"""Attention visualization for fine-tuned ModernBERT.

Extracts attention weights and creates token-level heatmaps showing
which tokens the model focuses on for classification.

Run with:
    python -m ml.explainability.attention_viz
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from loguru import logger
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "ml" / "models" / "production"
DATA_DIR = PROJECT_ROOT / "ml" / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "ml" / "explainability" / "outputs"

N_SAMPLES = 8
MAX_LENGTH = 128
PER_ROW = 14


def load_model() -> tuple:
    """Load fine-tuned model with attention output enabled."""
    logger.info(f"Loading model from {MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR,
        output_attentions=True,
        attn_implementation="eager",  # sdpa returns no attentions
    )
    model.eval()
    return model, tokenizer


def get_sample_texts(n: int = N_SAMPLES) -> list[str]:
    """Load diverse sample texts from the test split."""
    test_path = DATA_DIR / "test.parquet"
    if test_path.exists():
        df = pd.read_parquet(test_path)
        # Sample from different labels for diversity
        if "label" in df.columns:
            samples = df.groupby("label").first().reset_index()
            texts = samples["text"].tolist()[:n]
        else:
            texts = df["text"].tolist()[:n]
    else:
        logger.warning("Test data not found, using example texts")
        texts = [
            "I need to activate my new card",
            "Why was I charged twice for my purchase?",
            "How do I change my PIN number?",
            "I want to transfer money to another account",
        ]
    return texts[:n]


def extract_attention(model, tokenizer, text: str) -> tuple[np.ndarray, list[str], int]:
    """Extract how much attention each word receives in a single text.

    This model classifies from the mean of every token, so a word's figure is averaged over all the rows that
    look at it, not read from the first token's row.

    Returns
    -------
    attention : np.ndarray
        Last layer attention each word receives, averaged over heads and tokens and then scaled within the
        message so the lowest is 0 and the highest 1, shape (seq_len,).
    tokens : list[str]
        Decoded tokens.
    pred_label : int
        Predicted class index.
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)

    with torch.no_grad():
        outputs = model(**inputs)

    # outputs.attentions is a tuple of (n_layers,) each (batch, heads, seq, seq)
    last_layer_attn = outputs.attentions[-1]  # (1, heads, seq, seq)
    # Average across heads, then across the rows, which leaves what each token receives
    received = last_layer_attn[0].mean(dim=0).mean(dim=0).cpu().numpy()  # (seq_len,)

    # [CLS] and [SEP] are not words and take most of the attention, which flattens every real word's colour
    ids = inputs["input_ids"][0].tolist()
    keep = [i for i, token_id in enumerate(ids) if token_id not in tokenizer.all_special_ids]
    received = received[keep]

    # Normalize to [0, 1]
    scaled = (received - received.min()) / (received.max() - received.min() + 1e-8)

    # The tokenizer marks a leading space with U+0120; show each word piece without it
    tokens = [t.lstrip("\u0120") for t in tokenizer.convert_ids_to_tokens([ids[i] for i in keep])]
    pred_label = outputs.logits.argmax(dim=-1).item()

    return scaled, tokens, pred_label


def most_attended(tokens: list[str], attention: np.ndarray, count: int = 3) -> list[str]:
    """The word pieces a picture colours darkest, for someone who cannot see it. Punctuation is left out."""
    order = np.argsort(attention)[::-1]
    return [tokens[i] for i in order if any(c.isalnum() for c in tokens[i])][:count]


def plot_attention_heatmap(
    tokens: list[str],
    attention: np.ndarray,
    pred_label: int,
    label_map: dict | None,
    save_path: Path,
) -> None:
    """Create a horizontal token-level attention heatmap."""
    # A long message wraps onto more rows: one wide strip shrinks to unreadable type on the page.
    rows = [range(start, min(start + PER_ROW, len(tokens))) for start in range(0, len(tokens), PER_ROW)]
    fig, axes = plt.subplots(len(rows), 1, figsize=(8, 1.5 * len(rows) + 0.5), squeeze=False, layout="constrained")

    for ax, row in zip(axes[:, 0], rows, strict=True):
        values = np.full((1, PER_ROW if len(rows) > 1 else len(tokens)), np.nan)
        values[0, : len(row)] = attention[list(row)]
        im = ax.imshow(values, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(row)))
        ax.set_xticklabels([tokens[i] for i in row], rotation=45, ha="right", fontsize=10)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)

    label_str = label_map.get(pred_label, str(pred_label)) if label_map else str(pred_label)
    fig.suptitle(f"Predicted: {label_str.replace('_', ' ').rstrip('?')}", fontsize=11)

    fig.colorbar(im, ax=axes[:, 0], label="Scaled attention", shrink=0.8)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def load_label_map() -> dict | None:
    """Attempt to load label mapping from the model config."""
    config_path = MODEL_DIR / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        if "id2label" in config:
            return {int(k): v for k, v in config["id2label"].items()}
    return None


def main() -> None:
    """Generate attention visualizations for sample texts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model()
    label_map = load_label_map()
    texts = get_sample_texts()

    logger.info(f"Generating attention heatmaps for {len(texts)} samples...")

    samples = []
    for i, text in enumerate(texts):
        attention, tokens, pred_label = extract_attention(model, tokenizer, text)
        save_path = OUTPUT_DIR / f"attention_sample_{i}.png"
        plot_attention_heatmap(tokens, attention, pred_label, label_map, save_path)
        intent = label_map.get(pred_label, str(pred_label)) if label_map else str(pred_label)
        most = most_attended(tokens, attention)
        samples.append({"file": save_path.name, "message": text, "intent": intent, "most": most})
        logger.info(
            f"Sample {i}: '{text[:50]}...' -> {label_map.get(pred_label, pred_label) if label_map else pred_label}"
        )

    # What each picture shows, as text.
    (OUTPUT_DIR / "attention_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    logger.success(f"All attention visualizations saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
