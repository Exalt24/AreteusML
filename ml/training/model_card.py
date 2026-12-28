"""Generate a model card with metrics, bias considerations, and EU AI Act awareness.

Run with:
    python -m ml.training.model_card
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from textwrap import dedent

import pandas as pd
from loguru import logger
from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "ml" / "data" / "processed"
BENCHMARK_FILE = PROJECT_ROOT / "ml" / "models" / "onnx" / "benchmark_results.json"
ROBUSTNESS_FILE = PROJECT_ROOT / "results" / "robustness.json"

console = Console()

# ---------------------------------------------------------------------------
# Template
# ---------------------------------------------------------------------------
MODEL_CARD_TEMPLATE = dedent("""\
    # Model Card: AreteusML Banking Intent Classifier

    **Generated:** {generated_date}

    ## Model Description

    Fine-tuned **ModernBERT-base** (`answerdotai/ModernBERT-base`) for intent
    classification on the Banking77 dataset. The model classifies customer
    banking queries into 77 intent categories to support automated routing
    and customer service workflows.

    - **Architecture:** ModernBERT-base (encoder-only transformer)
    - **Task:** Multi-class text classification (77 classes)
    - **Data:** Banking77, {data_counts}
    - **Language:** English
    - **Fine-tuning:** Class-weighted cross-entropy loss with early stopping

    ## Intended Use

    - **Primary:** Research and educational demonstration of production ML
      pipeline practices (data validation, experiment tracking, model export,
      explainability).
    - **Secondary:** Prototyping automated intent routing for banking chatbots.
    - **Out of scope:** Direct deployment in production financial systems
      without additional validation, multilingual support, or handling of
      adversarial/out-of-distribution inputs.

    ## Performance Metrics

    {served_line}[Try it in the browser](https://areteusml.streamlit.app).

    ### ModernBERT (Fine-tuned, full precision)
    {modernbert_metrics}

    ### Classical Baselines (TF-IDF)
    {baseline_metrics}

    ### ONNX Export Benchmarks
    {onnx_benchmarks}

    ## Training Details

    - **Optimizer:** AdamW with batches of 16 on cards with 12 GB or more; Adafactor with batches of 2
      below that. Both use 32 messages per weight update.
    - **Learning rate:** 2e-5, cosine schedule, 10% warm-up, weight decay 0.01
    - **Epochs:** Up to 10 with early stopping on validation macro F1 (patience 3)
    - **Class weighting:** Inverse frequency weights to handle class imbalance
    - **Evaluation:** The official Banking77 test file, scored once after training
    - **Experiment tracking:** MLflow
    - **Seed:** 42

    ## Limitations

    - **Domain specificity:** Trained exclusively on banking queries; will not
      generalize to other domains without fine-tuning.
    - **Language:** English only. No multilingual capability.
    - **Class granularity:** Some Banking77 classes are semantically overlapping
      (e.g., "card_arrival" vs "card_delivery_estimate"), which creates an
      inherent ceiling on achievable accuracy.
    - **Input length:** Trained on messages cut at 64 tokens; long messages are outside what it saw.
    {typing_limits}
    - **Temporal drift:** Training data is static; real-world banking language
      evolves and may degrade performance over time.

    ## Bias Considerations

    - **Dataset bias:** Banking77 is crowd-sourced and may not represent the
      full diversity of real banking customers (accents, dialects, phrasing
      patterns across demographics).
    - **Class imbalance:** Some intents are underrepresented. Training weights the
      loss by intent. Over five training seeds the mean test accuracy was 92.6% with the weighting and 92.9% without it,
      and seed by seed the gap went either way (under 1 point), so the weighting shows no clear effect;
      `scripts/rigor_ablations.py` runs the comparison.
    - **Fairness:** No explicit fairness auditing has been performed across
      protected attributes (age, gender, ethnicity). Any production deployment
      should include bias testing with representative user populations.
    - **Geographic bias:** Training data skews toward English-speaking banking
      terminology and may not reflect banking practices in all regions.

    ## Ethical Considerations

    - This model processes financial-domain text. Misclassification could lead
      to incorrect routing of sensitive customer requests (e.g., fraud reports
      being routed to general inquiries).
    - The model should always be paired with a human fallback mechanism in any
      customer-facing deployment.

    ## EU AI Act Risk Classification Awareness

    Under the EU AI Act framework:

    - **Risk category:** This model would likely fall under **limited risk** if
      used for internal routing assistance, or **high risk** if used as part of
      a system that makes or influences decisions about financial services
      access.
    - **Transparency:** Users interacting with a system powered by this model
      should be informed they are interacting with an AI system.
    - **Human oversight:** A human-in-the-loop is recommended for any
      consequential decisions based on model predictions.
    - **Data governance:** Training data (Banking77, CC BY 4.0, PolyAI) is publicly
      available.

    ## How to Use

    With a model you trained (`python -m ml.training.train`). The published release holds only the INT8 ONNX
    export, which the API serves.

    ```python
    from transformers import pipeline

    clf = pipeline("text-classification", model="ml/models/production")
    result = clf("I need to activate my new card")
    print(result)
    ```

    ## Citation

    ```
    @inproceedings{{casanueva2020efficient,
        title={{Efficient Intent Detection with Dual Sentence Encoders}},
        author={{Casanueva et al.}},
        booktitle={{NLP for ConvAI - ACL 2020}},
        year={{2020}}
    }}
    ```
""")


def _format_metrics(metrics: dict, prefix: str = "") -> str:
    """Format a metrics dict as a markdown table."""
    if not metrics:
        return "_No metrics available._"

    lines = ["| Metric | Value |", "|--------|-------|"]
    for key, value in sorted(metrics.items()):
        display_key = key.replace(prefix, "").replace("_", " ").title()
        if isinstance(value, float):
            lines.append(f"| {display_key} | {value:.4f} |")
        else:
            lines.append(f"| {display_key} | {value} |")
    return "\n".join(lines)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def data_counts() -> str:
    """Row counts from the splits on disk, so the card cannot drift from the data."""
    paths = [DATA_DIR / f"{name}.parquet" for name in ("train", "val", "test")]
    if not all(p.exists() for p in paths):
        return "splits not built yet (run `python -m ml.data.load_data`)"
    train, val, test = (len(pd.read_parquet(p)) for p in paths)
    return f"{train:,} training, {val:,} validation and {test:,} official test messages"


def format_baselines(results: dict) -> str:
    if not results:
        return "_No metrics available._"
    lines = ["| Model | Accuracy | F1 macro |", "|-------|---------:|---------:|"]
    for name, m in sorted(results.items(), key=lambda item: item[1]["f1_macro"], reverse=True):
        lines.append(f"| {name} | {m['accuracy']:.4f} | {m['f1_macro']:.4f} |")
    return "\n".join(lines)


def load_onnx_benchmarks() -> str:
    """Load ONNX benchmark results if available."""
    benchmark_path = BENCHMARK_FILE
    if not benchmark_path.exists():
        return "_ONNX benchmarks not yet generated. Run `python -m ml.training.export_onnx`._"

    with open(benchmark_path) as f:
        results = json.load(f)

    lines = [
        "| Variant | Latency (ms/sample) | Speedup |",
        "|---------|--------------------:|--------:|",
        f"| PyTorch FP32 | {results['pytorch_fp32_ms']:.2f} | 1.00x |",
        f"| ONNX FP32 | {results['onnx_fp32_ms']:.2f} | {results['speedup_onnx_fp32']:.2f}x |",
        f"| ONNX INT8 | {results['onnx_int8_ms']:.2f} | {results['speedup_onnx_int8']:.2f}x |",
    ]
    served = results.get("onnx_int8_test")
    if served:
        lines += [
            "",
            f"The INT8 model the API serves scores {served['accuracy']:.4f} accuracy and "
            f"{served['f1_macro']:.4f} macro F1 on the {served['test_rows']:,} test messages.",
        ]
    return "\n".join(lines)


def served_line() -> str:
    """The score of the model people actually get, ahead of the full precision table."""
    served = _read_json(BENCHMARK_FILE).get("onnx_int8_test")
    if not served:
        return ""
    return (
        f"**The served INT8 model is right on {served['accuracy']:.1%} of the {served['test_rows']:,} test messages.** "
    )


def typing_limits() -> str:
    """What typos and capitals cost, from the file ml.training.robustness writes."""
    scores = _read_json(ROBUSTNESS_FILE).get("accuracy")
    if not scores:
        return "- **Typing mistakes and capitals:** Not measured. Run `python -m ml.training.robustness`."
    return (
        f"- **Typing mistakes:** On the test file the INT8 model scores {scores['as_written']:.1%} as written, "
        f"{scores['one_typo']:.1%} with one\n  typo in each message and {scores['two_typos']:.1%} with two "
        "(`results/robustness.json`).\n"
        f"- **Capitals:** The model is case sensitive: {scores['all_capitals_unchanged']:.1%} on the test file "
        "typed all in capitals. The API\n  lowers each line typed mostly in capitals before the model reads it, "
        f"which scores {scores['all_capitals_as_served']:.1%}."
    )


def main() -> None:
    """Generate the model card markdown file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    modernbert_metrics = _read_json(OUTPUT_DIR / "modernbert" / "test_metrics.json")
    baseline_metrics = _read_json(OUTPUT_DIR / "baseline" / "baseline_metrics.json")
    onnx_benchmarks = load_onnx_benchmarks()

    card = MODEL_CARD_TEMPLATE.format(
        generated_date=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        served_line=served_line(),
        modernbert_metrics=_format_metrics(modernbert_metrics),
        baseline_metrics=format_baselines(baseline_metrics),
        data_counts=data_counts(),
        onnx_benchmarks=onnx_benchmarks,
        typing_limits=typing_limits(),
    )

    output_path = OUTPUT_DIR / "MODEL_CARD.md"
    output_path.write_text(card, encoding="utf-8")

    console.print(f"\n[green]Model card saved to {output_path}[/green]")
    logger.success(f"Model card generated at {output_path}")


if __name__ == "__main__":
    main()
