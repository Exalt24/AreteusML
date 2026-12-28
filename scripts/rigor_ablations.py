"""How much of the headline is luck, does class weighting help, and what does a cheap model reach?

Run from the repository root, after `uv run python -m ml.data.load_data` and `uv run python scripts/download_model.py`
(the released model that `cheap` is compared with):

    uv run python scripts/rigor_ablations.py cheap       # CPU: TF-IDF and frozen sentence embeddings plus a linear head,
                                                         # then the released model and paired tests against them
    uv run python scripts/rigor_ablations.py latency     # CPU: time per message of the alternative encoders
    uv run python scripts/rigor_ablations.py finetune    # GPU: the next missing run of the seed and class-weight grid
    uv run python scripts/rigor_ablations.py summary     # writes results/rigor_ablations.json

`finetune` trains one model per call with the recipe of ml/training/train.py, so the card runs one job at a
time: repeat it until it says the grid is complete. Every choice is made on the validation split.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if len(sys.argv) > 1 and (
    sys.argv[1] in ("cheap", "released", "latency") or "--dry-run" in sys.argv or "--export-only" in sys.argv
):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # an empty value would unset the variable on Windows

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from ml.data.load_data import load_banking77
from ml.utils.reproducibility import SEED, set_seed

WORK = ROOT / "artifacts" / "rigor"
RESULTS = ROOT / "results" / "rigor_ablations.json"
DATA = ROOT / "ml" / "data" / "processed"
RELEASED = ROOT / "ml" / "models" / "onnx" / "int8"
MODERNBERT, DISTILBERT, DEBERTA = "answerdotai/ModernBERT-base", "distilbert-base-uncased", "microsoft/deberta-v3-base"
GRID = [(m, s, w) for m in (MODERNBERT, DISTILBERT) for s in (42, 43, 44, 45, 46) for w in ("on", "off")]
ENCODERS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
}
MAX_LENGTH = 64
TIMED = 100  # the same count ml/training/export_onnx.py times


def scores(y, p) -> dict:
    return {"accuracy": float(accuracy_score(y, p)), "f1_macro": float(f1_score(y, p, average="macro"))}


def save(name: str, value: dict) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{name}.json").write_text(json.dumps(value, indent=2), encoding="utf-8")


def per_message_ms(run, items) -> float:
    for item in items[:5]:  # warm-up, not counted
        run(item)
    start = time.perf_counter()
    for item in items:
        run(item)
    return (time.perf_counter() - start) / len(items) * 1000


def open_session(path: Path):
    import onnxruntime as ort

    try:
        from ml.int8 import session_options  # the repository's exact kernels for processors without VNNI

        options = session_options()
    except ImportError:
        options = ort.SessionOptions()
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def onnx_predictions(model_dir: Path, texts: list[str]) -> np.ndarray:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    session = open_session(model_dir / "model.onnx")
    out = []
    for text in texts:
        enc = tokenizer(text, return_tensors="np", truncation=True, max_length=MAX_LENGTH)
        feed = {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask")}
        out.append(int(session.run(None, feed)[0].argmax()))
    return np.array(out)


def onnx_latency(model_dir: Path, texts: list[str]) -> float:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    session = open_session(model_dir / "model.onnx")

    def run(text):
        enc = tokenizer(text, return_tensors="np", truncation=True, max_length=MAX_LENGTH)
        session.run(None, {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask")})

    return per_message_ms(run, texts)


# ---------------------------------------------------------------------------
# Cheap baselines (CPU)
# ---------------------------------------------------------------------------
def export_embedder(st, folder: Path) -> Path:
    """The sentence encoder, pooling included, as an INT8 ONNX graph."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    pooling = st[1].get_config_dict()["pooling_mode"]
    if pooling not in ("mean", "cls"):
        raise ValueError(f"unexpected pooling {pooling}")

    class Embed(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, input_ids, attention_mask):
            hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            if pooling == "cls":
                vec = hidden[:, 0]
            else:
                mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
                vec = (hidden * mask).sum(1) / mask.sum(1)
            return torch.nn.functional.normalize(vec, dim=-1)

    folder.mkdir(parents=True, exist_ok=True)
    enc = st.tokenizer("a short test message", return_tensors="pt")
    torch.onnx.export(
        Embed(st[0].auto_model).eval(),
        (enc["input_ids"], enc["attention_mask"]),
        str(folder / "fp32.onnx"),
        input_names=["input_ids", "attention_mask"],
        output_names=["embedding"],
        dynamic_axes={
            "input_ids": {0: "b", 1: "s"},
            "attention_mask": {0: "b", 1: "s"},
            "embedding": {0: "b"},
        },
        opset_version=18,
        dynamo=False,
    )
    quantize_dynamic(folder / "fp32.onnx", folder / "model.onnx", weight_type=QuantType.QInt8, per_channel=True)
    st.tokenizer.save_pretrained(folder)
    return folder


FAMILIES = ("tfidf", "tfidf-word-char", *ENCODERS)


def official_split():
    """The official files, and a function that draws a train/validation split the way load_data.py does."""
    from sklearn.model_selection import train_test_split

    train_file, test = load_banking77()
    labels = train_file["label"].to_numpy()

    def split(seed):
        return train_test_split(np.arange(len(train_file)), test_size=0.15, stratify=labels, random_state=seed)

    saved = pd.read_parquet(DATA / "train.parquet")["text"].tolist()
    if train_file["text"].iloc[split(SEED)[0]].tolist() != saved:
        raise SystemExit("The split on disk differs from the one this script draws; run ml.data.load_data again.")
    return train_file, test, split


def cheap(family: str) -> None:
    """One cheap system: chosen on validation, then re-run on five splits with class weights on and off."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion
    from sklearn.svm import LinearSVC

    warnings.filterwarnings("ignore")
    set_seed(SEED)
    train_file, test, split = official_split()
    y_all, y_test = train_file["label"].to_numpy(), test["label"].to_numpy()
    texts, test_texts = train_file["text"].tolist(), test["text"].tolist()
    idx = np.arange(len(texts))
    tr42, va42 = split(SEED)
    counts = np.bincount(y_all[tr42], minlength=77)
    rare = np.argsort(counts, kind="stable")[:15]  # the intents with the fewest training messages

    def full_scores(y, p):
        return {**scores(y, p), "rare15_f1": float(f1_score(y, p, labels=rare, average="macro"))}

    def classifier(kind, c, weight):
        if kind == "svm":
            return LinearSVC(C=c, class_weight=weight, random_state=SEED, max_iter=5000)
        return LogisticRegression(C=c, class_weight=weight, max_iter=5000, random_state=SEED)

    def vectorizer():
        if family == "tfidf":
            return TfidfVectorizer(max_features=10_000, ngram_range=(1, 2), sublinear_tf=True)
        chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
        return FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)), ("c", chars)])

    st = None
    if family in ENCODERS:
        from sentence_transformers import SentenceTransformer

        st = SentenceTransformer(ENCODERS[family], device="cpu")
        x_all, x_held = (st.encode(t, batch_size=64, normalize_embeddings=True) for t in (texts, test_texts))

    def features(train_rows):
        """A function giving the rows' features, and the test features."""
        if st is not None:
            return (lambda rows: x_all[rows]), x_held
        vec = vectorizer().fit([texts[i] for i in train_rows])
        return (lambda rows: vec.transform([texts[i] for i in rows])), vec.transform(test_texts)

    if st is None:
        grid = [("svm", c) for c in (0.1, 0.3, 1, 3, 10)] + [("logreg", c) for c in (1, 3, 10, 30, 100)]
    else:
        grid = [("logreg", c) for c in (3, 10, 30, 100, 300)] + [("svm", c) for c in (0.3, 1, 3, 10)]
    x_of, x_test = features(tr42)
    x_train, x_val = x_of(tr42), x_of(va42)
    tried = []
    for kind, c in grid:
        for weight in ("balanced", None):
            fitted = classifier(kind, c, weight).fit(x_train, y_all[tr42])
            val = full_scores(y_all[va42], fitted.predict(x_val))
            tried.append({"clf": kind, "C": c, "class_weight": weight, "val": val})
    best = max(tried, key=lambda r: r["val"]["f1_macro"])
    kind, c, weighting = best["clf"], best["C"], best["class_weight"]
    head = classifier(kind, c, weighting).fit(x_train, y_all[tr42])
    pred = head.predict(x_test)
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(WORK / f"pred__{family}.npy", pred)

    rows = []
    for seed in (42, 43, 44, 45, 46):  # new train/validation draws, the chosen setting
        train_rows, _ = split(seed)
        x_of_seed, x_test_seed = features(train_rows)
        for weight in ("balanced", None):
            fitted = classifier(kind, c, weight).fit(x_of_seed(train_rows), y_all[train_rows])
            rows.append(
                {"split_seed": seed, "class_weight": weight, **full_scores(y_test, fitted.predict(x_test_seed))}
            )
    x_of_all, x_test_all = features(idx)
    whole = classifier(kind, c, weighting).fit(x_of_all(idx), y_all)

    out = {
        "chosen_on_validation": best,
        "tried": len(tried),
        "test": full_scores(y_test, pred),
        "test_over_five_splits": rows,
        "trained_on_the_whole_official_train_file": full_scores(y_test, whole.predict(x_test_all)),
        "train_rows_per_intent": [int(counts.min()), int(counts.max())],
    }

    # Time per message, one at a time, end to end
    timed = test_texts[:TIMED]
    if st is None:
        vec = vectorizer().fit([texts[i] for i in tr42])
        out["ms_per_message"] = per_message_ms(lambda t: head.predict(vec.transform([t])), timed)
    else:
        out["ms_per_message"] = per_message_ms(lambda t: head.predict(st.encode([t], normalize_embeddings=True)), timed)
        folder = export_embedder(st, WORK / "onnx" / family)
        session = open_session(folder / "model.onnx")

        def embed(text):
            enc = st.tokenizer(text, return_tensors="np", truncation=True, max_length=st.max_seq_length)
            return session.run(None, {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask")})[0]

        q_head = classifier(kind, c, weighting).fit(np.vstack([embed(texts[i]) for i in tr42]), y_all[tr42])
        q_pred = q_head.predict(np.vstack([embed(t) for t in test_texts]))
        np.save(WORK / f"pred__{family}-int8.npy", q_pred)
        out["int8"] = {
            "test": full_scores(y_test, q_pred),
            "ms_per_message": per_message_ms(lambda t: q_head.predict(embed(t)), timed),
            "megabytes": round((folder / "model.onnx").stat().st_size / 1e6, 1),
        }
        shutil.rmtree(folder, ignore_errors=True)
    save(f"cheap__{family}", out)
    print(family, json.dumps({k: out[k] for k in ("chosen_on_validation", "test", "ms_per_message")}), flush=True)


def released() -> None:
    """The released INT8 model on this machine, and paired tests against the cheap systems' saved answers."""
    from scipy.stats import binomtest

    train_file, test, _ = official_split()
    y_test, test_texts = test["label"].to_numpy(), test["text"].tolist()
    pred = onnx_predictions(RELEASED, test_texts)
    np.save(WORK / "pred__released.npy", pred)
    right = pred == y_test
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(y_test), size=(10_000, len(y_test)))

    def plain(text):
        return " ".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())

    known = {plain(t) for t in train_file["text"]}
    repeated = np.array([plain(t) in known for t in test_texts])
    out = {
        "test": scores(y_test, pred),
        "accuracy_95ci_bootstrap_over_test_rows": [float(v) for v in np.percentile(right[draws].mean(1), [2.5, 97.5])],
        "ms_per_message": onnx_latency(RELEASED, test_texts[:TIMED]),
        "test_rows_also_in_the_train_file": int(repeated.sum()),
        "accuracy_without_them": float(right[~repeated].mean()),
        "paired": {},
    }
    for path in sorted(WORK.glob("pred__*.npy")):
        name = path.stem.removeprefix("pred__")
        if name == "released":
            continue
        other = np.load(path) == y_test
        only_released, only_other = int((right & ~other).sum()), int((~right & other).sum())
        diff = (right.astype(float) - other.astype(float))[draws].mean(1)
        out["paired"][name] = {
            "accuracy_points": float((right.mean() - other.mean()) * 100),
            "95ci_points": [float(v) * 100 for v in np.percentile(diff, [2.5, 97.5])],
            "only_released_right": only_released,
            "only_other_right": only_other,
            "mcnemar_exact_p": float(binomtest(only_released, only_released + only_other).pvalue),
        }
    save("released", out)
    print(json.dumps(out, indent=2))


# ---------------------------------------------------------------------------
# Latency of the alternative encoders (CPU, 77-way head, accuracy not involved)
# ---------------------------------------------------------------------------
def latency() -> None:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    set_seed(SEED)
    texts = pd.read_parquet(DATA / "test.parquet")["text"].tolist()[:TIMED]
    reference = AutoTokenizer.from_pretrained(MODERNBERT)
    out = {}
    for hub in (MODERNBERT, DISTILBERT, DEBERTA):
        model = AutoModelForSequenceClassification.from_pretrained(hub, num_labels=77, dtype=torch.float32).eval()
        try:
            tokenizer = AutoTokenizer.from_pretrained(hub)
            batches = [dict(tokenizer(t, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)) for t in texts]
            inputs = "own tokenizer"
        except Exception:  # DeBERTa needs sentencepiece, which the project does not install
            lengths = [len(reference(t, truncation=True, max_length=MAX_LENGTH)["input_ids"]) for t in texts]
            rng = np.random.default_rng(SEED)
            batches = [
                {
                    "input_ids": torch.tensor(rng.integers(5, model.config.vocab_size, size=(1, n))),
                    "attention_mask": torch.ones((1, n), dtype=torch.long),
                }
                for n in lengths
            ]
            inputs = "random ids of the same lengths as ModernBERT's tokens"
        with torch.no_grad():
            runs = [
                per_message_ms(
                    lambda b, m=model: m(input_ids=b["input_ids"], attention_mask=b["attention_mask"]), batches
                )
                for _ in range(3)
            ]
        out[hub] = {
            "pytorch_fp32_ms_median_of_3": float(np.median(runs)),
            "runs": [float(r) for r in runs],
            "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
            "inputs": inputs,
        }
        print(hub, json.dumps(out[hub]), flush=True)
    save("latency", out)


# ---------------------------------------------------------------------------
# Seed and class-weight grid (GPU), the recipe of ml/training/train.py
# ---------------------------------------------------------------------------
def tag_of(model: str, seed: int, weights: str) -> str:
    return f"{model.split('/')[-1]}__seed{seed}__weights_{weights}"


def int8_of(model, tokenizer, folder: Path) -> tuple[Path, str]:
    """The repository's ONNX export; its INT8 rule is for ModernBERT, other encoders get plain dynamic INT8."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    from ml.training import export_onnx

    export_onnx.ONNX_DIR = folder
    fp32 = export_onnx.export_to_onnx(model, tokenizer)
    if model.config.model_type == "modernbert":
        return export_onnx.quantize_int8(fp32, model.config), "repository rule"
    int8 = folder / "int8"
    int8.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(fp32 / "model.onnx", int8 / "model.onnx", weight_type=QuantType.QInt8, per_channel=True)
    tokenizer.save_pretrained(int8)
    return int8, "plain dynamic quantization"


def score_export(model_dir: Path, run_dir: Path) -> dict:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    test = pd.read_parquet(DATA / "test.parquet")
    texts = test["text"].tolist()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to("cpu").eval()
    int8, rule = int8_of(model, tokenizer, run_dir / "onnx")
    pred = onnx_predictions(int8, texts)
    np.save(run_dir / "test_pred_int8.npy", pred)
    out = {
        "test": scores(test["label"], pred),
        "ms_per_message": onnx_latency(int8, texts[:TIMED]),
        "quantization": rule,
    }
    shutil.rmtree(run_dir / "onnx", ignore_errors=True)
    return out


def finetune(model_name: str, seed: int, weights: str, dry_run: bool) -> None:
    from sklearn.utils.class_weight import compute_class_weight
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        EarlyStoppingCallback,
        TrainingArguments,
    )

    from ml.training import train as recipe

    run_dir = WORK / "runs" / tag_of(model_name, seed, weights)
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    names = recipe.load_label_names()
    train_df, val_df, test_df = recipe.load_splits()
    class_weights = compute_class_weight("balanced", classes=np.arange(len(names)), y=train_df["label"].values)
    if weights == "off":
        class_weights = np.ones(len(names))  # same loss code path, every intent counted alike
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def encode(df):
        enc = tokenizer(df["text"].tolist(), truncation=True, padding=True, max_length=recipe.MAX_LENGTH)
        return recipe.Banking77Dataset(enc, df["label"].tolist())

    train_set, val_set = encode(train_df), encode(val_df)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(names),
        id2label=dict(enumerate(names)),
        label2id={n: i for i, n in enumerate(names)},
        dtype=torch.float32,
    )
    gpu = torch.cuda.is_available()
    settings = recipe.memory_settings(torch.cuda.get_device_properties(0).total_memory if gpu else None)
    args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=10,
        **settings,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        weight_decay=0.01,
        fp16=gpu,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1_macro",
        greater_is_better=True,
        save_total_limit=1,
        save_only_model=True,
        seed=seed,
        report_to="none",
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )
    if settings["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
    trainer = recipe.WeightedTrainer(
        class_weights=torch.tensor(class_weights, dtype=torch.float32),
        model=model,
        args=args,
        train_dataset=train_set,
        eval_dataset=val_set,
        processing_class=tokenizer,
        compute_metrics=recipe.make_hf_compute_metrics(names),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    if dry_run:
        print("dry run: data, model and trainer built;", len(train_set), "training rows,", settings)
        return
    if not gpu:
        raise SystemExit("No GPU found; this step is written for one.")
    start = time.time()
    trainer.train()
    seconds = time.time() - start
    epochs = [r for r in trainer.state.log_history if "eval_f1_macro" in r]
    val_pred = trainer.predict(val_set).predictions.argmax(-1)
    test_pred = trainer.predict(encode(test_df)).predictions.argmax(-1)
    np.save(run_dir / "test_pred.npy", test_pred)
    trainer.save_model(str(run_dir / "model"))
    tokenizer.save_pretrained(str(run_dir / "model"))
    shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
    result = {
        "model": model_name,
        "seed": seed,
        "class_weights": weights,
        "epochs_run": len(epochs),
        "best_epoch": max(epochs, key=lambda r: r["eval_f1_macro"])["epoch"],
        "train_seconds": round(seconds, 1),
        "val": scores(val_df["label"], val_pred),
        "test": scores(test_df["label"], test_pred),
    }
    del trainer, model
    torch.cuda.empty_cache()
    result["int8"] = score_export(run_dir / "model", run_dir)
    shutil.rmtree(run_dir / "model", ignore_errors=True)
    save(f"run__{run_dir.name}", result)
    print(json.dumps(result, indent=2))


def finished(model: str, seed: int, weights: str) -> bool:
    """Run on this machine, or already in the committed results."""
    if (WORK / f"run__{tag_of(model, seed, weights)}.json").exists():
        return True
    if not RESULTS.exists():
        return False
    runs = json.loads(RESULTS.read_text(encoding="utf-8")).get("runs", [])
    return any((r["model"], r["seed"], r["class_weights"]) == (model, seed, weights) for r in runs)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def spread(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "sample_std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def summary() -> None:
    out: dict = {"cheap": {}, "released": None, "latency": None, "finetune": {}, "runs": []}
    if RESULTS.exists():  # artifacts/ is not in git: keep the committed sections this machine has not re-run
        out.update(json.loads(RESULTS.read_text(encoding="utf-8")))
    kept_runs = {tag_of(r["model"], r["seed"], r["class_weights"]): r for r in out["runs"]}
    for path in sorted(WORK.glob("cheap__*.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        rows = {(r["split_seed"], r["class_weight"]): r for r in entry["test_over_five_splits"]}
        seeds = sorted({seed for seed, _ in rows})
        entry["balanced_minus_unweighted_same_split"] = {
            key: spread([rows[(s, "balanced")][key] - rows[(s, None)][key] for s in seeds])
            for key in ("accuracy", "f1_macro", "rare15_f1")
        }
        entry["balanced_over_splits"] = spread([rows[(s, "balanced")]["accuracy"] for s in seeds])
        out["cheap"][path.stem.removeprefix("cheap__")] = entry
    for name in ("released", "latency"):
        if (WORK / f"{name}.json").exists():
            out[name] = json.loads((WORK / f"{name}.json").read_text(encoding="utf-8"))
    for path in WORK.glob("run__*.json"):
        run = json.loads(path.read_text(encoding="utf-8"))
        kept_runs[tag_of(run["model"], run["seed"], run["class_weights"])] = run
    out["runs"] = [kept_runs[tag] for tag in sorted(kept_runs)]
    for model in sorted({r["model"] for r in out["runs"]}):
        by_weight = {
            w: {r["seed"]: r for r in out["runs"] if r["model"] == model and r["class_weights"] == w}
            for w in ("on", "off")
        }
        entry: dict = {}
        for weight, runs in by_weight.items():
            if not runs:
                continue
            rows = list(runs.values())
            entry[f"weights_{weight}"] = {
                "test_accuracy": spread([r["test"]["accuracy"] for r in rows]),
                "test_f1_macro": spread([r["test"]["f1_macro"] for r in rows]),
                "int8_accuracy": spread([r["int8"]["test"]["accuracy"] for r in rows]),
                "int8_f1_macro": spread([r["int8"]["test"]["f1_macro"] for r in rows]),
                "int8_ms_per_message": spread([r["int8"]["ms_per_message"] for r in rows]),
            }
        both = sorted(set(by_weight["on"]) & set(by_weight["off"]))
        if both:
            entry["on_minus_off_same_seed"] = {
                key: spread([by_weight["on"][s]["test"][key] - by_weight["off"][s]["test"][key] for s in both])
                for key in ("accuracy", "f1_macro")
            }
        out["finetune"][model] = entry
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["finetune"], indent=2))
    print(f"wrote {RESULTS}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["cheap", "released", "latency", "finetune", "summary"])
    parser.add_argument("--family", choices=FAMILIES, help="cheap: one system (default: all of them, then released)")
    parser.add_argument("--model", help="finetune: a hub id (default: the next missing run of the grid)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--weights", choices=["on", "off"], default="on")
    parser.add_argument("--dry-run", action="store_true", help="finetune: build everything, train nothing")
    parser.add_argument("--export-only", type=Path, help="finetune: score the INT8 export of a saved model folder")
    args = parser.parse_args()
    if args.part == "cheap":
        for family in [args.family] if args.family else FAMILIES:
            cheap(family)
        if not args.family:
            released()
    elif args.part == "released":
        released()
    elif args.part == "latency":
        latency()
    elif args.part == "summary":
        summary()
    elif args.export_only:
        run_dir = WORK / "runs" / "export_check"
        run_dir.mkdir(parents=True, exist_ok=True)
        print(json.dumps(score_export(args.export_only, run_dir), indent=2))
    else:
        chosen = (
            (args.model, args.seed, args.weights) if args.model else next((g for g in GRID if not finished(*g)), None)
        )
        if chosen is None:
            print("The grid is complete; run the summary step.")
        elif not args.dry_run and finished(*chosen):
            print("Already done:", tag_of(*chosen))
        else:
            finetune(*chosen, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
