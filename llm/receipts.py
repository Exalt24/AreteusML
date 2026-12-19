"""Extract fields from receipt images with a small open vision language model and score them against known truth.

Documents are a seeded sample of the CORD v2 test split (naver-clova-ix/cord-v2 on the Hugging Face hub, CC BY 4.0), real
photographed receipts with hand-checked field labels. The model (Qwen2-VL-2B-Instruct by default) is asked for JSON with the
total, subtotal, tax and the line items. A field is scored only on documents whose ground truth has it. Numbers are compared
as digit strings (so 1,591,600 and 1591600 match), item names as lower-case letters and digits.

    python -m llm.receipts --docs 50 --out docs/llm/results-receipts.json
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
from pathlib import Path

PROMPT = (
    "Read this receipt. Reply with JSON only, using these keys: "
    '"total" (the final amount to pay), "subtotal", "tax", and "items" (a list of {"name", "quantity", "price"}, one per '
    "printed line item, in the order printed). Write amounts as printed. Use null for anything not printed."
)


def digits(value) -> str:
    return re.sub(r"\D", "", str(value)) if value is not None else ""


def norm_name(value) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower()) if value is not None else ""


def parse_json(raw: str) -> dict | None:
    """The first JSON object in the model's reply, or None when there is none that parses."""
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        out = json.loads(raw[start : end + 1])
    except ValueError:
        return None
    return out if isinstance(out, dict) else None


def truth_fields(gt: dict) -> dict:
    """Fields we score, from a CORD `gt_parse` dict; a key is absent when the receipt does not have it."""
    menu = gt.get("menu", [])
    menu = [menu] if isinstance(menu, dict) else menu
    sub = gt.get("sub_total", {}) or {}
    tot = gt.get("total", {}) or {}
    out = {"item_count": len(menu)}
    if tot.get("total_price"):
        out["total"] = digits(tot["total_price"])
    if sub.get("subtotal_price"):
        out["subtotal"] = digits(sub["subtotal_price"])
    if sub.get("tax_price"):
        out["tax"] = digits(sub["tax_price"])
    if menu and menu[0].get("nm"):
        out["first_item_name"] = norm_name(menu[0]["nm"])
    if menu and menu[0].get("price"):
        out["first_item_price"] = digits(menu[0]["price"])
    return out


def predicted_fields(pred: dict | None) -> dict:
    if not pred:
        return {}
    items = pred.get("items") if isinstance(pred.get("items"), list) else []
    items = [i for i in items if isinstance(i, dict)]
    out = {
        "total": digits(pred.get("total")),
        "subtotal": digits(pred.get("subtotal")),
        "tax": digits(pred.get("tax")),
        "item_count": len(items),
    }
    if items:
        out["first_item_name"] = norm_name(items[0].get("name"))
        out["first_item_price"] = digits(items[0].get("price"))
    return out


def score(truths: list[dict], preds: list[dict]) -> dict:
    """Per field: documents with that field in the truth, and how many the model got exactly right."""
    fields = ["total", "subtotal", "tax", "item_count", "first_item_name", "first_item_price"]
    res = {}
    for f in fields:
        n = sum(f in t for t in truths)
        ok = sum(f in t and p.get(f) == t[f] for t, p in zip(truths, preds, strict=True))
        res[f] = {"documents": n, "correct": ok, "accuracy": round(ok / n, 4) if n else None}
    return res


def main() -> None:
    import pandas as pd
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--docs", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    path = hf_hub_download(
        "naver-clova-ix/cord-v2", "data/test-00000-of-00001-9c204eb3f4e11791.parquet", repo_type="dataset"
    )
    df = pd.read_parquet(path).sample(a.docs, random_state=42).reset_index(drop=True)
    proc = AutoProcessor.from_pretrained(a.model, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
    model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}).eval()

    truths, preds, records, secs, valid = [], [], [], [], 0
    for i, row in df.iterrows():
        img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        gt = json.loads(row["ground_truth"])["gt_parse"]
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True)
        enc = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=700, do_sample=False)
        secs.append(time.perf_counter() - t0)
        raw = proc.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)[0]
        parsed = parse_json(raw)
        valid += parsed is not None
        truths.append(truth_fields(gt))
        preds.append(predicted_fields(parsed))
        records.append({"doc": int(i), "truth": truths[-1], "predicted": preds[-1], "seconds": round(secs[-1], 1)})
        print(f"{i + 1}/{len(df)} {secs[-1]:.1f}s", flush=True)

    res = {
        "model": a.model,
        "dataset": "naver-clova-ix/cord-v2 test, seeded sample",
        "documents": len(df),
        "valid_json": valid,
        "seconds_per_document": round(sum(secs) / len(secs), 2),
        "fields": score(truths, preds),
        "all_three_amounts_right": sum(
            all(f not in t or p.get(f) == t[f] for f in ("total", "subtotal", "tax")) and "total" in t
            for t, p in zip(truths, preds, strict=True)
        ),
        "examples": records[:5],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}))


if __name__ == "__main__":
    main()
