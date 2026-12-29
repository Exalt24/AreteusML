"""QLoRA fine-tune of a small instruct model (Qwen2.5 1.5B by default, --base takes a larger one) on Banking77 intent labels.

The base model is loaded in 4-bit NF4, the LoRA adapter (rank 16 on every attention and MLP projection)
is the only thing trained, and the loss is taken on the answer tokens only. Plain PyTorch loop on purpose:
every step is visible and nothing depends on a trainer library's version.

    python -m llm.train_qlora --out /work/out/adapter
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from llm.data import messages, splits
from ml.training.labels import LABEL_NAMES

BASE = "Qwen/Qwen2.5-1.5B-Instruct"


def load_jsonl_rows(path: str):
    """Rows written by `llm/synth.py`: one JSON object per line with `text` and `label` (the intent name)."""
    import pandas as pd

    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    index = {n: i for i, n in enumerate(LABEL_NAMES)}
    return pd.DataFrame({"text": [r["text"] for r in rows], "label": [index[r["label"]] for r in rows]})


def encode(tok, text: str, label: int, max_len: int) -> dict:
    """Prompt tokens get label -100, so the loss is on the intent name and the end token only."""
    prompt = tok.apply_chat_template(messages(text), tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages(text, label), tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
    return {"input_ids": f_ids, "labels": labels[: len(f_ids)]}


def batches(rows: list[dict], bs: int, pad: int):
    for i in range(0, len(rows), bs):
        chunk = rows[i : i + bs]
        n = max(len(r["input_ids"]) for r in chunk)
        ids = torch.full((len(chunk), n), pad)
        lab = torch.full((len(chunk), n), -100)
        att = torch.zeros((len(chunk), n), dtype=torch.long)
        for j, r in enumerate(chunk):
            k = len(r["input_ids"])
            ids[j, :k] = torch.tensor(r["input_ids"])
            lab[j, :k] = torch.tensor(r["labels"])
            att[j, :k] = 1
        yield ids, lab, att


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=1400)
    ap.add_argument("--limit", type=int, default=0, help="train on this many rows only (smoke run)")
    ap.add_argument(
        "--data", default=None, help="jsonl of {text, label (intent name)} rows to train on instead of Banking77"
    )
    a = ap.parse_args()

    # Batches differ in length, and PyTorch's cache grew to 11.7 GB of a 16 GB card until bitsandbytes, which allocates outside it,
    # ran out at step 20 of one data set. Expandable segments keep the cache near 6 GB. Read at the first CUDA allocation.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    random.seed(42)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(a.base)
    if a.data:
        train_df = load_jsonl_rows(a.data)
    else:
        train_df, _, _ = splits()
    if a.limit:
        train_df = train_df.sample(min(a.limit, len(train_df)), random_state=42)
    rows = [encode(tok, t, int(y), a.max_len) for t, y in zip(train_df["text"], train_df["label"], strict=True)]

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        a.base, quantization_config=bnb, dtype=torch.bfloat16, device_map={"": 0}
    )
    # Non-reentrant checkpointing: the reentrant default fails with "does not require grad" on this transformers and peft pair.
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    model.print_trainable_parameters()

    import bitsandbytes as bnbs

    opt = bnbs.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps_total = math.ceil(len(rows) * a.epochs / (a.bs * a.accum))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 10) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / max(1, steps_total))))
    )

    log, step, micro, t0, run_loss = [], 0, 0, time.time(), 0.0
    model.train()
    epoch = 0
    while step < steps_total:
        random.shuffle(rows)
        for ids, lab, att in batches(rows, a.bs, tok.pad_token_id):
            out = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda())
            (out.loss / a.accum).backward()
            run_loss += out.loss.item()
            micro += 1
            if micro % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == steps_total:
                    rec = {
                        "step": step,
                        "of": steps_total,
                        "loss": round(run_loss / (10 * a.accum), 4) if step % 10 == 0 else None,
                        "seconds": round(time.time() - t0),
                        "gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                    }
                    run_loss = 0.0
                    log.append(rec)
                    print(json.dumps(rec), flush=True)
                if step >= steps_total:
                    break
        epoch += 1

    out_dir = Path(a.out)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    (out_dir / "train_log.json").write_text(
        json.dumps({"base": a.base, "rows": len(rows), "steps": steps_total, "log": log}, indent=1)
    )
    print("saved", out_dir, flush=True)


if __name__ == "__main__":
    main()
