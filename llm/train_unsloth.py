"""The same QLoRA run as `train_qlora.py`, with the model loaded and the adapter attached through Unsloth.

Unsloth swaps in its own fast kernels and its own gradient checkpointing; the data, the loss mask, the loop and the
adapter shape (rank 16 on every attention and MLP projection) are the ones from `train_qlora.py`, so the two runs are
comparable and the adapter this writes is a normal PEFT adapter that `llm/serve.py` loads.

    python -m llm.train_unsloth --out /work/out/adapter-unsloth --limit 1000
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from unsloth import FastLanguageModel  # isort: skip  (Unsloth must be imported before transformers and peft)

import torch

from llm.data import splits
from llm.train_qlora import BASE, batches, encode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=1400)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    model, tok = FastLanguageModel.from_pretrained(
        a.base, max_seq_length=a.max_len, load_in_4bit=True, dtype=torch.bfloat16
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    model.print_trainable_parameters()

    train_df, _, _ = splits()
    if a.limit:
        train_df = train_df.sample(a.limit, random_state=42)
    rows = [encode(tok, t, int(y), a.max_len) for t, y in zip(train_df["text"], train_df["label"], strict=True)]

    import bitsandbytes as bnbs

    opt = bnbs.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps_total = math.ceil(len(rows) / (a.bs * a.accum))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 10) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / max(1, steps_total))))
    )

    FastLanguageModel.for_training(model)
    log, step, t0, run_loss = [], 0, time.time(), 0.0
    random.shuffle(rows)
    for micro, (ids, lab, att) in enumerate(batches(rows, a.bs, tok.pad_token_id), start=1):
        out = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda())
        (out.loss / a.accum).backward()
        run_loss += out.loss.item()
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

    out_dir = Path(a.out)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    (out_dir / "train_log.json").write_text(
        json.dumps(
            {"base": a.base, "trainer": "unsloth", "rows": len(rows), "steps": steps_total, "log": log}, indent=1
        )
    )
    print("saved", out_dir, flush=True)


if __name__ == "__main__":
    main()
