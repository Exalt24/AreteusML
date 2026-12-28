"""The QLoRA run of `llm/train_qlora.py` spread over several GPUs with PyTorch DistributedDataParallel.

Every process holds its own 4-bit copy of the base model on its own GPU and trains the same rank 16 adapter. Each process takes a different slice of the rows and DistributedDataParallel
averages the adapter gradients before every optimizer step, so with two GPUs and half the accumulation the step is still 8 rows. The compute type is float16 so that it also runs on cards
without bfloat16.

    torchrun --nproc_per_node=2 -m llm.train_ddp --out out/adapter-2gpu --limit 1000 --bs 4 --accum 1
    torchrun --nproc_per_node=1 -m llm.train_ddp --out out/adapter-1gpu --limit 1000 --bs 4 --accum 2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path


def shard(rows: list, rank: int, world: int) -> list:
    """The rows one process trains on. Every process gets the same count, so none waits on a step the others do not have."""
    keep = len(rows) // world * world
    return rows[:keep][rank::world]


def steps_for(n_rows: int, epochs: float, bs: int, accum: int, world: int) -> int:
    """Optimizer steps when one step covers `bs * accum * world` rows."""
    return math.ceil(n_rows * epochs / (bs * accum * world))


def main() -> None:
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.nn.parallel import DistributedDataParallel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from llm.data import splits
    from llm.train_qlora import BASE, batches, encode

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=1400)
    ap.add_argument("--limit", type=int, default=1000)
    a = ap.parse_args()

    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    dist.init_process_group("nccl")
    torch.cuda.set_device(local)
    random.seed(42)
    torch.manual_seed(42)

    tok = AutoTokenizer.from_pretrained(a.base)
    train_df, _, _ = splits()
    if a.limit:
        train_df = train_df.sample(min(a.limit, len(train_df)), random_state=42)
    rows = [encode(tok, t, int(y), a.max_len) for t, y in zip(train_df["text"], train_df["label"], strict=True)]

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        a.base, quantization_config=bnb, dtype=torch.float16, device_map={"": local}
    )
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
    params = [p for p in model.parameters() if p.requires_grad]
    ddp = DistributedDataParallel(model, device_ids=[local])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = steps_for(len(rows), a.epochs, a.bs, a.accum, world)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 10) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / max(1, total))))
    )

    log, step, micro, running = [], 0, 0, torch.zeros((), device=local)
    order = random.Random(42)  # noqa: S311 (a shuffle that must repeat, not a secret)
    ddp.train()
    dist.barrier()
    t0 = time.time()
    while step < total:
        order.shuffle(rows)  # the same order in every process, so the slices never overlap
        for ids, lab, att in batches(shard(rows, rank, world), a.bs, tok.pad_token_id):
            with torch.autocast("cuda", dtype=torch.float16):
                out = ddp(input_ids=ids.to(local), attention_mask=att.to(local), labels=lab.to(local))
            (out.loss / a.accum).backward()
            running += out.loss.detach()
            micro += 1
            if micro % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == total:
                    mean = running.clone() / max(1, (step - (log[-1]["step"] if log else 0)) * a.accum)
                    dist.all_reduce(mean, op=dist.ReduceOp.AVG)
                    running.zero_()
                    rec = {
                        "step": step,
                        "of": total,
                        "loss": round(mean.item(), 4),
                        "seconds": round(time.time() - t0),
                        "gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                    }
                    log.append(rec)
                    if rank == 0:
                        print(json.dumps(rec), flush=True)
                if step >= total:
                    break
    dist.barrier()
    seconds = round(time.time() - t0, 1)

    # A fingerprint of the adapter in every process: equal values show the gradients were shared and no copy drifted.
    prints = [torch.zeros((), dtype=torch.float64, device=local) for _ in range(world)]
    dist.all_gather(prints, torch.stack([p.detach().double().sum() for p in params]).sum())
    if rank == 0:
        out_dir = Path(a.out)
        model.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
        (out_dir / "train_log.json").write_text(
            json.dumps(
                {
                    "base": a.base,
                    "gpus": world,
                    "gpu": torch.cuda.get_device_name(local),
                    "rows": len(rows),
                    "rows_per_step": a.bs * a.accum * world,
                    "steps": total,
                    "train_seconds": seconds,
                    "adapter_sum_per_gpu": [x.item() for x in prints],
                    "log": log,
                },
                indent=1,
            )
        )
        print("saved", out_dir, "in", seconds, "s", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
