"""Direct preference optimisation (DPO) of a small instruct model, in a plain PyTorch loop.

The policy is the base model with a fresh LoRA adapter; the reference is the same model with the adapter switched off,
so no second copy is loaded. For each pair the loss is -log sigmoid(beta * ((policy_chosen - policy_rejected) -
(ref_chosen - ref_rejected))), where each term is the summed log probability of the answer tokens given the prompt.
Pairs come from `llm/prefs.py` (chosen is the gold intent name, rejected is the model's own wrong answer).

    python -m llm.train_dpo --base Qwen/Qwen2.5-1.5B-Instruct --prefs out/prefs-base.jsonl --out out/dpo-base
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm.data import messages


def encode_pair(tok, text: str, answer: str, max_len: int = 1400) -> tuple[list[int], int]:
    """Prompt ids plus answer ids with the end token, and where the answer starts."""
    prompt = tok.apply_chat_template(messages(text), tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return (p_ids + a_ids)[:max_len], len(p_ids)


def pad_batch(seqs: list[tuple[list[int], int]], pad: int, device: str):
    n = max(len(s[0]) for s in seqs)
    ids = torch.full((len(seqs), n), pad)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.bool)
    for j, (s, start) in enumerate(seqs):  # left padded, so every answer ends at the last column
        off = n - len(s)
        ids[j, off:] = torch.tensor(s)
        att[j, off:] = 1
        mask[j, off + start :] = True
    return ids.to(device), att.to(device), mask.to(device)


def answer_logprob(model, ids, att, mask, skip_end: bool = False) -> torch.Tensor:
    """Sum of log probabilities of the answer tokens, one value per row. `skip_end` leaves out the closing end token.

    The batch is left padded, so only the last `keep` positions are turned into logits (the answers are a few tokens next
    to a prompt of about 800), which is what keeps a 151k-word vocabulary from filling the card.
    """
    keep = int(mask.sum(-1).max()) + 1
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=keep).logits[:, :-1].float()
    tgt = ids[:, -keep + 1 :]
    lp = torch.gather(F.log_softmax(logits, dim=-1), 2, tgt.unsqueeze(-1)).squeeze(-1)
    counted = mask[:, -keep + 1 :].clone()
    if skip_end:  # left padded, so every row's end token is the last column
        counted[:, -1] = False
    return (lp * counted).sum(-1)


def dpo_loss(pc, pr, rc, rr, beta: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Loss, fraction of pairs where the policy prefers the chosen answer more than the reference does, mean margin."""
    margin = beta * ((pc - pr) - (rc - rr))
    return -F.logsigmoid(margin).mean(), (margin > 0).float().mean(), margin.mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--prefs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument(
        "--sft-alpha",
        type=float,
        default=1.0,
        help="weight of the log likelihood term on the chosen answer; 0 is plain DPO",
    )
    ap.add_argument(
        "--no-dpo",
        action="store_true",
        help="the control run: drop the preference loss and keep only the log likelihood of the chosen answer",
    )
    ap.add_argument(
        "--skip-end-token",
        action="store_true",
        help="keep the end token of both answers out of the loss, to test whether it is why plain DPO runs on",
    )
    a = ap.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(a.base)
    pairs = [json.loads(line) for line in Path(a.prefs).read_text().splitlines() if line.strip()]
    random.shuffle(pairs)
    pairs = pairs[: a.pairs]

    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map={"": 0})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()  # adapter weights in fp32, base stays bf16
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = (len(pairs) * a.epochs) // (a.bs * a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 5) * max(0.05, 1 - s / max(1, total)))

    log, step, micro, t0 = [], 0, 0, time.time()
    acc = {"loss": 0.0, "acc": 0.0, "margin": 0.0, "n": 0}
    model.train()
    for _ in range(a.epochs):
        random.shuffle(pairs)
        for i in range(0, len(pairs) - a.bs + 1, a.bs):
            chunk = pairs[i : i + a.bs]
            seqs = [encode_pair(tok, p["text"], p["chosen"]) for p in chunk] + [
                encode_pair(tok, p["text"], p["rejected"]) for p in chunk
            ]
            ids, att, mask = pad_batch(seqs, tok.pad_token_id, "cuda")
            with torch.no_grad(), model.disable_adapter():
                ref = answer_logprob(model, ids, att, mask, a.skip_end_token)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pol = answer_logprob(model, ids, att, mask, a.skip_end_token)
            n = len(chunk)
            loss, pref_acc, margin = dpo_loss(pol[:n], pol[n:], ref[:n], ref[n:], a.beta)
            if a.no_dpo:
                loss = loss * 0  # the control: supervised only, on the same right answers, steps and settings
            if a.sft_alpha:
                # DPO alone pushes down the end token after the rejected answer too (31% stop probability after the right name,
                # results-end-token.json) and the right name itself. The length-normalised log likelihood anchors both (RPO loss).
                length = mask[:n].sum(-1) - int(a.skip_end_token)  # the tokens `pol` actually sums
                loss = loss + a.sft_alpha * (-(pol[:n] / length).mean())
            (loss / a.accum).backward()
            acc["loss"] += loss.item()
            acc["acc"] += pref_acc.item()
            acc["margin"] += margin.item()
            acc["n"] += 1
            micro += 1
            if micro % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == total:
                    rec = {
                        "step": step,
                        "of": total,
                        "loss": round(acc["loss"] / acc["n"], 4),
                        "pairs_preferred": round(acc["acc"] / acc["n"], 3),
                        "margin": round(acc["margin"] / acc["n"], 3),
                        "seconds": round(time.time() - t0),
                        "gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                    }
                    acc = {"loss": 0.0, "acc": 0.0, "margin": 0.0, "n": 0}
                    log.append(rec)
                    print(json.dumps(rec), flush=True)
    out = Path(a.out)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "train_log.json").write_text(
        json.dumps(
            {"base": a.base, "pairs": len(pairs), "beta": a.beta, "lr": a.lr, "steps": total, "log": log}, indent=1
        )
    )
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
