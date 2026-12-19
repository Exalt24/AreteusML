"""Merge a LoRA adapter into its base model and save a plain Hugging Face folder that vLLM or Transformers can load.

    python -m llm.merge --base Qwen/Qwen2.5-1.5B-Instruct --adapter out/adapter --out out/merged
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    out = Path(a.out)
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
