"""LLM fine-tuning, serving and evaluation."""

import os

# transformers would otherwise fetch an optional compiled kernel on model load, which fails on Windows
# for want of triton
os.environ.setdefault("USE_HUB_KERNELS", "NO")
