"""AreteusML training, export and pipeline code."""

import os

# transformers would otherwise fetch optional compiled kernels from the Hugging Face Hub on model load,
# which stalls for minutes once anonymous requests are rate limited
os.environ.setdefault("USE_HUB_KERNELS", "NO")
