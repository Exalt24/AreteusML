"""Banking77 as chat examples for the LLM runs.

These runs were scored on a stratified 70/15/15 split of the official train and test files pooled together
(seed 42). `ml/data/load_data.py` keeps the official test file apart, so the LLM figures and the ModernBERT
figures in the README are from different rows. Pandas and scikit-learn only, no torch.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.training.labels import LABEL_NAMES

SEED = 42
TRAIN_URL = "https://huggingface.co/datasets/PolyAI/banking77/resolve/5724874eb34f7571b611868e14cba91202b9b2a9/default/train/0000.parquet"
TEST_URL = "https://huggingface.co/datasets/PolyAI/banking77/resolve/5724874eb34f7571b611868e14cba91202b9b2a9/default/test/0000.parquet"

SYSTEM = (
    "You label customer messages sent to a bank. Reply with exactly one intent name from this list and nothing else:\n"
    + "\n".join(LABEL_NAMES)
)


def splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.concat([pd.read_parquet(TRAIN_URL), pd.read_parquet(TEST_URL)], ignore_index=True)
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED)
    return train_df, val_df, test_df


def messages(text: str, label: int | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    if label is not None:
        msgs.append({"role": "assistant", "content": LABEL_NAMES[label]})
    return msgs
