"""Banking77 as chat examples for the LLM runs, on the same stratified split the ModernBERT run uses.

Same source files, same 70/15/15 split, same seed (42) as `ml/data/load_data.py`, so the LLM numbers sit
next to the ModernBERT ones in the README on the same test rows. Pandas and scikit-learn only, no torch.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.training.labels import LABEL_NAMES

SEED = 42
TRAIN_URL = (
    "https://huggingface.co/datasets/PolyAI/banking77/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)
TEST_URL = "https://huggingface.co/datasets/PolyAI/banking77/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"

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
