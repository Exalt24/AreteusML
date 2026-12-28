"""Load Banking77 and write the splits. The official test file is never trained or tuned on."""

from pathlib import Path

import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split

from ml.utils.reproducibility import SEED, set_seed
from ml.validation.data_validator import validate_split

# A fixed commit of the Hub's parquet copy, so a later re-upload cannot change the split
TRAIN_URL = "https://huggingface.co/datasets/PolyAI/banking77/resolve/5724874eb34f7571b611868e14cba91202b9b2a9/default/train/0000.parquet"
TEST_URL = "https://huggingface.co/datasets/PolyAI/banking77/resolve/5724874eb34f7571b611868e14cba91202b9b2a9/default/test/0000.parquet"

PROCESSED_DIR = Path(__file__).resolve().parent / "processed"


def load_banking77() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The official Banking77 train and test files, from the HuggingFace parquet export."""
    logger.info("Loading Banking77 dataset from HuggingFace parquet export...")
    train_file = pd.read_parquet(TRAIN_URL)
    test_file = pd.read_parquet(TEST_URL)
    logger.info(f"Loaded {len(train_file)} training and {len(test_file)} test messages")
    return train_file, test_file


def split_train_val(train_file: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold 15% of the official training file back for validation, stratified by intent."""
    set_seed(SEED)
    train_df, val_df = train_test_split(train_file, test_size=0.15, stratify=train_file["label"], random_state=SEED)
    logger.info(f"Split sizes - Train: {len(train_df)}, Val: {len(val_df)}")
    return train_df, val_df


def save_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Save split DataFrames as parquet files."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        path = PROCESSED_DIR / f"{name}.parquet"
        df.to_parquet(path, index=False)
        logger.info(f"Saved {name} split ({len(df)} samples) to {path}")


def main() -> None:
    """Load Banking77, split, and save to processed directory."""
    train_file, test_df = load_banking77()
    train_df, val_df = split_train_val(train_file)
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        validate_split(df, name)  # bad rows stop the run here, before anything is written
    save_splits(train_df, val_df, test_df)
    logger.success("Data loading and splitting complete.")


if __name__ == "__main__":
    main()
