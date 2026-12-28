"""Training fits the card it runs on."""

import pytest

from ml.training.train import memory_settings

GIB = 1024**3


@pytest.mark.parametrize("vram", [None, 6 * GIB, 8 * GIB, 11 * GIB])
def test_small_cards_use_small_batches(vram):
    s = memory_settings(vram)
    assert s["per_device_train_batch_size"] == 2 and s["optim"] == "adafactor" and s["gradient_checkpointing"]
    assert s["per_device_train_batch_size"] * s["gradient_accumulation_steps"] == 32


@pytest.mark.parametrize("vram", [12287 * 1024**2, 16 * GIB])
def test_large_cards_use_the_notebook_setup(vram):
    s = memory_settings(vram)
    assert s["per_device_train_batch_size"] == 16 and s["optim"] == "adamw_torch" and not s["gradient_checkpointing"]
    assert s["per_device_train_batch_size"] * s["gradient_accumulation_steps"] == 32
