"""The data split of the multi-GPU training run, checked without a GPU."""

from __future__ import annotations

from llm.train_ddp import shard, steps_for


def test_slices_are_equal_and_never_overlap():
    rows = list(range(1001))
    parts = [shard(rows, rank, 2) for rank in range(2)]
    assert [len(p) for p in parts] == [500, 500]
    assert not set(parts[0]) & set(parts[1])
    assert set(parts[0]) | set(parts[1]) == set(range(1000))


def test_one_process_keeps_every_row():
    assert shard(list(range(7)), 0, 1) == list(range(7))


def test_two_gpus_with_half_the_accumulation_take_the_same_steps():
    assert steps_for(1000, 1.0, 4, 2, 1) == steps_for(1000, 1.0, 4, 1, 2) == 125


def test_a_partial_step_is_rounded_up():
    assert steps_for(9, 1.0, 4, 1, 1) == 3
