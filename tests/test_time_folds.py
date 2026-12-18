"""Tests for time_folds in training/split.py (step 3.8)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from training.split import time_folds, time_split

DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "train_transaction.csv"


def make_neutral(ts):
    return pd.DataFrame({"ts": ts, "amount": 1.0, "card_id": "a", "is_fraud": 0})


def test_four_folds_of_equal_blocks():
    neutral = make_neutral(np.arange(100))
    folds = time_folds(neutral, np.arange(100), n_folds=4)
    assert len(folds) == 4
    assert [len(train) for train, _ in folds] == [20, 40, 60, 80]
    assert [len(check) for _, check in folds] == [20, 20, 20, 20]


def test_train_always_before_check_and_no_overlap():
    rng = np.random.default_rng(0)
    neutral = make_neutral(rng.integers(0, 10_000, size=500))
    ts = neutral["ts"].to_numpy()
    for train, check in time_folds(neutral, np.arange(500)):
        assert ts[train].max() < ts[check].min()
        assert not set(train) & set(check)


def test_train_part_grows_and_contains_previous_check():
    neutral = make_neutral(np.arange(100))
    folds = time_folds(neutral, np.arange(100))
    for (train_a, check_a), (train_b, _) in zip(folds, folds[1:]):
        assert set(train_a) | set(check_a) == set(train_b)


def test_same_second_never_crosses_a_cut():
    # 10 rows, blocks of 2; the first cut (after row 2) falls inside second 1
    ts = [0, 1, 1, 1, 4, 5, 6, 7, 8, 9]
    folds = time_folds(make_neutral(ts), np.arange(10), n_folds=4)
    t = np.asarray(ts)
    for train, check in folds:
        if len(check):
            assert t[train].max() < t[check].min()
    assert len(folds[0][0]) == 4    # all three rows of second 1 stay in the first block


def test_only_given_positions_are_used():
    # folds on train + validation never touch the test rows
    neutral = make_neutral(np.arange(100))
    train_pos, val_pos, test_pos = time_split(neutral)
    used = np.concatenate([train_pos, val_pos])
    for train, check in time_folds(neutral, used):
        assert not set(train) & set(test_pos)
        assert not set(check) & set(test_pos)


def test_unsorted_positions_and_rows():
    ts = np.arange(100)[::-1]          # newest row first
    neutral = make_neutral(ts)
    folds = time_folds(neutral, np.random.default_rng(2).permutation(100))
    train, check = folds[0]
    assert set(ts[train]) == set(range(20))
    assert set(ts[check]) == set(range(20, 40))


def test_input_not_modified():
    neutral = make_neutral([5, 3, 1, 4, 2] * 4)
    before = neutral.copy()
    positions = np.arange(20)
    time_folds(neutral, positions)
    pd.testing.assert_frame_equal(neutral, before)
    assert list(positions) == list(range(20))


@pytest.mark.skipif(not DATA.exists(), reason="IEEE-CIS data not present (not in git)")
def test_real_data_folds():
    neutral = pd.read_csv(DATA, usecols=["TransactionDT"]).rename(columns={"TransactionDT": "ts"})
    train_pos, val_pos, test_pos = time_split(neutral)
    folds = time_folds(neutral, np.concatenate([train_pos, val_pos]))
    ts = neutral["ts"].to_numpy()
    assert sum(len(c) for _, c in folds) + len(folds[0][0]) == len(train_pos) + len(val_pos)
    for train, check in folds:
        assert ts[train].max() < ts[check].min()
        assert ts[check].max() < ts[test_pos].min()
