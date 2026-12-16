"""Tests for training/split.py (step 3.4).

Expected interface:
    time_split(neutral, train_frac=0.7, val_frac=0.15) -> (train_pos, val_pos, test_pos)
Each part is a numpy array of row positions (for .iloc), ordered by time.
Cut rule: sort by ts (stable), cut at 70% and 85% of rows; if a cut falls inside
one second, move it later so that second stays entirely in the earlier part.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from training.split import time_split

DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "train_transaction.csv"


def make_neutral(ts):
    return pd.DataFrame({"ts": ts, "amount": 1.0, "card_id": "a", "is_fraud": 0})


def test_sizes_70_15_15():
    train, val, test = time_split(make_neutral(np.arange(100)))
    assert (len(train), len(val), len(test)) == (70, 15, 15)


def test_parts_cover_every_row_once():
    train, val, test = time_split(make_neutral(np.arange(100)))
    together = np.concatenate([train, val, test])
    assert sorted(together) == list(range(100))


def test_time_order_train_before_val_before_test():
    rng = np.random.default_rng(0)
    neutral = make_neutral(rng.integers(0, 10_000, size=500))
    train, val, test = time_split(neutral)
    ts = neutral["ts"].to_numpy()
    assert ts[train].max() < ts[val].min()
    assert ts[val].max() < ts[test].min()


def test_same_second_never_crosses_a_cut():
    # 10 rows; the 70% cut (after row 7) falls inside second 6 -> move it later
    ts = [0, 1, 2, 3, 4, 5, 6, 6, 6, 9]
    train, val, test = time_split(make_neutral(ts))
    assert len(train) == 9          # all three rows at second 6 stay in train
    assert len(val) == 0            # the 85% cut is also inside second 6, so it moves too
    assert len(test) == 1


def test_unsorted_input_gives_positions_of_the_right_rows():
    ts = np.arange(100)[::-1]       # newest row first
    train, val, test = time_split(make_neutral(ts))
    assert set(ts[train]) == set(range(70))
    assert set(ts[test]) == set(range(85, 100))


def test_shuffled_rows_give_the_same_split():
    rng = np.random.default_rng(1)
    neutral = make_neutral(rng.permutation(1000))
    shuffled = neutral.sample(frac=1, random_state=2).reset_index(drop=True)
    for a, b in zip(time_split(neutral), time_split(shuffled)):
        assert set(neutral["ts"].to_numpy()[a]) == set(shuffled["ts"].to_numpy()[b])


def test_input_not_modified():
    neutral = make_neutral([5, 3, 1, 4, 2] * 4)
    before = neutral.copy()
    time_split(neutral)
    pd.testing.assert_frame_equal(neutral, before)


@pytest.mark.skipif(not DATA.exists(), reason="IEEE-CIS data not present (not in git)")
def test_real_data_sizes():
    neutral = pd.read_csv(DATA, usecols=["TransactionDT"]).rename(columns={"TransactionDT": "ts"})
    train, val, test = time_split(neutral)
    assert (len(train), len(val), len(test)) == (413_378, 88_581, 88_581)
