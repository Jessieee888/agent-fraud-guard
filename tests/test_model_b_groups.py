"""Model B by buyer group: training/model_b_groups.py."""

import numpy as np
import pandas as pd
import pytest

from training import model_b_groups as g
from training.model_b import B_COLUMNS


def table(n, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(shift, 1, size=(n, len(B_COLUMNS))), columns=B_COLUMNS)


def test_cut_is_learned_from_returning_rows_only():
    is_new = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    count = np.array([99, 99, 99, 0, 0, 1, 1, 2, 2, 3, 4, 5, 9])   # new cards' counts ignored
    assert g.fit_frequent_cut(is_new, count, 0.9) == 6      # 5.4 rounded up: 1 of 10 returning rows
    assert g.fit_frequent_cut(is_new, count, 0.5) == 2


def test_cut_is_at_least_one():
    assert g.fit_frequent_cut([0, 0, 0], [0, 0, 0]) == 1


def test_groups_follow_history():
    got = g.assign_groups([1, 0, 0, 0], [0, 0, 4, 5], cut=5)
    assert list(got) == ["first", "occasional", "occasional", "frequent"]


def test_each_group_is_compared_with_its_own_kind():
    # Frequent buyers sit far from the others. Globally they would all look unusual;
    # within their own group a typical frequent checkout is ordinary.
    train = pd.concat([table(300, 0), table(300, 1, shift=6.0)], ignore_index=True)
    groups = np.array(["occasional"] * 300 + ["frequent"] * 300)
    train_groups = np.concatenate([groups, ["first"] * 50])
    train = pd.concat([train, table(50, 2, shift=-6.0)], ignore_index=True)
    fitted = g.fit_grouped(train, train_groups, n_estimators=50, max_samples=64, seed=0)
    typical_frequent = pd.DataFrame([[6.0] * len(B_COLUMNS)], columns=B_COLUMNS)
    odd_frequent = pd.DataFrame([[12.0] * len(B_COLUMNS)], columns=B_COLUMNS)
    assert g.score_grouped(fitted, typical_frequent, ["frequent"])[0] < 0.5
    assert g.score_grouped(fitted, odd_frequent, ["frequent"])[0] > 0.95
    assert g.score_grouped(fitted, typical_frequent, ["occasional"])[0] > 0.95


def test_percentiles_are_between_0_and_1_and_repeatable():
    train = table(400, 3)
    groups = np.array(["first"] * 100 + ["occasional"] * 200 + ["frequent"] * 100)
    one = g.fit_grouped(train, groups, n_estimators=30, max_samples=64, seed=1)
    two = g.fit_grouped(train, groups, n_estimators=30, max_samples=64, seed=1)
    rows = table(50, 4)
    s1 = g.score_grouped(one, rows, groups[:50])
    assert np.array_equal(s1, g.score_grouped(two, rows, groups[:50]))
    assert ((s1 >= 0) & (s1 <= 1)).all()


def test_refuses_wrong_columns_and_empty_groups():
    with pytest.raises(ValueError, match="columns"):
        g.fit_grouped(table(10).iloc[:, :3], ["first"] * 10)
    with pytest.raises(ValueError, match="too few"):
        g.fit_grouped(table(10), ["first"] * 9 + ["frequent"])


def test_any_group_names_work_and_unknown_groups_are_refused():
    train = table(200, 5)
    groups = np.array(["first"] * 50 + ["returning"] * 150)
    fitted = g.fit_grouped(train, groups, n_estimators=20, max_samples=64, seed=0)
    assert set(fitted) == {"first", "returning"}
    with pytest.raises(ValueError, match="unknown group"):
        g.score_grouped(fitted, table(3, 6), ["first", "returning", "frequent"])
