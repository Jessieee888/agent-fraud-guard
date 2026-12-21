"""The one-time test evaluation helpers (step 9.4): training/final_test.py."""

import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from training import combine as c
from training import final_test as ft


def test_weighted_ap_matches_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(1)
    y = rng.random(2000) < 0.1
    score = np.round(rng.random(2000) + y * 0.3, 1)          # rounding makes many ties
    w = rng.integers(0, 4, 2000).astype(float)
    order, ends = ft._sorted_for_ap(score)
    got = ft.weighted_ap(y[order].astype(int), w[order], ends)
    assert got == pytest.approx(average_precision_score(y, score, sample_weight=w), abs=1e-12)


def test_weighted_ap_with_all_weights_one_is_plain_ap():
    rng = np.random.default_rng(2)
    y = rng.random(500) < 0.2
    score = rng.random(500)
    order, ends = ft._sorted_for_ap(score)
    got = ft.weighted_ap(y[order].astype(int), np.ones(500), ends)
    assert got == pytest.approx(average_precision_score(y, score), abs=1e-12)


def test_check_frozen_refuses_a_changed_file(tmp_path):
    (tmp_path / "m.txt").write_text("model")
    sha = ft.file_sha(tmp_path / "m.txt")
    assert ft.check_frozen(tmp_path, {"m.txt": sha}) == {"m.txt": sha}
    (tmp_path / "m.txt").write_text("changed")
    with pytest.raises(ValueError, match="frozen files changed"):
        ft.check_frozen(tmp_path, {"m.txt": sha})


def test_the_frozen_list_names_the_deployed_files():
    assert set(ft.FROZEN) == {"model_a.txt", "thresholds.json", "model_b.joblib"}


def test_action_summary_counts_stopped_as_hold_or_block():
    y = np.array([1, 1, 0, 0, 1, 0])
    a = np.array([c.BLOCK, c.CONFIRM, c.HOLD, c.ALLOW, c.HOLD, c.CONFIRM])
    got = ft.action_summary(y, a)
    assert got["stopped"]["confusion"] == {"fraud_stopped": 2, "real_buyers_stopped": 1,
                                           "fraud_let_through": 1, "real_buyers_let_through": 2}
    assert got["stopped"]["precision"] == pytest.approx(2 / 3)
    assert got["stopped"]["recall"] == pytest.approx(2 / 3)
    assert got["per_action"]["confirm"]["rows"] == 2
    assert got["cost"] == pytest.approx(c.cost(y, a))


def test_row_costs_add_up_to_the_combine_cost():
    rng = np.random.default_rng(3)
    y = rng.random(300) < 0.3
    a = rng.integers(0, 4, 300)
    assert ft._cost_parts(y, a).sum() == pytest.approx(c.cost(y, a))


def test_bootstrap_is_repeatable_and_pairs_the_differences():
    rng = np.random.default_rng(4)
    y = (rng.random(800) < 0.1).astype(int)
    good = rng.random(800) + y
    weak = rng.random(800) + 0.3 * y
    a = c.a_actions(good / 2, {"confirm": 0.4, "hold": 0.5, "block": 0.9})
    actions = {"A": a, "A+B": np.where(weak > 1.0, np.maximum(a, c.HOLD), a)}
    one = ft.bootstrap(y, {"A": good, "B": weak}, actions, runs=50, seed=0)
    two = ft.bootstrap(y, {"A": good, "B": weak}, actions, runs=50, seed=0)
    assert one == two
    assert one["pr_auc A minus B"]["low"] > 0                  # the clearly better score wins
    assert one["cost A+B minus A"]["low"] <= one["cost A+B minus A"]["high"]
    point = c.cost(y, actions["A+B"]) - c.cost(y, a)
    assert one["cost A+B minus A"]["low"] - 5 < point < one["cost A+B minus A"]["high"] + 5


def test_extra_flags_pick_only_from_what_a_lets_through():
    y = np.array([1, 0, 1, 0, 1, 0, 0, 0, 0, 1])
    a = np.array([0.9, 0.8, 0.05, 0.04, 0.03, 0.02, 0.01, 0.0, 0.0, 0.0])   # rows 0-1 held
    b = np.array([1.0, 1.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.9])
    first = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1], dtype=bool)
    rows = ft.extra_flags(y, a, 0.5, {"A": a, "B": b}, first, shares=(0.2,))
    by = {r["picked_by"]: r for r in rows}
    assert by["A"]["k"] == 2 and by["A"]["fraud_caught"] == 1                 # rows 2 and 3
    assert by["B"]["fraud_caught"] == 1 and by["B"]["fraud_on_first_purchases"] == 1   # rows 9 and 8
    assert all(r["fraud_caught"] + r["real_buyers_flagged"] == r["k"] for r in rows)


def test_to_json_writes_nan_as_null(tmp_path):
    path = ft.to_json({"a": float("nan"), "b": np.int64(3), "c": [np.float64(0.5)]}, tmp_path / "r.json")
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": None, "b": 3, "c": [0.5]}
