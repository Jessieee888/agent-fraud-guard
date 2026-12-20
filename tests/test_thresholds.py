"""Tests for training/thresholds.py (step 6.1).

Small hand-made label/score lists, plus random test-only lists to exercise the
functions. None of this is training data: thresholds come from real validation
scores in notebook 05.
"""

import json

import numpy as np
import pytest

from training.thresholds import (at_threshold, cost_curve, flat_range, load_thresholds,
                                 min_cost_threshold, pick_tiers, save_thresholds,
                                 thresholds_record, tier_table)


def test_cost_curve_hand_example():
    # sorted by score: F(0.9), L(0.8), F(0.7), L(0.2)  -> 2 fraud
    y = [1, 0, 1, 0]
    s = [0.9, 0.8, 0.7, 0.2]
    curve = cost_curve(y, s, miss_cost=1, false_flag_cost=0.1)
    assert list(curve["threshold"]) == [np.inf, 0.9, 0.8, 0.7, 0.2]
    assert list(curve["flagged"]) == [0, 1, 2, 3, 4]
    assert list(curve["missed_fraud"]) == [2, 1, 1, 0, 0]
    assert list(curve["false_flags"]) == [0, 0, 1, 1, 2]
    assert list(curve["cost"]) == pytest.approx([2, 1, 1.1, 0.1, 0.2])
    assert curve["precision"].iloc[3] == pytest.approx(2 / 3)
    assert curve["recall"].iloc[3] == pytest.approx(1.0)


def test_ties_are_flagged_together():
    # ">= t" flags every row with that score, so a tie is one cut, not two
    y = [1, 0, 0]
    s = [0.5, 0.5, 0.1]
    curve = cost_curve(y, s)
    assert list(curve["threshold"]) == [np.inf, 0.5, 0.1]
    assert list(curve["flagged"]) == [0, 2, 3]


def test_input_order_does_not_matter():
    y = [1, 0, 1, 0, 0]
    s = [0.9, 0.3, 0.6, 0.6, 0.1]
    a = cost_curve(y, s)
    o = [4, 2, 0, 3, 1]
    b = cost_curve(np.array(y)[o], np.array(s)[o])
    assert a.equals(b)


def test_min_cost_picks_lowest_cost():
    curve = cost_curve([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.2])
    assert min_cost_threshold(curve)["threshold"] == 0.7


def test_min_cost_tie_goes_to_higher_threshold():
    # flag 0.9 -> cost 1 (miss one fraud); flag down to 0.5 -> 10 false flags * 0.1 = 1
    y = [1] + [0] * 10 + [1]
    s = [0.9] + [0.6] * 10 + [0.5]
    curve = cost_curve(y, s)
    assert min_cost_threshold(curve)["threshold"] == 0.9


def test_min_cost_refuses_flag_nobody():
    # one fraud hidden among many legit rows with higher scores: flagging never pays
    y = [0] * 20 + [1]
    s = [0.9] * 20 + [0.1]
    with pytest.raises(ValueError, match="nobody"):
        min_cost_threshold(cost_curve(y, s))


def test_higher_false_flag_cost_moves_threshold_up():
    rng = np.random.default_rng(0)
    s = rng.random(2000)
    y = (rng.random(2000) < s * 0.3).astype(int)     # fraud more likely at high scores
    cheap = min_cost_threshold(cost_curve(y, s, false_flag_cost=0.05))["threshold"]
    dear = min_cost_threshold(cost_curve(y, s, false_flag_cost=0.5))["threshold"]
    assert dear > cheap


def test_at_threshold_counts_equal_score_as_flagged():
    y = [1, 0, 1, 0]
    s = [0.9, 0.5, 0.5, 0.1]
    r = at_threshold(y, s, 0.5)
    assert r["flagged"] == 3
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(1.0)


def test_tier_table_bounds_go_to_higher_tier():
    y = [0, 0, 1, 0, 1, 1]
    s = [0.01, 0.05, 0.09, 0.2, 0.5, 0.7]
    t = tier_table(y, s, {"confirm": 0.05, "hold": 0.09, "block": 0.5})
    assert list(t.index) == ["allow", "confirm", "hold", "block"]
    assert list(t["rows"]) == [1, 1, 2, 2]          # 0.05 -> confirm, 0.09 -> hold, 0.5 -> block
    assert list(t["fraud"]) == [0, 0, 1, 2]
    assert t["rows"].sum() == len(y)
    assert t["share_of_fraud"].sum() == pytest.approx(1.0)


def test_tier_table_rejects_bad_bounds():
    with pytest.raises(ValueError):
        tier_table([0, 1], [0.1, 0.9], {"hold": 0.5, "block": 0.5})
    with pytest.raises(ValueError):
        tier_table([0, 1], [0.1, 0.9], {"allow": 0.0, "hold": 0.5})


def _synthetic(n=4000, seed=1):
    # test-only score/label lists (not training data): fraud more likely at high scores
    rng = np.random.default_rng(seed)
    s = rng.random(n) ** 3
    y = (rng.random(n) < 0.02 + 0.6 * s).astype(int)
    return y, s


def test_pick_tiers_orders_confirm_hold_block():
    y, s = _synthetic()
    t = pick_tiers(y, s, block=0.9)
    assert list(t) == ["confirm", "hold", "block"]
    assert t["confirm"] < t["hold"] < t["block"] == 0.9
    # each comes from the cost minimum of its own false-flag cost
    assert t["hold"] == min_cost_threshold(cost_curve(y, s, false_flag_cost=0.1))["threshold"]
    assert t["confirm"] == min_cost_threshold(cost_curve(y, s, false_flag_cost=0.05))["threshold"]


def test_pick_tiers_refuses_block_below_hold():
    y, s = _synthetic()
    with pytest.raises(ValueError, match="confirm < hold < block"):
        pick_tiers(y, s, block=0.001)


def test_flat_range_contains_minimum():
    y, s = _synthetic()
    curve = cost_curve(y, s)
    lo, hi = flat_range(curve)
    best = min_cost_threshold(curve)["threshold"]
    assert lo <= best <= hi


def test_save_and_load_round_trip(tmp_path):
    y, s = _synthetic()
    tiers = pick_tiers(y, s, block=0.9)
    record = thresholds_record(y, s, tiers, "abc123def456")
    save_thresholds(record, tmp_path)
    loaded = load_thresholds(tmp_path, expected_sha="abc123def456")
    assert loaded["tiers"] == tiers
    assert loaded["headline_at_hold"]["flagged"] == int((s >= tiers["hold"]).sum())
    assert sum(r["rows"] for r in loaded["tier_table"].values()) == len(y)


def test_load_refuses_other_model(tmp_path):
    y, s = _synthetic()
    save_thresholds(thresholds_record(y, s, pick_tiers(y, s, block=0.9), "aaaaaaaaaaaa"), tmp_path)
    with pytest.raises(ValueError, match="not bbbbbbbbbbbb"):
        load_thresholds(tmp_path, expected_sha="bbbbbbbbbbbb")


@pytest.mark.parametrize("tiers", [
    {"confirm": 0.2, "hold": 0.1, "block": 0.5},           # out of order
    {"confirm": 0.05, "hold": 0.1},                         # block missing
    {"confirm": 0.05, "hold": 0.1, "block": 1.5},           # outside (0, 1)
    {"hold": 0.1, "confirm": 0.05, "block": 0.5},           # wrong key order
])
def test_load_refuses_bad_tiers(tmp_path, tiers):
    (tmp_path / "thresholds.json").write_text(json.dumps({"model_sha": "x", "tiers": tiers}))
    with pytest.raises(ValueError):
        load_thresholds(tmp_path)
