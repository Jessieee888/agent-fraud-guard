"""Tests for fraud_api/decision.py (step 6.2): score -> action, tier checks.

Plan feature 9: at least 3 samples per tier plus threshold edge cases.
"""

import json

import pytest

from fraud_api.decision import (ACTIONS, check_tiers, file_sha, load_tiers, model_action,
                                strictest)
from fraud_api.scoring import ARTIFACTS

TIERS = {"confirm": 0.048, "hold": 0.093, "block": 0.5}


@pytest.mark.parametrize("score, action", [
    # at least 3 per tier
    (0.0, "allow"), (0.013, "allow"), (0.03, "allow"), (0.047999, "allow"),
    (0.05, "confirm"), (0.07, "confirm"), (0.0929, "confirm"),
    (0.1, "hold"), (0.25, "hold"), (0.4999, "hold"),
    (0.6, "block"), (0.776, "block"), (1.0, "block"),
    # exactly on each tier's lowest score -> that tier
    (0.048, "confirm"), (0.093, "hold"), (0.5, "block"),
])
def test_score_to_action(score, action):
    assert model_action(score, TIERS) == action


def test_just_below_each_edge_is_the_softer_tier():
    for softer, name in [("allow", "confirm"), ("confirm", "hold"), ("hold", "block")]:
        edge = TIERS[name]
        assert model_action(edge, TIERS) == name
        assert model_action(edge - 1e-12, TIERS) == softer


@pytest.mark.parametrize("score", [-0.01, 1.01, float("nan"), float("inf"), None, "0.5", True])
def test_bad_scores_are_refused(score):
    with pytest.raises(ValueError):
        model_action(score, TIERS)


def test_saved_thresholds_give_expected_sample_actions():
    # the 5 saved sample scores (step 3.10) -> the actions check_api.py expects
    tiers = load_tiers(ARTIFACTS, file_sha(ARTIFACTS / "model_a.txt"))
    scores = [0.0065, 0.0167, 0.0682, 0.2502, 0.4583]
    assert [model_action(s, tiers) for s in scores] == ["allow", "allow", "confirm", "hold", "hold"]


@pytest.mark.parametrize("tiers", [
    {"confirm": 0.1, "hold": 0.05, "block": 0.5},     # out of order
    {"confirm": 0.05, "hold": 0.05, "block": 0.5},    # equal
    {"confirm": 0.05, "hold": 0.1},                   # block missing
    {"confirm": 0.05, "hold": 0.1, "block": 0.5, "extra": 0.9},
    {"hold": 0.1, "confirm": 0.05, "block": 0.5},     # wrong order of keys
    {"confirm": 0.0, "hold": 0.1, "block": 0.5},      # 0 would confirm everyone
    {"confirm": 0.05, "hold": 0.1, "block": 1.0},     # 1.0 is outside (0, 1)
    {"confirm": "0.05", "hold": 0.1, "block": 0.5},
    {"confirm": True, "hold": 0.1, "block": 0.5},
    None, [0.05, 0.1, 0.5],
])
def test_bad_tiers_are_refused(tiers):
    with pytest.raises(ValueError):
        check_tiers(tiers)


def test_load_tiers_refuses_another_model(tmp_path):
    (tmp_path / "thresholds.json").write_text(json.dumps({"model_sha": "aaaaaaaaaaaa", "tiers": TIERS}))
    assert load_tiers(tmp_path, "aaaaaaaaaaaa") == TIERS
    with pytest.raises(ValueError, match="not 'bbbbbbbbbbbb'"):
        load_tiers(tmp_path, "bbbbbbbbbbbb")


def test_file_sha_changes_with_one_character(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text('{"hold": 0.093}')
    b.write_text('{"hold": 0.094}')
    assert len(file_sha(a)) == 12 and file_sha(a) != file_sha(b)


@pytest.mark.parametrize("actions, result", [
    (["allow"], "allow"),
    (["allow", "confirm"], "confirm"),
    (["confirm", "hold", "allow"], "hold"),
    (["hold", "block"], "block"),
    (["confirm", "confirm"], "confirm"),
])
def test_strictest(actions, result):
    assert strictest(actions) == result


@pytest.mark.parametrize("actions", [[], ["allow", "approve"], ["Allow"]])
def test_strictest_refuses_bad_input(actions):
    with pytest.raises(ValueError):
        strictest(actions)


def test_actions_order():
    assert ACTIONS == ("allow", "confirm", "hold", "block")
