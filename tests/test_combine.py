"""Combining A and B (step 9.3): training/combine.py."""

import numpy as np
import pytest

from training import combine as c

TIERS = {"confirm": 0.048, "hold": 0.093, "block": 0.5}


def test_a_actions_follow_the_tiers_lines_included():
    got = c.a_actions([0.0, 0.048, 0.07, 0.093, 0.2, 0.5, 0.9], TIERS)
    assert list(got) == [c.ALLOW, c.CONFIRM, c.CONFIRM, c.HOLD, c.HOLD, c.BLOCK, c.BLOCK]


def test_b_only_raises_allow_and_confirm_to_hold():
    a = np.array([c.ALLOW, c.CONFIRM, c.HOLD, c.BLOCK, c.ALLOW])
    b = np.array([0.7, 0.7, 0.7, 0.7, 0.3])
    assert list(c.combine(a, b, 0.6)) == [c.HOLD, c.HOLD, c.HOLD, c.BLOCK, c.ALLOW]
    assert list(c.combine(a, b, 0.7)) == [c.HOLD, c.HOLD, c.HOLD, c.BLOCK, c.ALLOW]   # on the line
    assert list(c.combine(a, b, 0.8)) == list(a)                                       # never fires


def test_scope_limits_b_to_first_purchases():
    a = np.array([c.ALLOW, c.ALLOW])
    b = np.array([0.9, 0.9])
    first = np.array([True, False])
    assert list(c.combine(a, b, 0.5, scope=first)) == [c.HOLD, c.ALLOW]


def test_cost_table():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    action = np.array([c.ALLOW, c.CONFIRM, c.HOLD, c.BLOCK, c.ALLOW, c.CONFIRM, c.HOLD, c.BLOCK])
    assert c.cost(y, action) == pytest.approx(1 + 1 + 0 + 0 + 0 + 0.05 + 0.1 + 0.1)


def brute_force(y, a, b, scope=None):
    lines = [np.inf] + sorted(set(b))
    base = c.cost(y, a)
    return min(c.cost(y, c.combine(a, b, t, scope)) - base for t in lines)


def test_best_line_matches_trying_every_line():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = 40
        y = rng.random(n) < 0.15
        a = rng.choice([c.ALLOW, c.CONFIRM, c.HOLD], size=n, p=[0.7, 0.2, 0.1])
        b = np.round(rng.random(n), 2)                    # ties on purpose
        scope = rng.random(n) < 0.5
        for s in (None, scope):
            got = c.best_line(y, a, b, s)
            assert got["change"] == pytest.approx(brute_force(y, a, b, s))
            if got["raised"]:
                final = c.combine(a, b, got["line"], s)
                assert c.cost(y, final) - c.cost(y, a) == pytest.approx(got["change"])
                assert int(((final != a)).sum()) == got["raised"]


def test_best_line_says_never_when_b_cannot_help():
    y = np.array([0, 0, 1])
    a = np.array([c.ALLOW, c.ALLOW, c.HOLD])           # the only fraud is already held
    got = c.best_line(y, a, np.array([0.9, 0.8, 0.95]))
    assert got == {"line": float("inf"), "change": 0.0, "raised": 0}


def test_best_line_raises_a_fraud_when_it_pays():
    y = np.array([1, 0, 0])
    a = np.array([c.ALLOW, c.ALLOW, c.ALLOW])
    got = c.best_line(y, a, np.array([0.9, 0.5, 0.4]))
    assert got == {"line": 0.9, "change": -1.0, "raised": 1}
