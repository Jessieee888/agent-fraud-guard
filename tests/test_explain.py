"""SHAP reasons for Model A (step 8.1): training/explain.py.

Checkouts are built with the API's own feature code (no IEEE-CIS data needed).
"""

import json

import numpy as np
import pandas as pd
import pytest

from fraud_api.schemas import Checkout
from fraud_api.scoring import ModelA
from training import explain
from training.features import FEATURE_COLUMNS

MODEL = ModelA()
PROFILE = {"card_network": "visa", "card_type": "debit", "email_domain": "gmail.com"}

ALICE_HELD = dict(amount=14.02, count_1h=0, count_24h=9, secs_since_prev=7200,
                  mean_prev_amount=53.98, **PROFILE)
BURST_BLOCKED = dict(amount=259.0, count_1h=4, count_24h=13, secs_since_prev=60,
                     mean_prev_amount=42.76, **PROFILE)
FIRST = dict(amount=14.02, count_1h=0, count_24h=0, secs_since_prev=None,
             mean_prev_amount=None, **PROFILE)


def features(**fields):
    return MODEL.build_features(Checkout(**fields))


def reasons(n=explain.TOP_N, min_push=explain.MIN_PUSH, **fields):
    return explain.explain(MODEL.booster, features(**fields), n, min_push)[0]


def table(*cases):
    return pd.concat([features(**c) for c in cases], ignore_index=True)


# --- the numbers -----------------------------------------------------------------------------

def test_pushes_add_up_to_the_model_output():
    X = table(ALICE_HELD, BURST_BLOCKED, FIRST)
    contrib = explain.contributions(MODEL.booster, X)
    assert list(contrib.columns) == [*FEATURE_COLUMNS, "base"]
    raw = MODEL.booster.predict(X, raw_score=True)
    assert np.allclose(contrib.sum(axis=1), raw)
    assert np.allclose(1 / (1 + np.exp(-raw)), MODEL.booster.predict(X))   # raw is log-odds


def test_same_as_the_shap_library():
    shap = pytest.importorskip("shap")
    X = table(ALICE_HELD, BURST_BLOCKED, FIRST)
    ours = explain.contributions(MODEL.booster, X).drop(columns="base").to_numpy()
    theirs = shap.TreeExplainer(MODEL.booster).shap_values(X)
    theirs = theirs[1] if isinstance(theirs, list) else theirs
    assert np.allclose(ours, theirs, atol=1e-9)


def test_wrong_columns_refused():
    with pytest.raises(ValueError, match="columns"):
        explain.contributions(MODEL.booster, features(**ALICE_HELD)[FEATURE_COLUMNS[::-1]])


def test_amount_and_log_amount_are_one_reason():
    X = features(**BURST_BLOCKED)
    contrib = explain.contributions(MODEL.booster, X).iloc[0]
    pushes = explain.reason_pushes(contrib, X.iloc[0])
    assert "log_amount" not in pushes
    assert pushes["amount"] == pytest.approx(contrib["amount"] + contrib["log_amount"])
    assert sum(pushes.values()) == pytest.approx(contrib.drop("base").sum())   # nothing lost


def test_first_purchase_merges_the_empty_history():
    X = features(**FIRST)
    contrib = explain.contributions(MODEL.booster, X).iloc[0]
    pushes = explain.reason_pushes(contrib, X.iloc[0])
    assert not set(explain.HISTORY) & set(pushes)
    assert pushes["first_purchase"] == pytest.approx(sum(contrib[c] for c in explain.HISTORY))


# --- the reasons -----------------------------------------------------------------------------

def test_alice_held_cart_is_mostly_her_average():
    got = reasons(**ALICE_HELD)
    assert got[0] == {"feature": "mean_prev_amount", "value": 53.98, "push": got[0]["push"],
                      "kind": "behavior", "text": "This buyer's earlier checkouts average $53.98."}
    assert got[0]["push"] > 1
    assert [r["feature"] for r in got] == ["mean_prev_amount", "email_domain", "amount"]
    assert got[1]["kind"] == "profile" and got[1]["text"] == "Email domain: gmail.com."


def test_blocked_burst_names_the_quick_repeat():
    got = reasons(**BURST_BLOCKED)
    assert [r["feature"] for r in got] == ["mean_prev_amount", "secs_since_prev", "email_domain"]
    assert got[1]["text"] == "60 seconds since this buyer's previous checkout."


def test_reasons_are_up_pushes_biggest_first_at_most_n():
    for case in (ALICE_HELD, BURST_BLOCKED, FIRST):
        got = reasons(**case)
        assert len(got) <= explain.TOP_N
        pushes = [r["push"] for r in got]
        assert pushes == sorted(pushes, reverse=True)
        assert all(p >= explain.MIN_PUSH for p in pushes)
    assert len(reasons(n=5, **BURST_BLOCKED)) == 5


def test_nothing_big_enough_gives_no_reasons():
    assert reasons(min_push=100, **ALICE_HELD) == []


def test_reasons_match_their_checkout_and_are_plain_json():
    for case in (ALICE_HELD, BURST_BLOCKED, FIRST):
        X = features(**case)
        got = reasons(n=20, min_push=-100, **case)                  # every reason, even down pushes
        assert all(explain.check_reason(r, X.iloc[0]) for r in got)
        json.dumps(got)
    got = reasons(n=20, min_push=-100, **ALICE_HELD)
    wrong = {**got[0], "value": 99.0}
    assert not explain.check_reason(wrong, features(**ALICE_HELD).iloc[0])


def test_first_purchase_reason_text():
    got = reasons(n=20, min_push=-100, **FIRST)
    first = [r for r in got if r["feature"] == "first_purchase"]
    assert first and first[0]["value"] is True
    assert first[0]["text"] == "This is the buyer's first purchase, so there is no history to compare with."


# --- sentences for every kind of value ----------------------------------------------------------

def row(**changes):
    base = features(**BURST_BLOCKED).iloc[0].copy()
    for k, v in changes.items():
        base[k] = v
    return base


@pytest.mark.parametrize("key, changes, text", [
    ("amount", {"amount": 1234.5}, "The order total is $1,234.50."),
    ("count_1h", {"count_1h": 0}, "No earlier checkouts by this buyer in the last hour."),
    ("count_1h", {"count_1h": 1}, "1 earlier checkout by this buyer in the last hour."),
    ("count_24h", {"count_24h": 13}, "13 earlier checkouts by this buyer in the last 24 hours."),
    ("secs_since_prev", {"secs_since_prev": 1}, "1 second since this buyer's previous checkout."),
    ("secs_since_prev", {"secs_since_prev": 600}, "10 minutes since this buyer's previous checkout."),
    ("secs_since_prev", {"secs_since_prev": 7200}, "2 hours since this buyer's previous checkout."),
    ("secs_since_prev", {"secs_since_prev": 3 * 86400}, "3 days since this buyer's previous checkout."),
    ("amount_ratio", {"amount_ratio": 6.06}, "This order is 6.1 times this buyer's average earlier checkout."),
    ("amount_ratio", {"amount_ratio": 0.26}, "This order is 26% of this buyer's average earlier checkout."),
    ("amount_ratio", {"amount_ratio": 1.0}, "This order is about the same as this buyer's average earlier checkout."),
    ("is_new_card", {"is_new_card": 0}, "This buyer has earlier checkouts."),
    ("card_type", {}, "Card type: debit."),
    ("email_domain", {"email_domain": "other"}, "Email domain: a less common one (grouped as \"other\")."),
    ("email_domain", {"email_domain": "missing"}, "Email domain: not given."),
    ("card_network", {"card_network": np.nan}, "Card network: one the model did not see in training."),
])
def test_sentences(key, changes, text):
    assert explain.sentence(key, row(**changes)) == text


def test_unknown_reason_refused():
    with pytest.raises(ValueError):
        explain.sentence("hour_of_day", row())
