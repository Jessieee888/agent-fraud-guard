"""SHAP reasons for Model A (step 8.1).

Why: a score alone ("0.130, held") tells nobody why. SHAP splits one checkout's
model output into one push per feature: plus = made it look riskier, minus =
safer. The pushes and a base value (the average checkout) add up exactly to the
model's raw output (log-odds), so nothing is hidden.

How: LightGBM computes exact TreeSHAP itself (predict(..., pred_contrib=True)),
so the API needs no extra library. Notebook 06 checks it against the shap library.

Reasons are built from the pushes:
- amount and log_amount are one fact, so their pushes are added ("amount").
- For a first purchase (is_new_card = 1) every history feature is empty, so their
  pushes are added into one "first_purchase" reason.
- The TOP_N biggest pushes UP that are at least MIN_PUSH become reasons, each with
  a sentence built from the checkout's real value. Sentences state facts only; they
  never say why something is fraud (SHAP explains the model, not fraud).
- kind "profile" (card network, card type, email domain) or "behavior" (the rest):
  the agent shows profile reasons to the buyer only as a summary (step 8.3).
"""

import math

import numpy as np
import pandas as pd

from training.features import CATEGORY_COLUMNS, FEATURE_COLUMNS, MISSING, OTHER

TOP_N = 3
MIN_PUSH = 0.05          # log-odds; smaller pushes are noise, not a reason
BASE = "base"
HISTORY = ["count_1h", "count_24h", "secs_since_prev", "mean_prev_amount", "amount_ratio",
           "is_new_card"]
PROFILE = list(CATEGORY_COLUMNS)
REASON_KEYS = ["amount", "first_purchase", *HISTORY, *PROFILE]


def contributions(booster, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP value of every feature for every row (log-odds), plus the "base" column.

    Each row sums to the model's raw output: booster.predict(X, raw_score=True).
    """
    if list(X.columns) != FEATURE_COLUMNS:
        raise ValueError(f"columns must be {FEATURE_COLUMNS}")
    values = booster.predict(X, pred_contrib=True)
    return pd.DataFrame(values, columns=[*FEATURE_COLUMNS, BASE], index=X.index)


def _missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA


def _first_purchase(row: pd.Series) -> bool:
    return not _missing(row["is_new_card"]) and int(row["is_new_card"]) == 1


def reason_pushes(contrib: pd.Series, row: pd.Series) -> dict[str, float]:
    """One checkout's pushes per reason (see the module text for the merges)."""
    pushes = {"amount": contrib["amount"] + contrib["log_amount"]}
    if _first_purchase(row):
        pushes["first_purchase"] = float(sum(contrib[c] for c in HISTORY))
    else:
        pushes.update({c: contrib[c] for c in HISTORY})
    pushes.update({c: contrib[c] for c in PROFILE})
    return {k: float(v) for k, v in pushes.items()}


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _duration(seconds: float) -> str:
    if seconds < 120:
        return _plural(int(round(seconds)), "second")
    if seconds < 2 * 3600:
        return _plural(int(round(seconds / 60)), "minute")
    if seconds < 48 * 3600:
        return _plural(int(round(seconds / 3600)), "hour")
    return _plural(int(round(seconds / 86400)), "day")


def _count(n: int, window: str) -> str:
    if n == 0:
        return f"No earlier checkouts by this buyer in the last {window}."
    return f"{_plural(n, 'earlier checkout')} by this buyer in the last {window}."


def _category(column: str, value) -> str:
    label = {"card_network": "Card network", "card_type": "Card type",
             "email_domain": "Email domain"}[column]
    if _missing(value):
        return f"{label}: one the model did not see in training."
    if value == MISSING:
        return f"{label}: not given."
    if value == OTHER:
        return f"{label}: a less common one (grouped as \"other\")."
    return f"{label}: {value}."


def sentence(key: str, row: pd.Series) -> str:
    """The fact behind one reason, from the checkout's own values."""
    if key == "amount":
        return f"The order total is ${row['amount']:,.2f}."
    if key in ("first_purchase", "is_new_card") and _first_purchase(row):
        return "This is the buyer's first purchase, so there is no history to compare with."
    if key == "is_new_card":
        return "This buyer has earlier checkouts."
    if key == "count_1h":
        return _count(int(row["count_1h"]), "hour")
    if key == "count_24h":
        return _count(int(row["count_24h"]), "24 hours")
    if key == "secs_since_prev":
        return f"{_duration(float(row['secs_since_prev']))} since this buyer's previous checkout."
    if key == "mean_prev_amount":
        return f"This buyer's earlier checkouts average ${row['mean_prev_amount']:,.2f}."
    if key == "amount_ratio":
        ratio = float(row["amount_ratio"])
        if ratio >= 1.05:
            return f"This order is {ratio:.1f} times this buyer's average earlier checkout."
        if ratio <= 0.95:
            return f"This order is {ratio:.0%} of this buyer's average earlier checkout."
        return "This order is about the same as this buyer's average earlier checkout."
    if key in PROFILE:
        return _category(key, row[key])
    raise ValueError(f"unknown reason {key!r}")


def _value(key: str, row: pd.Series):
    """The value behind a reason, as plain JSON (None when empty)."""
    if key == "first_purchase":
        return True
    value = row[key]
    if _missing(value):
        return None
    if key in PROFILE:
        return str(value)
    if key in ("count_1h", "count_24h", "is_new_card"):
        return int(value)
    return round(float(value), 4)


def top_reasons(contrib: pd.Series, row: pd.Series, n: int = TOP_N,
                min_push: float = MIN_PUSH) -> list[dict]:
    """Up to n reasons that raised this checkout's risk, biggest push first.

    Each: {"feature", "value", "push" (log-odds, 4 decimals), "kind", "text"}.
    Empty when nothing pushed up by at least min_push.
    """
    pushes = reason_pushes(contrib, row)
    up = sorted(((k, p) for k, p in pushes.items() if p >= min_push), key=lambda kp: -kp[1])[:n]
    return [{"feature": key, "value": _value(key, row), "push": round(push, 4),
             "kind": "profile" if key in PROFILE else "behavior", "text": sentence(key, row)}
            for key, push in up]


def explain(booster, X: pd.DataFrame, n: int = TOP_N, min_push: float = MIN_PUSH) -> list[list[dict]]:
    """top_reasons for every row of a feature table (build_features order)."""
    contrib = contributions(booster, X)
    return [top_reasons(contrib.loc[i], X.loc[i], n, min_push) for i in X.index]


def check_reason(reason: dict, row: pd.Series) -> bool:
    """True when a reason's value and text match the row's real feature values.

    Used by the spot check in notebook 06 and the tests: a reason must describe the
    checkout it came from.
    """
    key = reason["feature"]
    if key == "first_purchase":
        return _first_purchase(row) and reason["text"] == sentence(key, row)
    expected = _value(key, row)
    same = (expected == reason["value"] if not isinstance(expected, float)
            else np.isclose(expected, reason["value"]))
    return bool(same) and reason["text"] == sentence(key, row)
