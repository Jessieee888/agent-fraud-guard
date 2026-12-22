"""Model B by buyer group (exploration after step 9, validation only).

Idea (her choice): instead of asking "is this checkout unusual compared with
everyone?", ask "is it unusual compared with checkouts of the same kind of buyer?".
Three groups, decided from the card's history at checkout time (no future rows):

    first       no earlier checkout on this card (is_new_card = 1)
    occasional  earlier checkouts, but fewer than `cut` in the last 7 days
    frequent    at least `cut` checkouts in the last 7 days

`cut` is learned from TRAIN rows only: the 90th percentile of count_7d among
returning-buyer train rows (fit_frequent_cut), so about the busiest 10% of
returning checkouts are "frequent". One Isolation Forest per group, trained on
that group's train rows only. Each group's raw scores are on their own scale,
so every checkout is turned into its percentile within its group's TRAIN scores
(0 = like the most normal train rows of its group, 1 = beyond all of them).
Percentiles are comparable across groups and need nothing from later rows.

The frozen Model B (training/model_b.py, fraud_api/artifacts/model_b.joblib)
is not changed by any of this.
"""

import numpy as np
import pandas as pd

from training.model_b import B_COLUMNS, make_isolation_forest, score_b

GROUPS = ("first", "occasional", "frequent")
FREQUENT_QUANTILE = 0.90


def fit_frequent_cut(is_new_card, count_7d, quantile: float = FREQUENT_QUANTILE) -> int:
    """Lowest 7-day count that makes a returning checkout "frequent", from TRAIN rows.

    The quantile of count_7d among returning rows, rounded up to a whole count and at
    least 1 (counts are whole numbers, so the real share of "frequent" rows can
    differ from 1 - quantile; it is reported, not forced).
    """
    new = np.asarray(is_new_card) == 1
    counts = np.asarray(count_7d, dtype=float)[~new]
    if len(counts) == 0:
        raise ValueError("no returning rows to learn the cut from")
    return max(int(np.ceil(np.quantile(counts, quantile))), 1)


def assign_groups(is_new_card, count_7d, cut: int) -> np.ndarray:
    """Group name per checkout (see the module text)."""
    new = np.asarray(is_new_card) == 1
    counts = np.asarray(count_7d, dtype=float)
    return np.where(new, "first", np.where(counts >= cut, "frequent", "occasional"))


def fit_grouped(Xb_train: pd.DataFrame, groups_train, n_estimators: int = 100,
                max_samples: int = 256, seed: int = 0) -> dict:
    """One Isolation Forest per group present in groups_train, plus its sorted train scores.

    Returns {group: {"model": forest, "train_scores": sorted array}}. Any group names
    work (the 2-group reference uses "first" and "returning").
    """
    if list(Xb_train.columns) != B_COLUMNS:
        raise ValueError(f"columns must be {B_COLUMNS}")
    groups_train = np.asarray(groups_train)
    fitted = {}
    for g in sorted(set(groups_train)):
        rows = Xb_train[groups_train == g]
        if len(rows) < 2:
            raise ValueError(f"group {g!r} has too few train rows ({len(rows)})")
        forest = make_isolation_forest(n_estimators, min(max_samples, len(rows)), seed).fit(rows)
        fitted[g] = {"model": forest, "train_scores": np.sort(score_b(forest, rows))}
    return fitted


def score_grouped(fitted: dict, Xb: pd.DataFrame, groups) -> np.ndarray:
    """Percentile of each checkout's score within its own group's train scores (0 to 1)."""
    if list(Xb.columns) != B_COLUMNS:
        raise ValueError(f"columns must be {B_COLUMNS}")
    groups = np.asarray(groups)
    out = np.full(len(Xb), np.nan)
    for g in fitted:
        rows = groups == g
        if not rows.any():
            continue
        raw = score_b(fitted[g]["model"], Xb[rows])
        ref = fitted[g]["train_scores"]
        out[rows] = np.searchsorted(ref, raw, side="right") / len(ref)
    if np.isnan(out).any():
        raise ValueError("some rows have an unknown group")
    return out
