"""Tests for training/models.py (step 3.5).

The tables here are random numbers that only exercise the code (does it fit,
handle empty values, stay deterministic). They are never used to train a real
model (hard rule 3): Model A is trained on IEEE-CIS only.
"""

import numpy as np
import pandas as pd
import pytest

from training.features import BANNED, FEATURE_COLUMNS
from training.models import (
    LOG_COLUMNS,
    fit_model,
    logistic_coefficients,
    make_logistic,
    score,
)


def make_table(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "amount": rng.uniform(1, 500, n),
        "count_1h": rng.integers(0, 5, n),
        "count_24h": rng.integers(0, 20, n),
        "secs_since_prev": rng.uniform(0, 1e6, n),
        "mean_prev_amount": rng.uniform(1, 500, n),
        "amount_ratio": rng.uniform(0, 5, n),
        "is_new_card": 0,
    })
    X["log_amount"] = np.log1p(X["amount"])
    new = rng.random(n) < 0.1                      # first-seen cards: empty history
    X.loc[new, "is_new_card"] = 1
    X.loc[new, ["secs_since_prev", "mean_prev_amount", "amount_ratio"]] = np.nan
    y = (rng.random(n) < 0.1).astype(int)
    y[:2] = [0, 1]                                 # both classes always present
    return X[FEATURE_COLUMNS], y


def test_handles_empty_values_and_scores_between_0_and_1():
    X, y = make_table()
    assert X.isna().any().any()
    model = fit_model(make_logistic(), X, y)
    s = score(model, X)
    assert s.shape == (len(X),)
    assert np.all((s >= 0) & (s <= 1))
    assert not np.isnan(s).any()


def test_deterministic():
    X, y = make_table()
    a = score(fit_model(make_logistic(), X, y), X)
    b = score(fit_model(make_logistic(), X, y), X)
    np.testing.assert_array_equal(a, b)


def test_learns_only_from_fit_rows():
    # wildly different later rows must not change what was learned from train
    X, y = make_table(seed=1)
    later, _ = make_table(seed=2)
    later = later * 1000
    model = fit_model(make_logistic(), X, y)
    before = score(model, X)
    score(model, later)
    np.testing.assert_array_equal(before, score(model, X))


def test_fill_value_comes_from_train_only():
    X, y = make_table(seed=3)
    model = fit_model(make_logistic(), X, y)
    fill = model.named_steps["prepare"].named_transformers_["log"].named_steps["fill"]
    medians = dict(zip(LOG_COLUMNS, fill.statistics_))
    assert medians["secs_since_prev"] == pytest.approx(X["secs_since_prev"].median())


def test_wrong_columns_refused():
    X, y = make_table()
    with pytest.raises(ValueError, match="expected columns"):
        fit_model(make_logistic(), X.drop(columns="amount"), y)
    model = fit_model(make_logistic(), X, y)
    with pytest.raises(ValueError, match="expected columns"):
        score(model, X[FEATURE_COLUMNS[::-1]])
    with pytest.raises(ValueError, match="expected columns"):
        score(model, X.assign(isFraud=0))


def test_uses_exactly_feature_columns():
    X, y = make_table()
    model = fit_model(make_logistic(), X, y)
    coef = logistic_coefficients(model)
    assert list(coef.index) == FEATURE_COLUMNS
    assert not coef.isna().any()
    assert not set(coef.index) & set(BANNED)


def test_learns_an_obvious_pattern():
    # sanity: if fraud rows clearly have higher count_1h, its weight is positive
    X, y = make_table(n=1000, seed=4)
    X["count_1h"] = np.where(y == 1, 4, 0)
    coef = logistic_coefficients(fit_model(make_logistic(), X, y))
    assert coef["count_1h"] > 0
