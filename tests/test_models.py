"""Tests for training/models.py (step 3.5).

The tables here are random numbers that only exercise the code (does it fit,
handle empty values, stay deterministic). They are never used to train a real
model (hard rule 3): Model A is trained on IEEE-CIS only.
"""

import numpy as np
import pandas as pd
import pytest

from training.features import BANNED, CATEGORY_COLUMNS, FEATURE_COLUMNS, NUMERIC_FEATURES
from training.models import (
    LOG_COLUMNS,
    MAX_TREES,
    fit_lightgbm,
    fit_model,
    logistic_coefficients,
    make_forest,
    make_lightgbm,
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
    X["card_network"] = pd.Categorical(rng.choice(["mastercard", "visa", "missing"], n),
                                       categories=["mastercard", "missing", "visa"])
    X["card_type"] = pd.Categorical(rng.choice(["credit", "debit"], n),
                                    categories=["credit", "debit"])
    X["email_domain"] = pd.Categorical(rng.choice(["gmail.com", "other", "missing"], n),
                                       categories=["gmail.com", "missing", "other"])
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
    later[NUMERIC_FEATURES] = later[NUMERIC_FEATURES] * 1000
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
    assert list(coef.index) == NUMERIC_FEATURES   # the 8-feature baseline
    assert not coef.isna().any()
    assert not set(coef.index) & set(BANNED)


def test_learns_an_obvious_pattern():
    # sanity: if fraud rows clearly have higher count_1h, its weight is positive
    X, y = make_table(n=1000, seed=4)
    X["count_1h"] = np.where(y == 1, 4, 0)
    coef = logistic_coefficients(fit_model(make_logistic(), X, y))
    assert coef["count_1h"] > 0


# --- step 3.6: LightGBM and Random Forest ---

def fit_small_lightgbm(seed=0, class_weight=None):
    X, y = make_table(n=400, seed=seed)
    X_val, y_val = make_table(n=200, seed=seed + 100)
    return fit_lightgbm(make_lightgbm(class_weight), X, y, X_val, y_val), X, X_val


def test_lightgbm_handles_empty_values_and_scores_between_0_and_1():
    model, _, X_val = fit_small_lightgbm()
    assert X_val.isna().any().any()
    s = score(model, X_val)
    assert s.shape == (len(X_val),)
    assert np.all((s >= 0) & (s <= 1))
    assert not np.isnan(s).any()


def test_lightgbm_deterministic():
    a, _, X_val = fit_small_lightgbm()
    b, _, _ = fit_small_lightgbm()
    np.testing.assert_array_equal(score(a, X_val), score(b, X_val))


def test_lightgbm_early_stopping_stops():
    # random labels: nothing to learn, so it must stop long before MAX_TREES
    model, _, _ = fit_small_lightgbm()
    assert model.best_iteration_ < MAX_TREES
    assert model.booster_.current_iteration() < MAX_TREES


def test_lightgbm_class_weight_options():
    model, _, X_val = fit_small_lightgbm(class_weight="balanced")
    assert model.class_weight == "balanced"
    with pytest.raises(ValueError, match="class_weight"):
        make_lightgbm(class_weight="heavy")


def test_lightgbm_wrong_columns_refused():
    X, y = make_table()
    with pytest.raises(ValueError, match="expected columns"):
        fit_lightgbm(make_lightgbm(), X.assign(isFraud=0), y, X, y)
    with pytest.raises(ValueError, match="expected columns"):
        fit_lightgbm(make_lightgbm(), X, y, X.drop(columns="amount"), y)
    model, _, X_val = fit_small_lightgbm()
    with pytest.raises(ValueError, match="expected columns"):
        score(model, X_val[FEATURE_COLUMNS[::-1]])


def test_lightgbm_uses_exactly_feature_columns():
    model, _, _ = fit_small_lightgbm()
    assert list(model.feature_name_) == FEATURE_COLUMNS


def test_lightgbm_learns_an_obvious_pattern():
    X, y = make_table(n=1000, seed=4)
    X["count_1h"] = np.where(y == 1, 4, 0)
    X_val, y_val = make_table(n=500, seed=5)
    X_val["count_1h"] = np.where(y_val == 1, 4, 0)
    model = fit_lightgbm(make_lightgbm(), X, y, X_val, y_val)
    s = score(model, X_val)
    assert s[y_val == 1].min() > s[y_val == 0].max()


def test_forest_handles_empty_values_and_is_deterministic():
    X, y = make_table()
    a = score(fit_model(make_forest(), X, y), X)
    b = score(fit_model(make_forest(), X, y), X)
    assert np.all((a >= 0) & (a <= 1))
    np.testing.assert_array_equal(a, b)


def test_forest_wrong_columns_refused():
    X, y = make_table()
    with pytest.raises(ValueError, match="expected columns"):
        fit_model(make_forest(), X.assign(isFraud=0), y)



def test_logistic_ignores_category_columns():
    # the baseline stays the 8 numeric features: changing categories changes nothing
    X, y = make_table()
    model = fit_model(make_logistic(), X, y)
    shuffled = X.copy()
    for col in CATEGORY_COLUMNS:
        shuffled[col] = shuffled[col].sample(frac=1, random_state=0).to_numpy()
    np.testing.assert_array_equal(score(model, X), score(model, shuffled))


def test_lightgbm_learns_from_a_category():
    # fraud only on one email domain: LightGBM must rank those rows highest
    X, y = make_table(n=1000, seed=6)
    X_val, y_val = make_table(n=500, seed=7)
    for table, labels in ((X, y), (X_val, y_val)):
        table["email_domain"] = pd.Categorical(np.where(labels == 1, "other", "gmail.com"),
                                               categories=["gmail.com", "missing", "other"])
    model = fit_lightgbm(make_lightgbm(), X, y, X_val, y_val)
    s = score(model, X_val)
    assert s[y_val == 1].min() > s[y_val == 0].max()


def test_forest_handles_unknown_category():
    X, y = make_table()
    model = fit_model(make_forest(), X, y)
    later = X.copy()
    later["card_network"] = pd.Categorical([np.nan] * len(later), categories=["mastercard", "missing", "visa"])
    s = score(model, later)
    assert not np.isnan(s).any()



def test_declared_numeric_columns_accepted_only_when_declared():
    # earlier 8-feature experiments declare their list; undeclared, it is refused
    X, y = make_table()
    X8 = X[NUMERIC_FEATURES]
    with pytest.raises(ValueError, match="expected columns"):
        fit_model(make_forest(), X8, y)
    model = fit_model(make_forest(), X8, y, columns=NUMERIC_FEATURES)
    assert score(model, X8, columns=NUMERIC_FEATURES).shape == (len(X8),)
    with pytest.raises(ValueError, match="expected columns"):
        score(model, X8.assign(isFraud=0), columns=NUMERIC_FEATURES)
