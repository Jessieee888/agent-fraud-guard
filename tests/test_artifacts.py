"""Tests for training/artifacts.py (step 3.10).

The unit tests use the random table from test_models.py (code checks only,
never used to train the real model). The last test checks the real saved
Model A against the 5 local samples, and is skipped when those files are absent
(for example on a fresh clone, where data/ does not exist).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.test_models import make_table
from training.artifacts import (
    CATEGORIES_FILE,
    FEATURES_FILE,
    METADATA_FILE,
    MODEL_FILE,
    load_model_a,
    load_samples,
    pick_sample_positions,
    save_model_a,
    save_samples,
    score_model_a,
)
from training.features import CATEGORY_COLUMNS, FEATURE_COLUMNS
from training.models import fit_lightgbm, make_lightgbm, score

ROOT = Path(__file__).resolve().parents[1]
REAL_ARTIFACTS = ROOT / "fraud_api" / "artifacts"
REAL_SAMPLES = ROOT / "data" / "artifacts" / "samples_a.json"


def categories_of(X):
    return {col: list(X[col].cat.categories) for col in CATEGORY_COLUMNS}


@pytest.fixture(scope="module")
def fitted():
    X, _ = make_table(n=3000, seed=1)
    rng = np.random.default_rng(1)
    # learnable signal (plus 5% flipped labels) so early stopping keeps many trees
    y = (((X["amount"] > 300) & (X["count_24h"] > 8)) ^ (rng.random(len(X)) < 0.05)).astype(int).to_numpy()
    X_tr, X_va, y_tr, y_va = X.iloc[:2000], X.iloc[2000:], y[:2000], y[2000:]
    model = fit_lightgbm(make_lightgbm(), X_tr, y_tr, X_va, y_va)
    return model, X_va


def test_round_trip_gives_identical_scores(fitted, tmp_path):
    model, X = fitted
    save_model_a(model, categories_of(X), tmp_path)
    bundle = load_model_a(tmp_path)
    np.testing.assert_allclose(score_model_a(bundle, X), score(model, X), rtol=0, atol=1e-12)


def test_saves_text_not_pickle_and_best_trees_only(fitted, tmp_path):
    model, X = fitted
    save_model_a(model, categories_of(X), tmp_path)
    text = (tmp_path / MODEL_FILE).read_text(encoding="utf-8")
    assert text.startswith("tree")                       # LightGBM text format
    assert load_model_a(tmp_path)["booster"].num_trees() == model.best_iteration_
    assert model.best_iteration_ > 1


def test_feature_order_categories_and_metadata_saved(fitted, tmp_path):
    model, X = fitted
    save_model_a(model, categories_of(X), tmp_path, metadata={"note": "x"}, metrics={"m": 1})
    assert json.loads((tmp_path / FEATURES_FILE).read_text()) == FEATURE_COLUMNS
    assert json.loads((tmp_path / CATEGORIES_FILE).read_text()) == categories_of(X)
    meta = json.loads((tmp_path / METADATA_FILE).read_text())
    assert meta["trees"] == model.best_iteration_
    assert meta["note"] == "x"
    assert set(meta["libraries"]) >= {"lightgbm", "numpy", "pandas", "scikit-learn", "python"}


def test_refuses_wrong_columns_order(fitted, tmp_path):
    model, X = fitted
    save_model_a(model, categories_of(X), tmp_path)
    bundle = load_model_a(tmp_path)
    with pytest.raises(ValueError):
        score_model_a(bundle, X[list(reversed(FEATURE_COLUMNS))])


def test_refuses_categories_that_differ_from_saved(fitted, tmp_path):
    model, X = fitted
    save_model_a(model, categories_of(X), tmp_path)
    bundle = load_model_a(tmp_path)
    X_text = X.copy()
    X_text["card_type"] = X_text["card_type"].astype(str)   # plain text, not categories
    with pytest.raises(ValueError):
        score_model_a(bundle, X_text)


def test_refuses_model_without_early_stopping(tmp_path):
    X, y = make_table()
    model = make_lightgbm().set_params(n_estimators=5).fit(X, y)
    with pytest.raises(ValueError):
        save_model_a(model, categories_of(X), tmp_path)


def test_pick_sample_positions_spreads_over_scores():
    scores = np.array([0.5, 0.1, 0.9, 0.3, 0.7])
    positions = pick_sample_positions(scores, quantiles=(0.0, 0.5, 1.0))
    assert positions == [1, 0, 2]                         # lowest, middle, highest


def test_samples_round_trip_keeps_empty_values(fitted, tmp_path):
    model, X = fitted
    rows = X.head(5).copy()
    rows.loc[rows.index[0], "secs_since_prev"] = np.nan
    rows.loc[rows.index[1], "card_network"] = np.nan        # value not learned from train
    expected = score(model, rows)
    path = tmp_path / "samples.json"
    save_samples(rows, expected, path)
    loaded, exp = load_samples(path, categories_of(X))
    assert np.isnan(loaded["secs_since_prev"].iloc[0])
    assert pd.isna(loaded["card_network"].iloc[1])          # stays empty, not "missing"
    np.testing.assert_allclose(score(model, loaded), exp, rtol=0, atol=1e-12)


def test_load_samples_refuses_unknown_category(fitted, tmp_path):
    model, X = fitted
    rows = X.head(1)
    path = tmp_path / "samples.json"
    save_samples(rows, score(model, rows), path)
    data = json.loads(path.read_text())
    data[0]["features"]["email_domain"] = "never-seen.example"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_samples(path, categories_of(X))


@pytest.mark.skipif(not (REAL_SAMPLES.exists() and (REAL_ARTIFACTS / MODEL_FILE).exists()),
                    reason="real samples are local only (data/ is git-ignored)")
def test_real_model_reproduces_saved_samples():
    bundle = load_model_a(REAL_ARTIFACTS)
    X, expected = load_samples(REAL_SAMPLES, bundle["categories"])
    np.testing.assert_allclose(score_model_a(bundle, X), expected, rtol=0, atol=1e-9)
