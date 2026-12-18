"""Tests for training/tune.py and make_lightgbm(params=...) (step 3.7).

Small random tables only check the code (hard rule 3: never used for training
the real model). Few trials keep the tests fast.
"""

import pytest

from training.models import make_lightgbm
from training.tune import SEARCH_SPACE, best_params, trials_table, tune_lightgbm
from tests.test_models import make_table


def run_small_study(seed=0, n_trials=3):
    X, y = make_table(n=400, seed=1)
    X_val, y_val = make_table(n=200, seed=2)
    return tune_lightgbm(X, y, X_val, y_val, n_trials=n_trials, seed=seed)


def test_same_seed_gives_same_search():
    a, b = run_small_study(), run_small_study()
    assert best_params(a) == best_params(b)
    assert a.best_value == b.best_value
    assert [t.params for t in a.trials] == [t.params for t in b.trials]


def test_settings_stay_inside_search_space():
    study = run_small_study(n_trials=5)
    for trial in study.trials:
        for name, (low, high, _) in SEARCH_SPACE.items():
            assert low <= trial.params[name] <= high


def test_best_params_ready_for_make_lightgbm():
    params = best_params(run_small_study())
    assert set(params) == set(SEARCH_SPACE) | {"subsample_freq"}
    assert params["subsample_freq"] == 1
    model = make_lightgbm(params=params)
    assert model.get_params()["num_leaves"] == params["num_leaves"]


def test_trials_table_best_first():
    table = trials_table(run_small_study(n_trials=4))
    assert len(table) == 4
    assert table["PR-AUC"].is_monotonic_decreasing
    assert {"trees", "clean PR-AUC", *SEARCH_SPACE} <= set(table.columns)


def test_clean_pr_auc_recorded_when_given():
    X, y = make_table(n=400, seed=1)
    X_val, y_val = make_table(n=200, seed=2)
    clean = X_val["is_new_card"] == 0
    study = tune_lightgbm(X, y, X_val, y_val, clean_val=clean, n_trials=2)
    assert all("pr_auc_clean" in t.user_attrs for t in study.trials)


def test_wrong_columns_refused():
    X, y = make_table(n=400, seed=1)
    with pytest.raises(ValueError, match="expected columns"):
        tune_lightgbm(X.assign(isFraud=0), y, X, y, n_trials=1)


def test_make_lightgbm_uses_given_params():
    model = make_lightgbm(params={"num_leaves": 8, "learning_rate": 0.03})
    assert model.get_params()["num_leaves"] == 8
    assert model.get_params()["learning_rate"] == 0.03
    assert model.get_params()["deterministic"] is True


def test_make_lightgbm_refuses_unknown_params():
    # tuning must never override the seed, metric or determinism
    for bad in ({"random_state": 1}, {"deterministic": False}, {"metric": "auc"}):
        with pytest.raises(ValueError, match="unknown LightGBM params"):
            make_lightgbm(params=bad)
