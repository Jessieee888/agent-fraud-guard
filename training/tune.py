"""Optuna tuning for LightGBM (step 3.7, plan A7). Validation data only.

Each trial: Optuna picks settings from SEARCH_SPACE, LightGBM trains on train
with early stopping on validation, and the trial's score is validation PR-AUC on
all rows. The TPE sampler uses earlier trials to choose promising next settings.
A fixed seed makes the whole search repeatable. Rules (40 trials, keep rule) are
in docs/decisions.md.
"""

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score

from training.models import fit_lightgbm, make_lightgbm, score

# (low, high, log scale?). Log scale tries 0.01, 0.02, 0.05, 0.1 about equally often.
# Names follow scikit-learn style (see TUNABLE_PARAMS in training/models.py).
SEARCH_SPACE = {
    "learning_rate": (0.01, 0.2, True),
    "num_leaves": (8, 128, False),
    "min_child_samples": (20, 1000, True),
    "colsample_bytree": (0.5, 1.0, False),   # feature_fraction
    "subsample": (0.5, 1.0, False),          # bagging_fraction
    "reg_lambda": (0.001, 10.0, True),       # lambda_l2
}
INT_PARAMS = {"num_leaves", "min_child_samples"}


def suggest_params(trial):
    """Ask Optuna for one set of settings inside SEARCH_SPACE."""
    params = {}
    for name, (low, high, log) in SEARCH_SPACE.items():
        if name in INT_PARAMS:
            params[name] = trial.suggest_int(name, low, high, log=log)
        else:
            params[name] = trial.suggest_float(name, low, high, log=log)
    params["subsample_freq"] = 1  # subsample only works when this is 1 or more
    return params


def tune_lightgbm(X_train, y_train, X_val, y_val, clean_val=None, n_trials=40, seed=0,
                  columns=None):
    """Run the Optuna search and return the study (all trials and the best one).

    Each trial stores its full settings ("params"), tree count ("trees") and,
    if clean_val is given, clean-ID PR-AUC ("pr_auc_clean", info only: never
    used to choose). columns: the expected feature list (default FEATURE_COLUMNS),
    as in training.models.check_columns.
    """
    y_val = np.asarray(y_val)
    clean = None if clean_val is None else np.asarray(clean_val, dtype=bool)

    def objective(trial):
        params = suggest_params(trial)
        model = fit_lightgbm(make_lightgbm(seed=seed, params=params),
                             X_train, y_train, X_val, y_val, columns=columns)
        s = score(model, X_val, columns=columns)
        trial.set_user_attr("params", params)
        trial.set_user_attr("trees", int(model.best_iteration_))
        if clean is not None:
            trial.set_user_attr("pr_auc_clean",
                                float(average_precision_score(y_val[clean], s[clean])))
        return float(average_precision_score(y_val, s))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study


def best_params(study):
    """Full settings of the best trial, ready for make_lightgbm(params=...)."""
    return dict(study.best_trial.user_attrs["params"])


def trials_table(study):
    """One row per trial, best first: PR-AUC, clean PR-AUC, trees, settings."""
    rows = []
    for t in study.trials:
        rows.append({
            "trial": t.number,
            "PR-AUC": t.value,
            "clean PR-AUC": t.user_attrs.get("pr_auc_clean", np.nan),
            "trees": t.user_attrs.get("trees"),
            **t.params,
        })
    return pd.DataFrame(rows).sort_values("PR-AUC", ascending=False).reset_index(drop=True)
