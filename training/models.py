"""Model A building blocks (step 3.5 onward).

Every model takes the features in FEATURE_COLUMNS order and returns a score
between 0 and 1 per row (higher = riskier). Each model is fit on train rows only;
it is scored with training.evaluate on validation.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from training.features import CATEGORY_COLUMNS, FEATURE_COLUMNS, NUMERIC_FEATURES

MAX_TREES = 5000          # upper limit; early stopping picks the real count
EARLY_STOP_ROUNDS = 100   # stop after this many trees with no validation gain

# Skewed, never negative: log1p pulls huge values (secs_since_prev reaches
# about 15 million) into a fair range for a linear model. Fixed before results.
LOG_COLUMNS = ["count_1h", "count_24h", "secs_since_prev",
               "mean_prev_amount", "amount_ratio"]
PLAIN_COLUMNS = [c for c in NUMERIC_FEATURES if c not in LOG_COLUMNS]


def check_columns(X, columns=None):
    """Refuse any table whose columns are not exactly the expected list, in order.

    columns defaults to FEATURE_COLUMNS (Model A). Earlier experiments that used
    only the 8 numeric features pass NUMERIC_FEATURES explicitly, so the gate
    still checks an exact, declared list and never just accepts what it is given.
    """
    expected = FEATURE_COLUMNS if columns is None else list(columns)
    if list(X.columns) != expected:
        raise ValueError(f"expected columns {expected}, got {list(X.columns)}")


def make_logistic(seed=0):
    """Logistic regression baseline (plan A6) as one scikit-learn Pipeline.

    Uses the 8 numeric features only: the category columns are dropped inside
    the pipeline, so it stays the same baseline as in step 3.5 and still takes
    the full FEATURE_COLUMNS table.

    1. Empty values (first-seen cards) -> median of the training rows.
       is_new_card already tells the model those rows had no history.
    2. log1p on LOG_COLUMNS.
    3. StandardScaler, so no feature counts more just because its numbers are big.
    4. LogisticRegression with class_weight="balanced": fraud rows weigh more,
       because only about 3.5% of rows are fraud.
    Every step learns from the rows passed to fit (train) and is only applied
    to later rows. Scores rank risk; with balanced weights they are not
    calibrated probabilities.
    """
    log_part = Pipeline([
        ("fill", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
    ])
    prepare = ColumnTransformer(
        [("log", log_part, LOG_COLUMNS),
         ("plain", SimpleImputer(strategy="median", keep_empty_features=True), PLAIN_COLUMNS)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("prepare", prepare),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000,
                                     random_state=seed)),
    ]).set_output(transform="pandas")


def fit_model(model, X, y, columns=None):
    """Fit after checking the columns (see check_columns). Returns the fitted model."""
    check_columns(X, columns)
    return model.fit(X, np.asarray(y))


def score(model, X, columns=None):
    """Fraud score between 0 and 1 for each row (higher = riskier)."""
    check_columns(X, columns)
    return model.predict_proba(X)[:, 1]


def logistic_coefficients(model):
    """Weight per feature after scaling (positive = pushes the score up).

    Because features are scaled, weights can be compared with each other.
    For LOG_COLUMNS the weight is on the log of the feature.
    """
    names = model.named_steps["prepare"].get_feature_names_out()
    coef = model.named_steps["model"].coef_[0]
    return pd.Series(coef, index=names).reindex(NUMERIC_FEATURES)


# Settings that tuning (training/tune.py) may change. scikit-learn style names:
# colsample_bytree = feature_fraction, subsample = bagging_fraction,
# subsample_freq = bagging_freq, reg_lambda = lambda_l2.
TUNABLE_PARAMS = ["learning_rate", "num_leaves", "min_child_samples",
                  "colsample_bytree", "subsample", "subsample_freq", "reg_lambda"]


def make_lightgbm(class_weight=None, seed=0, params=None):
    """LightGBM, plan A7. Default settings unless params are given.

    class_weight: None or "balanced" (fraud rows weigh more).
    params: optional dict of tuned settings (only TUNABLE_PARAMS), e.g. from
    training.tune. Anything else is refused, so tuning can never switch off the
    seed, the metric or determinism.
    No filling, log or scaling: trees only ask "is it bigger than x?", and
    LightGBM handles empty values itself. deterministic=True with a fixed seed
    gives the same model on every run. The metric is average precision
    (= our PR-AUC), used by early stopping in fit_lightgbm.
    """
    if class_weight not in (None, "balanced"):
        raise ValueError('class_weight must be None or "balanced"')
    params = dict(params or {})
    unknown = set(params) - set(TUNABLE_PARAMS)
    if unknown:
        raise ValueError(f"unknown LightGBM params {sorted(unknown)}, allowed: {TUNABLE_PARAMS}")
    return lgb.LGBMClassifier(
        **params,
        n_estimators=MAX_TREES,
        class_weight=class_weight,
        metric="average_precision",
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )


def fit_lightgbm(model, X_train, y_train, X_val, y_val, columns=None):
    """Fit on train; validation is used only to decide when to stop adding trees.

    After each tree, validation PR-AUC is checked; training stops after
    EARLY_STOP_ROUNDS trees with no gain and keeps the best tree count
    (model.best_iteration_). Because validation picks that count, the
    validation score is slightly optimistic (see docs/decisions.md).
    """
    check_columns(X_train, columns)
    check_columns(X_val, columns)
    return model.fit(
        X_train, np.asarray(y_train),
        eval_X=X_val, eval_y=np.asarray(y_val),
        callbacks=[lgb.early_stopping(EARLY_STOP_ROUNDS, first_metric_only=True, verbose=False)],
    )


def make_forest(seed=0):
    """Random Forest comparison (plan A7b): mostly defaults, not deployed.

    class_weight="balanced_subsample" re-weights fraud inside each tree's
    random sample. Handles empty values itself (scikit-learn 1.4 or later).
    Category columns become their number codes first (an unknown or empty value
    becomes empty), because RandomForestClassifier cannot read text categories.
    Fit with fit_model, like the logistic baseline.
    """
    return Pipeline([
        ("codes", FunctionTransformer(category_codes)),
        ("forest", RandomForestClassifier(
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )),
    ])


def category_codes(X):
    """Copy of X with each category column replaced by its code (empty -> NaN)."""
    out = X.copy()
    for col in [c for c in CATEGORY_COLUMNS if c in out.columns]:
        codes = out[col].cat.codes.astype("float64")
        out[col] = codes.where(codes >= 0)
    return out
