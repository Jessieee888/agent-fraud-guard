"""Model A building blocks (step 3.5 onward).

Every model takes the features in FEATURE_COLUMNS order and returns a score
between 0 and 1 per row (higher = riskier). Each model is fit on train rows only;
it is scored with training.evaluate on validation.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from training.features import FEATURE_COLUMNS

# Skewed, never negative: log1p pulls huge values (secs_since_prev reaches
# about 15 million) into a fair range for a linear model. Fixed before results.
LOG_COLUMNS = ["count_1h", "count_24h", "secs_since_prev",
               "mean_prev_amount", "amount_ratio"]
PLAIN_COLUMNS = [c for c in FEATURE_COLUMNS if c not in LOG_COLUMNS]


def check_columns(X):
    """Refuse any table whose columns are not exactly FEATURE_COLUMNS, in order."""
    if list(X.columns) != FEATURE_COLUMNS:
        raise ValueError(f"expected columns {FEATURE_COLUMNS}, got {list(X.columns)}")


def make_logistic(seed=0):
    """Logistic regression baseline (plan A6) as one scikit-learn Pipeline.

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
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("prepare", prepare),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000,
                                     random_state=seed)),
    ]).set_output(transform="pandas")


def fit_model(model, X, y):
    """Fit after checking the columns. Returns the fitted model."""
    check_columns(X)
    return model.fit(X, np.asarray(y))


def score(model, X):
    """Fraud score between 0 and 1 for each row (higher = riskier)."""
    check_columns(X)
    return model.predict_proba(X)[:, 1]


def logistic_coefficients(model):
    """Weight per feature after scaling (positive = pushes the score up).

    Because features are scaled, weights can be compared with each other.
    For LOG_COLUMNS the weight is on the log of the feature.
    """
    names = model.named_steps["prepare"].get_feature_names_out()
    coef = model.named_steps["model"].coef_[0]
    return pd.Series(coef, index=names).reindex(FEATURE_COLUMNS)
