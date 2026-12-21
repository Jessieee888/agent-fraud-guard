"""Model B: Isolation Forest on checkout features, labels never used (step 9.1).

Why: Model A learned fraud from labels, so it knows only patterns it has seen.
Model B learns what normal checkouts look like and scores how unusual one is.
Unusual is not the same as fraud; step 9.2 measures how far it helps.

How Isolation Forest scores: many random trees, each cut = a random feature and a
random value between that feature's min and max in the group. An unusual checkout
ends up alone after few cuts. score_b turns the average depth into a score: higher
= more unusual (about 0.5 for a typical checkout, closer to 1 for odd ones).

Isolation Forest needs finite numbers, so B's features are A's 11 features in
another form (b_features), with every learned value fitted on TRAIN rows only
(fit_b_spec):
- counts, gaps and amounts are log-transformed: cuts are uniform between min and max,
  so without logs almost every cut would fall in the long empty tail of big values;
- a first purchase has no history: the gap gets the longest gap seen in train
  ("as long ago as it gets"), the earlier average gets this order's amount, the
  ratio gets 1, and is_new_card says it was filled;
- card network, card type and email domain become how common the value is in train
  (share of train rows), so a rare value is easy to isolate; a value never seen
  in train gets 0.
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from training.features import CATEGORY_COLUMNS, FEATURE_COLUMNS

B_COLUMNS = ["log_amount", "log_count_1h", "log_count_24h", "log_secs_since_prev",
             "log_mean_prev_amount", "log_amount_ratio", "is_new_card",
             "freq_card_network", "freq_card_type", "freq_email_domain"]
MODEL_FILE = "model_b.joblib"
SPEC_FILE = "model_b.json"


def _check(X: pd.DataFrame) -> None:
    if list(X.columns) != FEATURE_COLUMNS:
        raise ValueError(f"columns must be {FEATURE_COLUMNS} (build_features output)")


def fit_b_spec(X_train: pd.DataFrame) -> dict:
    """What B's features learn from TRAIN rows: the first-purchase gap and category shares.

    Never fit this on validation or test rows.
    """
    _check(X_train)
    gaps = np.log1p(X_train["secs_since_prev"].to_numpy(dtype=float))
    if np.isnan(gaps).all():
        raise ValueError("train rows have no history at all")
    frequencies = {}
    for col in CATEGORY_COLUMNS:
        shares = X_train[col].astype(object).value_counts(normalize=True, dropna=True)
        frequencies[col] = {str(value): float(share) for value, share in shares.items()}
    return {"gap_fill": float(np.nanmax(gaps)), "frequencies": frequencies,
            "train_rows": int(len(X_train))}


def b_features(X: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """B's 10 finite features for a build_features table (see the module text)."""
    _check(X)
    amount = X["amount"].to_numpy(dtype=float)
    mean_prev = X["mean_prev_amount"].to_numpy(dtype=float)
    ratio = X["amount_ratio"].to_numpy(dtype=float)
    gap = np.log1p(X["secs_since_prev"].to_numpy(dtype=float))
    out = pd.DataFrame({
        "log_amount": np.log1p(amount),
        "log_count_1h": np.log1p(X["count_1h"].to_numpy(dtype=float)),
        "log_count_24h": np.log1p(X["count_24h"].to_numpy(dtype=float)),
        "log_secs_since_prev": np.where(np.isnan(gap), spec["gap_fill"], gap),
        "log_mean_prev_amount": np.log1p(np.where(np.isnan(mean_prev), amount, mean_prev)),
        "log_amount_ratio": np.log(np.where(np.isnan(ratio), 1.0, ratio)),
        "is_new_card": X["is_new_card"].to_numpy(dtype=float),
    }, index=X.index)
    for col in CATEGORY_COLUMNS:
        shares = spec["frequencies"][col]
        out[f"freq_{col}"] = (X[col].astype(object)
                              .map(lambda v: shares.get(str(v), 0.0) if pd.notna(v) else 0.0)
                              .astype(float))
    out = out[B_COLUMNS]
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("B features must all be finite")
    return out


def make_isolation_forest(n_estimators: int = 200, max_samples: int = 256,
                          seed: int = 0) -> IsolationForest:
    """sklearn's Isolation Forest; every tree sees max_samples rows drawn without replacement."""
    return IsolationForest(n_estimators=n_estimators, max_samples=max_samples,
                           random_state=seed, n_jobs=-1)


def score_b(model: IsolationForest, Xb: pd.DataFrame) -> np.ndarray:
    """How unusual each checkout is: higher = more unusual (the paper's anomaly score)."""
    if list(Xb.columns) != B_COLUMNS:
        raise ValueError(f"columns must be {B_COLUMNS}")
    return -model.score_samples(Xb)


MAD_TO_SD = 1.4826   # turns a median absolute deviation into a standard deviation for normal data


def fit_distance_spec(Xb_train: pd.DataFrame) -> dict:
    """The "distance from normal" baseline (step 9.2), learned from TRAIN rows only.

    Per B feature: the median and a robust spread (1.4826 x median absolute deviation).
    When half the rows share one value (e.g. count in the last hour = 0) that spread is
    0, so the standard deviation is used; a constant column gets 1.
    """
    if list(Xb_train.columns) != B_COLUMNS:
        raise ValueError(f"columns must be {B_COLUMNS}")
    median = Xb_train.median()
    spread = MAD_TO_SD * (Xb_train - median).abs().median()
    spread = spread.where(spread > 0, Xb_train.std(ddof=0))
    spread = spread.where(spread > 0, 1.0)
    return {"median": median.to_dict(), "spread": spread.to_dict()}


def distance_score(Xb: pd.DataFrame, spec: dict) -> np.ndarray:
    """Average distance from the train median, in robust spreads, over B's 10 features.

    Higher = further from normal (same direction as score_b). Plain arithmetic: the
    baseline Isolation Forest has to beat, as logistic regression was for Model A.
    """
    if list(Xb.columns) != B_COLUMNS:
        raise ValueError(f"columns must be {B_COLUMNS}")
    median = pd.Series(spec["median"])[B_COLUMNS]
    spread = pd.Series(spec["spread"])[B_COLUMNS]
    return ((Xb - median).abs() / spread).mean(axis=1).to_numpy()


def save_model_b(model: IsolationForest, spec: dict, out_dir, metadata: dict | None = None) -> dict:
    """Write the model (joblib: only ever a file from our own training) and its spec.

    Returns what was written in model_b.json (spec, settings, file fingerprint).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / MODEL_FILE, compress=3)
    record = {"spec": spec, "columns": B_COLUMNS,
              "settings": {"n_estimators": model.n_estimators, "max_samples": model.max_samples,
                           "seed": model.random_state},
              "model_sha": hashlib.sha256((out_dir / MODEL_FILE).read_bytes()).hexdigest()[:12],
              **(metadata or {})}
    (out_dir / SPEC_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return record


def load_model_b(out_dir) -> tuple[IsolationForest, dict]:
    """(model, record). Refuses a model file that is not the one recorded in model_b.json."""
    out_dir = Path(out_dir)
    record = json.loads((out_dir / SPEC_FILE).read_text(encoding="utf-8"))
    sha = hashlib.sha256((out_dir / MODEL_FILE).read_bytes()).hexdigest()[:12]
    if sha != record["model_sha"]:
        raise ValueError("model_b.joblib differs from the one recorded in model_b.json")
    if record["columns"] != B_COLUMNS:
        raise ValueError("model_b.json columns differ from B_COLUMNS")
    return joblib.load(out_dir / MODEL_FILE), record
