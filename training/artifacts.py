"""Save and load Model A (step 3.10).

What is saved, and where:
- fraud_api/artifacts/ (committed, used by the API in step 4):
    model_a.txt        LightGBM text format (not pickle), best tree count only
    feature_list.json  the 11 feature names, in the order the model expects
    categories.json    card/email values learned from TRAIN rows
    metadata.json      settings, tree count, training rows/days, library versions
    metrics.json       validation precision/recall at flag rates, PR-AUC, fold summary
- data/artifacts/samples_a.json (git-ignored, local only):
    5 real validation rows (features only, no label) with their expected scores.
    They come from IEEE-CIS, which must not be redistributed (CLAUDE.md rule 11),
    so they are never committed. The step 4 parity test reads them locally.

The model saved is the one trained on train rows only, with validation used for
early stopping. It is never refit on train + validation (plan A10), so the
validation numbers and the step 6 thresholds belong to exactly this model.
"""

import json
import platform
import subprocess
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from training.features import CATEGORY_COLUMNS, FEATURE_COLUMNS
from training.models import check_columns

MODEL_FILE = "model_a.txt"
FEATURES_FILE = "feature_list.json"
CATEGORIES_FILE = "categories.json"
METADATA_FILE = "metadata.json"
METRICS_FILE = "metrics.json"
SAMPLE_QUANTILES = (0.10, 0.50, 0.90, 0.99, 0.999)   # spread over the score range
LIBRARIES = ["lightgbm", "numpy", "pandas", "scikit-learn"]


def library_versions():
    """Versions used for training; step 4 pins fraud_api/requirements.txt to these."""
    from importlib.metadata import version
    versions = {name: version(name) for name in LIBRARIES}
    versions["python"] = platform.python_version()
    return versions


def _git_commit():
    """Current commit and whether there were uncommitted changes (None if no git)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                               text=True, check=True).stdout.strip() != ""
        return {"commit": commit, "uncommitted_changes": dirty}
    except (OSError, subprocess.CalledProcessError):
        return None


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_model_a(model, categories, out_dir, metadata=None, metrics=None):
    """Save a fitted LightGBM Model A and what is needed to use it.

    model: LGBMClassifier fit with fit_lightgbm (early stopping), on FEATURE_COLUMNS.
    categories: the dict from fit_categories on train rows.
    metadata, metrics: extra plain dicts (JSON-safe) stored next to the model.
    Only the best tree count (model.best_iteration_) is saved, so the file
    scores exactly like the model did on validation.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if list(model.feature_name_) != FEATURE_COLUMNS:
        raise ValueError(f"model was fit on {list(model.feature_name_)}, expected {FEATURE_COLUMNS}")
    if set(categories) != set(CATEGORY_COLUMNS):
        raise ValueError(f"categories must have exactly {CATEGORY_COLUMNS}")
    trees = model.best_iteration_
    if not trees:
        raise ValueError("model has no best_iteration_; fit it with fit_lightgbm (early stopping)")

    model.booster_.save_model(str(out_dir / MODEL_FILE), num_iteration=trees)
    _write_json(out_dir / FEATURES_FILE, FEATURE_COLUMNS)
    _write_json(out_dir / CATEGORIES_FILE, {col: list(categories[col]) for col in CATEGORY_COLUMNS})
    _write_json(out_dir / METADATA_FILE, {
        "model": "Model A, LightGBM",
        "trees": int(trees),
        "params": {k: v for k, v in model.get_params().items()
                   if v is not None and k not in ("importance_type",)},
        "saved_on": date.today().isoformat(),
        "git": _git_commit(),
        "libraries": library_versions(),
        **(metadata or {}),
    })
    _write_json(out_dir / METRICS_FILE, metrics or {})
    return {name: (out_dir / name).stat().st_size
            for name in [MODEL_FILE, FEATURES_FILE, CATEGORIES_FILE, METADATA_FILE, METRICS_FILE]}


def load_model_a(out_dir):
    """Load what save_model_a wrote. Returns a dict: booster, features, categories, metadata."""
    out_dir = Path(out_dir)
    booster = lgb.Booster(model_file=str(out_dir / MODEL_FILE))
    features = _read_json(out_dir / FEATURES_FILE)
    if features != FEATURE_COLUMNS:
        raise ValueError(f"saved feature list {features} differs from FEATURE_COLUMNS {FEATURE_COLUMNS}")
    if booster.feature_name() != features:
        raise ValueError(f"model file features {booster.feature_name()} differ from {features}")
    return {"booster": booster, "features": features,
            "categories": _read_json(out_dir / CATEGORIES_FILE),
            "metadata": _read_json(out_dir / METADATA_FILE)}


def score_model_a(bundle, X):
    """Scores (0 to 1, higher = riskier) for a feature table from build_features."""
    check_columns(X, bundle["features"])
    for col in CATEGORY_COLUMNS:
        if not isinstance(X[col].dtype, pd.CategoricalDtype) or \
                list(X[col].cat.categories) != bundle["categories"][col]:
            raise ValueError(f"{col} must be a category column with the saved categories")
    return bundle["booster"].predict(X)


def pick_sample_positions(scores, quantiles=SAMPLE_QUANTILES):
    """Row positions at the given score quantiles (lowest score = 0, highest = 1).

    Rows are sorted by score (stable, ties keep input order) and the row at
    position round(q * (n - 1)) is taken, so the samples cover low, middle and
    high risk instead of 5 similar rows.
    """
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores, kind="stable")
    return [int(order[int(round(q * (len(scores) - 1)))]) for q in quantiles]


def save_samples(X, expected, path):
    """Save feature rows and their expected scores as JSON (empty values -> null).

    Category values are saved as their text; an empty category (a value not
    learned from train) is saved as null and stays empty when loaded.
    """
    check_columns(X)
    if len(X) != len(expected):
        raise ValueError("one expected score per row")
    rows = []
    for (_, row), exp in zip(X.iterrows(), expected):
        values = {col: (None if pd.isna(row[col]) else
                        (str(row[col]) if col in CATEGORY_COLUMNS else float(row[col])))
                  for col in FEATURE_COLUMNS}
        rows.append({"features": values, "expected_score": float(exp)})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, rows)


def load_samples(path, categories):
    """Read save_samples output. Returns (feature table, expected scores)."""
    rows = _read_json(path)
    X = pd.DataFrame([r["features"] for r in rows], columns=FEATURE_COLUMNS)
    for col in CATEGORY_COLUMNS:
        if col not in categories:
            raise ValueError(f"categories has no {col}")
        known = categories[col]
        unknown = set(X[col].dropna()) - set(known)
        if unknown:
            raise ValueError(f"{col} has values not in the saved categories: {sorted(unknown)}")
        X[col] = pd.Categorical(X[col], categories=known)
    numeric = [c for c in FEATURE_COLUMNS if c not in CATEGORY_COLUMNS]
    X[numeric] = X[numeric].astype(float)
    return X, np.array([r["expected_score"] for r in rows])
