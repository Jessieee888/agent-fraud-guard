"""Reference for the Model B watchlist (step 10.3), built once from TRAIN rows.

    uv run python -m training.watch_reference

Writes fraud_api/artifacts/model_b_reference.json. The frozen Model B (model_b.joblib)
is loaded, never refit. Labels are never read into anything here.

What it holds, all from the rows B was trained on (the train split, all days):
- line: the B score that only 3.5% of train rows reach or pass. A paid order at or above
  it goes on the watchlist. 3.5% is the fixed flag rate from step 9.2 (about the fraud
  rate), chosen before any watchlist result, never tuned.
- score_grid and feature grids: the 0.0%, 0.1%, ..., 100.0% percentiles of B's score and of
  each of B's 10 features. They let the watchlist say "only 0.4% of training orders were
  this large or larger" without shipping the data. Resolution is 0.1%.

Only percentiles of features (amounts, counts, gaps, category shares) are saved, as the
model files already hold; no row of the data.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from training import model_b

REFERENCE_FILE = "model_b_reference.json"
WATCH_RATE = 0.035              # top 3.5%, fixed in step 9.2
GRID = np.linspace(0, 1, 1001)  # 0.1% steps


def build_reference(forest, Xb_train, model_sha: str) -> dict:
    """The line and percentile grids for B's scores and features on train rows."""
    if list(Xb_train.columns) != model_b.B_COLUMNS:
        raise ValueError(f"columns must be {model_b.B_COLUMNS}")
    scores = model_b.score_b(forest, Xb_train)
    return {
        "model_sha": model_sha,
        "rows": int(len(Xb_train)),
        "watch_rate": WATCH_RATE,
        "line": float(np.quantile(scores, 1 - WATCH_RATE)),
        "score_grid": [float(v) for v in np.quantile(scores, GRID)],
        "features": {col: [float(v) for v in np.quantile(Xb_train[col].to_numpy(), GRID)]
                     for col in model_b.B_COLUMNS},
    }


def main() -> None:
    from training.artifacts import load_model_a
    from training.features import build_features, ieee_to_neutral, load_ieee
    from training.split import time_split

    root = Path(__file__).resolve().parents[1]
    artifacts = root / "fraud_api" / "artifacts"
    raw = load_ieee(root / "data" / "raw" / "train_transaction.csv")
    neutral = ieee_to_neutral(raw)
    del raw
    train_pos, _, _ = time_split(neutral)
    bundle = load_model_a(artifacts)                     # categories learned from train (step 3)
    X_train = build_features(neutral, bundle["categories"]).iloc[train_pos]
    forest, record = model_b.load_model_b(artifacts)
    Xb_train = model_b.b_features(X_train, record["spec"])
    if len(Xb_train) != record["train_rows_used"]:
        raise ValueError(f"{len(Xb_train)} train rows, but B was trained on {record['train_rows_used']}")
    reference = build_reference(forest, Xb_train, record["model_sha"])
    path = artifacts / REFERENCE_FILE
    path.write_text(json.dumps(reference) + "\n", encoding="utf-8", newline="\n")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    print(f"line {reference['line']:.4f} (top {WATCH_RATE:.1%} of {reference['rows']} train rows), "
          f"wrote {path.name} ({path.stat().st_size / 1e3:.0f} kB, sha {sha})")


if __name__ == "__main__":
    main()
