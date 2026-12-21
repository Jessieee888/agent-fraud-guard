"""Load Model A once and score checkouts (step 4).

Uses the files saved in step 3.10 (fraud_api/artifacts/) and the same
category mapping as training (training.features.category_features), so a
checkout is turned into features exactly as in training.
"""

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from training import explain
from training.features import CATEGORY_COLUMNS, FEATURE_COLUMNS, category_features

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
MODEL_NAME = "model_a"


class ModelA:
    """Model A loaded from its artifact folder. Refuses to load if the files disagree."""

    def __init__(self, folder=ARTIFACTS):
        folder = Path(folder)
        model_path = folder / "model_a.txt"
        self.booster = lgb.Booster(model_file=str(model_path))
        self.features = json.loads((folder / "feature_list.json").read_text(encoding="utf-8"))
        self.categories = json.loads((folder / "categories.json").read_text(encoding="utf-8"))
        if self.features != FEATURE_COLUMNS:
            raise ValueError(f"feature_list.json {self.features} differs from training {FEATURE_COLUMNS}")
        if self.booster.feature_name() != self.features:
            raise ValueError("model_a.txt features differ from feature_list.json")
        if set(self.categories) != set(CATEGORY_COLUMNS):
            raise ValueError(f"categories.json must have exactly {CATEGORY_COLUMNS}")
        self.sha = hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]

    def build_features(self, checkout):
        """One-row feature table (FEATURE_COLUMNS order) from a validated Checkout.

        Computed here, as in training/features.py:
        log_amount = log(1 + amount); amount_ratio = amount / mean_prev_amount
        (empty for a first purchase); is_new_card = 1 when there is no history.
        """
        c = checkout.model_dump()
        new_card = c["secs_since_prev"] is None
        mean_prev = np.nan if new_card else c["mean_prev_amount"]
        row = pd.DataFrame({
            "amount": [float(c["amount"])],
            "log_amount": [np.log1p(float(c["amount"]))],
            "count_1h": [int(c["count_1h"])],
            "count_24h": [int(c["count_24h"])],
            "secs_since_prev": [np.nan if new_card else float(c["secs_since_prev"])],
            "mean_prev_amount": [mean_prev],
            "amount_ratio": [np.nan if new_card else float(c["amount"]) / mean_prev],
            "is_new_card": [int(new_card)],
        })
        text = pd.DataFrame({col: [c[col]] for col in CATEGORY_COLUMNS}, dtype=object)
        row = pd.concat([row, category_features(text, self.categories)], axis=1)
        return row[FEATURE_COLUMNS]

    def score(self, checkout):
        """Risk score between 0 and 1 for one validated Checkout."""
        return float(self.booster.predict(self.build_features(checkout))[0])

    def score_and_reasons(self, checkout):
        """(score, reasons) for one validated Checkout; reasons as in training/explain.py."""
        X = self.build_features(checkout)
        score = float(self.booster.predict(X)[0])
        contrib = explain.contributions(self.booster, X)
        return score, explain.top_reasons(contrib.iloc[0], X.iloc[0])
