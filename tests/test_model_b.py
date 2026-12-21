"""Model B's features and Isolation Forest wrapper (step 9.1): training/model_b.py.

Small hand-made checkouts through the API's feature code test the code only;
Model B itself is trained on IEEE-CIS train rows in notebook 04.
"""

import numpy as np
import pandas as pd
import pytest

from fraud_api.schemas import Checkout
from fraud_api.scoring import ModelA
from training import model_b
from training.features import FEATURE_COLUMNS

MODEL = ModelA()
PROFILE = {"card_network": "visa", "card_type": "debit", "email_domain": "gmail.com"}
REPEAT = dict(amount=14.02, count_1h=1, count_24h=3, secs_since_prev=600.0,
              mean_prev_amount=20.0, **PROFILE)
FIRST = dict(amount=50.0, count_1h=0, count_24h=0, secs_since_prev=None,
             mean_prev_amount=None, **PROFILE)


def table(*cases):
    return pd.concat([MODEL.build_features(Checkout(**c)) for c in cases], ignore_index=True)


TRAIN = table(REPEAT, REPEAT, {**REPEAT, "secs_since_prev": 7200.0, "count_1h": 0},
              {**REPEAT, "card_type": "credit"}, FIRST)


def test_spec_learns_gap_fill_and_category_shares():
    spec = model_b.fit_b_spec(TRAIN)
    assert spec["gap_fill"] == pytest.approx(np.log1p(7200.0))           # longest gap in train
    assert spec["frequencies"]["card_type"] == {"debit": 0.8, "credit": 0.2}
    assert spec["frequencies"]["email_domain"] == {"gmail.com": 1.0}
    assert spec["train_rows"] == 5


def test_features_are_finite_logged_and_in_order():
    spec = model_b.fit_b_spec(TRAIN)
    Xb = model_b.b_features(table(REPEAT), spec)
    assert list(Xb.columns) == model_b.B_COLUMNS
    row = Xb.iloc[0]
    assert row["log_amount"] == pytest.approx(np.log1p(14.02))
    assert row["log_count_24h"] == pytest.approx(np.log1p(3))
    assert row["log_secs_since_prev"] == pytest.approx(np.log1p(600.0))
    assert row["log_amount_ratio"] == pytest.approx(np.log(14.02 / 20.0))
    assert row["freq_card_type"] == pytest.approx(0.8)


def test_first_purchase_is_filled():
    spec = model_b.fit_b_spec(TRAIN)
    row = model_b.b_features(table(FIRST), spec).iloc[0]
    assert row["is_new_card"] == 1
    assert row["log_secs_since_prev"] == pytest.approx(spec["gap_fill"])
    assert row["log_mean_prev_amount"] == pytest.approx(np.log1p(50.0))   # its own amount
    assert row["log_amount_ratio"] == 0.0                                 # ratio 1


def test_unseen_or_unknown_category_counts_as_rare():
    spec = model_b.fit_b_spec(TRAIN)
    rows = model_b.b_features(table({**REPEAT, "email_domain": "yahoo.com"},
                                    {**REPEAT, "card_network": "never-seen-network"}), spec)
    assert rows["freq_email_domain"].iloc[0] == 0.0       # known to A, not in this train
    assert rows["freq_card_network"].iloc[1] == 0.0       # unknown to the model at all


def test_wrong_columns_refused():
    spec = model_b.fit_b_spec(TRAIN)
    with pytest.raises(ValueError, match="build_features"):
        model_b.b_features(TRAIN[FEATURE_COLUMNS[::-1]], spec)
    with pytest.raises(ValueError, match="B_COLUMNS|columns"):
        model_b.score_b(None, TRAIN)


def test_odd_checkout_scores_higher():
    spec = model_b.fit_b_spec(TRAIN)
    normal = [{**REPEAT, "amount": a, "secs_since_prev": g}
              for a in (12.0, 14.0, 16.0, 18.0, 20.0) for g in (500.0, 600.0, 700.0)]
    Xb = model_b.b_features(table(*normal), spec)
    model = model_b.make_isolation_forest(n_estimators=100, max_samples=len(Xb), seed=0)
    model.fit(Xb)
    odd = model_b.b_features(table({**REPEAT, "amount": 900.0, "secs_since_prev": 5.0,
                                    "count_1h": 9, "count_24h": 9}), spec)
    normal_scores = model_b.score_b(model, Xb)
    assert model_b.score_b(model, odd)[0] > np.median(normal_scores)
    assert model_b.score_b(model, odd)[0] > 0.5


def test_beyond_the_train_range_is_no_more_unusual_than_its_edge():
    """A known limit: cuts are drawn between train's min and max, so a checkout far
    outside that range lands in the same leaf as train's most extreme rows."""
    spec = model_b.fit_b_spec(TRAIN)
    normal = [{**REPEAT, "amount": a} for a in (12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0)]
    Xb = model_b.b_features(table(*normal), spec)
    model = model_b.make_isolation_forest(n_estimators=200, max_samples=len(Xb), seed=0).fit(Xb)
    edge, far = (model_b.score_b(model, model_b.b_features(table({**REPEAT, "amount": a}), spec))[0]
                 for a in (26.0, 26000.0))
    assert far == pytest.approx(edge)


def test_save_and_load_round_trip(tmp_path):
    spec = model_b.fit_b_spec(TRAIN)
    Xb = model_b.b_features(TRAIN, spec)
    model = model_b.make_isolation_forest(n_estimators=20, max_samples=5, seed=1).fit(Xb)
    record = model_b.save_model_b(model, spec, tmp_path, {"note": "test"})
    loaded, again = model_b.load_model_b(tmp_path)
    assert again == record and again["settings"] == {"n_estimators": 20, "max_samples": 5, "seed": 1}
    assert np.array_equal(model_b.score_b(loaded, Xb), model_b.score_b(model, Xb))
    (tmp_path / model_b.MODEL_FILE).write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        model_b.load_model_b(tmp_path)


# --- the distance-from-normal baseline (step 9.2) ---------------------------------------------

def test_distance_spec_uses_robust_spread_with_fallbacks():
    Xb = pd.DataFrame({c: [1.0, 2.0, 3.0, 4.0, 100.0] for c in model_b.B_COLUMNS})
    Xb["log_count_1h"] = [0.0, 0.0, 0.0, 1.0, 1.0]       # MAD 0 -> standard deviation
    Xb["is_new_card"] = [0.0] * 5                          # constant -> 1
    spec = model_b.fit_distance_spec(Xb)
    assert spec["median"]["log_amount"] == 3.0
    assert spec["spread"]["log_amount"] == pytest.approx(1.4826 * 1.0)     # MAD of 1,2,3,4,100 is 1
    assert spec["spread"]["log_count_1h"] == pytest.approx(np.std([0, 0, 0, 1, 1]))
    assert spec["spread"]["is_new_card"] == 1.0


def test_distance_score_grows_with_distance_and_ignores_outliers_in_spread():
    Xb = pd.DataFrame({c: [1.0, 2.0, 3.0, 4.0, 1000.0] for c in model_b.B_COLUMNS})
    spec = model_b.fit_distance_spec(Xb)
    near = Xb.iloc[[2]]                                  # exactly the median
    far = Xb.iloc[[2]] + 5.0
    assert model_b.distance_score(near, spec)[0] == 0.0
    assert model_b.distance_score(far, spec)[0] == pytest.approx(5.0 / 1.4826)
    with pytest.raises(ValueError):
        model_b.distance_score(Xb[model_b.B_COLUMNS[::-1]], spec)
