"""Tests for training/features.py (step 3.2: neutral format and basic features).

Hand-made rows below test the feature code only. They are never used for
training (hard rule 3).
"""

import numpy as np
import pandas as pd
import pytest

from training.features import (
    BANNED,
    CARD_COLUMNS,
    FEATURE_COLUMNS,
    basic_features,
    build_features,
    ieee_to_neutral,
)


def make_raw(rows):
    """Build a small IEEE-CIS-like table. Each row starts from valid defaults;
    a test gives only the columns it wants to change."""
    default = {
        "TransactionID": 1, "isFraud": 0, "TransactionDT": 100,
        "TransactionAmt": 50.0, "ProductCD": "W",
        "card1": 1000, "card2": 200.0, "card3": 150.0,
        "card5": 226.0, "addr1": 300.0,
    }
    return pd.DataFrame([{**default, **row} for row in rows])


def test_card_id_missing_becomes_nan():
    neutral = ieee_to_neutral(make_raw([{"addr1": np.nan}]))
    assert neutral["card_id"].iloc[0].endswith("_nan")


def test_card_id_joins_all_card_columns_in_order():
    neutral = ieee_to_neutral(make_raw([{}]))
    assert neutral["card_id"].iloc[0] == "1000_200.0_150.0_226.0_300.0"


def test_same_card_columns_give_same_id():
    neutral = ieee_to_neutral(make_raw([{"TransactionDT": 100}, {"TransactionDT": 200}]))
    assert neutral["card_id"].iloc[0] == neutral["card_id"].iloc[1]


def test_different_card_columns_give_different_id():
    neutral = ieee_to_neutral(make_raw([{}, {"card2": 999.0}]))
    assert neutral["card_id"].iloc[0] != neutral["card_id"].iloc[1]


def test_clean_id():
    neutral = ieee_to_neutral(make_raw([{}, {"card2": np.nan}]))
    assert neutral["clean_id"].tolist() == [True, False]


def test_neutral_columns_and_values():
    neutral = ieee_to_neutral(make_raw([{"TransactionDT": 86400, "TransactionAmt": 68.5,
                                         "ProductCD": "C", "isFraud": 1}]))
    assert list(neutral.columns) == ["card_id", "ts", "amount", "product_cd",
                                     "clean_id", "is_fraud"]
    row = neutral.iloc[0]
    assert row["ts"] == 86400          # TransactionDT unchanged (only gaps are used)
    assert row["amount"] == 68.5       # already dollars
    assert row["product_cd"] == "C"
    assert row["is_fraud"] == 1


def test_unknown_product_code_raises():
    with pytest.raises(ValueError, match="unknown product_cd"):
        ieee_to_neutral(make_raw([{"ProductCD": "X"}]))


def test_log_amount():
    neutral = ieee_to_neutral(make_raw([{"TransactionAmt": 0.0}, {"TransactionAmt": 99.0}]))
    feats = basic_features(neutral)
    assert feats["log_amount"].iloc[0] == 0.0
    assert np.isclose(feats["log_amount"].iloc[1], np.log(100))


def test_basic_features_columns():
    feats = basic_features(ieee_to_neutral(make_raw([{}])))
    assert list(feats.columns) == ["amount", "log_amount"]


def test_build_features_columns_match_feature_list():
    feats = build_features(ieee_to_neutral(make_raw([{}])))
    assert list(feats.columns) == FEATURE_COLUMNS


def test_no_banned_features():
    assert not set(FEATURE_COLUMNS) & set(BANNED)


def test_card_columns_are_banned():
    assert set(CARD_COLUMNS) <= set(BANNED)


def test_input_not_modified():
    raw = make_raw([{"addr1": np.nan}])
    before = raw.copy()
    neutral = ieee_to_neutral(raw)
    pd.testing.assert_frame_equal(raw, before)

    neutral_before = neutral.copy()
    basic_features(neutral)
    pd.testing.assert_frame_equal(neutral, neutral_before)


# --- step 3.3 part 4: the "d1" card ID (card columns + start day) ---

def test_basic_mode_is_the_default():
    raw = make_raw([{}, {"addr1": np.nan}])
    pd.testing.assert_frame_equal(ieee_to_neutral(raw), ieee_to_neutral(raw, id_mode="basic"))


def test_basic_mode_ignores_d1_column():
    raw = make_raw([{"D1": 5.0}])
    assert ieee_to_neutral(raw)["card_id"].iloc[0] == "1000_200.0_150.0_226.0_300.0"


def test_d1_mode_appends_start_day():
    # day 50 (50 * 86400 + 10 s), D1 = 10 -> start day 40, written without ".0"
    raw = make_raw([{"TransactionDT": 50 * 86400 + 10, "D1": 10.0}])
    card_id = ieee_to_neutral(raw, id_mode="d1")["card_id"].iloc[0]
    assert card_id == "1000_200.0_150.0_226.0_300.0_40"


def test_d1_mode_same_start_day_gives_same_id():
    # day 50 with D1 10 and day 55 with D1 15: both started on day 40
    raw = make_raw([{"TransactionDT": 50 * 86400, "D1": 10.0},
                    {"TransactionDT": 55 * 86400, "D1": 15.0}])
    ids = ieee_to_neutral(raw, id_mode="d1")["card_id"]
    assert ids.iloc[0] == ids.iloc[1]


def test_d1_mode_different_start_day_splits_the_id():
    # same card columns, but start days 40 and 45: two different cards
    raw = make_raw([{"TransactionDT": 50 * 86400, "D1": 10.0},
                    {"TransactionDT": 50 * 86400, "D1": 5.0}])
    ids = ieee_to_neutral(raw, id_mode="d1")["card_id"]
    assert ids.iloc[0] != ids.iloc[1]


def test_d1_mode_missing_d1_becomes_nan():
    raw = make_raw([{"D1": np.nan}])
    assert ieee_to_neutral(raw, id_mode="d1")["card_id"].iloc[0].endswith("_nan")


def test_d1_mode_does_not_change_clean_id():
    raw = make_raw([{"D1": np.nan}, {"card2": np.nan, "D1": 3.0}])
    assert ieee_to_neutral(raw, id_mode="d1")["clean_id"].tolist() == [True, False]


def test_d1_mode_without_d1_column_raises():
    with pytest.raises(ValueError, match="needs the D1 column"):
        ieee_to_neutral(make_raw([{}]), id_mode="d1")


def test_d1_mode_fractional_d1_raises():
    with pytest.raises(ValueError, match="whole days"):
        ieee_to_neutral(make_raw([{"D1": 2.5}]), id_mode="d1")


def test_unknown_id_mode_raises():
    with pytest.raises(ValueError, match="unknown id_mode"):
        ieee_to_neutral(make_raw([{}]), id_mode="exact")


def test_d1_is_banned():
    assert "D1" in BANNED
