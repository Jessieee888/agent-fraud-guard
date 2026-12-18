"""Tests for extra_velocity_features (2026-12-18 quick check candidates).

extra_reference is a slow, plain version that follows the definitions directly;
the fast version must always agree with it. Tables here test code only and are
never used for training (hard rule 3).
"""

import numpy as np
import pandas as pd

from tests.test_velocity import assert_same, make_neutral
from training.features import EXTRA_VELOCITY_COLUMNS, WEEK, extra_velocity_features

# Times close to the 1 h, 24 h and 7 d edges.
EDGE_TIMES = [0, 1, 3599, 3600, 3601, 86399, 86400, 86401, WEEK - 1, WEEK, WEEK + 1, 700000]


def extra_reference(neutral):
    """Slow, plain version of extra_velocity_features, for tests only."""
    rows = []
    for i in range(len(neutral)):
        card, now = neutral["card_id"].iloc[i], neutral["ts"].iloc[i]
        history = neutral[(neutral["card_id"] == card) & (neutral["ts"] < now)]
        earlier_ts = np.sort(history["ts"].to_numpy())
        rows.append({
            "count_7d": (history["ts"] >= now - WEEK).sum(),
            "sum_amount_1h": history.loc[history["ts"] >= now - 3600, "amount"].sum(),
            "sum_amount_24h": history.loc[history["ts"] >= now - 86400, "amount"].sum(),
            "secs_since_prev2": now - earlier_ts[-2] if len(earlier_ts) >= 2 else np.nan,
        })
    return pd.DataFrame(rows, index=neutral.index)[EXTRA_VELOCITY_COLUMNS]


def random_neutral(rng, n_rows):
    table = make_neutral({
        "card_id": rng.choice(["a", "b", "c"], n_rows),
        "ts": rng.choice(EDGE_TIMES, n_rows),
        "amount": rng.uniform(1, 500, n_rows).round(2),
    })
    table.index = rng.permutation(n_rows) + 100
    return table


def test_matches_reference_on_random_tables():
    rng = np.random.default_rng(0)
    for _ in range(100):
        table = random_neutral(rng, int(rng.integers(1, 30)))
        assert_same(extra_velocity_features(table), extra_reference(table))


def test_known_values():
    # card a: purchases at 0, 3000, 3500 (amounts 10, 20, 30), then now = 3600
    table = make_neutral([("a", 0, 10.0), ("a", 3000, 20.0), ("a", 3500, 30.0), ("a", 3600, 5.0)])
    last = extra_velocity_features(table).iloc[-1]
    assert last["count_7d"] == 3
    assert last["sum_amount_1h"] == 60.0       # 0, 3000 and 3500 are all within 3600 s
    assert last["sum_amount_24h"] == 60.0
    assert last["secs_since_prev2"] == 600     # 3600 - 3000


def test_week_edge():
    table = make_neutral([("a", 0, 1.0), ("a", WEEK, 1.0), ("b", 0, 1.0), ("b", WEEK + 1, 1.0)])
    out = extra_velocity_features(table)
    assert out["count_7d"].tolist() == [0, 1, 0, 0]   # exactly 7 days counts, 1 s more does not


def test_other_cards_and_same_second_are_not_history():
    table = make_neutral([("a", 100, 50.0), ("b", 200, 70.0), ("a", 200, 9.0), ("a", 200, 9.0)])
    out = extra_velocity_features(table)
    assert out["sum_amount_1h"].tolist() == [0.0, 0.0, 50.0, 50.0]
    assert out["secs_since_prev2"].isna().all()


def test_truncation_future_rows_change_nothing():
    rng = np.random.default_rng(1)
    table = random_neutral(rng, 60)
    cut = np.sort(table["ts"].to_numpy())[30]
    past = table[table["ts"] <= cut]
    full = extra_velocity_features(table).loc[past.index]
    assert_same(full, extra_velocity_features(past))


def test_labels_not_used_and_input_not_modified():
    table = make_neutral([("a", 0, 1.0), ("a", 10, 2.0), ("a", 20, 3.0)])
    table["is_fraud"] = [0, 1, 0]
    before = table.copy()
    a = extra_velocity_features(table)
    table2 = table.assign(is_fraud=[1, 0, 1])
    assert_same(a, extra_velocity_features(table2))
    pd.testing.assert_frame_equal(table, before)
