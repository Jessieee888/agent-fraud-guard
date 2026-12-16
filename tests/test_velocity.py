"""Leakage and correctness tests for velocity_features (step 3.3).

velocity_reference below is a slow, plain version that follows the definitions
directly; the fast version must always agree with it. Hand-made and random
tables test code only and are never used for training (hard rule 3).
"""

import numpy as np
import pandas as pd
import pytest

from training.features import VELOCITY_COLUMNS, velocity_features


def velocity_reference(neutral):
    """Slow, plain version of velocity_features, for tests only."""
    rows = []
    for i in range(len(neutral)):
        card = neutral["card_id"].iloc[i]
        now = neutral["ts"].iloc[i]
        amount = neutral["amount"].iloc[i]

        same_card = neutral["card_id"] == card
        earlier = neutral["ts"] < now
        history = neutral[same_card & earlier]

        if len(history) == 0:
            rows.append({
                "count_1h": 0,
                "count_24h": 0,
                "secs_since_prev": np.nan,
                "mean_prev_amount": np.nan,
                "amount_ratio": np.nan,
                "is_new_card": 1,
            })
        else:
            mean_prev = history["amount"].mean()
            rows.append({
                "count_1h": (history["ts"] >= now - 3600).sum(),
                "count_24h": (history["ts"] >= now - 86400).sum(),
                "secs_since_prev": now - history["ts"].max(),
                "mean_prev_amount": mean_prev,
                "amount_ratio": amount / mean_prev if mean_prev > 0 else np.nan,
                "is_new_card": 0,
            })

    return pd.DataFrame(rows, index=neutral.index)[VELOCITY_COLUMNS]


def make_neutral(rows):
    """Neutral table from (card_id, ts, amount) tuples."""
    return pd.DataFrame(rows, columns=["card_id", "ts", "amount"])


def assert_same(a, b):
    pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=1e-9)


# Times close to the 1 h and 24 h edges, so edge mistakes show up.
EDGE_TIMES = [0, 1, 5, 3599, 3600, 3601, 7200, 86399, 86400, 86401, 90000, 200000]


def random_neutral(rng, n_rows):
    table = make_neutral({
        "card_id": rng.choice(["a", "b", "c", "d"], n_rows),
        "ts": rng.choice(EDGE_TIMES, n_rows),
        "amount": rng.uniform(1, 500, n_rows).round(2),
    })
    table.index = rng.permutation(n_rows) + 100  # unusual index on purpose
    return table


def test_matches_reference_on_random_tables():
    rng = np.random.default_rng(0)
    for _ in range(100):
        table = random_neutral(rng, int(rng.integers(1, 30)))
        assert_same(velocity_features(table), velocity_reference(table))


def test_new_card():
    feats = velocity_features(make_neutral([("a", 100, 50.0)])).iloc[0]
    assert feats["count_1h"] == 0
    assert feats["count_24h"] == 0
    assert feats["is_new_card"] == 1
    assert np.isnan(feats["secs_since_prev"])
    assert np.isnan(feats["mean_prev_amount"])
    assert np.isnan(feats["amount_ratio"])


def test_known_values():
    feats = velocity_features(make_neutral([
        ("a", 0, 10.0),
        ("a", 600, 30.0),
        ("a", 1200, 80.0),
    ])).iloc[2]
    assert feats["count_1h"] == 2
    assert feats["secs_since_prev"] == 600
    assert feats["mean_prev_amount"] == 20.0     # (10 + 30) / 2
    assert feats["amount_ratio"] == 4.0          # 80 / 20
    assert feats["is_new_card"] == 0


def test_other_cards_are_not_history():
    feats = velocity_features(make_neutral([("a", 0, 10.0), ("b", 60, 20.0)]))
    assert feats["is_new_card"].tolist() == [1, 1]


def test_same_second_not_history():
    feats = velocity_features(make_neutral([("a", 500, 10.0), ("a", 500, 20.0)]))
    assert feats["is_new_card"].tolist() == [1, 1]
    assert feats["count_1h"].tolist() == [0, 0]


def test_window_edges():
    at_edge = velocity_features(make_neutral([("a", 0, 10.0), ("a", 3600, 10.0)]))
    past_edge = velocity_features(make_neutral([("a", 0, 10.0), ("a", 3601, 10.0)]))
    assert at_edge["count_1h"].iloc[1] == 1      # exactly 1 h earlier counts
    assert past_edge["count_1h"].iloc[1] == 0
    assert past_edge["count_24h"].iloc[1] == 1

    day_edge = velocity_features(make_neutral([("a", 0, 10.0), ("a", 86400, 10.0)]))
    day_past = velocity_features(make_neutral([("a", 0, 10.0), ("a", 86401, 10.0)]))
    assert day_edge["count_24h"].iloc[1] == 1
    assert day_past["count_24h"].iloc[1] == 0


def test_truncation_future_rows_change_nothing():
    rng = np.random.default_rng(1)
    for _ in range(50):
        table = random_neutral(rng, int(rng.integers(2, 30)))
        cutoff = rng.choice(EDGE_TIMES)
        past = table[table["ts"] <= cutoff]
        if past.empty:
            continue
        on_all = velocity_features(table).loc[past.index]
        on_past = velocity_features(past)
        assert_same(on_all, on_past)


def test_row_order_does_not_matter():
    rng = np.random.default_rng(2)
    table = random_neutral(rng, 25)
    shuffled = table.sample(frac=1, random_state=3)
    assert_same(velocity_features(table).sort_index(),
                velocity_features(shuffled).sort_index())


def test_labels_not_used():
    rng = np.random.default_rng(4)
    table = random_neutral(rng, 20)
    with_labels = table.assign(is_fraud=rng.integers(0, 2, len(table)))
    flipped = with_labels.assign(is_fraud=1 - with_labels["is_fraud"])
    assert_same(velocity_features(with_labels), velocity_features(flipped))


def test_input_not_modified():
    table = make_neutral([("a", 0, 10.0), ("a", 600, 30.0)])
    before = table.copy()
    velocity_features(table)
    pd.testing.assert_frame_equal(table, before)


def test_fractional_seconds_rejected():
    with pytest.raises(ValueError, match="whole seconds"):
        velocity_features(make_neutral([("a", 0.5, 10.0)]))


def test_large_epoch_times_work():
    # The agent uses real epoch seconds (about 1.7 billion); gaps must still work.
    base = 1_765_843_200
    feats = velocity_features(make_neutral([("buyer", base, 10.0), ("buyer", base + 69, 20.0)]))
    assert feats["secs_since_prev"].iloc[1] == 69
    assert feats["count_1h"].iloc[1] == 1
