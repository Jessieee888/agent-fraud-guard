"""Each card against its own past: training/model_b_own.py."""

import numpy as np
import pandas as pd
import pytest

from training.model_b_own import MIN_HISTORY, OWN_COLUMNS, own_past_features

DAY, WEEK2 = 86400, 14 * 86400


def rows(card, times, amounts, emails=None):
    emails = emails or ["gmail.com"] * len(times)
    return pd.DataFrame({"card_id": card, "ts": times, "amount": amounts, "email_domain": emails})


def card_y():
    """The example from the chat: $15, $18, $20, $17 every two weeks, then $90 an hour later."""
    t = [0, WEEK2, 2 * WEEK2, 3 * WEEK2, 3 * WEEK2 + 3600]
    return rows("Y", t, [15.0, 18.0, 20.0, 17.0, 90.0])


def test_no_usual_before_three_earlier_checkouts():
    f = own_past_features(card_y())
    assert list(f.columns) == OWN_COLUMNS
    assert (f.iloc[:MIN_HISTORY] == 0).all().all()          # orders 1-3: nothing to compare with
    assert f["has_own_past"].tolist() == [0, 0, 0, 1, 1]


def test_a_big_sudden_order_is_far_from_the_cards_usual():
    f = own_past_features(card_y())
    assert abs(f["own_amount_z"].iloc[3]) < 1              # $17: close to its usual
    assert f["own_amount_z"].iloc[4] > 5                   # $90: far above it
    assert abs(f["own_gap_z"].iloc[3]) < 1                 # two weeks, as usual
    assert f["own_gap_z"].iloc[4] < -5                     # one hour: far sooner than usual


def test_the_same_order_is_normal_for_a_card_that_always_does_it():
    reseller = rows("X", [i * 3600 for i in range(5)], [90.0, 88.0, 92.0, 91.0, 90.0])
    f = own_past_features(reseller)
    assert abs(f["own_amount_z"].iloc[4]) < 1 and abs(f["own_gap_z"].iloc[4]) < 1


def test_new_email_for_the_card():
    t = [0, DAY, 2 * DAY, 3 * DAY, 4 * DAY]
    f = own_past_features(rows("Z", t, [20.0] * 5, ["gmail.com"] * 4 + ["odd.example"]))
    assert f["own_email_new"].iloc[3] == 0.0               # gmail again: seen every time
    assert f["own_email_new"].iloc[4] == 1.0               # never seen on this card


def test_burst_counts_above_the_usual_rate():
    t = [0, 10 * DAY, 20 * DAY, 30 * DAY] + [30 * DAY + 600 * i for i in range(1, 6)]
    f = own_past_features(rows("B", t, [20.0] * len(t)))
    assert f["own_count_ratio"].iloc[-1] > f["own_count_ratio"].iloc[3] + 1


def test_only_earlier_rows_count():
    base = card_y()
    later = pd.concat([base, rows("Y", [10 * WEEK2], [999.0])], ignore_index=True)
    assert own_past_features(later).iloc[:5].equals(own_past_features(base))   # the future changes nothing
    same_second = rows("S", [0, DAY, 2 * DAY, 3 * DAY, 3 * DAY], [10.0, 10.0, 10.0, 10.0, 500.0])
    f = own_past_features(same_second)
    assert f["has_own_past"].iloc[3] == 1 and f["has_own_past"].iloc[4] == 1
    assert abs(f["own_amount_z"].iloc[3]) < 1              # the $500 in the same second is not its history


def test_row_order_does_not_matter_and_the_index_is_kept():
    data = pd.concat([card_y(), rows("other", [5, 6, 7, 8, 9], [1000.0] * 5)], ignore_index=True)
    shuffled = data.sample(frac=1, random_state=0)
    f = own_past_features(shuffled)
    assert f.index.equals(shuffled.index)
    assert np.allclose(f.sort_index().to_numpy(), own_past_features(data).to_numpy())


def test_cards_do_not_mix():
    a = card_y()
    b = rows("other", [5, 6, 7, 8, 9], [1000.0] * 5)
    together = own_past_features(pd.concat([a, b], ignore_index=True))
    assert np.allclose(together.iloc[:5].to_numpy(), own_past_features(a).to_numpy())


def test_identical_earlier_amounts_stay_finite():
    f = own_past_features(rows("C", [0, DAY, 2 * DAY, 3 * DAY], [10.0, 10.0, 10.0, 50.0]))
    assert np.isfinite(f.to_numpy()).all() and f["own_amount_z"].iloc[3] > 5
