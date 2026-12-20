"""Tests for agent_payments/fraud_features.py (step 5.2).

Expected values are worked out by hand, independently of the training code,
so these tests also check that the agent and training agree. Every result is
also validated with the API's own request rules (fraud_api.schemas.Checkout).
"""

import random

import pytest

from agent_payments import store_log
from agent_payments.buyer_profile import UnknownBuyer
from agent_payments.fraud_features import request_fields
from fraud_api.schemas import Checkout

T0 = 1_800_000_000.0   # a fixed epoch time (2027)


@pytest.fixture
def clock(monkeypatch):
    """Control store_log's clock: clock.now = <epoch seconds>."""
    class Clock:
        now = T0
    c = Clock()
    monkeypatch.setattr(store_log, "_now", lambda: c.now)
    return c


def created(clock, at, cents, checkout_id, buyer="alice", event="checkout_created"):
    clock.now = at
    store_log.record(event, buyer_id=buyer, merchant_url="http://localhost:8081",
                     checkout_id=checkout_id,
                     items=[{"variant_id": "mug", "product": "Mug", "quantity": 1}], amount=cents)


def fields(clock, at, cents=3000, checkout_id="now", buyer="alice"):
    clock.now = at
    result = request_fields(buyer, checkout_id, cents)
    Checkout(**result)            # the API would accept it
    return result


def test_first_purchase(clock):
    f = fields(clock, T0)
    assert f == {"amount": 30.0, "count_1h": 0, "count_24h": 0, "secs_since_prev": None,
                 "mean_prev_amount": None, "card_network": "visa", "card_type": "debit",
                 "email_domain": "gmail.com"}


def test_three_purchases_in_two_minutes(clock):
    created(clock, T0, 2000, "c1")           # $20 at 10:00
    created(clock, T0 + 60, 2500, "c2")      # $25 at 10:01
    f = fields(clock, T0 + 120, 3000)        # $30 checked at 10:02
    assert f["count_1h"] == 2 and f["count_24h"] == 2
    assert f["secs_since_prev"] == 61        # check time rounded up to the next second
    assert f["mean_prev_amount"] == 22.5
    assert f["amount"] == 30.0


def test_windows(clock):
    created(clock, T0 - 2 * 86400, 1000, "old")      # 2 days ago: in neither window
    created(clock, T0 - 2 * 3600, 2000, "two_hours")  # 2 h ago: 24 h window only
    created(clock, T0 - 600, 3000, "ten_minutes")     # 10 min ago: both windows
    f = fields(clock, T0)
    assert (f["count_1h"], f["count_24h"]) == (1, 2)
    assert f["secs_since_prev"] == 601
    assert f["mean_prev_amount"] == 20.0              # all earlier checkouts, any age


def test_only_old_history(clock):
    created(clock, T0 - 3 * 86400, 5000, "old")
    f = fields(clock, T0)
    assert (f["count_1h"], f["count_24h"]) == (0, 0)  # history exists but not recent
    assert f["secs_since_prev"] == 3 * 86400 + 1 and f["mean_prev_amount"] == 50.0


def test_unpaid_checkouts_count(clock):
    created(clock, T0 - 30, 2000, "c1")
    created(clock, T0 - 20, 2000, "c2")
    created(clock, T0 - 10, 2000, "c3")               # never paid: still attempts
    assert fields(clock, T0)["count_1h"] == 3


def test_completed_and_failed_events_not_counted_twice(clock):
    created(clock, T0 - 100, 2000, "c1")
    created(clock, T0 - 90, 2000, "c1", event="completed")
    created(clock, T0 - 50, 2000, "c2")
    created(clock, T0 - 40, 2000, "c2", event="failed")
    assert fields(clock, T0)["count_1h"] == 2


def test_the_checked_checkout_is_not_its_own_history(clock):
    created(clock, T0 - 5, 3000, "now")
    assert fields(clock, T0, checkout_id="now")["count_1h"] == 0


def test_same_second_checkout_still_counts(clock):
    created(clock, T0 + 0.2, 2000, "c1")
    f = fields(clock, T0 + 0.7)                       # same whole second as c1
    assert f["count_1h"] == 1 and f["secs_since_prev"] == 1


def test_later_checkouts_are_not_history(clock):
    created(clock, T0 + 100, 2000, "later")
    assert fields(clock, T0)["count_1h"] == 0


def test_other_buyers_are_separate(clock):
    created(clock, T0 - 60, 2000, "b1", buyer="bob")
    assert fields(clock, T0, buyer="alice")["count_1h"] == 0
    assert fields(clock, T0, buyer="bob")["count_1h"] == 1


def test_unknown_buyer_refused(clock):
    with pytest.raises(UnknownBuyer):
        request_fields("nobody", "now", 3000)


@pytest.mark.parametrize("cents", [0, -100, None])
def test_bad_amount_refused(clock, cents):
    with pytest.raises(ValueError):
        request_fields("alice", "now", cents)


def test_random_histories_always_pass_api_rules(clock):
    rng = random.Random(0)
    for trial in range(30):
        store_log.log_path().unlink(missing_ok=True)
        start = T0 + trial * 10 * 86400
        for i in range(rng.randint(0, 8)):
            created(clock, start + rng.uniform(0, 3 * 86400), rng.randint(100, 200_000), f"c{i}")
        fields(clock, start + 3 * 86400 + rng.uniform(0, 7200), rng.randint(100, 200_000))
