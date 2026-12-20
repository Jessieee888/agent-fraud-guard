"""Tests for the per-buyer purchase log (agent_payments/store_log.py)."""

import json

import pytest

from agent_payments import store_log


def _record(event="checkout_created", buyer="buyer_a", amount=1000):
    return store_log.record(
        event, buyer_id=buyer, merchant_url="http://localhost:8081",
        checkout_id="chk_1",
        items=[{"variant_id": "tshirt_m", "product": "Basic Cotton T-Shirt (M)", "quantity": 1}],
        amount=amount)


@pytest.fixture
def clock(monkeypatch):
    """A controllable clock: set clock.t to choose the time of the next record."""
    class Clock:
        t = 1_000_000.0
    monkeypatch.setattr(store_log, "_now", lambda: Clock.t)
    return Clock


def test_log_goes_to_the_test_file_not_the_real_logs(purchase_log):
    assert store_log.log_path() == purchase_log
    _record()
    assert purchase_log.exists()


def test_record_writes_one_json_line_with_time_from_the_clock(purchase_log, clock):
    clock.t = 1_781_533_928.0
    entry = _record(amount=8098)
    lines = purchase_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0]) == entry
    assert entry["ts_epoch"] == 1_781_533_928.0
    assert entry["ts"] == "2026-06-15T14:32:08Z"
    assert entry["amount"] == 8098 and "detail" not in entry


def test_history_is_per_buyer_and_oldest_first(clock):
    for t, buyer in [(300, "buyer_a"), (100, "buyer_a"), (200, "buyer_b")]:
        clock.t = t
        _record(buyer=buyer)
    assert [e["ts_epoch"] for e in store_log.history("buyer_a", before_ts=1000)] == [100, 300]
    assert [e["ts_epoch"] for e in store_log.history("buyer_b", before_ts=1000)] == [200]
    assert store_log.history("nobody", before_ts=1000) == []


def test_history_is_strictly_before_the_given_time(clock):
    # Same no-leakage rule as training: the current checkout is not its own history
    for t in (100, 200, 300):
        clock.t = t
        _record()
    assert [e["ts_epoch"] for e in store_log.history("buyer_a", before_ts=200)] == [100]


def test_history_can_filter_events(clock):
    _record("checkout_created")
    _record("completed")
    _record("failed")
    only = store_log.history("buyer_a", before_ts=float("inf"), events=("completed",))
    assert [e["event"] for e in only] == ["completed"]


def test_history_of_missing_log_is_empty():
    assert store_log.history("buyer_a", before_ts=float("inf")) == []


def test_record_rejects_unknown_event_and_missing_buyer():
    with pytest.raises(ValueError, match="unknown event"):
        _record(event="refund")
    with pytest.raises(ValueError, match="buyer_id is required"):
        _record(buyer="")


def test_malformed_line_raises_instead_of_being_skipped(purchase_log):
    _record()
    with purchase_log.open("a", encoding="utf-8") as f:
        f.write("{not json\n")
    with pytest.raises(ValueError, match="line 2 is not valid JSON"):
        store_log.history("buyer_a", before_ts=float("inf"))


# --- multi-item cart (step 6) ---------------------------------------------------

def test_cart_rows_keep_every_item(clock):
    items = [{"variant_id": "tshirt_m", "product": "T-Shirt (M)", "quantity": 2},
             {"variant_id": "mug", "product": "Mug", "quantity": 1}]
    store_log.record("checkout_created", buyer_id="buyer_a", merchant_url="http://localhost:8081",
                     checkout_id="chk_cart", items=items, amount=5000)
    clock.t += 1
    [row] = store_log.history("buyer_a", before_ts=clock.t)
    assert row["items"] == items and row["amount"] == 5000
    assert "variant_id" not in row


def test_old_one_item_rows_are_read_as_a_cart(purchase_log, clock):
    # rows written before the cart change (e.g. the step 5 real runs)
    old = {"ts": "2026-12-20T10:00:00Z", "ts_epoch": 999_000.0, "event": "completed",
           "buyer_id": "buyer_a", "merchant_url": "http://localhost:8081", "checkout_id": "chk_old",
           "variant_id": "coffee_250g", "product": "Whole Bean Coffee (250 g)", "quantity": 1,
           "amount": 1618}
    purchase_log.parent.mkdir(parents=True, exist_ok=True)
    purchase_log.write_text(json.dumps(old) + "\n", encoding="utf-8")
    _record()                                    # a new-format row after it
    rows = store_log.history("buyer_a", before_ts=float("inf"))
    assert rows[0]["items"] == [{"variant_id": "coffee_250g",
                                 "product": "Whole Bean Coffee (250 g)", "quantity": 1}]
    assert "variant_id" not in rows[0] and rows[0]["amount"] == 1618
    assert rows[1]["items"][0]["variant_id"] == "tshirt_m"
    assert json.loads(purchase_log.read_text(encoding="utf-8").splitlines()[0]) == old   # file unchanged


@pytest.mark.parametrize("items", [
    [], None,
    [{"variant_id": "mug", "product": "Mug"}],                                  # quantity missing
    [{"variant_id": "mug", "product": "Mug", "quantity": 0}],
    [{"variant_id": "mug", "product": "Mug", "quantity": True}],
    [{"variant_id": "mug", "product": "Mug", "quantity": 1, "card": "4111"}],   # nothing extra
])
def test_record_refuses_bad_items(items):
    with pytest.raises(ValueError):
        store_log.record("checkout_created", buyer_id="buyer_a", merchant_url="x",
                         checkout_id="c", items=items, amount=1)
