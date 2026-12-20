"""Tests for the deterministic rules (agent_payments/rules.py, step 6.3).

Unit tests write a purchase log with a controlled clock. The last tests run the
rules through check_fraud_risk with in-memory stores and a fake fraud API answer.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest
from store_fixtures import in_memory_stores

from agent_payments import fraud_client, guard, rules, store_log, tools
from agent_payments.fraud_client import FraudResult, expected_model_sha

T0 = 1_000_000.0
HEADPHONES = {"variant_id": "headphones_black", "product": "Wireless Headphones (Black)", "quantity": 1}
CASES = {"variant_id": "phone_case_black", "product": "Phone Case (Black)", "quantity": 2}
MUG = {"variant_id": "mug", "product": "Mug", "quantity": 1}


@pytest.fixture
def clock(monkeypatch):
    class Clock:
        now = T0
    monkeypatch.setattr(store_log, "_now", lambda: Clock.now)
    return Clock


def write(clock, at, event, items, checkout_id, buyer="alice", amount=1000):
    clock.now = at
    store_log.record(event, buyer_id=buyer, merchant_url="http://localhost:8081",
                     checkout_id=checkout_id, items=items, amount=amount)


def paid(clock, at, items, checkout_id, buyer="alice"):
    write(clock, at - 5, "checkout_created", items, checkout_id, buyer)
    write(clock, at, "completed", items, checkout_id, buyer)


def hits(items, now, buyer="alice", checkout_id="chk_now"):
    return [(h.rule, h.action) for h in rules.check_rules(buyer, checkout_id, items, now)]


# --- duplicate ---------------------------------------------------------------------

def test_no_history_no_hits(clock):
    assert hits([HEADPHONES], T0) == []


def test_same_cart_paid_recently_is_a_duplicate(clock):
    paid(clock, T0, [HEADPHONES, CASES], "chk_1")
    [hit] = rules.check_rules("alice", "chk_now", [HEADPHONES, CASES], T0 + 240)
    assert (hit.rule, hit.action) == ("duplicate", "confirm")
    assert "4 minutes ago" in hit.reason


def test_line_order_does_not_matter(clock):
    paid(clock, T0, [HEADPHONES, CASES], "chk_1")
    assert hits([CASES, HEADPHONES], T0 + 60) == [("duplicate", "confirm")]


@pytest.mark.parametrize("cart", [
    [HEADPHONES],                                   # part of the paid cart
    [CASES, MUG],                                   # one matching line plus another item
    [HEADPHONES, {**CASES, "quantity": 3}],         # same items, other quantity
    [HEADPHONES, CASES, MUG],                       # paid cart plus one more
])
def test_only_the_exact_cart_is_a_duplicate(clock, cart):
    paid(clock, T0, [HEADPHONES, CASES], "chk_1")
    assert hits(cart, T0 + 60) == []


def test_duplicate_window_edge(clock):
    paid(clock, T0, [HEADPHONES], "chk_1")
    assert hits([HEADPHONES], T0 + 599) == [("duplicate", "confirm")]
    assert hits([HEADPHONES], T0 + 600) == []


def test_unpaid_checkout_is_not_a_duplicate(clock):
    write(clock, T0, "checkout_created", [HEADPHONES], "chk_1")
    write(clock, T0 + 1, "failed", [HEADPHONES], "chk_1")
    assert hits([HEADPHONES], T0 + 60) == []


def test_other_buyer_is_not_a_duplicate(clock):
    paid(clock, T0, [HEADPHONES], "chk_1", buyer="bob")
    assert hits([HEADPHONES], T0 + 60) == []


def test_payment_in_the_same_second_or_later_is_not_history(clock):
    paid(clock, T0, [HEADPHONES], "chk_1")
    assert hits([HEADPHONES], T0) == []            # strictly before the check only


# --- rapid repeats -------------------------------------------------------------------

def paid_many(clock, n, start=T0, gap=60):
    for i in range(n):
        paid(clock, start + i * gap, [{**MUG, "variant_id": f"item_{i}"}], f"chk_{i}")
    return start + (n - 1) * gap


def test_ten_paid_in_the_last_hour_is_held(clock):
    last = paid_many(clock, 10)
    assert hits([HEADPHONES], last + 60) == [("rapid_repeats", "hold")]


def test_nine_paid_is_fine(clock):
    last = paid_many(clock, 9)
    assert hits([HEADPHONES], last + 60) == []


def test_rapid_window_edge(clock):
    paid_many(clock, 10, start=T0, gap=1)            # T0 .. T0 + 9
    assert hits([HEADPHONES], T0 + 3599) == [("rapid_repeats", "hold")]
    assert hits([HEADPHONES], T0 + 3600) == []      # the first one is now an hour old


def test_unpaid_checkouts_do_not_count_as_repeats(clock):
    for i in range(15):
        write(clock, T0 + i, "checkout_created", [MUG], f"chk_{i}")
    assert hits([HEADPHONES], T0 + 60) == []


# --- large quantity ------------------------------------------------------------------

def test_more_than_ten_of_one_item_asks_to_confirm(clock):
    [hit] = rules.check_rules("alice", "c", [{**CASES, "quantity": 11}], T0)
    assert (hit.rule, hit.action) == ("large_quantity", "confirm")
    assert "11 x Phone Case (Black)" in hit.reason


def test_exactly_ten_is_fine(clock):
    assert hits([{**CASES, "quantity": 10}], T0) == []


def test_many_items_of_ten_each_is_fine(clock):
    # the rule is per item: 3 different items x 10 is not "more than 10 of one item"
    cart = [{**MUG, "variant_id": f"v{i}", "quantity": 10} for i in range(3)]
    assert hits(cart, T0) == []


def test_each_large_line_is_reported(clock):
    cart = [{**CASES, "quantity": 12}, {**MUG, "quantity": 50}]
    assert hits(cart, T0) == [("large_quantity", "confirm"), ("large_quantity", "confirm")]


# --- several rules, bad input ----------------------------------------------------------

def test_several_rules_at_once(clock):
    big = [{**CASES, "quantity": 20}]
    last = paid_many(clock, 9)
    paid(clock, last + 30, big, "chk_big")           # 10th paid, same big cart
    assert hits(big, last + 90) == [("duplicate", "confirm"), ("rapid_repeats", "hold"),
                                    ("large_quantity", "confirm")]


def test_empty_cart_raises(clock):
    with pytest.raises(ValueError):
        rules.check_rules("alice", "c", [], T0)


def test_broken_log_raises(clock, purchase_log):
    purchase_log.parent.mkdir(parents=True, exist_ok=True)
    purchase_log.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError):
        rules.check_rules("alice", "c", [HEADPHONES], T0)


# --- through check_fraud_risk -------------------------------------------------------------

HARBOR = "http://localhost:8081"


def fake_api(monkeypatch, action, score=0.01):
    """The fraud API answers with this action; returns the list of calls."""
    calls = []

    async def fake_score(fields, **kwargs):
        calls.append(fields)
        return FraudResult(ok=True, score=score, action=action, model_sha=expected_model_sha())
    monkeypatch.setattr(fraud_client, "score", fake_score)
    return calls


def check(items, ctx=None):
    ctx = ctx or SimpleNamespace(user_id="alice", state={})

    async def main():
        async with in_memory_stores():
            await tools.discover_stores()
            co = json.loads(await tools.create_checkout(HARBOR, items, ctx))
            reply = json.loads(await tools.check_fraud_risk(co["id"], HARBOR, ctx))
            return reply, guard.get_check(ctx, merchant_url=HARBOR, checkout_id=co["id"])
    return asyncio.run(main())


def test_rule_beats_a_softer_api_action(monkeypatch):
    calls = fake_api(monkeypatch, "allow")
    reply, record = check([{"variant_id": "phone_case_black", "quantity": 11}])
    assert reply["action"] == "confirm" and reply["model_action"] == "allow"
    assert [h["rule"] for h in reply["rule_hits"]] == ["large_quantity"]
    assert record["action"] == "confirm" and record["api_action"] == "allow"
    assert record["rule_hits"] == reply["rule_hits"]
    assert len(calls) == 1                           # the model is still asked


def test_stricter_api_action_beats_a_rule(monkeypatch):
    fake_api(monkeypatch, "block", score=0.6)
    reply, record = check([{"variant_id": "phone_case_black", "quantity": 11}])
    assert reply["action"] == record["action"] == "block"


def test_no_rule_hit_keeps_the_api_action(monkeypatch):
    fake_api(monkeypatch, "hold", score=0.2)
    reply, record = check([{"variant_id": "phone_case_black", "quantity": 1}])
    assert reply["action"] == "hold" and reply["rule_hits"] == []
    assert record["action"] == "hold"


def test_rules_use_the_store_items_not_gemini(monkeypatch):
    # check_fraud_risk has no items parameter: Gemini cannot pass a smaller cart
    fake_api(monkeypatch, "allow")
    from google.adk.tools import FunctionTool
    params = FunctionTool(tools.check_fraud_risk)._get_declaration().parameters_json_schema["properties"]
    assert set(params) == {"checkout_id", "merchant_url"}


def test_broken_log_fails_closed(monkeypatch, purchase_log):
    calls = fake_api(monkeypatch, "allow")
    ctx = SimpleNamespace(user_id="alice", state={})

    async def main():
        async with in_memory_stores():
            await tools.discover_stores()
            co = json.loads(await tools.create_checkout(
                HARBOR, [{"variant_id": "tshirt_m", "quantity": 1}], ctx))
            with purchase_log.open("a", encoding="utf-8") as f:
                f.write("{broken\n")
            return json.loads(await tools.check_fraud_risk(co["id"], HARBOR, ctx)), co["id"]
    reply, checkout_id = asyncio.run(main())
    assert reply["fraud_check"] == "unavailable" and reply["paid"] is False
    assert guard.get_check(ctx, merchant_url=HARBOR, checkout_id=checkout_id) is None
    assert calls == []                               # failed before asking the model
