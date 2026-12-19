"""Tests for the check_fraud_risk tool (step 5.4), without Gemini or Render.

The stores run in memory (store_fixtures) and the fraud API is the real API
app run in memory, so the whole path store -> history -> fields -> API -> record
is exercised.
"""

import asyncio
import inspect
import json
from types import SimpleNamespace

import httpx
import pytest
from store_fixtures import in_memory_stores

import fraud_api.main as api_main
from agent_payments import fraud_client, guard, tools
from agent_payments.fraud_features import request_fields
from fraud_api.main import app, model
from fraud_api.schemas import Checkout

HARBOR = "http://localhost:8081"
KEY = "tool-test-key"


def session(user_id="alice"):
    """Stand-in for ADK's ToolContext: the session's buyer and its state."""
    return SimpleNamespace(user_id=user_id, state={})


@pytest.fixture
def fraud_api(monkeypatch):
    """Route fraud_client to the real API app in memory. Returns the list of sent fields."""
    monkeypatch.setenv("FRAUD_API_URL", "http://fraud.test")
    monkeypatch.setenv("FRAUD_API_KEY", KEY)
    monkeypatch.setattr(api_main, "KEY_ENV", "FRAUD_API_SERVER_KEY_IN_TEST")
    monkeypatch.setenv("FRAUD_API_SERVER_KEY_IN_TEST", KEY)
    sent, original = [], fraud_client.score

    async def score_in_memory(fields, **kwargs):
        sent.append(fields)
        return await original(fields, transport=httpx.ASGITransport(app=app), **kwargs)

    monkeypatch.setattr(fraud_client, "score", score_in_memory)
    return sent


def run(body):
    async def main():
        async with in_memory_stores():
            await tools.discover_stores()
            return await body()
    return asyncio.run(main())


async def new_checkout(ctx, variant="headphones_black", quantity=1):
    return json.loads(await tools.create_checkout(HARBOR, variant, ctx, quantity))


def test_check_records_the_store_total_and_score(fraud_api):
    ctx = session()

    async def body():
        co = await new_checkout(ctx, "laptop_8_256")
        return co, json.loads(await tools.check_fraud_risk(co["id"], HARBOR, ctx))

    co, result = run(body)
    record = guard.get_check(ctx, merchant_url=HARBOR, checkout_id=co["id"])
    total = tools._total(co)
    assert result["fraud_check"] == "done"
    assert record["total"] == total and record["used"] is False
    assert fraud_api[0]["amount"] == total / 100            # amount came from the store, in dollars
    assert result["risk_score"] == round(model.score(Checkout(**fraud_api[0])), 4)
    assert record["score"] == model.score(Checkout(**fraud_api[0]))
    assert record["latest_checkout_ts"] == guard.latest_checkout_ts("alice")


def test_second_checkout_sees_the_first_as_history(fraud_api):
    ctx = session()

    async def body():
        first = await new_checkout(ctx, "gift_card_25")
        second = await new_checkout(ctx, "headphones_black")
        await tools.check_fraud_risk(second["id"], HARBOR, ctx)
        return first

    first = run(body)
    sent = fraud_api[0]
    assert sent["count_1h"] == 1 and sent["mean_prev_amount"] == tools._total(first) / 100
    assert sent["card_network"] == "visa" and sent["email_domain"] == "gmail.com"   # alice's profile


def test_gemini_cannot_pass_an_amount():
    params = list(inspect.signature(tools.check_fraud_risk).parameters)
    assert params == ["checkout_id", "merchant_url", "tool_context"]


def test_unknown_buyer_is_unavailable(fraud_api):
    ctx = session("buyer_without_profile")

    async def body():
        co = await new_checkout(ctx)
        return co, json.loads(await tools.check_fraud_risk(co["id"], HARBOR, ctx))

    co, result = run(body)
    assert result["fraud_check"] == "unavailable" and result["paid"] is False
    assert "no buyer profile" in result["problem"]
    assert guard.get_check(ctx, merchant_url=HARBOR, checkout_id=co["id"]) is None
    assert fraud_api == []                                   # nothing was sent


def test_someone_elses_checkout_is_unavailable(fraud_api):
    bob, alice = session("bob"), session("alice")

    async def body():
        co = await new_checkout(bob)
        return json.loads(await tools.check_fraud_risk(co["id"], HARBOR, alice))

    result = run(body)
    assert result["fraud_check"] == "unavailable" and "not created by this buyer" in result["problem"]


def test_unknown_checkout_is_unavailable(fraud_api):
    result = run(lambda: tools.check_fraud_risk("no_such_checkout", HARBOR, session()))
    assert json.loads(result)["fraud_check"] == "unavailable"


@pytest.mark.parametrize("break_it", ["wrong key", "not configured"])
def test_failed_recheck_removes_the_earlier_check(fraud_api, monkeypatch, break_it):
    ctx = session()

    async def body():
        co = await new_checkout(ctx)
        first = json.loads(await tools.check_fraud_risk(co["id"], HARBOR, ctx))
        if break_it == "wrong key":
            monkeypatch.setenv("FRAUD_API_KEY", "wrong")
        else:
            monkeypatch.delenv("FRAUD_API_URL")
        second = json.loads(await tools.check_fraud_risk(co["id"], HARBOR, ctx))
        return co, first, second

    co, first, second = run(body)
    assert first["fraud_check"] == "done"
    assert second["fraud_check"] == "unavailable" and second["paid"] is False
    assert "Nothing was paid" in second["next_step"]
    assert guard.get_check(ctx, merchant_url=HARBOR, checkout_id=co["id"]) is None


def test_blocked_store_is_not_checked(fraud_api):
    ctx = session()
    ctx.state[tools.BLOCKED_KEY] = [HARBOR]
    result = json.loads(run(lambda: tools.check_fraud_risk("any", HARBOR, ctx)))
    assert "blocked" in result["error"] and fraud_api == []


def test_search_starts_waking_the_fraud_api(monkeypatch):
    calls = []
    monkeypatch.setattr(fraud_client, "wake", lambda *a, **k: calls.append(1))
    run(lambda: tools.search_products("headphones"))
    assert calls == [1]


def test_fields_match_what_fraud_features_computes(fraud_api):
    ctx = session()

    async def body():
        await new_checkout(ctx, "coffee_250g")
        co = await new_checkout(ctx, "headphones_black")
        expected = request_fields("alice", co["id"], tools._total(co))
        await tools.check_fraud_risk(co["id"], HARBOR, ctx)
        return expected

    expected = run(body)
    sent = fraud_api[0]
    assert {k: v for k, v in sent.items() if k != "secs_since_prev"} == \
           {k: v for k, v in expected.items() if k != "secs_since_prev"}
