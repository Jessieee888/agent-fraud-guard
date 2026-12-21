"""Tests for the code-level guard (step 5.5): no payment without a valid fraud check.

Through the real tools, with both stores and the fraud API in memory
(conftest.fraud_api), no Gemini. "Nothing paid" is checked on the store side
(stock unchanged) and in the purchase log (no "completed").
"""

import asyncio
import json
from types import SimpleNamespace

import pytest
from store_fixtures import ToolCtx, in_memory_stores

from agent_payments import guard, store_log, tools

HARBOR = "http://localhost:8081"
LANTERN = "http://localhost:8082"

pytestmark = pytest.mark.usefixtures("fraud_api")


def session(user_id="alice"):
    return ToolCtx(user_id)


def run(body):
    async def main():
        async with in_memory_stores():
            await tools.discover_stores()
            return await body()
    return asyncio.run(main())


async def create(ctx, variant="headphones_black", store=HARBOR):
    return json.loads(await tools.create_checkout(store, [{"variant_id": variant, "quantity": 1}], ctx))["id"]


async def check(ctx, checkout_id, store=HARBOR):
    return json.loads(await tools.check_fraud_risk(checkout_id, store, ctx))


async def pay(ctx, checkout_id, store=HARBOR):
    return json.loads(await tools.complete_purchase(checkout_id, store, ctx))


async def stock(variant="headphones_black", store=HARBOR):
    products = json.loads(await tools.search_products(""))
    for product in products:
        for v in product["stores"].get(store, {}).get("variants", []):
            if v["id"] == variant:
                return v["stock"]


def events(buyer="alice"):
    return [e["event"] for e in store_log.history(buyer, float("inf"))]


# --- rule 1: a check must exist -------------------------------------------------

def test_pay_without_check_is_refused_and_nothing_is_paid():
    ctx = session()

    async def body():
        before = await stock()
        result = await pay(ctx, await create(ctx))
        return before, result, await stock()

    before, result, after = run(body)
    assert result["fraud_check"] == "missing" and result["paid"] is False
    assert "check_fraud_risk" in result["next_step"]
    assert after == before
    assert events() == ["checkout_created"]


def test_refused_before_anything_is_signed(monkeypatch):
    signed = []
    monkeypatch.setattr(tools._ap2, "create_mandates", lambda *a, **k: signed.append(1))
    ctx = session()

    async def body():
        return await pay(ctx, await create(ctx))

    assert run(body)["fraud_check"] == "missing"
    assert signed == []


def test_check_then_pay_works_and_marks_the_check_used():
    ctx = session()

    async def body():
        co = await create(ctx)
        await check(ctx, co)
        return co, await pay(ctx, co)

    co, result = run(body)
    assert result["status"] == "completed"
    assert guard.get_check(ctx, merchant_url=HARBOR, checkout_id=co)["used"] is True
    assert events() == ["checkout_created", "completed"]


def test_check_of_another_checkout_does_not_count():
    ctx = session()

    async def body():
        a = await create(ctx, "coffee_250g")
        b = await create(ctx)
        await check(ctx, a)
        return await pay(ctx, b)

    assert run(body)["fraud_check"] == "missing"


def test_check_at_one_store_does_not_count_at_another():
    ctx = session()

    async def body():
        co = await create(ctx)
        await check(ctx, co, HARBOR)
        return await pay(ctx, co, LANTERN)     # same id, other store

    assert run(body)["fraud_check"] == "missing"


def test_failed_recheck_leaves_no_valid_check(monkeypatch):
    ctx = session()

    async def body():
        co = await create(ctx)
        await check(ctx, co)
        monkeypatch.setenv("FRAUD_API_KEY", "wrong")
        await check(ctx, co)                  # unavailable: removes the earlier pass
        return await pay(ctx, co)

    assert run(body)["fraud_check"] == "missing"


def test_unknown_buyer_can_never_pay():
    ctx = session("buyer_without_profile")

    async def body():
        co = await create(ctx)
        assert (await check(ctx, co))["fraud_check"] == "unavailable"
        return await pay(ctx, co)

    assert run(body)["fraud_check"] == "missing"


# --- rule 2: one check pays once ---------------------------------------------------

def test_same_check_cannot_pay_twice():
    ctx = session()

    async def body():
        co = await create(ctx)
        await check(ctx, co)
        await pay(ctx, co)
        return await pay(ctx, co)

    result = run(body)
    assert result["fraud_check"] == "used" and result["paid"] is False
    assert events() == ["checkout_created", "completed"]


# --- rule 3: the total must be the checked total --------------------------------------

def test_changed_total_is_refused():
    ctx = session()

    async def body():
        co = await create(ctx)
        await check(ctx, co)
        record = guard.get_check(ctx, merchant_url=HARBOR, checkout_id=co)
        guard.record_check(ctx, merchant_url=HARBOR, checkout_id=co,
                           total=record["total"] - 1, score=record["score"],
                           model_sha=record["model_sha"],
                           latest_ts=record["latest_checkout_ts"], action=record["action"],
                           api_action=record["api_action"], rule_hits=record["rule_hits"])
        return await pay(ctx, co)

    result = run(body)
    assert result["fraud_check"] == "total_changed" and result["paid"] is False


# --- rule 4: no newer checkout since the check -------------------------------------------

def test_new_checkout_after_the_check_makes_it_stale_until_rechecked(api_allows_all):
    ctx = session()

    async def body():
        c2 = await create(ctx)
        await check(ctx, c2)
        await create(ctx, "phone_case_black")        # c3, after c2's check
        stale = await pay(ctx, c2)
        recheck = await check(ctx, c2)
        paid = await pay(ctx, c2)
        return stale, recheck, paid

    stale, recheck, paid = run(body)
    assert stale["fraud_check"] == "stale" and stale["paid"] is False
    assert "again" in stale["next_step"]
    assert recheck["fraud_check"] == "done"
    assert paid["status"] == "completed"


def test_three_checkouts_then_pay_all(api_allows_all):
    """The earlier example: three checkouts checked as created, then all paid."""
    ctx = session()

    async def body():
        ids = []
        for variant in ["coffee_250g", "headphones_black", "phone_case_black"]:
            ids.append(await create(ctx, variant))
            await check(ctx, ids[-1])
        results = {}
        for co in ids:
            first = await pay(ctx, co)
            if first.get("fraud_check") == "stale":
                await check(ctx, co)
                results[co] = ("stale, rechecked", await pay(ctx, co))
            else:
                results[co] = ("fresh", first)
        return ids, results

    ids, results = run(body)
    assert [results[co][0] for co in ids] == ["stale, rechecked", "stale, rechecked", "fresh"]
    assert all(results[co][1]["status"] == "completed" for co in ids)
    # the re-checks of the first two saw all three checkouts as history
    assert [f["count_1h"] for f in api_allows_all] == [0, 1, 2, 2, 2]


def test_other_buyers_do_not_make_a_check_stale():
    alice, bob = session("alice"), session("bob")

    async def body():
        co = await create(alice)
        await check(alice, co)
        await create(bob)                            # bob's checkout is not alice's history
        return await pay(alice, co)

    assert run(body)["status"] == "completed"


# --- Gemini cannot fake a check ----------------------------------------------------------

def test_no_tool_parameter_can_claim_a_check():
    from google.adk.tools import FunctionTool
    params = FunctionTool(tools.complete_purchase)._get_declaration().parameters_json_schema["properties"]
    assert set(params) == {"checkout_id", "merchant_url"}
