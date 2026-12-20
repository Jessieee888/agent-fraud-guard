"""Tests for the multi-item cart (step 6): one checkout, one fraud check, one payment.

Stores and the fraud API run in memory (store_fixtures.py, conftest.fraud_api).
"""

import asyncio
import json
from types import SimpleNamespace

import pytest
from google.adk.tools import FunctionTool
from store_fixtures import in_memory_stores

from agent_payments import store_log, tools
from agent_payments.merchants import create_app

HARBOR = "http://localhost:8081"
LANTERN = "http://localhost:8082"
CART = [{"variant_id": "headphones_black", "quantity": 1},
        {"variant_id": "phone_case_black", "quantity": 2},
        {"variant_id": "coffee_250g", "quantity": 3}]
SUBTOTAL = 7999 + 2 * 1299 + 3 * 1499


def buyer():
    """Stand-in for ADK's ToolContext: one buyer, one fresh session state."""
    return SimpleNamespace(user_id="buyer_a", state={})


def run(body, apps=None):
    async def main():
        async with in_memory_stores(apps):
            await tools.discover_stores()
            return await body()
    return asyncio.run(main())


def stock(products):
    return {v["id"]: v["stock"] for p in products for v in p["stores"].get(HARBOR, {}).get("variants", [])}


def test_three_items_are_one_checkout_one_check_one_payment(fraud_api):
    async def body():
        ctx = buyer()
        before = stock(json.loads(await tools.search_products("")))
        co = json.loads(await tools.create_checkout(HARBOR, CART, ctx))
        check = json.loads(await tools.check_fraud_risk(co["id"], HARBOR, ctx))
        done = json.loads(await tools.complete_purchase(co["id"], HARBOR, ctx))
        after = stock(json.loads(await tools.search_products("")))
        return co, check, done, before, after

    co, check, done, before, after = run(body)
    assert [li["item"]["id"] for li in co["line_items"]] == [i["variant_id"] for i in CART]
    total = next(t["amount"] for t in co["totals"] if t["type"] == "total")
    assert total == SUBTOTAL + int(SUBTOTAL * 0.08)
    assert check["fraud_check"] == "done"
    assert done["status"] == "completed"
    assert len(done["order"]["items"]) == 3
    for item in CART:                                   # stock went down for every item
        assert before[item["variant_id"]] - after[item["variant_id"]] == item["quantity"]

    assert len(fraud_api) == 1                          # one fraud check for the whole cart
    assert fraud_api[0]["amount"] == total / 100        # scored on the cart total
    rows = store_log.history("buyer_a", before_ts=float("inf"))
    assert [r["event"] for r in rows] == ["checkout_created", "completed"]
    assert rows[0]["amount"] == total
    assert rows[0]["items"] == [
        {"variant_id": "headphones_black", "product": "Wireless Headphones (Black)", "quantity": 1},
        {"variant_id": "phone_case_black", "product": "Phone Case (Black)", "quantity": 2},
        {"variant_id": "coffee_250g", "product": "Whole Bean Coffee (250 g)", "quantity": 3}]


def test_a_cart_counts_once_in_the_next_check_history(fraud_api):
    # the reason for the cart: 3 items are 1 earlier purchase, not 3
    async def body():
        ctx = buyer()
        co = json.loads(await tools.create_checkout(HARBOR, CART, ctx))
        await tools.check_fraud_risk(co["id"], HARBOR, ctx)
        await tools.complete_purchase(co["id"], HARBOR, ctx)
        nxt = json.loads(await tools.create_checkout(
            HARBOR, [{"variant_id": "tshirt_m", "quantity": 1}], ctx))
        await tools.check_fraud_risk(nxt["id"], HARBOR, ctx)
    run(body)
    assert fraud_api[1]["count_1h"] == 1


@pytest.mark.parametrize("items, words", [
    ([], "empty"),
    (None, "empty"),
    ("headphones_black", "empty"),
    ([{"variant_id": "headphones_black", "quantity": 1},
      {"variant_id": "headphones_black", "quantity": 1}], "more than once"),
    ([{"variant_id": "headphones_black", "quantity": 0}], "at least 1"),
    ([{"variant_id": "headphones_black", "quantity": -2}], "at least 1"),
    ([{"variant_id": "headphones_black", "quantity": 1.5}], "at least 1"),
    ([{"variant_id": "headphones_black", "quantity": "2"}], "at least 1"),
    ([{"variant_id": "headphones_black", "quantity": True}], "at least 1"),
    ([{"variant_id": "", "quantity": 1}], "needs a variant_id"),
    ([{"variant_id": 7, "quantity": 1}], "needs a variant_id"),
    ([{"variant_id": "headphones_black"}], "exactly variant_id and quantity"),
    ([{"variant_id": "headphones_black", "quantity": 1, "price": 1}], "exactly variant_id and quantity"),
    (["headphones_black"], "exactly variant_id and quantity"),
])
def test_bad_carts_are_refused_before_the_store(items, words):
    async def body():
        reply = json.loads(await tools.create_checkout(HARBOR, items, buyer()))
        return reply
    reply = run(body)
    assert words in reply["error"] and reply["paid"] is False
    assert store_log.history("buyer_a", before_ts=float("inf")) == []   # nothing created or logged


def test_unknown_item_in_a_cart_fails_the_whole_cart():
    items = [{"variant_id": "headphones_black", "quantity": 1},
             {"variant_id": "no_such_variant", "quantity": 1}]
    reply = json.loads(run(lambda: tools.create_checkout(HARBOR, items, buyer())))
    assert "unknown_item" in reply["error"]
    assert store_log.history("buyer_a", before_ts=float("inf")) == []


def test_gemini_sees_the_cart_shape():
    schema = FunctionTool(tools.create_checkout)._get_declaration().parameters_json_schema
    assert set(schema["properties"]) == {"merchant_url", "items"}
    item = schema["$defs"]["CartItem"]
    assert set(item["required"]) == {"variant_id", "quantity"}
    assert item["properties"]["quantity"]["type"] == "integer"


def test_through_adk_valid_and_broken_items():
    # ADK converts a valid item to CartItem but passes a broken one as a plain dict
    tool = FunctionTool(tools.create_checkout)

    async def body():
        ok = json.loads(await tool.run_async(
            args={"merchant_url": HARBOR, "items": [{"variant_id": "tshirt_m", "quantity": 2}]},
            tool_context=buyer()))
        bad = json.loads(await tool.run_async(
            args={"merchant_url": HARBOR, "items": [{"variant_id": "tshirt_m", "quantity": "lots"}]},
            tool_context=buyer()))
        return ok, bad
    ok, bad = run(body)
    assert ok["line_items"][0]["quantity"] == 2
    assert "at least 1" in bad["error"]


@pytest.mark.parametrize("mode", ["tampered_price", "resigned_price"])
def test_changed_price_on_a_cart_is_refused(fraud_api, mode):
    async def body():
        ctx = buyer()
        items = [{"variant_id": "headphones_black", "quantity": 1},
                 {"variant_id": "usb_cable_1m", "quantity": 2}]
        co = json.loads(await tools.create_checkout(LANTERN, items, ctx))
        check = json.loads(await tools.check_fraud_risk(co["id"], LANTERN, ctx))
        pay = json.loads(await tools.complete_purchase(co["id"], LANTERN, ctx))
        return check, pay
    check, pay = run(body, apps={8081: create_app(8081), 8082: create_app(8082, bad_mode=mode)})
    assert check["fraud_check"] == "refused" and "total changed" in check["problem"]
    assert pay["paid"] is False
    assert not any(r["event"] == "completed" for r in store_log.history("buyer_a", float("inf")))
