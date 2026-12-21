"""Tests for the agent tools (agent_payments/tools.py), without Gemini.

Both stores run in memory (see store_fixtures.py), so no server is needed.
"""

import asyncio
import json
from types import SimpleNamespace

from google.adk.tools import FunctionTool
from store_fixtures import ToolCtx, in_memory_stores

from agent_payments import merchants, store_log, tools
from agent_payments.agent import root_agent

HARBOR = "http://localhost:8081"
LANTERN = "http://localhost:8082"

# Stand-in for the ToolContext ADK injects in a real run (only user_id is used)
def buyer():
    """Stand-in for ADK's ToolContext: the session's buyer and a fresh session state."""
    return ToolCtx("buyer_a")



def run(body, discover=True):
    """Run an async test body with fresh in-memory stores."""
    async def main():
        async with in_memory_stores():
            if discover:
                await tools.discover_stores()
            return await body()
    return asyncio.run(main())


def test_agent_exposes_the_shopping_tools():
    names = {getattr(t, "name", None) or t.__name__ for t in root_agent.tools}
    assert names == {"discover_stores", "search_products", "get_product_detail",
                     "create_checkout", "check_fraud_risk", "complete_purchase",
                     "request_review", "get_review_updates"}
    # Gemini can appeal and read reviews, never decide them (step 6.5)
    assert not any(word in name for name in names for word in ("approve", "decide", "reject"))
    assert root_agent.name == "shopagent"


def test_discover_finds_both_stores():
    stores = json.loads(run(tools.discover_stores, discover=False))
    assert [s["merchant_url"] for s in stores] == [HARBOR, LANTERN]
    assert all("dev.ucp.shopping.checkout" in s["capabilities"] for s in stores)
    assert [s["store_name"] for s in stores] == ["Harbor Goods", "Lantern Market"]


def test_agent_store_names_match_the_mock_stores():
    # The agent keeps its own name list; it must agree with what the stores call themselves
    for url, name in tools.STORE_NAMES.items():
        assert merchants.STORES[int(url.rsplit(":", 1)[1])]["name"] == name


def test_search_merges_a_product_sold_by_both_stores():
    products = json.loads(run(lambda: tools.search_products("headphones")))
    assert len(products) == 1
    stores = products[0]["stores"]
    assert set(stores) == {HARBOR, LANTERN}
    harbor_black = next(v for v in stores[HARBOR]["variants"] if v["id"] == "headphones_black")
    assert harbor_black == {"id": "headphones_black", "options": {"color": "Black"},
                            "price": 7999, "currency": "USD", "stock": 40}
    assert stores[LANTERN]["variants"][0]["price"] == 7499
    # Descriptions are shown per store (step 7 puts attack texts into one store)
    assert "noise cancelling" in stores[HARBOR]["description"]
    assert stores[HARBOR]["store_name"] == "Harbor Goods"
    assert stores[LANTERN]["store_name"] == "Lantern Market"


def test_search_empty_query_lists_every_product_once():
    products = json.loads(run(lambda: tools.search_products("")))
    assert len(products) == 12  # 8 + 7 products, 3 sold by both stores


def test_unknown_product_and_variant_return_readable_errors():
    detail = json.loads(run(lambda: tools.get_product_detail("no_such_product", HARBOR)))
    assert "Not found" in detail["error"]
    co = json.loads(run(lambda: tools.create_checkout(HARBOR, [{"variant_id": "no_such_variant", "quantity": 1}], buyer())))
    assert "unknown_item: no_such_variant" in co["error"]


def test_checkout_totals_in_cents():
    co = json.loads(run(lambda: tools.create_checkout(LANTERN, [{"variant_id": "usb_cable_1m", "quantity": 3}], buyer())))
    totals = {t["type"]: t["amount"] for t in co["totals"]}
    assert totals == {"subtotal": 1797, "tax": 143, "total": 1940}  # tax = int(1797 * 0.08)


async def checked_purchase(co, ctx):
    """Fraud check, then pay (what the agent does since step 5)."""
    await tools.check_fraud_risk(co["id"], HARBOR, ctx)
    return await tools.complete_purchase(co["id"], HARBOR, ctx)


def test_full_purchase_through_the_tools(fraud_api):
    async def body():
        ctx = buyer()
        co = json.loads(await tools.create_checkout(HARBOR, [{"variant_id": "gift_card_100", "quantity": 2}], ctx))
        return json.loads(await checked_purchase(co, ctx))
    done = run(body)
    assert done["status"] == "completed"
    assert done["order"]["items"] == [
        {"product": "Digital Gift Card ($100)", "variant_id": "gift_card_100", "quantity": 2}]


# ── Purchase log (store_log) ───────────────────────────────

def test_buyer_is_not_a_parameter_gemini_can_fill():
    # ADK hides tool_context from the tool description sent to Gemini, so the
    # model (or a prompt injection) cannot choose which buyer a purchase counts for.
    for fn in (tools.create_checkout, tools.check_fraud_risk, tools.complete_purchase):
        params = FunctionTool(fn)._get_declaration().parameters_json_schema["properties"]
        assert "tool_context" not in params and "buyer_id" not in params


def test_purchase_logs_created_then_completed_for_the_session_buyer(fraud_api):
    async def body():
        ctx = buyer()
        co = json.loads(await tools.create_checkout(HARBOR, [{"variant_id": "gift_card_100", "quantity": 2}], ctx))
        await checked_purchase(co, ctx)
        return co["id"]
    checkout_id = run(body)
    events = store_log.history("buyer_a", before_ts=float("inf"))
    assert [e["event"] for e in events] == ["checkout_created", "completed"]
    for e in events:
        assert e["checkout_id"] == checkout_id
        assert e["merchant_url"] == HARBOR
        assert e["items"] == [{"variant_id": "gift_card_100",
                               "product": "Digital Gift Card ($100)", "quantity": 2}]
        assert e["amount"] == 20000 + 1600  # total in cents, 8% tax included


def test_failed_checkout_creation_logs_nothing():
    run(lambda: tools.create_checkout(HARBOR, [{"variant_id": "no_such_variant", "quantity": 1}], buyer()))
    assert store_log.history("buyer_a", before_ts=float("inf")) == []


def test_rejected_payment_is_logged_as_failed_and_still_raised(fraud_api):
    async def body():
        ctx = buyer()
        co = json.loads(await tools.create_checkout(HARBOR, [{"variant_id": "coffee_250g", "quantity": 1}], ctx))
        await checked_purchase(co, ctx)
        try:  # paying the same checkout again (new check, freshly signed mandates)
            await checked_purchase(co, ctx)
        except Exception as e:
            return str(e)
        return None
    error = run(body)
    assert error and "already_completed" in error
    events = store_log.history("buyer_a", before_ts=float("inf"))
    assert [e["event"] for e in events] == ["checkout_created", "completed", "failed"]
    assert "already_completed" in events[-1]["detail"]
