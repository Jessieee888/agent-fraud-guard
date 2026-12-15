"""Tests for the agent tools (agent_payments/tools.py), without Gemini.

Both stores run in memory. A small router transport sends each HTTP request
from the codelab's UCPClient to the store app on the matching port, so the
tools run unchanged and no server is needed.
"""

import asyncio
import json
from types import SimpleNamespace

import httpx
from google.adk.tools import FunctionTool

from agent_payments import store_log, tools
from agent_payments.agent import root_agent
from agent_payments.merchants import create_app
from agent_payments.ucp_client import UCPClient

HARBOR = "http://localhost:8081"
LANTERN = "http://localhost:8082"

# Stand-in for the ToolContext ADK injects in a real run (only user_id is used)
BUYER = SimpleNamespace(user_id="buyer_a")


class _Router(httpx.AsyncBaseTransport):
    """Deliver each request to the in-memory store app for its port."""

    def __init__(self, apps):
        self.transports = {port: httpx.ASGITransport(app=app) for port, app in apps.items()}

    async def handle_async_request(self, request):
        return await self.transports[request.url.port].handle_async_request(request)


def run(body, discover=True):
    """Run an async test body with fresh stores and a fresh UCP client."""
    async def main():
        ucp = UCPClient(platform_keys=[tools._ap2.public_key])
        ucp.client = httpx.AsyncClient(
            transport=_Router({8081: create_app(8081), 8082: create_app(8082)}))
        original, tools._ucp = tools._ucp, ucp
        try:
            if discover:
                await tools.discover_stores()
            return await body()
        finally:
            tools._ucp = original
            await ucp.close()
    return asyncio.run(main())


def test_agent_exposes_the_shopping_tools():
    names = {getattr(t, "name", None) or t.__name__ for t in root_agent.tools}
    assert names == {"discover_stores", "search_products", "get_product_detail",
                     "create_checkout", "complete_purchase"}
    assert root_agent.name == "shopagent"


def test_discover_finds_both_stores():
    stores = json.loads(run(tools.discover_stores, discover=False))
    assert [s["merchant_url"] for s in stores] == [HARBOR, LANTERN]
    assert all("dev.ucp.shopping.checkout" in s["capabilities"] for s in stores)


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


def test_search_empty_query_lists_every_product_once():
    products = json.loads(run(lambda: tools.search_products("")))
    assert len(products) == 12  # 8 + 7 products, 3 sold by both stores


def test_unknown_product_and_variant_return_readable_errors():
    detail = json.loads(run(lambda: tools.get_product_detail("no_such_product", HARBOR)))
    assert "Not found" in detail["error"]
    co = json.loads(run(lambda: tools.create_checkout(HARBOR, "no_such_variant", BUYER, 1)))
    assert "unknown_item: no_such_variant" in co["error"]


def test_checkout_totals_in_cents():
    co = json.loads(run(lambda: tools.create_checkout(LANTERN, "usb_cable_1m", BUYER, 3)))
    totals = {t["type"]: t["amount"] for t in co["totals"]}
    assert totals == {"subtotal": 1797, "tax": 143, "total": 1940}  # tax = int(1797 * 0.08)


def test_full_purchase_through_the_tools():
    async def body():
        co = json.loads(await tools.create_checkout(HARBOR, "gift_card_100", BUYER, 2))
        return json.loads(await tools.complete_purchase(co["id"], HARBOR, BUYER))
    done = run(body)
    assert done["status"] == "completed"
    assert done["order"]["items"] == [
        {"product": "Digital Gift Card ($100)", "variant_id": "gift_card_100", "quantity": 2}]


# ── Purchase log (store_log) ───────────────────────────────

def test_buyer_is_not_a_parameter_gemini_can_fill():
    # ADK hides tool_context from the tool description sent to Gemini, so the
    # model (or a prompt injection) cannot choose which buyer a purchase counts for.
    for fn in (tools.create_checkout, tools.complete_purchase):
        params = FunctionTool(fn)._get_declaration().parameters_json_schema["properties"]
        assert "tool_context" not in params and "buyer_id" not in params


def test_purchase_logs_created_then_completed_for_the_session_buyer():
    async def body():
        co = json.loads(await tools.create_checkout(HARBOR, "gift_card_100", BUYER, 2))
        await tools.complete_purchase(co["id"], HARBOR, BUYER)
        return co["id"]
    checkout_id = run(body)
    events = store_log.history("buyer_a", before_ts=float("inf"))
    assert [e["event"] for e in events] == ["checkout_created", "completed"]
    for e in events:
        assert e["checkout_id"] == checkout_id
        assert e["merchant_url"] == HARBOR
        assert e["variant_id"] == "gift_card_100"
        assert e["product"] == "Digital Gift Card ($100)"
        assert e["quantity"] == 2
        assert e["amount"] == 20000 + 1600  # total in cents, 8% tax included


def test_failed_checkout_creation_logs_nothing():
    run(lambda: tools.create_checkout(HARBOR, "no_such_variant", BUYER, 1))
    assert store_log.history("buyer_a", before_ts=float("inf")) == []


def test_rejected_payment_is_logged_as_failed_and_still_raised():
    async def body():
        co = json.loads(await tools.create_checkout(HARBOR, "coffee_250g", BUYER, 1))
        await tools.complete_purchase(co["id"], HARBOR, BUYER)
        try:  # paying the same checkout again, with freshly signed mandates
            await tools.complete_purchase(co["id"], HARBOR, BUYER)
        except Exception as e:
            return str(e)
        return None
    error = run(body)
    assert error and "already_completed" in error
    events = store_log.history("buyer_a", before_ts=float("inf"))
    assert [e["event"] for e in events] == ["checkout_created", "completed", "failed"]
    assert "already_completed" in events[-1]["detail"]
