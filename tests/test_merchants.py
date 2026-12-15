"""Tests for the e-commerce mock store (agent_payments/merchants.py).

The store runs in memory (no server needed). Every successful response is also
checked against the UCP SDK models inside the store itself (`_ok`), so a test
that gets a result back has passed that check too.
"""

import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from agent_payments.ap2_handler import AP2Handler
from agent_payments.merchants import STORES, create_app
from agent_payments.ucp_client import UCPClient

PORT = 8081
URL = f"http://localhost:{PORT}"


@pytest.fixture
def client():
    return TestClient(create_app(PORT))


def mcp(client, tool, arguments):
    """Send one MCP tool call and return the JSON-RPC response body."""
    body = {"jsonrpc": "2.0", "id": "1", "method": "tools/call",
            "params": {"name": tool, "arguments": arguments}}
    return client.post("/mcp", json=body).json()


def result(resp):
    assert "error" not in resp, resp.get("error")
    return resp["result"]["structuredContent"]


def checkout(client, variant_id, quantity=1):
    return mcp(client, "create_checkout", {"checkout": {
        "line_items": [{"item": {"id": variant_id}, "quantity": quantity}],
        "context": {"address_country": "US", "currency": "USD"},
    }})


def totals(session):
    return {t["type"]: t["amount"] for t in session["totals"]}


# ── Discovery ──────────────────────────────────────────────

def test_discovery_profile_is_valid_ucp(client):
    resp = client.get("/.well-known/ucp")
    assert resp.status_code == 200  # the store validates it against BusinessSchema
    assert "dev.ucp.shopping.checkout" in resp.json()["ucp"]["capabilities"]


# ── Search ─────────────────────────────────────────────────

def test_search_empty_query_returns_all_products(client):
    products = result(mcp(client, "search_catalog", {"catalog": {"query": ""}}))["products"]
    assert len(products) == len(STORES[PORT]["products"])


def test_search_by_title_and_category(client):
    by_title = result(mcp(client, "search_catalog", {"catalog": {"query": "headphones"}}))
    assert [p["id"] for p in by_title["products"]] == ["headphones"]
    by_category = result(mcp(client, "search_catalog", {"catalog": {"query": "clothing"}}))
    assert {p["id"] for p in by_category["products"]} == {"tshirt", "sneakers"}


def test_search_does_not_match_descriptions(client):
    # "noise cancelling" appears only in the headphones description
    resp = result(mcp(client, "search_catalog", {"catalog": {"query": "noise cancelling"}}))
    assert resp["products"] == []


def test_product_shape_has_variants_with_options_and_stock(client):
    resp = result(mcp(client, "search_catalog", {"catalog": {"query": "laptop"}}))
    laptop = resp["products"][0]
    assert laptop["price_range"]["min"]["amount"] == 99900
    assert laptop["price_range"]["max"]["amount"] == 129900
    variant = laptop["variants"][0]
    assert variant["title"] == "8 GB, 256 GB"
    assert {"name": "memory", "label": "8 GB"} in variant["options"]
    assert variant["metadata"]["stock"] == 10
    assert variant["availability"]["available"] is True


# ── Lookup ─────────────────────────────────────────────────

def test_lookup_found_and_not_found(client):
    found = result(mcp(client, "lookup_catalog", {"catalog": {"ids": ["gift_card"]}}))
    assert len(found["products"][0]["variants"]) == 3
    missing = mcp(client, "lookup_catalog", {"catalog": {"ids": ["no_such_product"]}})
    assert missing["error"]["message"] == "Not found"


# ── Checkout ───────────────────────────────────────────────

def test_checkout_totals_include_8_percent_tax(client):
    session = result(checkout(client, "headphones_black", 2))
    assert session["status"] == "ready_for_complete"
    assert session["line_items"][0]["item"]["title"] == "Wireless Headphones (Black)"
    t = totals(session)
    assert t["subtotal"] == 2 * 7999
    assert t["tax"] == int(2 * 7999 * 0.08)
    assert t["total"] == t["subtotal"] + t["tax"]
    assert session["ap2"]["merchant_authorization"]  # merchant signed it


@pytest.mark.parametrize("variant_id, quantity, error", [
    ("no_such_variant", 1, "unknown_item: no_such_variant"),
    ("tshirt_m", 0, "invalid_quantity: tshirt_m"),
    ("tshirt_m", -3, "invalid_quantity: tshirt_m"),
    ("laptop_16_512", 6, "insufficient_stock: laptop_16_512"),  # stock is 5
])
def test_checkout_rejects_bad_lines(client, variant_id, quantity, error):
    assert checkout(client, variant_id, quantity)["error"]["message"] == error


def test_checkout_rejects_unknown_item_even_next_to_a_valid_one(client):
    resp = mcp(client, "create_checkout", {"checkout": {"line_items": [
        {"item": {"id": "tshirt_m"}, "quantity": 1},
        {"item": {"id": "no_such_variant"}, "quantity": 1},
    ]}})
    assert resp["error"]["message"] == "unknown_item: no_such_variant"


def test_checkout_counts_stock_across_repeated_lines(client):
    # laptop_16_512 has stock 5: two lines of 3 must fail together
    resp = mcp(client, "create_checkout", {"checkout": {"line_items": [
        {"item": {"id": "laptop_16_512"}, "quantity": 3},
        {"item": {"id": "laptop_16_512"}, "quantity": 3},
    ]}})
    assert resp["error"]["message"] == "insufficient_stock: laptop_16_512"


def test_get_checkout(client):
    sid = result(checkout(client, "coffee_250g"))["id"]
    assert result(mcp(client, "get_checkout", {"id": sid}))["id"] == sid
    assert mcp(client, "get_checkout", {"id": "chk_nope"})["error"]["message"] == "Not found"


# ── Full purchase with the codelab's UCP client and AP2 handler ─────

async def _buy(app, variant_id, quantity):
    """Same steps as tools.complete_purchase, against the in-memory store."""
    ap2 = AP2Handler()
    ucp = UCPClient(platform_keys=[ap2.public_key])
    ucp.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))
    try:
        merchant = await ucp.discover(URL)
        session = await ucp.mcp_call(URL, "create_checkout", {"checkout": {
            "line_items": [{"item": {"id": variant_id}, "quantity": quantity}]}})
        checkout_jwt = ap2.verify_merchant_authorization(session, merchant["keys"])
        assert checkout_jwt, "merchant signature should verify"
        cm, pm = ap2.create_mandates(session, checkout_jwt, merchant["name"])
        complete_args = {"id": session["id"], "checkout": {
            "payment": {"instruments": [{
                "id": "instr_1", "handler_id": merchant["payment_handlers"][0],
                "type": "card", "selected": True,
                "credential": {"type": "ap2_payment_mandate", "token": pm}}]},
            "ap2": {"checkout_mandate": cm}}}
        done = await ucp.mcp_call(URL, "complete_checkout", complete_args)
        # Replay: send the exact same signed mandates a second time
        try:
            await ucp.mcp_call(URL, "complete_checkout", complete_args)
            replay_error = None
        except Exception as e:
            replay_error = str(e)
        stock = await ucp.mcp_call(URL, "lookup_catalog", {"catalog": {"ids": ["sneakers"]}})
        return done, replay_error, stock
    finally:
        await ucp.close()


def test_full_purchase_with_ap2_mandates_reduces_stock_once():
    done, replay_error, stock = asyncio.run(_buy(create_app(PORT), "sneakers_us9", 2))

    assert done["status"] == "completed"
    assert done["order"]["label"] == "Harbor Goods"
    assert done["order"]["items"] == [
        {"product": "Running Sneakers (US 9)", "variant_id": "sneakers_us9", "quantity": 2}]

    # Replaying the same mandates is rejected (checkout already paid), so stock is reduced once
    assert replay_error and "already_completed" in replay_error
    us9 = next(v for v in stock["products"][0]["variants"] if v["id"] == "sneakers_us9")
    assert us9["metadata"]["stock"] == 20 - 2

    # The shared catalog data is not changed: each store app has its own copy
    module_us9 = next(v for p in STORES[PORT]["products"] for v in p["variants"]
                      if v["id"] == "sneakers_us9")
    assert module_us9["stock"] == 20
