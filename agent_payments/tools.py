"""Agent tools: each one wraps a UCP or AP2 operation.

ADK sends each tool's name, parameters and docstring to Gemini as the tool
description, so the docstrings below are part of the agent's behavior.
"""

import json

from google.adk.tools import ToolContext

from . import store_log
from .ucp_client import UCPClient
from .ap2_handler import AP2Handler

# Initialize clients directly
_merchant_urls = ["http://localhost:8081", "http://localhost:8082"]
_ap2 = AP2Handler()
_ucp = UCPClient(platform_keys=[_ap2.public_key])


def _error(e: Exception) -> str:
    """Turn a store or lookup error into a JSON message the agent can read."""
    return json.dumps({"error": str(e)})


def _log(event: str, tool_context: ToolContext, merchant_url: str,
         checkout: dict, detail: str | None = None) -> None:
    """Record a checkout event for the session's buyer (see store_log.py).

    The buyer comes from the ADK session, never from a parameter Gemini fills.
    One variant per checkout, so the first line item describes the purchase.
    """
    line = checkout["line_items"][0]
    store_log.record(
        event,
        buyer_id=tool_context.user_id,
        merchant_url=merchant_url,
        checkout_id=checkout["id"],
        variant_id=line["item"]["id"],
        product=line["item"]["title"],
        quantity=line["quantity"],
        amount=next(t["amount"] for t in checkout["totals"] if t["type"] == "total"),
        detail=detail,
    )


async def discover_stores() -> str:
    """Discover the available online stores and what they support, via UCP.

    Call this first, before searching or buying. Stores are identified by
    their URL (merchant_url), which the other tools need.
    """
    stores = []
    for url in _merchant_urls:
        info = await _ucp.discover(url)
        stores.append(
            {
                "merchant_url": url,
                "capabilities": info["capabilities"],
                "payment_handlers": info["payment_handlers"],
            }
        )
    return json.dumps(stores, indent=2)


async def search_products(query: str = "") -> str:
    """Search for products across all discovered stores.

    Args:
        query: Words to match in product titles or categories, for example
            "headphones" or "clothing". Use "" to browse everything.

    Returns a list of products. For each product, every store that sells it is
    listed under "stores" with its own description and variants. A variant is
    the exact thing you buy (a color, size, storage option...), with its id,
    options, price in cents (1999 = $19.99) and stock.
    """
    all_products = {}
    for url in _ucp.merchants:
        result = await _ucp.mcp_call(
            url, "search_catalog", {"catalog": {"query": query}}
        )
        for product in result.get("products", []):
            pid = product["id"]
            if pid not in all_products:
                all_products[pid] = {
                    "id": pid,
                    "title": product["title"],
                    "categories": [
                        c["value"] for c in product.get("categories", [])
                    ],
                    "stores": {},
                }
            all_products[pid]["stores"][url] = {
                "description": product.get("description", {}).get("plain", ""),
                "variants": [
                    {
                        "id": v["id"],
                        "options": {
                            o["name"]: o["label"] for o in v.get("options", [])
                        },
                        "price": v["price"]["amount"],
                        "currency": v["price"]["currency"],
                        "stock": v.get("metadata", {}).get("stock", 0),
                    }
                    for v in product.get("variants", [])
                ],
            }
    return json.dumps(list(all_products.values()), indent=2)


async def get_product_detail(product_id: str, merchant_url: str) -> str:
    """Get full details of one product at one store.

    Args:
        product_id: The product id from search_products, for example "headphones".
        merchant_url: The store URL, for example "http://localhost:8081".
    """
    try:
        result = await _ucp.mcp_call(
            merchant_url, "lookup_catalog", {"catalog": {"ids": [product_id]}}
        )
    except Exception as e:
        return _error(e)
    return json.dumps(result, indent=2)


async def create_checkout(
    merchant_url: str, variant_id: str, tool_context: ToolContext, quantity: int = 1
) -> str:
    """Create a checkout for one product variant at one store.

    The store returns the line item, subtotal, tax and total (all in cents),
    signed by the store. Nothing is paid yet.

    Args:
        merchant_url: The store URL, for example "http://localhost:8081".
        variant_id: The exact variant to buy, for example "headphones_black".
            Use a variant id, not a product id.
        quantity: How many to buy. Must be the number the user asked for.
    """
    try:
        result = await _ucp.mcp_call(merchant_url, "create_checkout", {
            "checkout": {
                "line_items": [
                    {"item": {"id": variant_id}, "quantity": quantity}
                ],
                "context": {"address_country": "US", "currency": "USD"},
            }
        })
    except Exception as e:
        return _error(e)  # no checkout was created, so nothing is logged
    _log("checkout_created", tool_context, merchant_url, result)
    return json.dumps(result, indent=2)


async def complete_purchase(
    checkout_id: str, merchant_url: str, tool_context: ToolContext
) -> str:
    """Complete purchase with AP2 payment authorization."""
    merchant = _ucp.merchants[merchant_url]

    # 1. Get the checkout and verify the merchant's signature on it
    checkout = await _ucp.mcp_call(
        merchant_url, "get_checkout", {"id": checkout_id}
    )
    checkout_jwt = _ap2.verify_merchant_authorization(checkout, merchant["keys"])
    if not checkout_jwt:
        error = "Merchant signature is missing or invalid"
        _log("failed", tool_context, merchant_url, checkout, detail=error)
        return json.dumps({"error": error})

    # 2. Create and sign the CheckoutMandate and PaymentMandate
    # In production, this step asks the user to approve on a trusted device
    # (biometric or device auth). In this demo, the agent signs with a local key.
    checkout_mandate, payment_mandate = _ap2.create_mandates(
        checkout, checkout_jwt, merchant["name"]
    )

    # 3. Send both mandates to the merchant to complete the purchase
    try:
        result = await _ucp.mcp_call(merchant_url, "complete_checkout", {
            "id": checkout_id,
            "checkout": {
                "payment": {
                    "instruments": [{
                        "id": "instr_1",
                        "handler_id": merchant["payment_handlers"][0],
                        "type": "card",
                        "selected": True,
                        "credential": {
                            "type": "ap2_payment_mandate",
                            "token": payment_mandate,
                        },
                    }],
                },
                "ap2": {"checkout_mandate": checkout_mandate},
            },
        })
    except Exception as e:
        # Log the failure, then raise it as before: nothing is hidden
        _log("failed", tool_context, merchant_url, checkout, detail=str(e))
        raise
    _log("completed", tool_context, merchant_url, result)
    return json.dumps(result, indent=2)