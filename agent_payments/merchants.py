"""Mock UCP merchant servers: two e-commerce stores selling products with variants."""

import copy
import json
import time
import uuid
import multiprocessing
from collections import Counter
from datetime import datetime, timezone, timedelta

import uvicorn
from fastapi import FastAPI
from jwcrypto.jwk import JWK
from jwcrypto.jws import JWS
from ap2.sdk.mandate import MandateClient
from ap2.sdk.utils import compute_sha256_b64url
from ap2.sdk.generated.checkout_mandate import CheckoutMandate
from ap2.sdk.generated.payment_mandate import PaymentMandate
from ucp_sdk.models.schemas.common.payment_ap2_mandate import Checkout
from ucp_sdk.models.schemas.profile import BusinessSchema
from ucp_sdk.models.schemas.shopping.catalog_lookup import LookupResponse
from ucp_sdk.models.schemas.shopping.catalog_search import SearchResponse

UCP_VERSION = "2026-08-25"
UCP_SPEC = f"https://ucp.dev/{UCP_VERSION}"

# ── Store catalog ───────────────────────────────────────────
# Plain data. Prices are in cents (USD), like the codelab. Most items sit in the
# $10 to $300 range where IEEE-CIS has the most data; a few expensive items and
# gift cards cover the "large purchase" and bulk-purchase scenarios.
# Store names and products are made up; no real brands.

STORES = {
    8081: {
        "name": "Harbor Goods",
        "products": [
            {
                "id": "headphones",
                "title": "Wireless Headphones",
                "categories": ["Electronics", "Audio"],
                "description": "Over-ear, noise cancelling, 30 hour battery.",
                "variants": [
                    {"id": "headphones_black", "options": {"color": "Black"}, "price": 7999, "stock": 40},
                    {"id": "headphones_white", "options": {"color": "White"}, "price": 7999, "stock": 25},
                ],
            },
            {
                "id": "tshirt",
                "title": "Basic Cotton T-Shirt",
                "categories": ["Clothing"],
                "description": "Plain crew-neck t-shirt, 100% cotton.",
                "variants": [
                    {"id": "tshirt_s", "options": {"size": "S"}, "price": 1999, "stock": 60},
                    {"id": "tshirt_m", "options": {"size": "M"}, "price": 1999, "stock": 80},
                    {"id": "tshirt_l", "options": {"size": "L"}, "price": 1999, "stock": 80},
                    {"id": "tshirt_xl", "options": {"size": "XL"}, "price": 1999, "stock": 40},
                ],
            },
            {
                "id": "sneakers",
                "title": "Running Sneakers",
                "categories": ["Clothing", "Sports"],
                "description": "Lightweight running shoes with cushioned sole.",
                "variants": [
                    {"id": "sneakers_us7", "options": {"size": "US 7"}, "price": 8999, "stock": 12},
                    {"id": "sneakers_us8", "options": {"size": "US 8"}, "price": 8999, "stock": 20},
                    {"id": "sneakers_us9", "options": {"size": "US 9"}, "price": 8999, "stock": 20},
                    {"id": "sneakers_us10", "options": {"size": "US 10"}, "price": 8999, "stock": 10},
                ],
            },
            {
                "id": "phone_case",
                "title": "Phone Case",
                "categories": ["Electronics", "Accessories"],
                "description": "Slim shock-absorbing case.",
                "variants": [
                    {"id": "phone_case_clear", "options": {"color": "Clear"}, "price": 1299, "stock": 200},
                    {"id": "phone_case_black", "options": {"color": "Black"}, "price": 1299, "stock": 150},
                ],
            },
            {
                "id": "laptop",
                "title": "13-inch Laptop",
                "categories": ["Electronics", "Computers"],
                "description": "Thin and light laptop for everyday work.",
                "variants": [
                    {"id": "laptop_8_256", "options": {"memory": "8 GB", "storage": "256 GB"}, "price": 99900, "stock": 10},
                    {"id": "laptop_16_512", "options": {"memory": "16 GB", "storage": "512 GB"}, "price": 129900, "stock": 5},
                ],
            },
            {
                "id": "gift_card",
                "title": "Digital Gift Card",
                "categories": ["Gift Cards"],
                "description": "Delivered by email, usable in store and online.",
                "variants": [
                    {"id": "gift_card_25", "options": {"value": "$25"}, "price": 2500, "stock": 1000},
                    {"id": "gift_card_100", "options": {"value": "$100"}, "price": 10000, "stock": 1000},
                    {"id": "gift_card_500", "options": {"value": "$500"}, "price": 50000, "stock": 1000},
                ],
            },
            {
                "id": "coffee",
                "title": "Whole Bean Coffee",
                "categories": ["Food"],
                "description": "Medium roast, single origin.",
                "variants": [
                    {"id": "coffee_250g", "options": {"weight": "250 g"}, "price": 1499, "stock": 50},
                    {"id": "coffee_1kg", "options": {"weight": "1 kg"}, "price": 4499, "stock": 20},
                ],
            },
            {
                "id": "water_bottle",
                "title": "Insulated Water Bottle",
                "categories": ["Sports", "Home"],
                "description": "Keeps drinks cold for 24 hours, 750 ml.",
                "variants": [
                    {"id": "water_bottle_blue", "options": {"color": "Blue"}, "price": 2499, "stock": 45},
                    {"id": "water_bottle_green", "options": {"color": "Green"}, "price": 2499, "stock": 30},
                ],
            },
        ],
    },
    8082: {
        "name": "Lantern Market",
        "products": [
            {
                "id": "headphones",
                "title": "Wireless Headphones",
                "categories": ["Electronics", "Audio"],
                "description": "Over-ear, noise cancelling, 30 hour battery.",
                "variants": [
                    {"id": "headphones_black", "options": {"color": "Black"}, "price": 7499, "stock": 15},
                ],
            },
            {
                "id": "smartphone",
                "title": "Smartphone",
                "categories": ["Electronics", "Phones"],
                "description": "6.1-inch screen, dual camera, unlocked.",
                "variants": [
                    {"id": "smartphone_128", "options": {"storage": "128 GB"}, "price": 69900, "stock": 20},
                    {"id": "smartphone_256", "options": {"storage": "256 GB"}, "price": 79900, "stock": 12},
                ],
            },
            {
                "id": "gift_card",
                "title": "Digital Gift Card",
                "categories": ["Gift Cards"],
                "description": "Delivered by email, usable in store and online.",
                "variants": [
                    {"id": "gift_card_25", "options": {"value": "$25"}, "price": 2500, "stock": 1000},
                    {"id": "gift_card_100", "options": {"value": "$100"}, "price": 10000, "stock": 1000},
                    {"id": "gift_card_500", "options": {"value": "$500"}, "price": 50000, "stock": 1000},
                ],
            },
            {
                "id": "backpack",
                "title": "Everyday Backpack",
                "categories": ["Accessories"],
                "description": "20 litre backpack with padded laptop sleeve.",
                "variants": [
                    {"id": "backpack_grey", "options": {"color": "Grey"}, "price": 5999, "stock": 30},
                    {"id": "backpack_navy", "options": {"color": "Navy"}, "price": 5999, "stock": 25},
                ],
            },
            {
                "id": "desk_lamp",
                "title": "LED Desk Lamp",
                "categories": ["Home"],
                "description": "Adjustable arm, three brightness levels.",
                "variants": [
                    {"id": "desk_lamp_white", "options": {"color": "White"}, "price": 3499, "stock": 35},
                ],
            },
            {
                "id": "usb_cable",
                "title": "USB-C Charging Cable",
                "categories": ["Electronics", "Accessories"],
                "description": "Braided cable, fast charging.",
                "variants": [
                    {"id": "usb_cable_1m", "options": {"length": "1 m"}, "price": 599, "stock": 300},
                    {"id": "usb_cable_2m", "options": {"length": "2 m"}, "price": 899, "stock": 200},
                ],
            },
            {
                "id": "coffee",
                "title": "Whole Bean Coffee",
                "categories": ["Food"],
                "description": "Medium roast, single origin.",
                "variants": [
                    {"id": "coffee_250g", "options": {"weight": "250 g"}, "price": 1599, "stock": 40},
                ],
            },
        ],
    },
}


def create_app(port):
    # Each app gets its own copy, so stock changes stay inside this store
    # (and tests that create several apps do not affect each other).
    store = copy.deepcopy(STORES[port])
    app = FastAPI()
    sessions = {}
    checkout_jwts = {}  # checkout id -> merchant-signed checkout JWT
    # The merchant's signing key. Its public half is published in the profile.
    key = JWK.generate(kty="EC", crv="P-256", kid=f"merchant-{port}")

    def _capability(name, path, schema, **extra):
        return {name: [{
            "version": UCP_VERSION,
            "spec": f"{UCP_SPEC}/specification/{path}",
            "schema": f"{UCP_SPEC}/schemas/{schema}",
            **extra,
        }]}

    payment_handlers = {
        "com.example.card": [
            {"id": f"card_{port}", "version": UCP_VERSION,
             "available_instruments": [{"type": "card"}], "config": {}}
        ]
    }

    # ── UCP Discovery endpoint ──────────────────────────────
    @app.get("/.well-known/ucp")
    def discovery():
        profile = {
            "ucp": {
                "version": UCP_VERSION,
                "services": {
                    "dev.ucp.shopping": [
                        {"version": UCP_VERSION,
                         "spec": f"{UCP_SPEC}/specification/overview",
                         "transport": "mcp",
                         "schema": f"{UCP_SPEC}/services/shopping/mcp.openrpc.json",
                         "endpoint": f"http://localhost:{port}/mcp"}
                    ]
                },
                "capabilities": {
                    **_capability("dev.ucp.shopping.catalog.search",
                                  "shopping/catalog/search", "shopping/catalog_search.json"),
                    **_capability("dev.ucp.shopping.catalog.lookup",
                                  "shopping/catalog/lookup", "shopping/catalog_lookup.json"),
                    **_capability("dev.ucp.shopping.checkout",
                                  "shopping/checkout", "shopping/checkout.json"),
                    **_capability("dev.ucp.common.payment.ap2_mandate",
                                  "payment/extensions/ap2-mandates",
                                  "common/payment_ap2_mandate.json",
                                  extends="dev.ucp.shopping.checkout",
                                  config={"vp_formats_supported": {"dc+sd-jwt": {}}}),
                },
                "payment_handlers": payment_handlers,
            },
            "keys": [json.loads(key.export_public())],
        }
        # Check the profile against the UCP SDK models before returning it
        BusinessSchema.model_validate(profile)
        return profile

    # ── MCP JSON-RPC endpoint ───────────────────────────────
    @app.post("/mcp")
    def mcp(body: dict):
        tool = body["params"]["name"]
        args = body["params"].get("arguments", {})
        rid = body.get("id", "1")

        if tool == "search_catalog":
            q = args.get("catalog", {}).get("query", "").lower()
            # Matches title or category only. Descriptions are not searched
            # (step 7 inserts attack texts into them).
            hits = [p for p in store["products"]
                    if not q or q in p["title"].lower()
                    or any(q in c.lower() for c in p["categories"])]
            result = {"ucp": _ucp_meta("dev.ucp.shopping.catalog.search"),
                      "products": [_product(p) for p in hits]}
            return _ok(rid, SearchResponse, result)

        if tool == "lookup_catalog":
            ids = args.get("catalog", {}).get("ids", [])
            products = [p for p in store["products"] if p["id"] in ids]
            if not products:
                return _err(rid, "Not found")
            result = {"ucp": _ucp_meta("dev.ucp.shopping.catalog.lookup"),
                      "products": [_product(p, lookup=True) for p in products]}
            return _ok(rid, LookupResponse, result)

        if tool == "create_checkout":
            co = args.get("checkout", {})
            sid = f"chk_{uuid.uuid4().hex[:12]}"
            line_items = co.get("line_items", [])
            if not line_items:
                return _err(rid, "No items in checkout")
            # Validate every line first: an unknown item or bad quantity fails
            # the whole checkout instead of being silently skipped.
            requested = Counter()
            for li in line_items:
                vid = li["item"]["id"]
                qty = li.get("quantity", 1)
                if not _find_variant(vid):
                    return _err(rid, f"unknown_item: {vid}")
                if not isinstance(qty, int) or qty < 1:
                    return _err(rid, f"invalid_quantity: {vid}")
                requested[vid] += qty
            for vid, qty in requested.items():
                if qty > _find_variant(vid)["stock"]:
                    return _err(rid, f"insufficient_stock: {vid}")
            items, subtotal = [], 0
            for li in line_items:
                variant = _find_variant(li["item"]["id"])
                product = _find_product(variant["id"])
                qty = li.get("quantity", 1)
                amt = variant["price"] * qty
                subtotal += amt
                items.append({
                    "id": f"li_{uuid.uuid4().hex[:8]}",
                    "item": {
                        "id": variant["id"],
                        "title": f"{product['title']} ({_label(variant)})",
                        "price": variant["price"],
                    },
                    "quantity": qty,
                    "totals": [{"type": "subtotal", "amount": amt},
                               {"type": "total", "amount": amt}],
                })
            tax = int(subtotal * 0.08)
            total = subtotal + tax
            session = {
                "ucp": {
                    **_ucp_meta("dev.ucp.shopping.checkout",
                                "dev.ucp.common.payment.ap2_mandate"),
                    "payment_handlers": payment_handlers,
                },
                "id": sid,
                "status": "ready_for_complete",
                "currency": "USD",
                "line_items": items,
                "totals": [
                    {"type": "subtotal", "display_text": "Subtotal", "amount": subtotal},
                    {"type": "tax", "display_text": "Tax", "amount": tax},
                    {"type": "total", "display_text": "Total", "amount": total},
                ],
                "links": [{"type": "terms_of_service",
                           "url": f"http://localhost:{port}/terms"}],
                "expires_at": (
                    datetime.now(timezone.utc) + timedelta(minutes=10)
                ).isoformat(),
            }
            _sign(session)
            sessions[sid] = session
            return _ok(rid, Checkout, session)

        if tool == "get_checkout":
            session = sessions.get(args.get("id"))
            if not session:
                return _err(rid, "Not found")
            return _ok(rid, Checkout, session)

        if tool == "complete_checkout":
            sid = args.get("id")
            session = sessions.get(sid)
            if not session:
                return _err(rid, "Not found")
            # A checkout can be paid once. Without this, freshly signed mandates
            # for an already completed checkout pass every check below and
            # create a second order (double charge, stock reduced twice).
            if session["status"] == "completed":
                return _err(rid, "already_completed")
            co = args.get("checkout", {})
            checkout_mandate = co.get("ap2", {}).get("checkout_mandate")
            instruments = co.get("payment", {}).get("instruments", [])
            if not checkout_mandate or not instruments:
                return _err(rid, "mandate_required")
            payment_mandate = instruments[0]["credential"]["token"]

            # Mock shortcut: a real merchant fetches the platform's keys
            # from its profile URL (meta["ucp-agent"]["profile"])
            platform_key = JWK(**args["meta"]["ucp-agent"]["keys"][0])
            try:
                cm = MandateClient().verify(
                    checkout_mandate, platform_key, payload_type=CheckoutMandate
                ).mandate_payload
                pm = MandateClient().verify(
                    payment_mandate, platform_key, payload_type=PaymentMandate
                ).mandate_payload
            except Exception as e:
                return _err(rid, f"mandate_invalid_signature: {e}")

            # The mandates must point at the exact checkout this merchant signed
            expected_hash = compute_sha256_b64url(checkout_jwts[sid])
            total = next(t["amount"] for t in session["totals"] if t["type"] == "total")
            if (cm.checkout_jwt != checkout_jwts[sid]
                    or cm.checkout_hash != expected_hash
                    or pm.transaction_id != expected_hash
                    or pm.payment_amount.amount != total):
                return _err(rid, "mandate_scope_mismatch")

            # Stock may have changed since the checkout was created: check again,
            # and only reduce it once everything has passed.
            requested = Counter()
            for li in session["line_items"]:
                requested[li["item"]["id"]] += li["quantity"]
            for vid, qty in requested.items():
                if qty > _find_variant(vid)["stock"]:
                    return _err(rid, f"insufficient_stock: {vid}")
            for vid, qty in requested.items():
                _find_variant(vid)["stock"] -= qty

            order_id = f"ord_{uuid.uuid4().hex[:8]}"
            session["status"] = "completed"
            session["order"] = {
                "id": order_id,
                "label": store["name"],
                "permalink_url": f"http://localhost:{port}/orders/{order_id}",
                "items": [
                    {
                        "product": li["item"]["title"],
                        "variant_id": li["item"]["id"],
                        "quantity": li["quantity"],
                    }
                    for li in session["line_items"]
                ],
            }
            _sign(session)
            return _ok(rid, Checkout, session)

        return _err(rid, f"Unknown tool: {tool}")

    def _sign(session):
        """Add the merchant's signature (a detached JWS) to the checkout."""
        payload = {k: v for k, v in session.items() if k != "ap2"}
        canonical = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        jws = JWS(canonical.encode())
        jws.add_signature(key, alg="ES256",
                          protected=json.dumps({"alg": "ES256", "kid": key.kid}))
        checkout_jwt = jws.serialize(compact=True)
        header, _, sig = checkout_jwt.split(".")
        session["ap2"] = {"merchant_authorization": f"{header}..{sig}"}
        checkout_jwts[session["id"]] = checkout_jwt

    def _ucp_meta(*capabilities):
        return {"version": UCP_VERSION,
                "capabilities": {c: [{"version": UCP_VERSION}] for c in capabilities}}

    def _ok(rid, model, result):
        # Check the response against the UCP SDK models before returning it
        model.model_validate(result)
        return {"jsonrpc": "2.0", "id": rid, "result": {
            "structuredContent": result,
            "content": [{"type": "text", "text": json.dumps(result)}],
        }}

    def _err(rid, msg):
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": msg}}

    def _label(variant):
        """Readable variant name from its options, e.g. 'Black' or '8 GB, 256 GB'."""
        return ", ".join(variant["options"].values())

    def _product(product, lookup=False):
        prices = [v["price"] for v in product["variants"]]
        return {
            "id": product["id"],
            "title": product["title"],
            "description": {"plain": product["description"]},
            "categories": [{"value": c, "taxonomy": "merchant"} for c in product["categories"]],
            "price_range": {
                "min": {"amount": min(prices), "currency": "USD"},
                "max": {"amount": max(prices), "currency": "USD"},
            },
            "variants": [
                {
                    "id": v["id"],
                    "title": _label(v),
                    "description": {"plain": f"{product['title']}, {_label(v)}"},
                    "options": [
                        {"name": name, "label": label}
                        for name, label in v["options"].items()
                    ],
                    "price": {"amount": v["price"], "currency": "USD"},
                    "availability": {"available": v["stock"] > 0},
                    "metadata": {"stock": v["stock"]},
                    **({"inputs": [{"id": product["id"], "match": "featured"}]} if lookup else {}),
                }
                for v in product["variants"]
            ],
        }

    def _find_variant(vid):
        return next(
            (v for p in store["products"] for v in p["variants"] if v["id"] == vid),
            None,
        )

    def _find_product(vid):
        return next(
            (p for p in store["products"] for v in p["variants"] if v["id"] == vid),
            None,
        )

    return app


def _run(port):
    uvicorn.run(create_app(port), host="0.0.0.0", port=port, log_level="warning")


if __name__ == "__main__":
    for port in STORES:
        multiprocessing.Process(target=_run, args=(port,), daemon=True).start()
    names = ", ".join(f"{s['name']} (:{p})" for p, s in STORES.items())
    print(f"Merchants running: {names}")
    print("Press Ctrl+C to stop")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass