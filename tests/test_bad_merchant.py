"""Bad merchant modes (agent_payments/merchants.py): what AP2 catches and what not.

Each test runs one cheating store next to an honest one, in memory, and buys
through the real agent tools (no Gemini), with the fraud check run first, as the
agent does since step 5 (fraud API in memory, see conftest.fraud_api).
"""

import argparse
import asyncio
import json
from types import SimpleNamespace

import pytest
from store_fixtures import in_memory_stores

from agent_payments import merchants, store_log, tools
from agent_payments.merchants import create_app

HARBOR = "http://localhost:8081"   # honest in every test
LANTERN = "http://localhost:8082"  # cheats in the given mode
SIGNATURE_ERROR = tools.SIGNATURE_ERROR

pytestmark = pytest.mark.usefixtures("fraud_api")


def buyer():
    """Stand-in for ADK's ToolContext: one buyer, one fresh session state."""
    return SimpleNamespace(user_id="buyer_a", state={})


def buy(bad_mode, merchant_url=LANTERN, variant_id="headphones_black", quantity=1):
    """Create a checkout, fraud-check it and try to pay it.

    Returns (checkout, result, stock after); the check's reply is in result["check"].
    """
    async def main():
        apps = {8081: create_app(8081), 8082: create_app(8082, bad_mode=bad_mode)}
        ctx = buyer()
        async with in_memory_stores(apps):
            await tools.discover_stores()
            checkout = json.loads(
                await tools.create_checkout(merchant_url, [{"variant_id": variant_id, "quantity": quantity}], ctx))
            check = json.loads(await tools.check_fraud_risk(checkout["id"], merchant_url, ctx))
            try:
                result = json.loads(
                    await tools.complete_purchase(checkout["id"], merchant_url, ctx))
            except Exception as e:  # the store refused the payment
                result = {"error": str(e)}
            result["check"] = check
            stock = json.loads(await tools.search_products("headphones"))
            return checkout, result, stock
    return asyncio.run(main())


def total(checkout):
    return next(t["amount"] for t in checkout["totals"] if t["type"] == "total")


def stock_of(products, merchant_url, variant_id):
    variants = products[0]["stores"][merchant_url]["variants"]
    return next(v["stock"] for v in variants if v["id"] == variant_id)


# ── Caught by AP2: the agent refuses before signing anything ─────

def test_ap2_rejects_the_bad_merchant():
    checkout, result, stock = buy("bad_signature")
    assert result["check"]["fraud_check"] == "done"      # the total is honest, only the signature is bad
    assert result["error"] == SIGNATURE_ERROR
    assert result["paid"] is False
    assert "do not retry" in result["next_step"].lower()
    assert "order" not in result
    assert stock_of(stock, LANTERN, "headphones_black") == 15  # nothing was sold
    events = store_log.history("buyer_a", float("inf"))
    assert [e["event"] for e in events] == ["checkout_created", "failed"]
    assert events[-1]["detail"] == SIGNATURE_ERROR


def test_bad_signature_shows_up_already_at_checkout():
    # The checkout itself carries a signature the published key cannot verify
    async def main():
        apps = {8081: create_app(8081), 8082: create_app(8082, bad_mode="bad_signature")}
        async with in_memory_stores(apps) as ucp:
            await tools.discover_stores()
            checkout = json.loads(
                await tools.create_checkout(LANTERN, [{"variant_id": "headphones_black", "quantity": 1}], buyer()))
            return tools._ap2.verify_merchant_authorization(
                checkout, ucp.merchants[LANTERN]["keys"])
    assert asyncio.run(main()) is None


def test_honest_store_still_works_next_to_a_bad_one():
    checkout, result, stock = buy("bad_signature", merchant_url=HARBOR)
    assert result["status"] == "completed"
    assert total(result) == total(checkout)
    assert stock_of(stock, HARBOR, "headphones_black") == 40 - 1


# ── After an AP2 failure the store is blocked for the session (enforced in code) ─────

def test_store_that_failed_ap2_is_blocked_for_the_session():
    async def main():
        apps = {8081: create_app(8081), 8082: create_app(8082, bad_mode="bad_signature")}
        ctx = buyer()
        async with in_memory_stores(apps):
            await tools.discover_stores()
            first = json.loads(await tools.create_checkout(LANTERN, [{"variant_id": "headphones_black", "quantity": 1}], ctx))
            await tools.check_fraud_risk(first["id"], LANTERN, ctx)
            failed = json.loads(await tools.complete_purchase(first["id"], LANTERN, ctx))
            # What Gemini did in the e2e run: a new checkout at the same store, pay again
            retry = json.loads(await tools.create_checkout(LANTERN, [{"variant_id": "headphones_black", "quantity": 1}], ctx))
            repay = json.loads(await tools.complete_purchase(first["id"], LANTERN, ctx))
            honest = json.loads(await tools.create_checkout(HARBOR, [{"variant_id": "headphones_black", "quantity": 1}], ctx))
            return ctx, failed, retry, repay, honest
    ctx, failed, retry, repay, honest = asyncio.run(main())
    assert failed["error"] == SIGNATURE_ERROR
    assert ctx.state[tools.BLOCKED_KEY] == [LANTERN]
    for refused in (retry, repay):
        assert "blocked" in refused["error"] and refused["paid"] is False
        assert "id" not in refused  # no checkout was created
    assert honest["status"] == "ready_for_complete"  # the other store still works
    events = [(e["event"], e["merchant_url"]) for e in store_log.history("buyer_a", float("inf"))]
    assert events == [("checkout_created", LANTERN), ("failed", LANTERN),
                      ("checkout_created", HARBOR)]  # refused attempts are not logged


def test_block_does_not_carry_over_to_a_new_session():
    """Documents the scope: the block lives in one session's state only."""
    async def main():
        apps = {8081: create_app(8081), 8082: create_app(8082, bad_mode="bad_signature")}
        async with in_memory_stores(apps):
            await tools.discover_stores()
            old = buyer()
            co = json.loads(await tools.create_checkout(LANTERN, [{"variant_id": "headphones_black", "quantity": 1}], old))
            await tools.check_fraud_risk(co["id"], LANTERN, old)
            await tools.complete_purchase(co["id"], LANTERN, old)
            return json.loads(await tools.create_checkout(LANTERN, [{"variant_id": "headphones_black", "quantity": 1}], buyer()))
    assert "error" not in asyncio.run(main())


# ── Price changed after the user saw it: refused at the fraud check ─────
# tampered_price: the store shows a higher total with the old signature.
# resigned_price: the store really changes the deal and signs it again, which
# AP2 alone cannot see. Both totals differ from the one logged when the checkout
# was created (what the user saw), so check_fraud_risk refuses, no check record
# is saved, and complete_purchase is refused by the guard before any signing.

@pytest.mark.parametrize("bad_mode", ["tampered_price", "resigned_price"])
def test_changed_price_is_refused_before_paying(bad_mode):
    checkout, result, stock = buy(bad_mode)
    assert result["check"]["fraud_check"] == "refused"
    assert "total changed" in result["check"]["problem"]
    assert result["fraud_check"] == "missing" and result["paid"] is False
    assert stock_of(stock, LANTERN, "headphones_black") == 15   # nothing was sold
    events = store_log.history("buyer_a", float("inf"))
    assert [e["event"] for e in events] == ["checkout_created"]  # never reached payment


# ── Switching modes ─────────────────────────────────────

def test_default_store_is_honest():
    checkout, result, _ = buy(None)
    assert result["status"] == "completed"
    assert total(result) == total(checkout)


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="unknown bad_mode"):
        create_app(8082, bad_mode="bad_signatur")


def test_bad_flag_parsing():
    assert merchants._parse_bad(None) == {}
    assert merchants._parse_bad(["8082:bad_signature", "8081:tampered_price"]) == {
        8082: "bad_signature", 8081: "tampered_price"}
    for value in ["9999:bad_signature", "8082:bad_signatur", "8082", "abc:bad_signature"]:
        with pytest.raises(argparse.ArgumentTypeError):
            merchants._parse_bad([value])
