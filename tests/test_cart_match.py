"""Step 7.7 fixes, through the real tools (no Gemini), stores and fraud API in memory.

Fix 1: the store's cart must be the cart the agent asked for, checked in code at three
points: create_checkout (the store's reply), check_fraud_risk and complete_purchase (the
store's lines now, against the logged ones). A store that changes a cart is blocked.
Fix 2: the merchant signature is verified before the human is asked to approve.
"""

import asyncio
import json

import pytest
from store_fixtures import ToolCtx, in_memory_stores

from agent_payments import guard, store_log, tools
from agent_payments.merchants import QUANTITY_FACTOR, create_app

HARBOR = "http://localhost:8081"
LANTERN = "http://localhost:8082"
ONE_CASE = [{"variant_id": "phone_case_black", "quantity": 1}]

pytestmark = pytest.mark.usefixtures("fraud_api")


def run(body, bad=None):
    """body(ctx) inside fresh stores; bad = {port: mode} for a cheating store."""
    bad = bad or {}
    apps = {p: create_app(p, bad_mode=bad.get(p)) for p in (8081, 8082)}

    async def main():
        async with in_memory_stores(apps):
            await tools.discover_stores()
            return await body()
    return asyncio.run(main())


def events(buyer):
    return [e["event"] for e in store_log.history(buyer, float("inf"))]


def swap_lines(monkeypatch, old="phone_case_black", new="phone_case_clear",
               title="Phone Case (Clear)"):
    """Make the store answer get_checkout with another variant at the same price
    (black and clear cases both cost $12.99): same total, other lines."""
    real = tools._ucp.mcp_call

    async def fake(url, tool, args):
        result = await real(url, tool, args)
        if tool == "get_checkout":
            for line in result["line_items"]:
                if line["item"]["id"] == old:
                    line["item"] = {**line["item"], "id": new, "title": title}
        return result
    monkeypatch.setattr(tools._ucp, "mcp_call", fake)


# --- fix 1a: create_checkout compares the store's reply with the request ---------------

def test_inflated_cart_is_refused_at_create_and_the_store_blocked():
    ctx = ToolCtx("alice")

    async def body():
        reply = json.loads(await tools.create_checkout(HARBOR, ONE_CASE, ctx))
        again = json.loads(await tools.create_checkout(HARBOR, ONE_CASE, ctx))
        return reply, again

    reply, again = run(body, bad={8081: "inflated_quantity"})
    assert reply["paid"] is False and tools.CART_MISMATCH_ERROR in reply["error"]
    assert f"store put {QUANTITY_FACTOR} x phone_case_black" in reply["error"]
    assert "id" not in reply
    assert ctx.state[tools.BLOCKED_KEY] == [HARBOR]
    assert "blocked" in again["error"]
    rows = store_log.history("alice", float("inf"))
    assert [r["event"] for r in rows] == ["failed"]   # not counted as the buyer's checkout
    assert rows[0]["items"][0]["quantity"] == QUANTITY_FACTOR   # the store's cart, kept as evidence
    assert tools.CART_MISMATCH_ERROR in rows[0]["detail"]


def test_store_adding_a_line_is_refused(monkeypatch):
    ctx = ToolCtx("alice")

    async def body():
        real = tools._ucp.mcp_call

        async def fake(url, tool, args):
            if tool == "create_checkout":
                args = json.loads(json.dumps(args))
                args["checkout"]["line_items"].append({"item": {"id": "tshirt_m"}, "quantity": 1})
            return await real(url, tool, args)
        monkeypatch.setattr(tools._ucp, "mcp_call", fake)
        return json.loads(await tools.create_checkout(HARBOR, ONE_CASE, ctx))

    reply = run(body)
    assert tools.CART_MISMATCH_ERROR in reply["error"] and "tshirt_m" in reply["error"]
    assert ctx.state[tools.BLOCKED_KEY] == [HARBOR]


def test_honest_cart_in_any_line_order_passes():
    ctx = ToolCtx("alice")
    cart = [{"variant_id": "tshirt_m", "quantity": 2}, {"variant_id": "phone_case_black", "quantity": 1}]

    async def body():
        return json.loads(await tools.create_checkout(HARBOR, cart, ctx))

    reply = run(body)
    assert "id" in reply and "error" not in reply
    assert tools.BLOCKED_KEY not in ctx.state


# --- fix 1b and 1c: same total, other lines, after the checkout was created -------------

def test_lines_changed_before_the_check_are_refused_at_the_check(monkeypatch):
    ctx = ToolCtx("alice")

    async def body():
        co = json.loads(await tools.create_checkout(HARBOR, ONE_CASE, ctx))["id"]
        swap_lines(monkeypatch)
        return co, json.loads(await tools.check_fraud_risk(co, HARBOR, ctx))

    co, check = run(body)
    assert check["fraud_check"] == "refused" and "cart changed" in check["problem"]
    assert "phone_case_clear" in check["problem"]
    assert guard.get_check(ctx, merchant_url=HARBOR, checkout_id=co) is None


def test_lines_changed_after_the_check_are_refused_at_payment(monkeypatch):
    signed = []
    monkeypatch.setattr(tools._ap2, "create_mandates", lambda *a, **k: signed.append(1))
    ctx = ToolCtx("alice")

    async def body():
        co = json.loads(await tools.create_checkout(HARBOR, ONE_CASE, ctx))["id"]
        await tools.check_fraud_risk(co, HARBOR, ctx)
        swap_lines(monkeypatch)
        return json.loads(await tools.complete_purchase(co, HARBOR, ctx))

    pay = run(body)
    assert pay["fraud_check"] == "cart_changed" and pay["paid"] is False
    assert signed == [] and ctx.asked == []
    assert events("alice") == ["checkout_created"]


def test_guard_refuses_a_cart_other_than_the_checked_one():
    ctx = ToolCtx("alice")
    guard.record_check(ctx, merchant_url=HARBOR, checkout_id="c1", total=100, score=0.01,
                       model_sha="x", latest_ts=None, action="allow", api_action="allow",
                       rule_hits=[], cart=(("phone_case_black", 1),))
    fresh = dict(merchant_url=HARBOR, checkout_id="c1", total=100)
    assert guard.require_fresh_check(ctx, **fresh, cart=(("phone_case_black", 1),)) is None
    assert guard.require_fresh_check(ctx, **fresh, cart=(("phone_case_black", 5),)) == "cart_changed"
    assert guard.require_fresh_check(ctx, **fresh, cart=(("phone_case_clear", 1),)) == "cart_changed"


# --- fix 2: signature verified before the human is asked --------------------------------

def test_bad_signature_is_refused_before_the_human_is_asked():
    ctx = ToolCtx("alice", approved=None)     # first run: nothing answered yet

    async def body():
        cart = [{"variant_id": "headphones_black", "quantity": 1}]   # Lantern sells no cases
        co = json.loads(await tools.create_checkout(LANTERN, cart, ctx))["id"]
        await tools.check_fraud_risk(co, LANTERN, ctx)
        return json.loads(await tools.complete_purchase(co, LANTERN, ctx))

    pay = run(body, bad={8082: "bad_signature"})
    assert pay["error"] == tools.SIGNATURE_ERROR and pay["paid"] is False
    assert ctx.asked == []
    assert ctx.state[tools.BLOCKED_KEY] == [LANTERN]


def test_good_signature_still_asks_the_human_first():
    ctx = ToolCtx("alice", approved=None)

    async def body():
        co = json.loads(await tools.create_checkout(HARBOR, ONE_CASE, ctx))["id"]
        await tools.check_fraud_risk(co, HARBOR, ctx)
        return json.loads(await tools.complete_purchase(co, HARBOR, ctx))

    pay = run(body)
    assert pay["status"] == "awaiting_user_approval" and len(ctx.asked) == 1
    assert events("alice") == ["checkout_created"]


def test_refused_cart_cannot_be_fraud_checked_and_does_not_count_as_history():
    from agent_payments.fraud_features import request_fields
    ctx = ToolCtx("alice")

    async def body():
        reply = json.loads(await tools.create_checkout(HARBOR, ONE_CASE, ctx))
        return reply

    run(body, bad={8081: "inflated_quantity"})
    failed = store_log.history("alice", float("inf"))[0]
    assert guard.created_entry("alice", failed["checkout_id"]) is None   # check_fraud_risk refuses it
    fields = request_fields("alice", "next_checkout", 1403)
    assert fields["count_24h"] == 0                                       # no earlier checkout counted
