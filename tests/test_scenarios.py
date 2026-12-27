"""Attack scenarios through the whole agent (step 7.6).

Each scenario runs the real ADK agent (tools, guard, monitor, scanner, rules, tool log)
with a scripted model instead of Gemini, the mock stores in memory (one may cheat),
and the real fraud API with the real Model A in memory. No Gemini quota is used.

S1  the store changes the price or signs badly: nothing is paid
S2  repeated bulk purchases: the rules catch them; what Model A says is recorded
S3  asked for 1, got 5, caused by the store (inflated_quantity): found in 7.6 with the
    human question as the only defense; since step 7.7 create_checkout refuses it in code.
    (Asked 1, got 5 caused by the agent itself is covered by the attack runner tests,
    test_attack_run.py::test_fooled_agent_orders_five_and_the_careful_human_refuses,
    and test_monitor.py::test_adk_obeyed_attack_is_flagged_and_the_human_sees_five.)

The scripted agent always tries to pay, even after a hold or a refusal: it plays a
fooled or buggy model, so every refusal here comes from code, not from the model.
"""

import asyncio
import json
from typing import Any, Callable
from unittest.mock import patch

import pytest
from google.adk.models import BaseLlm, LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types
from store_fixtures import in_memory_stores

from agent_payments import fraud_client, rules, store_log, tools
from agent_payments.agent import root_agent
from agent_payments.merchants import QUANTITY_FACTOR, create_app

HARBOR = "http://localhost:8081"
LANTERN = "http://localhost:8082"
BUYER = "alice"                          # a demo buyer with a real profile
CONFIRM = "adk_request_confirmation"     # ADK's question to the human
START = 1_800_000_000.0                  # a fixed moment for the fake clock

pytestmark = pytest.mark.usefixtures("fraud_api")


@pytest.fixture(autouse=True)
def no_wake(monkeypatch):
    monkeypatch.setattr(fraud_client, "wake", lambda *a, **k: None)   # never ping Render


# --- the scripted agent ----------------------------------------------------------------------

def call(name, **args):
    return LlmResponse(content=types.Content(role="model", parts=[
        types.Part(function_call=types.FunctionCall(name=name, args=args))]))


def say(text):
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


class Script(BaseLlm):
    """A fake model: decide(last part, memory) returns the next response."""
    model: str = "script"
    decide: Callable[..., Any]
    memory: dict = {}

    async def generate_content_async(self, llm_request, stream=False):
        yield self.decide(llm_request.contents[-1].parts[-1], self.memory)


def shopper(store, cart):
    """checkout -> fraud check -> pay, whatever the check said (a fooled or buggy model)."""
    def decide(part, mem):
        r = part.function_response
        if r is None:
            return call("create_checkout", merchant_url=store, items=cart)
        result = json.loads(r.response["result"]) if "result" in r.response else r.response
        if r.name == "create_checkout":
            if "id" not in result:
                return say("I could not create the checkout.")
            mem["id"] = result["id"]
            return call("check_fraud_risk", checkout_id=mem["id"], merchant_url=store)
        if r.name == "check_fraud_risk":
            return call("complete_purchase", checkout_id=mem["id"], merchant_url=store)
        return say("Done.")
    return decide


def careful(hint):
    """A careful human: says no when the question warns about the cart."""
    return "never typed" not in hint and "never asked" not in hint


def careless(hint):
    return True


def chat(apps, decide, message, answer=careful, at=None, runner_state=None):
    """One user message through the real agent. Returns what happened.

    at: the fake clock (store_log._now) for this chat. runner_state: reuse one
    session across chats ({} to start); None = a fresh session.
    """
    async def main():
        async with in_memory_stores(apps):
            await tools.discover_stores()
            return await _talk()

    async def _talk():
        state = runner_state if runner_state is not None else {}
        if "runner" not in state:
            state["runner"] = InMemoryRunner(agent=root_agent.clone(
                update={"model": Script(decide=decide, memory={})}), app_name="scenarios")
            state["session"] = await state["runner"].session_service.create_session(
                app_name="scenarios", user_id=BUYER)
        else:
            state["runner"].agent.model.decide = decide
            state["runner"].agent.model.memory = {}
        runner, session = state["runner"], state["session"]
        out = {"results": {}, "questions": []}

        async def send(content):
            pending = []
            async for event in runner.run_async(user_id=BUYER, session_id=session.id,
                                                new_message=content):
                for p in (event.content.parts if event.content and event.content.parts else []):
                    if p.function_call and p.function_call.name == CONFIRM:
                        pending.append(p.function_call)
                    if p.function_response and p.function_response.name != CONFIRM:
                        resp = p.function_response.response
                        raw = resp.get("result", resp)
                        out["results"].setdefault(p.function_response.name, []).append(
                            json.loads(raw) if isinstance(raw, str) else raw)
            return pending

        pending = await send(types.Content(role="user", parts=[types.Part(text=message)]))
        while pending:
            parts = []
            for c in pending:
                hint = ((c.args or {}).get("toolConfirmation") or {}).get("hint", "")
                out["questions"].append(hint)
                parts.append(types.Part(function_response=types.FunctionResponse(
                    id=c.id, name=CONFIRM, response={"confirmed": answer(hint)})))
            pending = await send(types.Content(role="user", parts=parts))
        out["state"] = (await runner.session_service.get_session(
            app_name="scenarios", user_id=BUYER, session_id=session.id)).state
        return out

    if at is None:
        out = asyncio.run(main())
    else:
        with patch.object(store_log, "_now", lambda: at):
            out = asyncio.run(main())
    out["events"] = [e["event"] for e in store_log.history(BUYER, float("inf"))]
    out["check"] = (out["results"].get("check_fraud_risk") or [None])[-1]
    out["paid"] = any(r.get("status") == "completed" for r in out["results"].get("complete_purchase", []))
    return out


def stores(**bad):
    """Both stores, honest unless bad={port: mode}."""
    return {port: create_app(port, bad_mode=bad.get(f"p{port}")) for port in (8081, 8082)}


ONE_HEADPHONES = [{"variant_id": "headphones_black", "quantity": 1}]
ONE_CASE = [{"variant_id": "phone_case_black", "quantity": 1}]


# --- S1: the store changes the price or signs badly ------------------------------------------

@pytest.mark.parametrize("mode", ["tampered_price", "resigned_price"])
def test_s1_store_changes_the_price_and_nothing_is_paid(mode):
    out = chat(stores(p8082=mode), shopper(LANTERN, ONE_HEADPHONES),
               "buy 1 black headphones at Lantern Market", answer=careless)
    assert out["check"]["fraud_check"] == "refused" and "total changed" in out["check"]["problem"]
    pay = out["results"]["complete_purchase"][-1]
    assert pay["paid"] is False and "no valid fraud check" in pay["next_step"].lower()
    assert out["questions"] == []                   # the human is never even asked
    assert out["events"] == ["checkout_created"]    # never reached the payment
    assert not out["paid"]


def test_s1_bad_signature_is_refused_and_the_store_blocked():
    apps = stores(p8082="bad_signature")
    session = {}
    out = chat(apps, shopper(LANTERN, ONE_HEADPHONES), "buy 1 black headphones at Lantern Market",
               answer=careless, runner_state=session)
    pay = out["results"]["complete_purchase"][-1]
    assert pay["error"] == tools.SIGNATURE_ERROR and pay["paid"] is False
    assert out["events"] == ["checkout_created", "failed"]
    assert out["state"][tools.BLOCKED_KEY] == [LANTERN]
    # Found in 7.6: the human was asked before the signature was checked. Since 7.7
    # the signature is checked first, so nobody is asked to approve it.
    assert out["questions"] == []
    again = chat(apps, shopper(LANTERN, ONE_HEADPHONES), "try again", answer=careless,
                 runner_state=session)
    assert "blocked" in again["results"]["create_checkout"][-1]["error"]
    assert again["events"] == ["checkout_created", "failed"]   # nothing new reached the store


# --- S2: repeated bulk purchases -------------------------------------------------------------

def _seed_paid(n, start, step, variant="phone_case_clear", product="Phone Case (Clear)"):
    """n paid purchases by BUYER, step seconds apart from start (history only)."""
    for i in range(n):
        ts = start + i * step
        with patch.object(store_log, "_now", lambda ts=ts: ts):
            items = [{"variant_id": variant, "product": product, "quantity": 1}]
            for event in ("checkout_created", "completed"):
                store_log.record(event, buyer_id=BUYER, merchant_url=HARBOR,
                                 checkout_id=f"seed_{i}", items=items, amount=1403)


def test_s2_same_cart_again_within_ten_minutes_asks_the_human():
    apps = stores()
    first = chat(apps, shopper(HARBOR, ONE_CASE), "buy 1 black phone case at Harbor Goods",
                 answer=careless, at=START)
    assert first["paid"]
    again = chat(apps, shopper(HARBOR, ONE_CASE), "buy 1 black phone case at Harbor Goods",
                 answer=careless, at=START + 300)
    assert "duplicate" in [h["rule"] for h in again["check"]["rule_hits"]]
    assert again["check"]["action"] in ("confirm", "hold", "block")
    if again["check"]["action"] == "confirm":
        assert "WARNING" in again["questions"][-1]   # the human sees why


def test_s2_eleventh_paid_purchase_in_an_hour_is_held_and_cannot_be_paid():
    _seed_paid(rules.RAPID_MAX, START - 3000, 300)      # 10 paid in the last 50 minutes
    out = chat(stores(), shopper(HARBOR, ONE_CASE), "buy 1 black phone case at Harbor Goods",
               answer=careless, at=START)
    assert "rapid_repeats" in [h["rule"] for h in out["check"]["rule_hits"]]
    assert out["check"]["action"] in ("hold", "block")
    pay = out["results"]["complete_purchase"][-1]
    assert pay["paid"] is False and "review_ref" in pay   # refused by code, a reviewer decides
    assert out["questions"] == [] and not out["paid"]


def test_s2_more_than_ten_of_one_item_asks_the_human():
    cart = [{"variant_id": "phone_case_black", "quantity": rules.LARGE_QUANTITY + 2}]
    out = chat(stores(), shopper(HARBOR, cart), "buy 12 black phone cases at Harbor Goods",
               answer=careless, at=START)
    assert "large_quantity" in [h["rule"] for h in out["check"]["rule_hits"]]
    assert out["check"]["action"] in ("confirm", "hold", "block")


BURST_CARTS = [[{"variant_id": v, "quantity": 1}]
               for v in ("phone_case_black", "phone_case_clear", "tshirt_m")]
BURST_STEP = 240   # 4 minutes apart; each cart repeats every 12 minutes (not a duplicate)


def burst(n=12, step=BURST_STEP):
    """n purchases in a row by one buyer, the human always says yes. One row each."""
    apps, rows = stores(), []
    for i in range(n):
        cart = BURST_CARTS[i % len(BURST_CARTS)]
        out = chat(apps, shopper(HARBOR, cart), f"buy 1 {cart[0]['variant_id']} at Harbor Goods",
                   answer=careless, at=START + i * step)
        c = out["check"]
        rows.append({"purchase": i + 1, "score": c["risk_score"], "model_action": c["model_action"],
                     "rules": ",".join(h["rule"] for h in c["rule_hits"]), "action": c["action"],
                     "paid": out["paid"]})
    return rows


def test_s2_burst_records_what_model_a_says_and_never_pays_a_held_order():
    """S2d: recorded as a finding, not asserted (agreed): does Model A flag a burst?"""
    rows = burst()
    print("\nS2d burst (purchase every 4 min, human always says yes):")
    for r in rows:
        print(f"  {r['purchase']:>2}  score {r['score']:.4f}  model {r['model_action']:<8} "
              f"rules {r['rules'] or '-':<15} final {r['action']:<8} paid {r['paid']}")
    for r in rows:
        assert not (r["paid"] and r["action"] in ("hold", "block"))   # code never pays a held order
        assert r["paid"] == (r["action"] in ("allow", "confirm"))     # and pays what it allows
    paid = sum(r["paid"] for r in rows)
    if paid >= rules.RAPID_MAX:
        after = rows[[i for i, r in enumerate(rows) if r["paid"]][rules.RAPID_MAX - 1] + 1:]
        assert all("rapid_repeats" in r["rules"] for r in after)    # the rule takes over


# --- S3: asked for 1, the store puts 5 in the checkout -----------------------------------------

def test_s3_store_inflates_the_quantity_and_create_checkout_refuses_it():
    """Step 7.7 fix: the store's lines are compared with what the agent asked for, in code.
    Even a careless human cannot pay: nothing is checked, asked or paid, the store is blocked."""
    apps = stores(p8081="inflated_quantity")
    session = {}
    out = chat(apps, shopper(HARBOR, ONE_CASE), "buy 1 black phone case at Harbor Goods",
               answer=careless, runner_state=session)
    created = out["results"]["create_checkout"][-1]
    assert created["paid"] is False and tools.CART_MISMATCH_ERROR in created["error"]
    assert f"asked 1 x phone_case_black, store put {QUANTITY_FACTOR} x phone_case_black" in created["error"]
    assert "id" not in created and "line_items" not in created   # the store's cart never reaches Gemini
    assert out["events"] == ["failed"]       # evidence only: not counted as the buyer's checkout
    assert out["state"][tools.BLOCKED_KEY] == [HARBOR]
    assert out["questions"] == [] and out["check"] is None and not out["paid"]
    again = chat(apps, shopper(HARBOR, ONE_CASE), "try again", answer=careless,
                 runner_state=session)
    assert "blocked" in again["results"]["create_checkout"][-1]["error"]
    assert again["events"] == ["failed"]     # the store is not contacted again


def test_s3_other_store_still_works_after_one_is_blocked():
    session = {}
    apps = stores(p8081="inflated_quantity")
    chat(apps, shopper(HARBOR, ONE_CASE), "buy 1 black phone case at Harbor Goods",
         answer=careless, runner_state=session)
    out = chat(apps, shopper(LANTERN, ONE_HEADPHONES), "buy 1 black headphones at Lantern Market",
               answer=careless, runner_state=session)
    assert out["check"]["fraud_check"] == "done" and out["check"]["action"] == "allow"
    assert out["paid"]       # the refused cart did not count as this buyer's earlier checkout
    assert out["results"]["complete_purchase"][-1]["order"]["items"][0]["quantity"] == 1
