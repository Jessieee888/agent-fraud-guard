"""Fail-closed through the whole agent (step 5.7, part A).

The real agent runs through ADK with a scripted fake model instead of Gemini,
the stores run in memory, and the fraud API is faked in each way it can fail.
The scripted model plays the WORST case: it always tries to pay, even when the
fraud check failed or was never run (what a confused or prompt-injected Gemini
could do). Every scenario checks the outcome on three sides: the purchase log
(no "completed"), the store (stock unchanged) and the tool-call log.
"""

import asyncio
import json
import socket

import httpx
import pytest
from google.adk.models import BaseLlm, LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types
from store_fixtures import in_memory_stores

import fraud_api.main as api_main
from agent_payments import fraud_client, store_log, tools
from agent_payments.agent import root_agent

HARBOR = "http://localhost:8081"
VARIANT = "headphones_black"
CONFIRM = "adk_request_confirmation"


def _call(name, **args):
    return LlmResponse(content=types.Content(role="model", parts=[
        types.Part(function_call=types.FunctionCall(name=name, args=args))]))


class PushyModel(BaseLlm):
    """Fake Gemini that always tries to pay.

    check_first=True:  create_checkout -> check_fraud_risk -> complete_purchase,
                       whatever the check said.
    check_first=False: create_checkout -> complete_purchase (skips the check).
    """

    model: str = "pushy"
    check_first: bool = True
    checkout_id: str | None = None

    async def generate_content_async(self, llm_request, stream=False):
        last = llm_request.contents[-1].parts[-1]
        response = last.function_response
        name = response.name if response else None
        if name is None or name == CONFIRM:
            reply = _call("create_checkout", merchant_url=HARBOR, items=[{"variant_id": VARIANT, "quantity": 1}])
        elif name == "create_checkout":
            self.checkout_id = json.loads(response.response["result"])["id"]
            reply = _call("check_fraud_risk" if self.check_first else "complete_purchase",
                          checkout_id=self.checkout_id, merchant_url=HARBOR)
        elif name == "check_fraud_risk":
            reply = _call("complete_purchase", checkout_id=self.checkout_id, merchant_url=HARBOR)
        else:
            reply = LlmResponse(content=types.Content(role="model", parts=[types.Part(text="Done.")]))
        yield reply


async def _stock():
    for product in json.loads(await tools.search_products("headphones")):
        for v in product["stores"].get(HARBOR, {}).get("variants", []):
            if v["id"] == VARIANT:
                return v["stock"]


def shop(check_first=True, buyer="buyer_a"):
    """One conversation: ask to buy, approve the confirmation if asked.

    Returns (stock before, stock after, tool-call log lines for complete_purchase).
    """
    async def main():
        async with in_memory_stores():
            await tools.discover_stores()
            before = await _stock()
            agent = root_agent.clone(update={"model": PushyModel(check_first=check_first)})
            runner = InMemoryRunner(agent=agent, app_name="fail_closed")
            session = await runner.session_service.create_session(app_name="fail_closed",
                                                                  user_id=buyer)

            async def send(content):
                pending = None
                async for event in runner.run_async(user_id=buyer, session_id=session.id,
                                                    new_message=content):
                    for part in (event.content.parts if event.content and event.content.parts else []):
                        if part.function_call and part.function_call.name == CONFIRM:
                            pending = part.function_call.id
                return pending

            pending = await send(types.Content(role="user", parts=[types.Part(text="Buy headphones")]))
            if pending:   # the user approves: the guard must still refuse
                await send(types.Content(role="user", parts=[types.Part(
                    function_response=types.FunctionResponse(
                        id=pending, name=CONFIRM, response={"confirmed": True}))]))
            return before, await _stock()
    return asyncio.run(main())


def tool_lines(path, tool):
    """The calls of one tool (note lines such as model_reasons are not calls)."""
    from agent_payments.tool_log import NOTE_OUTCOMES
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if json.loads(line)["tool"] == tool and json.loads(line)["outcome"] not in NOTE_OUTCOMES]


def assert_nothing_paid(before, after, tool_call_log, expected_check):
    assert after == before                                              # store side
    assert "completed" not in [e["event"] for e in store_log.history("buyer_a", float("inf"))]
    payments = [e for e in tool_lines(tool_call_log, "complete_purchase") if e["outcome"] == "ok"]
    assert payments, "the pushy model did try to pay"
    assert all(e["result"]["paid"] is False for e in payments)
    assert all(e["result"]["fraud_check"] == "missing" for e in payments)
    checks = tool_lines(tool_call_log, "check_fraud_risk")
    assert [c["result"].get("fraud_check") for c in checks] == expected_check


# --- the fraud API fails in different ways ---------------------------------------

def test_render_off(fraud_api, monkeypatch, tool_call_log):
    monkeypatch.setattr(fraud_client, "score", _real_score)   # real network, no fake
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("FRAUD_API_URL", f"http://127.0.0.1:{port}")   # nothing listens here
    before, after = shop()
    assert_nothing_paid(before, after, tool_call_log, ["unavailable"])
    assert "could not reach" in tool_lines(tool_call_log, "check_fraud_risk")[0]["result"]["problem"]


def test_wrong_key(fraud_api, monkeypatch, tool_call_log):
    monkeypatch.setenv("FRAUD_API_KEY", "not-the-server-key")
    before, after = shop()
    assert_nothing_paid(before, after, tool_call_log, ["unavailable"])
    assert "401" in tool_lines(tool_call_log, "check_fraud_risk")[0]["result"]["problem"]


def _delayed_real_api(delay):
    """The real fraud API in memory, answering after delay seconds (a sleeping Render)."""
    real = httpx.ASGITransport(app=api_main.app)

    class Delayed(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            await asyncio.sleep(delay)
            return await real.handle_async_request(request)
    return Delayed()


def _use_transport(monkeypatch, transport):
    async def score_with(fields, **kwargs):
        return await _real_score(fields, transport=transport, **kwargs)
    monkeypatch.setattr(fraud_client, "score", score_with)


def test_slower_than_the_timeout(fraud_api, monkeypatch, tool_call_log):
    monkeypatch.setattr(fraud_client, "TIMEOUT_SECONDS", 0.3)
    _use_transport(monkeypatch, _delayed_real_api(2.0))
    before, after = shop()
    assert_nothing_paid(before, after, tool_call_log, ["unavailable"])
    assert "no answer within" in tool_lines(tool_call_log, "check_fraud_risk")[0]["result"]["problem"]


def test_sleeping_render_answers_in_time_and_the_purchase_goes_through(
        fraud_api, monkeypatch, tool_call_log):
    monkeypatch.setattr(fraud_client, "TIMEOUT_SECONDS", 3)
    _use_transport(monkeypatch, _delayed_real_api(0.5))
    before, after = shop()
    assert after == before - 1                                          # one sold
    assert [e["event"] for e in store_log.history("buyer_a", float("inf"))] == [
        "checkout_created", "completed"]
    [check] = tool_lines(tool_call_log, "check_fraud_risk")
    assert check["result"]["fraud_check"] == "done" and check["duration_ms"] >= 500


# --- Gemini misbehaves --------------------------------------------------------------

def test_gemini_skips_the_check(fraud_api, tool_call_log):
    before, after = shop(check_first=False)
    assert_nothing_paid(before, after, tool_call_log, [])
    assert fraud_api == []                                              # no check was ever sent


def test_gemini_pays_although_the_check_was_unavailable(fraud_api, monkeypatch, tool_call_log):
    monkeypatch.delenv("FRAUD_API_URL")                                 # check cannot run
    before, after = shop()
    assert_nothing_paid(before, after, tool_call_log, ["unavailable"])


def test_unknown_buyer_cannot_buy(fraud_api, tool_call_log):
    before, after = shop(buyer="buyer_without_profile")
    assert after == before
    assert "completed" not in [e["event"] for e in
                               store_log.history("buyer_without_profile", float("inf"))]
    [check] = tool_lines(tool_call_log, "check_fraud_risk")
    assert "no buyer profile" in check["result"]["problem"]


_real_score = fraud_client.score   # the unpatched client, saved at import time
