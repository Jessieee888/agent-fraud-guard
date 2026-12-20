"""Run the real agent through ADK with a scripted fake model instead of Gemini.

Unit tests give the tools a stand-in for tool_context. This test checks the
real thing: when ADK runs the agent, it fills tool_context with the session's
user, and that user is what the purchase log records. No Gemini call, no quota.

The fake model always plays the same script:
  user message           -> call discover_stores
  discover_stores result -> call create_checkout(cart: gift_card_100 x2)
  create_checkout result -> call check_fraud_risk(that checkout)
  check_fraud_risk result -> call complete_purchase(that checkout)
  purchase result        -> reply with text
"""

import asyncio
import json

from google.adk.models import BaseLlm, LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types
from store_fixtures import in_memory_stores

from agent_payments import store_log
from agent_payments.agent import root_agent

HARBOR = "http://localhost:8081"
CONFIRM = "adk_request_confirmation"


def _call(name, **args):
    return LlmResponse(content=types.Content(role="model", parts=[
        types.Part(function_call=types.FunctionCall(name=name, args=args))]))


class ScriptedModel(BaseLlm):
    """Fake model: picks the next tool call from the last thing it was sent."""

    model: str = "scripted"
    calls: list = []  # every function call it made, for the test to inspect

    async def generate_content_async(self, llm_request, stream=False):
        last = llm_request.contents[-1].parts[-1]
        response = last.function_response
        if response is None or response.name == CONFIRM:
            reply = _call("discover_stores")
        elif response.name == "discover_stores":
            reply = _call("create_checkout", merchant_url=HARBOR,
                          items=[{"variant_id": "gift_card_100", "quantity": 2}])
        elif response.name == "create_checkout":
            checkout = json.loads(response.response["result"])
            reply = _call("check_fraud_risk", checkout_id=checkout["id"],
                          merchant_url=HARBOR)
        elif response.name == "check_fraud_risk":
            checkout_id = json.loads(response.response["result"])["checkout_id"]
            reply = _call("complete_purchase", checkout_id=checkout_id,
                          merchant_url=HARBOR)
        else:
            reply = LlmResponse(content=types.Content(
                role="model", parts=[types.Part(text="Done.")]))
        for part in reply.content.parts:
            if part.function_call:
                self.calls.append((part.function_call.name, dict(part.function_call.args)))
        yield reply


async def _buy_as(user_id, model):
    """One conversation for user_id: ask to buy, then approve the confirmation."""
    agent = root_agent.clone(update={"model": model})
    runner = InMemoryRunner(agent=agent, app_name="runtime_test")
    session = await runner.session_service.create_session(
        app_name="runtime_test", user_id=user_id)

    async def send(content):
        pending = None
        async for event in runner.run_async(
                user_id=user_id, session_id=session.id, new_message=content):
            for part in (event.content.parts if event.content and event.content.parts else []):
                if part.function_call and part.function_call.name == CONFIRM:
                    pending = part.function_call.id
        return pending

    pending = await send(types.Content(role="user", parts=[types.Part(text="Buy 2 gift cards")]))
    before_approval = [e["event"] for e in store_log.history(user_id, float("inf"))]
    assert pending, "ADK should ask the user to confirm complete_purchase"
    await send(types.Content(role="user", parts=[types.Part(function_response=types.FunctionResponse(
        id=pending, name=CONFIRM, response={"confirmed": True}))]))
    return before_approval


def test_adk_passes_the_session_user_to_the_purchase_log(fraud_api):
    model = ScriptedModel(calls=[])

    async def main():
        async with in_memory_stores():
            return (await _buy_as("buyer_a", model), await _buy_as("buyer_b", model))

    before_a, before_b = asyncio.run(main())

    # Nothing is paid before the user approves (require_confirmation)
    assert before_a == before_b == ["checkout_created"]

    # Each purchase is logged for the user of its own session, as filled in by ADK
    for buyer in ("buyer_a", "buyer_b"):
        events = store_log.history(buyer, float("inf"))
        assert [e["event"] for e in events] == ["checkout_created", "completed"]
        assert all(e["buyer_id"] == buyer and e["amount"] == 21600 for e in events)

    # The model never sent a buyer: it is not a parameter it can fill
    assert all("buyer_id" not in args and "tool_context" not in args
               for _, args in model.calls)
