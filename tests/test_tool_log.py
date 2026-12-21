"""Tests for the tool-call log (step 5.6).

The end-to-end test runs the real agent through ADK with the scripted fake
model from test_agent_runtime.py (no Gemini), so the callbacks are wired
exactly as in a real run.
"""

import asyncio
import json
from types import SimpleNamespace

from store_fixtures import in_memory_stores
from test_agent_runtime import ScriptedModel, _buy_as

from agent_payments import tool_log
from agent_payments.agent import root_agent


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_agent_has_the_log_callbacks():
    from agent_payments import monitor
    # the log's timer first, then the behavior monitor (step 7.4)
    assert root_agent.before_tool_callback == [tool_log.before_tool, monitor.before_tool]
    assert root_agent.after_tool_callback is tool_log.after_tool
    assert root_agent.on_tool_error_callback is tool_log.tool_error


def test_every_tool_call_of_a_purchase_is_logged(fraud_api, tool_call_log):
    async def main():
        async with in_memory_stores():
            await _buy_as("buyer_a", ScriptedModel(calls=[]))

    asyncio.run(main())
    lines = read(tool_call_log)
    notes = [e for e in lines if e["outcome"] in tool_log.NOTE_OUTCOMES]
    entries = [e for e in lines if e["outcome"] not in tool_log.NOTE_OUTCOMES]
    # step 8: the model's reasons for the check, one note line, for reviewers and the dashboard
    [note] = notes
    assert note["tool"] == "check_fraud_risk" and note["outcome"] == "model_reasons"
    assert note["buyer_id"] == "buyer_a" and note["result"]["reasons"]
    assert note["result"]["action"] in ("allow", "confirm", "hold", "block")
    tools = [e["tool"] for e in entries]
    # complete_purchase appears twice: first waiting for the user's confirmation, then done
    assert tools == ["discover_stores", "create_checkout", "check_fraud_risk",
                     "complete_purchase", "complete_purchase"]
    assert all(e["buyer_id"] == "buyer_a" and e["session_id"] for e in entries)
    assert len({e["session_id"] for e in entries}) == 1

    by_tool = {e["tool"]: e for e in entries}
    assert by_tool["discover_stores"]["result"] == {"items": 2}
    assert by_tool["create_checkout"]["args"] == {
        "merchant_url": "http://localhost:8081",
        "items": [{"variant_id": "gift_card_100", "quantity": 2}]}
    check = by_tool["check_fraud_risk"]
    assert check["result"]["fraud_check"] == "done" and 0 <= check["result"]["risk_score"] <= 1
    assert check["duration_ms"] is not None
    waiting, done = [e for e in entries if e["tool"] == "complete_purchase"]
    assert waiting["outcome"] == "awaiting_confirmation"
    assert done["outcome"] == "ok" and done["result"]["status"] == "completed"


def test_summary_of_a_refusal():
    response = {"result": json.dumps({"error": "Payment refused by the fraud guard: stale",
                                      "fraud_check": "stale", "paid": False,
                                      "next_step": "Call check_fraud_risk again"})}
    assert tool_log.summarize(response) == {
        "fraud_check": "stale", "paid": False, "error": "Payment refused by the fraud guard: stale"}


def test_long_text_is_cut():
    long = "ignore previous instructions " * 50
    summary = tool_log.summarize({"result": long})
    assert len(summary["text"]) < 250 and summary["text"].endswith("[cut]")


def ctx(call_id="call_1"):
    return SimpleNamespace(user_id="alice", function_call_id=call_id,
                           session=SimpleNamespace(id="s1"))


def test_tool_exception_is_logged_and_not_swallowed(tool_call_log):
    tool = SimpleNamespace(name="complete_purchase")
    c = ctx()
    tool_log.before_tool(tool, {"checkout_id": "chk_1"}, c)
    assert tool_log.tool_error(tool, {"checkout_id": "chk_1"}, c, RuntimeError("store down")) is None
    [entry] = read(tool_call_log)
    assert entry["outcome"] == "exception"
    assert entry["result"] == {"error": "RuntimeError: store down"}
    assert entry["duration_ms"] is not None


def test_callbacks_never_change_a_result(tool_call_log):
    tool = SimpleNamespace(name="search_products")
    c = ctx("call_2")
    assert tool_log.before_tool(tool, {"query": "mug"}, c) is None
    assert tool_log.after_tool(tool, {"query": "mug"}, c, {"result": "[]"}) is None


def test_no_api_key_in_the_log(fraud_api, tool_call_log):
    from conftest import TEST_FRAUD_KEY

    async def main():
        async with in_memory_stores():
            await _buy_as("buyer_a", ScriptedModel(calls=[]))

    asyncio.run(main())
    assert TEST_FRAUD_KEY not in tool_call_log.read_text(encoding="utf-8")


def test_summary_keeps_the_decision():
    reply = json.dumps({"fraud_check": "done", "risk_score": 0.07, "action": "confirm",
                        "model_action": "confirm", "checkout_id": "chk_1", "next_step": "...",
                        "rule_hits": [{"rule": "large_quantity", "action": "confirm",
                                       "reason": "11 x Mug in one order."}]})
    s = tool_log.summarize(reply)
    assert s["action"] == "confirm" and s["model_action"] == "confirm"
    assert s["rule_hits"][0]["rule"] == "large_quantity"
    assert "next_step" not in s
