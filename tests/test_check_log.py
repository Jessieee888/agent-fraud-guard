"""Tests for the fraud-check log (step 10.1): one line per check, every outcome.

Through the real tools with the stores and the fraud API in memory (no Gemini).
conftest points CHECK_LOG_PATH at a temporary file in every test.
"""

import asyncio
import json

import pytest
from store_fixtures import ToolCtx, in_memory_stores

from agent_payments import check_log, review_log, tools
from agent_payments.fraud_features import request_fields

HARBOR = "http://localhost:8081"
LAPTOP = [{"variant_id": "laptop_8_256", "quantity": 1}]


def run(body):
    async def main():
        async with in_memory_stores():
            await tools.discover_stores()
            return await body()
    return asyncio.run(main())


async def create(ctx, cart=LAPTOP):
    return json.loads(await tools.create_checkout(HARBOR, cart, ctx))["id"]


async def check(ctx, checkout_id):
    return json.loads(await tools.check_fraud_risk(checkout_id, HARBOR, ctx))


# --- the module ----------------------------------------------------------------------------

def test_record_and_read_back(check_log_file):
    entry = check_log.record(buyer_id="alice", merchant_url=HARBOR, checkout_id="c1",
                             fraud_check="done", score=0.01, action="allow")
    assert check_log.checks() == [entry]
    assert entry["model_action"] is None and entry["fields"] is None   # every field present
    assert set(check_log.FIELDS) <= set(entry)


def test_unknown_outcome_or_field_is_refused():
    with pytest.raises(ValueError):
        check_log.record(buyer_id="a", merchant_url=HARBOR, checkout_id="c", fraud_check="ok")
    with pytest.raises(ValueError):
        check_log.record(buyer_id="a", merchant_url=HARBOR, checkout_id="c",
                         fraud_check="done", card_number="4111")


def test_missing_log_is_empty_and_broken_log_raises(check_log_file):
    assert check_log.checks() == []
    check_log_file.write_text('{"ok": 1}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        check_log.checks()


# --- through check_fraud_risk -----------------------------------------------------------------

def test_a_done_check_logs_what_the_model_saw(fraud_api):
    ctx = ToolCtx("alice")

    async def body():
        co = await create(ctx)
        return co, await check(ctx, co)

    co, reply = run(body)
    [row] = check_log.checks()
    assert row["fraud_check"] == "done" and row["checkout_id"] == co and row["buyer_id"] == "alice"
    assert row["action"] == reply["action"] and row["model_action"] == reply["model_action"]
    assert round(row["score"], 4) == reply["risk_score"]         # exact score kept
    assert row["reasons"] == reply["reasons"] and row["rule_hits"] == reply["rule_hits"]
    assert row["fields"] == fraud_api[0]                         # exactly what the API received
    assert row["items"] == [{"variant_id": "laptop_8_256", "product": row["items"][0]["product"],
                             "quantity": 1}]
    assert row["amount"] == round(fraud_api[0]["amount"] * 100)
    assert row["model_sha"] and row["problem"] is None


def test_held_check_logs_its_review_ref(fraud_api, monkeypatch):
    import fraud_api.main as api_main
    monkeypatch.setattr(api_main, "tiers", {"confirm": 0.0001, "hold": 0.0002, "block": 0.999})
    ctx = ToolCtx("alice")

    async def body():
        return await check(ctx, await create(ctx))

    reply = run(body)
    [row] = check_log.checks()
    assert row["action"] == "hold" and row["review_ref"] == reply["review_ref"]
    assert review_log.get(row["review_ref"])["status"] == "pending"
    assert row["model_reasons"] == review_log.get(row["review_ref"])["model_reasons"]


def test_unavailable_and_unknown_checkout_are_logged_too(fraud_api, monkeypatch):
    ctx = ToolCtx("alice")

    async def body():
        await check(ctx, "chk_not_mine")
        co = await create(ctx)

        async def down(*a, **k):
            return tools.fraud_client.FraudResult(ok=False, problem="fraud API timed out")
        monkeypatch.setattr(tools.fraud_client, "score", down)
        return await check(ctx, co)

    reply = run(body)
    first, second = check_log.checks()
    assert first["fraud_check"] == "unavailable" and "not created by this buyer" in first["problem"]
    assert second["fraud_check"] == "unavailable" and second["problem"] == "fraud API timed out"
    assert second["fields"] is not None and second["score"] is None and second["action"] is None
    assert reply["fraud_check"] == "unavailable"


def test_blocked_store_is_logged_without_contacting_it(fraud_api):
    ctx = ToolCtx("alice")
    ctx.state[tools.BLOCKED_KEY] = [HARBOR]

    async def body():
        return await check(ctx, "chk_any")

    run(body)
    [row] = check_log.checks()
    assert row["fraud_check"] == "blocked_store" and row["items"] is None
    assert "blocked" in row["problem"]


def test_a_broken_check_log_never_changes_the_decision(fraud_api, monkeypatch):
    def broken(**kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(check_log, "record", broken)
    ctx = ToolCtx("alice")

    async def body():
        co = await create(ctx)
        return await check(ctx, co), await tools.complete_purchase(co, HARBOR, ctx)

    reply, paid = run(body)
    assert reply["fraud_check"] == "done"
    if reply["action"] in ("allow", "confirm"):
        assert json.loads(paid)["status"] == "completed"


def test_the_reply_to_gemini_is_unchanged_by_the_log(fraud_api):
    ctx = ToolCtx("alice")

    async def body():
        return await check(ctx, await create(ctx))

    reply = run(body)
    assert set(reply) <= {"fraud_check", "checkout_id", "risk_score", "action", "model_action",
                          "rule_hits", "reasons", "next_step", "review_ref", "paid",
                          "approved_review", "action_before_review"}
    assert "fields" not in reply and "model_sha" not in reply
