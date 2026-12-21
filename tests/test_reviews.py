"""Reviews, appeals and approvals (step 6.5).

- review_log: status changes, refusals, the 24 h window, matching an approval
- check_fraud_risk: an approved re-order becomes allow; anything different does not
- complete_purchase: the approval is used only when the payment goes through
- request_review / get_review_updates: what Gemini can do (appeal, read) and see
- scripts/review.py: the reviewer's commands
"""

import asyncio
import json

import pytest
from store_fixtures import ToolCtx, in_memory_stores

from agent_payments import fraud_client, review_log, store_log, tools
from agent_payments.fraud_client import FraudResult, expected_model_sha
from scripts import review as review_script

HARBOR = "http://localhost:8081"
LANTERN = "http://localhost:8082"
CASES = "phone_case_black"
CLEAR = "phone_case_clear"
DAY = review_log.APPROVAL_WINDOW


class Clock:
    t = 1_800_000_000.0


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    Clock.t = 1_800_000_000.0
    monkeypatch.setattr(store_log, "_now", lambda: Clock.t)
    return Clock


def later(seconds):
    Clock.t += seconds


def api(monkeypatch, action, score=None, ok=True):
    """The fraud API answers `action` (or is unavailable with ok=False)."""
    score = score if score is not None else {"allow": 0.01, "confirm": 0.06,
                                             "hold": 0.2, "block": 0.6}[action]

    async def fake_score(fields, **kwargs):
        if not ok:
            return FraudResult(ok=False, problem="fraud API unreachable")
        return FraudResult(ok=True, score=score, action=action, model_sha=expected_model_sha())
    monkeypatch.setattr(fraud_client, "score", fake_score)


ITEM = [{"variant_id": CASES, "product": "Phone Case (Black)", "quantity": 1}]


def opened(action="hold", buyer="alice", store=HARBOR, checkout="chk_held", items=ITEM, amount=1402):
    return review_log.open_review(buyer_id=buyer, merchant_url=store, checkout_id=checkout,
                                  items=items, amount=amount, score=0.2, api_action=action,
                                  rule_hits=[], action=action)["ref"]


def approved(**kwargs):
    ref = opened(**kwargs)
    review_log.decide(ref, "approved", "ok")
    return ref


# --- review_log --------------------------------------------------------------------------

def test_hold_opens_pending_then_approve_gives_24_hours():
    ref = opened()
    assert review_log.status(review_log.get(ref)) == "pending"
    review = review_log.decide(ref, "approved", "known customer")
    assert review_log.status(review) == "approved" and review["note"] == "known customer"
    assert review_log.expires_at(review) == Clock.t + DAY


def test_approval_expires_after_24_hours():
    ref = approved()
    later(DAY - 1)
    assert review_log.status(review_log.get(ref)) == "approved"
    later(1)
    assert review_log.status(review_log.get(ref)) == "expired"


def test_cannot_decide_twice():
    ref = approved()
    with pytest.raises(review_log.ReviewRefused) as e:
        review_log.decide(ref, "rejected")
    assert e.value.code == "already_decided"


def test_block_is_decided_only_after_an_appeal():
    ref = opened("block")
    assert review_log.status(review_log.get(ref)) == "blocked"
    with pytest.raises(review_log.ReviewRefused) as e:
        review_log.decide(ref, "approved")
    assert e.value.code == "not_appealed"
    assert review_log.appeal(ref, "alice")["status"] == "appealed"
    assert review_log.decide(ref, "rejected")["status"] == "rejected"


@pytest.mark.parametrize("setup, buyer, code", [
    ("pending", "alice", "already_waiting"),
    ("appealed", "alice", "already_appealed"),
    ("decided", "alice", "already_decided"),
    ("blocked", "bob", "not_found"),             # someone else's reference
])
def test_appeal_refusals(setup, buyer, code):
    ref = opened("hold" if setup == "pending" else "block")
    if setup in ("appealed", "decided"):
        review_log.appeal(ref, "alice")
    if setup == "decided":
        review_log.decide(ref, "approved")
    with pytest.raises(review_log.ReviewRefused) as e:
        review_log.appeal(ref, buyer)
    assert e.value.code == code


def test_unknown_ref_and_bad_decision():
    with pytest.raises(review_log.ReviewRefused):
        review_log.decide("r_nope", "approved")
    with pytest.raises(review_log.ReviewRefused):
        review_log.appeal("r_nope", "alice")
    with pytest.raises(ValueError):
        review_log.decide(opened(), "maybe")


def match(**overrides):
    args = dict(buyer_id="alice", merchant_url=HARBOR, checkout_id="chk_new",
                items=ITEM, amount=1402, now=Clock.t)
    args.update(overrides)
    return review_log.approval_for(**args)


def test_approval_matches_same_cart_in_any_line_order():
    two = [{"variant_id": CASES, "product": "A", "quantity": 1},
           {"variant_id": CLEAR, "product": "B", "quantity": 2}]
    ref = approved(items=two, amount=4206)
    assert match(items=list(reversed(two)), amount=4206)["ref"] == ref


@pytest.mark.parametrize("overrides", [
    {"items": [{"variant_id": CASES, "product": "Phone Case (Black)", "quantity": 2}]},
    {"items": [{"variant_id": CLEAR, "product": "Phone Case (Clear)", "quantity": 1}]},
    {"merchant_url": LANTERN},
    {"buyer_id": "bob"},
    {"amount": 1403},
    {"checkout_id": "chk_held"},                 # the held checkout itself: re-order instead
])
def test_approval_does_not_match_anything_different(overrides):
    approved()
    assert match(**overrides) is None


def test_expired_used_and_rejected_approvals_do_not_match():
    ref = approved()
    later(DAY)
    assert match(now=Clock.t) is None            # expired
    ref = approved(checkout="chk_2")
    review_log.claim(ref, "chk_new")
    assert match(now=Clock.t) is None            # used
    rejected = opened(checkout="chk_3")
    review_log.decide(rejected, "rejected")
    assert match(now=Clock.t) is None


def test_claim_once_and_release():
    ref = approved()
    review_log.claim(ref, "chk_new")
    assert review_log.status(review_log.get(ref)) == "used"
    with pytest.raises(review_log.ReviewRefused):
        review_log.claim(ref, "chk_other")
    review_log.release(ref, "chk_other")         # not the one that used it: no change
    assert review_log.status(review_log.get(ref)) == "used"
    review_log.release(ref, "chk_new")
    assert review_log.status(review_log.get(ref)) == "approved"


def test_broken_review_log_raises(review_log_file):
    review_log_file.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(ValueError):
        match()


# --- through the tools: hold or block, then a re-order --------------------------------------

def run(steps, monkeypatch, buyer="alice"):
    """Run ("create", name, url, variant, qty), ("check", name), ("pay", name, answer),
    ("api", action[, ok]), ("approve", name), ("appeal", name), ("wait", seconds),
    ("fail_payments",) in order against fresh stores. Returns (replies by step, refs, ctx)."""
    ctx = ToolCtx(buyer, approved=None)
    ids, urls, refs, replies = {}, {}, {}, []

    async def main():
        async with in_memory_stores() as ucp:
            await tools.discover_stores()
            for step in steps:
                kind = step[0]
                if kind == "create":
                    _, name, url, variant, qty = step
                    co = json.loads(await tools.create_checkout(
                        url, [{"variant_id": variant, "quantity": qty}], ctx))
                    ids[name], urls[name] = co["id"], url
                    replies.append(co)
                elif kind == "check":
                    reply = json.loads(await tools.check_fraud_risk(ids[step[1]], urls[step[1]], ctx))
                    if "review_ref" in reply:
                        refs[step[1]] = reply["review_ref"]
                    replies.append(reply)
                elif kind == "pay":
                    ctx.approved = step[2]
                    replies.append(json.loads(await tools.complete_purchase(
                        ids[step[1]], urls[step[1]], ctx)))
                elif kind == "api":
                    api(monkeypatch, step[1], ok=step[2] if len(step) > 2 else True)
                    replies.append(None)
                elif kind == "approve":
                    replies.append(review_log.decide(refs[step[1]], "approved", "fine"))
                elif kind == "appeal":
                    replies.append(json.loads(await tools.request_review(refs[step[1]], ctx)))
                elif kind == "wait":
                    later(step[1])
                    replies.append(None)
                elif kind == "fail_payments":
                    original = ucp.mcp_call

                    async def failing(url, method, params, _original=original):
                        if method == "complete_checkout":
                            raise RuntimeError("store down")
                        return await _original(url, method, params)
                    ucp.mcp_call = failing
                    replies.append(None)
    asyncio.run(main())
    return replies, refs, ctx


HELD_THEN_APPROVED = [("api", "hold"), ("create", "held", HARBOR, CASES, 1), ("check", "held"),
                      ("approve", "held"), ("wait", 600)]


def paid_rows():
    return [r for r in store_log.history("alice", float("inf")) if r["event"] == "completed"]


def test_approved_reorder_is_allowed_and_paid_once(monkeypatch):
    replies, refs, ctx = run(HELD_THEN_APPROVED + [
        ("create", "again", HARBOR, CASES, 1), ("check", "again"),
        ("pay", "again", None), ("pay", "again", True)], monkeypatch)
    check = replies[-3]
    assert check["action"] == "allow" and check["model_action"] == "hold"
    assert check["approved_review"] == refs["held"] and check["action_before_review"] == "hold"
    assert check["reasons"] == [tools.APPROVED_REASON.format(ref=refs["held"])]
    assert "review_ref" not in check                 # no new review for the re-order
    assert ctx.asked == ["Approve paying $14.02 at Harbor Goods for 1 x Phone Case (Black)?"]
    assert replies[-1]["status"] == "completed" and len(paid_rows()) == 1
    review = review_log.get(refs["held"])
    assert review["status"] == "used" and review["used_checkout_id"] == replies[-4]["id"]


def test_blocked_order_appealed_then_approved_can_be_reordered(monkeypatch):
    replies, refs, _ = run([("api", "block"), ("create", "blocked", HARBOR, CASES, 1),
                            ("check", "blocked"), ("appeal", "blocked"), ("approve", "blocked"),
                            ("create", "again", HARBOR, CASES, 1), ("check", "again"),
                            ("pay", "again", True)], monkeypatch)
    assert replies[3]["appeal"] == "sent" and replies[3]["status"] == "appealed"
    assert replies[-2]["action"] == "allow" and replies[-2]["action_before_review"] == "block"
    assert replies[-1]["status"] == "completed"


def test_different_quantity_is_held_again(monkeypatch):
    replies, refs, _ = run(HELD_THEN_APPROVED + [
        ("create", "more", HARBOR, CASES, 2), ("check", "more")], monkeypatch)
    assert replies[-1]["action"] == "hold" and replies[-1]["review_ref"] != refs["held"]
    assert review_log.status(review_log.get(refs["held"])) == "approved"   # still unused


def test_after_24_hours_the_reorder_is_held_again(monkeypatch):
    replies, _, _ = run(HELD_THEN_APPROVED + [
        ("wait", DAY), ("create", "late", HARBOR, CASES, 1), ("check", "late")], monkeypatch)
    assert replies[-1]["action"] == "hold" and "approved_review" not in replies[-1]


def test_used_approval_does_not_work_twice(monkeypatch):
    replies, _, _ = run(HELD_THEN_APPROVED + [
        ("create", "a", HARBOR, CASES, 1), ("check", "a"), ("pay", "a", True),
        ("wait", 700), ("create", "b", HARBOR, CASES, 1), ("check", "b")], monkeypatch)
    assert replies[-5]["action"] == "allow" and replies[-1]["action"] == "hold"


def test_saying_no_keeps_the_approval(monkeypatch):
    replies, refs, _ = run(HELD_THEN_APPROVED + [
        ("create", "again", HARBOR, CASES, 1), ("check", "again"),
        ("pay", "again", None), ("pay", "again", False)], monkeypatch)
    assert replies[-1]["status"] == "not_approved" and paid_rows() == []
    assert review_log.status(review_log.get(refs["held"])) == "approved"


def test_failed_payment_releases_the_approval(monkeypatch):
    with pytest.raises(RuntimeError, match="store down"):
        run(HELD_THEN_APPROVED + [("create", "again", HARBOR, CASES, 1), ("check", "again"),
                                  ("fail_payments",), ("pay", "again", True)], monkeypatch)
    [review] = review_log.all_reviews()
    assert review_log.status(review) == "approved" and paid_rows() == []


def test_second_checkout_cannot_use_an_approval_already_used(monkeypatch):
    replies, _, _ = run(HELD_THEN_APPROVED + [
        ("create", "a", HARBOR, CASES, 1), ("create", "b", HARBOR, CASES, 1),
        ("check", "a"), ("check", "b"),
        ("pay", "b", True), ("pay", "a", True)], monkeypatch)
    assert replies[-4]["action"] == replies[-3]["action"] == "allow"
    assert replies[-2]["status"] == "completed"
    assert replies[-1]["fraud_check"] == "approval_gone" and replies[-1]["paid"] is False
    assert len(paid_rows()) == 1


def test_fraud_api_down_still_fails_closed_for_an_approved_order(monkeypatch):
    replies, _, _ = run(HELD_THEN_APPROVED + [
        ("api", "hold", False), ("create", "again", HARBOR, CASES, 1), ("check", "again")],
        monkeypatch)
    assert replies[-1]["fraud_check"] == "unavailable"


def test_approval_is_not_used_when_the_check_allows_anyway(monkeypatch):
    replies, refs, _ = run(HELD_THEN_APPROVED + [
        ("api", "allow"), ("create", "again", HARBOR, CASES, 1), ("check", "again"),
        ("pay", "again", True)], monkeypatch)
    assert "approved_review" not in replies[-2] and replies[-1]["status"] == "completed"
    assert review_log.status(review_log.get(refs["held"])) == "approved"


def test_the_held_checkout_itself_stays_held(monkeypatch):
    replies, refs, _ = run(HELD_THEN_APPROVED + [("check", "held"), ("pay", "held", True)],
                           monkeypatch)
    assert replies[-2]["action"] == "hold" and replies[-2]["review_ref"] == refs["held"]
    assert replies[-1]["paid"] is False and paid_rows() == []


# --- request_review and get_review_updates ---------------------------------------------------

def tool(coro_fn, *args, buyer="alice"):
    return json.loads(asyncio.run(coro_fn(*args, ToolCtx(buyer))))


def test_request_review_replies():
    hold, block = opened("hold"), opened("block", checkout="chk_b")
    assert tool(tools.request_review, hold)["reason"] == "already_waiting"
    assert tool(tools.request_review, block, buyer="bob")["reason"] == "not_found"
    sent = tool(tools.request_review, block)
    assert sent["appeal"] == "sent" and sent["store"] == "Harbor Goods"
    assert sent["items"] == [{"product": "Phone Case (Black)", "quantity": 1}]
    assert tool(tools.request_review, block)["reason"] == "already_appealed"


def test_updates_show_approved_until_used_and_rejected_once():
    ok = approved()
    no = opened(checkout="chk_no")
    review_log.decide(no, "rejected", "card looks stolen")
    first = tool(tools.get_review_updates)
    assert [r["review_ref"] for r in first["approved"]] == [ok]
    assert first["approved"][0]["expires_at"] == review_log._iso(Clock.t + DAY)
    assert [r["review_ref"] for r in first["rejected"]] == [no]
    assert "card looks stolen" not in json.dumps(first)      # the note stays internal
    second = tool(tools.get_review_updates)
    assert [r["review_ref"] for r in second["approved"]] == [ok]
    assert second["rejected"] == []                           # shown once
    review_log.claim(ok, "chk_x")
    assert tool(tools.get_review_updates)["approved"] == []


def test_updates_list_waiting_but_not_unappealed_blocks_or_other_buyers():
    pending = opened()
    opened("block", checkout="chk_b")                         # never appealed: no reminder
    appealed = opened("block", checkout="chk_c")
    review_log.appeal(appealed, "alice")
    opened(buyer="bob", checkout="chk_bob")
    updates = tool(tools.get_review_updates)
    assert [(r["review_ref"], r["status"]) for r in updates["waiting"]] == [
        (pending, "pending"), (appealed, "appealed")]
    assert updates["approved"] == updates["rejected"] == []


def test_broken_review_log_in_the_tools(review_log_file):
    review_log_file.write_text("{not json\n", encoding="utf-8")
    assert "error" in tool(tools.get_review_updates)
    assert tool(tools.request_review, "r_x")["reason"] == "review_log_unreadable"


# --- scripts/review.py -------------------------------------------------------------------

def test_script_list_approve_show(capsys):
    ref = opened()
    blocked = opened("block", checkout="chk_b")
    assert review_script.main(["list"]) == 0
    out = capsys.readouterr().out
    assert ref in out and blocked not in out                  # blocks need an appeal first
    assert review_script.main(["approve", ref, "--note", "known customer"]) == 0
    assert "re-order exactly this once" in capsys.readouterr().out
    assert review_script.main(["show", ref]) == 0
    out = capsys.readouterr().out
    assert "known customer" in out and "decided" in out and "usable until" in out
    assert review_script.main(["list"]) == 0
    assert "Nothing needs a decision." in capsys.readouterr().out
    assert review_script.main(["list", "--all"]) == 0
    assert ref in capsys.readouterr().out


def test_script_refusals(capsys, review_log_file):
    blocked = opened("block")
    assert review_script.main(["approve", blocked]) == 1
    assert "only after the buyer appeals" in capsys.readouterr().out
    assert review_script.main(["reject", "r_nope"]) == 1
    assert review_script.main(["show", "r_nope"]) == 1
    review_log_file.write_text("{not json\n", encoding="utf-8")
    assert review_script.main(["list"]) == 2


# --- through ADK: the new tools can be called, and appealing never approves -----------------

def test_adk_model_can_read_updates_and_appeal_but_not_approve():
    from google.adk.models import BaseLlm, LlmResponse
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    from agent_payments.agent import root_agent

    block = opened("block")

    def call(name, **args):
        return LlmResponse(content=types.Content(role="model", parts=[
            types.Part(function_call=types.FunctionCall(name=name, args=args))]))

    class ReviewModel(BaseLlm):
        model: str = "review"

        async def generate_content_async(self, llm_request, stream=False):
            response = llm_request.contents[-1].parts[-1].function_response
            name = response.name if response else None
            if name is None:
                yield call("get_review_updates")
            elif name == "get_review_updates":
                yield call("request_review", review_ref=block)
            else:
                yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="ok")]))

    async def main():
        agent = root_agent.clone(update={"model": ReviewModel()})
        runner = InMemoryRunner(agent=agent, app_name="reviews")
        session = await runner.session_service.create_session(app_name="reviews", user_id="alice")
        results = {}
        async for event in runner.run_async(user_id="alice", session_id=session.id,
                                            new_message=types.Content(role="user", parts=[
                                                types.Part(text="hi, I want to appeal")])):
            for part in (event.content.parts if event.content and event.content.parts else []):
                if part.function_response:
                    results[part.function_response.name] = json.loads(
                        part.function_response.response["result"])
        return results
    results = asyncio.run(main())
    assert results["get_review_updates"]["waiting"] == []     # unappealed block: no reminder
    assert results["request_review"]["appeal"] == "sent"
    assert review_log.status(review_log.get(block)) == "appealed"   # appealed, not approved
