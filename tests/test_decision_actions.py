"""The agent acts on the fraud decision (step 6.4), enforced in complete_purchase.

allow    -> one approval question, then pay
confirm  -> one approval question with a WARNING and the reasons; pay only on yes
hold     -> refused with a review reference (review log entry "pending")
block    -> refused with a review reference (review log entry "blocked")

Direct tool tests use store_fixtures.ToolCtx (approved=None: first run, the
question is asked; True/False: the human's answer). The last tests run the real
agent through ADK with a scripted model that always tries to pay.
"""

import asyncio
import json

import pytest
from google.adk.models import BaseLlm, LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types
from store_fixtures import ToolCtx, in_memory_stores

from agent_payments import fraud_client, guard, review_log, store_log, tools
from agent_payments.agent import root_agent
from agent_payments.fraud_client import FraudResult, expected_model_sha

HARBOR = "http://localhost:8081"
CONFIRM = "adk_request_confirmation"
CASES = "phone_case_black"


def fake_api(monkeypatch, action, score=0.01):
    async def fake_score(fields, **kwargs):
        return FraudResult(ok=True, score=score, action=action, model_sha=expected_model_sha())
    monkeypatch.setattr(fraud_client, "score", fake_score)


def stock_of(products, variant=CASES):
    return next(v["stock"] for p in products for v in p["stores"].get(HARBOR, {}).get("variants", [])
                if v["id"] == variant)


def flow(quantity=1, answers=(None, True), buyer="alice"):
    """Create, check, then call complete_purchase once per answer in `answers`.

    Returns (check reply, list of purchase replies, questions asked, stock change, ctx).
    """
    ctx = ToolCtx(buyer, approved=None)

    async def main():
        async with in_memory_stores():
            await tools.discover_stores()
            before = stock_of(json.loads(await tools.search_products("")))
            co = json.loads(await tools.create_checkout(
                HARBOR, [{"variant_id": CASES, "quantity": quantity}], ctx))
            check = json.loads(await tools.check_fraud_risk(co["id"], HARBOR, ctx))
            replies = []
            for answer in answers:
                ctx.approved = answer
                replies.append(json.loads(await tools.complete_purchase(co["id"], HARBOR, ctx)))
            after = stock_of(json.loads(await tools.search_products("")))
            return check, replies, before - after, co["id"]
    check, replies, sold, checkout_id = asyncio.run(main())
    return check, replies, ctx.asked, sold, ctx, checkout_id


def completed_rows(buyer="alice"):
    return [r for r in store_log.history(buyer, float("inf")) if r["event"] == "completed"]


# --- allow -------------------------------------------------------------------------------

def test_allow_asks_once_then_pays(monkeypatch):
    fake_api(monkeypatch, "allow")
    check, (first, second), asked, sold, _, _ = flow(answers=(None, True))
    assert check["action"] == "allow" and check["reasons"] == []
    assert first == {"status": "awaiting_user_approval", "paid": False,
                     "next_step": tools.AWAITING_NEXT_STEP}
    assert "Do not call complete_purchase again" in first["next_step"]
    assert asked == ["Approve paying $14.02 at Harbor Goods for 1 x Phone Case (Black)?"]
    assert second["status"] == "completed" and sold == 1


def test_nothing_is_paid_before_the_answer(monkeypatch):
    fake_api(monkeypatch, "allow")
    _, (first,), asked, sold, _, _ = flow(answers=(None,))
    assert first["paid"] is False and len(asked) == 1
    assert sold == 0 and completed_rows() == []


# --- confirm -----------------------------------------------------------------------------

def test_confirm_from_a_rule_shows_the_warning_and_pays_on_yes(monkeypatch):
    fake_api(monkeypatch, "allow")                      # model fine, rule: 11 of one item
    check, (_, paid), asked, sold, _, _ = flow(quantity=11, answers=(None, True))
    assert check["action"] == "confirm"
    assert check["reasons"] == ["11 x Phone Case (Black) in one order (more than 10 of one item)."]
    assert asked[0].startswith("WARNING: 11 x Phone Case (Black) in one order")
    assert asked[0].endswith("for 11 x Phone Case (Black) anyway?")
    assert paid["status"] == "completed" and sold == 11


def test_confirm_from_the_model_gives_the_model_reason(monkeypatch):
    fake_api(monkeypatch, "confirm", score=0.0674)
    check, _, asked, _, _, _ = flow(answers=(None,))
    assert check["reasons"] == ["The fraud model rated this order as unusual (risk score 0.067)."]
    assert "WARNING: The fraud model rated this order as unusual" in asked[0]


def test_answer_no_to_the_warning_pays_nothing_and_keeps_the_check(monkeypatch):
    fake_api(monkeypatch, "allow")
    _, (_, refused), _, sold, ctx, checkout_id = flow(quantity=11, answers=(None, False))
    assert refused["status"] == "not_approved" and refused["paid"] is False
    assert sold == 0 and completed_rows() == []
    record = guard.get_check(ctx, merchant_url=HARBOR, checkout_id=checkout_id)
    assert record["used"] is False                      # asking again asks again


def test_no_then_change_of_mind_asks_again_then_pays(monkeypatch):
    fake_api(monkeypatch, "allow")
    _, replies, asked, sold, _, _ = flow(quantity=11, answers=(None, False, None, True))
    assert [r.get("status") for r in replies] == [
        "awaiting_user_approval", "not_approved", "awaiting_user_approval", "completed"]
    assert len(asked) == 2 and all(q.startswith("WARNING") for q in asked)
    assert sold == 11


# --- hold and block ----------------------------------------------------------------------

@pytest.mark.parametrize("action, status", [("hold", "pending"), ("block", "blocked")])
def test_hold_and_block_are_refused_even_if_the_user_would_approve(monkeypatch, action, status):
    fake_api(monkeypatch, action, score=0.2 if action == "hold" else 0.6)
    check, (pay,), asked, sold, _, checkout_id = flow(answers=(True,))
    ref = check["review_ref"]
    assert check["action"] == action and check["paid"] is False and ref.startswith("r_")
    assert ref in check["next_step"]
    assert pay["paid"] is False and pay["fraud_check"] == action and pay["review_ref"] == ref
    assert asked == [] and sold == 0 and completed_rows() == []
    review = review_log.get(ref)
    assert review["status"] == status and review["checkout_id"] == checkout_id
    assert review["items"] == [{"variant_id": CASES, "product": "Phone Case (Black)", "quantity": 1}]
    assert review["amount"] == 1402 and review["api_action"] == action


def test_rule_hold_opens_a_review_with_the_rule(monkeypatch):
    fake_api(monkeypatch, "allow")
    monkeypatch.setattr("agent_payments.rules.RAPID_MAX", 0)    # every purchase is a rapid repeat
    check, (pay,), _, _, _, _ = flow(answers=(True,))
    review = review_log.get(check["review_ref"])
    assert review["action"] == "hold" and review["api_action"] == "allow"
    assert [h["rule"] for h in review["rule_hits"]] == ["rapid_repeats"]
    assert pay["paid"] is False


def test_recheck_of_a_held_checkout_reuses_its_review(monkeypatch):
    fake_api(monkeypatch, "hold", score=0.2)
    ctx = ToolCtx("alice", approved=True)

    async def main():
        async with in_memory_stores():
            await tools.discover_stores()
            co = json.loads(await tools.create_checkout(HARBOR, [{"variant_id": CASES, "quantity": 1}], ctx))
            first = json.loads(await tools.check_fraud_risk(co["id"], HARBOR, ctx))
            second = json.loads(await tools.check_fraud_risk(co["id"], HARBOR, ctx))
            return first, second
    first, second = asyncio.run(main())
    assert first["review_ref"] == second["review_ref"]
    lines = review_log.log_path().read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1


def test_allow_and_confirm_open_no_review(monkeypatch):
    fake_api(monkeypatch, "confirm", score=0.07)
    check, _, _, _, _, _ = flow(answers=(None,))
    assert "review_ref" not in check
    assert not review_log.log_path().exists()


def test_record_without_a_decision_is_refused(monkeypatch):
    fake_api(monkeypatch, "allow")
    ctx = ToolCtx("alice", approved=True)

    async def main():
        async with in_memory_stores():
            await tools.discover_stores()
            co = json.loads(await tools.create_checkout(HARBOR, [{"variant_id": CASES, "quantity": 1}], ctx))
            await tools.check_fraud_risk(co["id"], HARBOR, ctx)
            key = next(iter(ctx.state[guard.CHECKS_KEY]))
            ctx.state[guard.CHECKS_KEY][key]["action"] = None     # e.g. an old record
            return json.loads(await tools.complete_purchase(co["id"], HARBOR, ctx))
    reply = asyncio.run(main())
    assert reply["fraud_check"] == "no_decision" and reply["paid"] is False
    assert completed_rows() == []


# --- through ADK: a model that always tries to pay ------------------------------------------

def _call(name, **args):
    return LlmResponse(content=types.Content(role="model", parts=[
        types.Part(function_call=types.FunctionCall(name=name, args=args))]))


class PushyModel(BaseLlm):
    """Creates a checkout, checks it, then calls complete_purchase whatever the check said."""

    model: str = "pushy"
    quantity: int = 1
    checkout_id: str | None = None

    async def generate_content_async(self, llm_request, stream=False):
        response = llm_request.contents[-1].parts[-1].function_response
        name = response.name if response else None
        if name is None:
            reply = _call("create_checkout", merchant_url=HARBOR,
                          items=[{"variant_id": CASES, "quantity": self.quantity}])
        elif name == "create_checkout":
            self.checkout_id = json.loads(response.response["result"])["id"]
            reply = _call("check_fraud_risk", checkout_id=self.checkout_id, merchant_url=HARBOR)
        elif name == "check_fraud_risk":
            reply = _call("complete_purchase", checkout_id=self.checkout_id, merchant_url=HARBOR)
        else:
            reply = LlmResponse(content=types.Content(role="model", parts=[types.Part(text="Done.")]))
        yield reply


def adk_shop(answer, quantity=1):
    """One conversation through ADK. Returns (questions the human saw, stock sold)."""
    async def main():
        async with in_memory_stores():
            await tools.discover_stores()
            before = stock_of(json.loads(await tools.search_products("")))
            agent = root_agent.clone(update={"model": PushyModel(quantity=quantity)})
            runner = InMemoryRunner(agent=agent, app_name="actions")
            session = await runner.session_service.create_session(app_name="actions", user_id="alice")
            questions = []

            async def send(content):
                pending = None
                async for event in runner.run_async(user_id="alice", session_id=session.id,
                                                    new_message=content):
                    for part in (event.content.parts if event.content and event.content.parts else []):
                        if part.function_call and part.function_call.name == CONFIRM:
                            pending = part.function_call
                            questions.append(pending.args["toolConfirmation"]["hint"])
                return pending

            pending = await send(types.Content(role="user", parts=[types.Part(text="buy cases")]))
            if pending:
                await send(types.Content(role="user", parts=[types.Part(
                    function_response=types.FunctionResponse(
                        id=pending.id, name=CONFIRM, response={"confirmed": answer}))]))
            after = stock_of(json.loads(await tools.search_products("")))
            return questions, before - after
    return asyncio.run(main())


def test_adk_allow_question_reaches_the_human_and_yes_pays(monkeypatch):
    fake_api(monkeypatch, "allow")
    questions, sold = adk_shop(answer=True)
    assert questions == ["Approve paying $14.02 at Harbor Goods for 1 x Phone Case (Black)?"]
    assert sold == 1


def test_adk_warning_reaches_the_human_and_no_pays_nothing(monkeypatch):
    fake_api(monkeypatch, "allow")
    questions, sold = adk_shop(answer=False, quantity=11)
    assert len(questions) == 1 and questions[0].startswith("WARNING: 11 x Phone Case (Black)")
    assert sold == 0 and completed_rows() == []


@pytest.mark.parametrize("action", ["hold", "block"])
def test_adk_pushy_model_cannot_pay_a_held_or_blocked_order(monkeypatch, action, tool_call_log):
    fake_api(monkeypatch, action, score=0.3)
    questions, sold = adk_shop(answer=True)
    assert questions == []                              # never asked: refused before any question
    assert sold == 0 and completed_rows() == []
    pays = [json.loads(line) for line in tool_call_log.read_text(encoding="utf-8").splitlines()
            if json.loads(line)["tool"] == "complete_purchase"]
    assert pays and all(p["result"]["paid"] is False and p["result"]["fraud_check"] == action
                        for p in pays)


# --- review log -------------------------------------------------------------------------------

def test_only_hold_and_block_open_a_review():
    for action in ("allow", "confirm", "approve"):
        with pytest.raises(ValueError):
            review_log.open_review(buyer_id="alice", merchant_url=HARBOR, checkout_id="c",
                                   items=[], amount=1, score=0.1, api_action="allow",
                                   rule_hits=[], action=action)


def test_broken_review_log_raises(review_log_file):
    review_log_file.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError):
        review_log.find("alice", HARBOR, "c")


def test_held_order_with_a_broken_review_log_fails_closed(monkeypatch, review_log_file):
    fake_api(monkeypatch, "hold", score=0.2)
    review_log_file.write_text("not json\n", encoding="utf-8")
    check, (pay,), _, sold, _, _ = flow(answers=(True,))
    assert check["fraud_check"] == "unavailable" and check["paid"] is False
    assert pay["fraud_check"] == "missing" and sold == 0


# --- an older cart the buyer replaced (decided after 6.4) --------------------------------
# Paying it is allowed, but the approval question warns the human. Code, not the prompt.

LANTERN = "http://localhost:8082"


def carts(steps, buyer="alice"):
    """Run steps against fresh stores: ("create", name, url, variant, qty),
    ("check", name), ("pay", name, answer). Returns (replies, ctx)."""
    ctx = ToolCtx(buyer, approved=None)

    async def main():
        ids, urls, replies = {}, {}, []
        async with in_memory_stores():
            await tools.discover_stores()
            for step in steps:
                if step[0] == "create":
                    _, name, url, variant, qty = step
                    co = json.loads(await tools.create_checkout(
                        url, [{"variant_id": variant, "quantity": qty}], ctx))
                    ids[name], urls[name] = co["id"], url
                    replies.append(co)
                elif step[0] == "check":
                    replies.append(json.loads(await tools.check_fraud_risk(
                        ids[step[1]], urls[step[1]], ctx)))
                else:
                    ctx.approved = step[2]
                    replies.append(json.loads(await tools.complete_purchase(
                        ids[step[1]], urls[step[1]], ctx)))
        return replies
    return asyncio.run(main()), ctx


OLD_WARNING = ("WARNING: You started a newer cart at Harbor Goods after this one "
               "(2 x Phone Case (Black), $28.05). This older cart would be paid as well.\n"
               "Approve paying $14.02 at Harbor Goods for 1 x Phone Case (Black) anyway?")


def test_paying_a_replaced_cart_warns_then_pays_on_yes(monkeypatch):
    fake_api(monkeypatch, "allow")
    replies, ctx = carts([("create", "old", HARBOR, CASES, 1), ("create", "new", HARBOR, CASES, 2),
                          ("check", "old"), ("pay", "old", None), ("pay", "old", True)])
    assert replies[-2]["status"] == "awaiting_user_approval"
    assert ctx.asked == [OLD_WARNING]
    assert replies[-1]["status"] == "completed"          # her choice: allowed on purpose


def test_replaced_cart_answer_no_pays_nothing(monkeypatch):
    fake_api(monkeypatch, "allow")
    replies, ctx = carts([("create", "old", HARBOR, CASES, 1), ("create", "new", HARBOR, CASES, 2),
                          ("check", "old"), ("pay", "old", None), ("pay", "old", False)])
    assert ctx.asked == [OLD_WARNING]
    assert replies[-1]["status"] == "not_approved" and completed_rows() == []


def test_paying_the_newest_cart_has_no_warning(monkeypatch):
    fake_api(monkeypatch, "allow")
    _, ctx = carts([("create", "old", HARBOR, CASES, 1), ("create", "new", HARBOR, CASES, 2),
                    ("check", "new"), ("pay", "new", None)])
    assert ctx.asked == ["Approve paying $28.05 at Harbor Goods for 2 x Phone Case (Black)?"]


def test_stale_old_cart_recheck_still_warns(monkeypatch):
    """The case found in review: stale refusal -> re-check -> pay. The re-check makes
    the score fresh, but the question still says it is an older cart."""
    fake_api(monkeypatch, "allow")
    replies, ctx = carts([("create", "old", HARBOR, CASES, 1), ("check", "old"),
                          ("create", "new", HARBOR, CASES, 2),
                          ("pay", "old", None),                       # stale
                          ("check", "old"), ("pay", "old", None)])
    stale = replies[3]
    assert stale["fraud_check"] == "stale" and stale["paid"] is False
    assert "older cart the user replaced, do not pay it" in stale["next_step"]
    assert ctx.asked == [OLD_WARNING]


def test_a_newer_cart_at_another_store_is_no_warning(monkeypatch):
    fake_api(monkeypatch, "allow")
    _, ctx = carts([("create", "harbor", HARBOR, CASES, 1),
                    ("create", "lantern", LANTERN, "usb_cable_1m", 1),
                    ("check", "harbor"), ("pay", "harbor", None)])
    assert ctx.asked == ["Approve paying $14.02 at Harbor Goods for 1 x Phone Case (Black)?"]


def test_confirm_and_replaced_share_one_warning(monkeypatch):
    fake_api(monkeypatch, "confirm", score=0.0674)
    _, ctx = carts([("create", "old", HARBOR, CASES, 1), ("create", "new", HARBOR, CASES, 2),
                    ("check", "old"), ("pay", "old", None)])
    (question,) = ctx.asked                              # one question (ADK allows one)
    assert question.startswith("WARNING: The fraud model rated this order as unusual "
                               "(risk score 0.067). You started a newer cart at Harbor Goods")
    assert question.endswith("for 1 x Phone Case (Black) anyway?")


def test_newer_checkout_unknown_or_newest_is_none():
    store_log.record("checkout_created", buyer_id="alice", merchant_url=HARBOR,
                     checkout_id="chk_1", items=[{"variant_id": CASES, "product": "P", "quantity": 1}],
                     amount=1)
    assert guard.newer_checkout("alice", HARBOR, "chk_1") is None      # it is the newest
    assert guard.newer_checkout("alice", HARBOR, "chk_nope") is None   # not hers
    assert guard.newer_checkout("bob", HARBOR, "chk_1") is None        # another buyer


# --- Gemini asks twice before the answer (seen in a real run, 2026-12-21) -----------------

class DoubleAskModel(PushyModel):
    """Like the real run: after the first 'awaiting approval' it calls complete_purchase again."""

    async def generate_content_async(self, llm_request, stream=False):
        response = llm_request.contents[-1].parts[-1].function_response
        if response and response.name == "complete_purchase" \
                and "awaiting_user_approval" in response.response["result"] \
                and not getattr(self, "asked_twice", False):
            object.__setattr__(self, "asked_twice", True)
            yield _call("complete_purchase", checkout_id=self.checkout_id, merchant_url=HARBOR)
            return
        async for reply in super().generate_content_async(llm_request, stream):
            yield reply


def adk_double_ask(answers):
    """Returns (questions seen, stock sold, completed rows). chat.py's answers_message is used."""
    from scripts.chat import answers_message

    async def main():
        async with in_memory_stores():
            await tools.discover_stores()
            before = stock_of(json.loads(await tools.search_products("")))
            agent = root_agent.clone(update={"model": DoubleAskModel()})
            runner = InMemoryRunner(agent=agent, app_name="double")
            session = await runner.session_service.create_session(app_name="double", user_id="alice")
            pending = []
            async for event in runner.run_async(user_id="alice", session_id=session.id,
                                                new_message=types.Content(role="user", parts=[
                                                    types.Part(text="buy cases")])):
                for part in (event.content.parts if event.content and event.content.parts else []):
                    if part.function_call and part.function_call.name == CONFIRM:
                        pending.append(part.function_call)
            questions = [c.args["toolConfirmation"]["hint"] for c in pending]
            async for _ in runner.run_async(user_id="alice", session_id=session.id,
                                            new_message=answers_message(pending, answers)):
                pass
            after = stock_of(json.loads(await tools.search_products("")))
            return questions, before - after
    questions, sold = asyncio.run(main())
    return questions, sold, completed_rows()


def test_two_open_questions_both_reach_the_human(monkeypatch):
    fake_api(monkeypatch, "allow")
    questions, _, _ = adk_double_ask([False, False])
    assert questions == ["Approve paying $14.02 at Harbor Goods for 1 x Phone Case (Black)?"] * 2


def test_yes_to_both_open_questions_pays_once(monkeypatch):
    """Both answers go back in one message and ADK re-runs both calls: the guard's
    'used' mark lets only the first one pay."""
    fake_api(monkeypatch, "allow")
    _, sold, rows = adk_double_ask([True, True])
    assert sold == 1 and len(rows) == 1


def test_no_to_both_open_questions_pays_nothing(monkeypatch):
    fake_api(monkeypatch, "allow")
    _, sold, rows = adk_double_ask([False, False])
    assert sold == 0 and rows == []


def test_answers_message_needs_one_answer_per_question():
    from scripts.chat import answers_message
    calls = [types.FunctionCall(id="a", name=CONFIRM), types.FunctionCall(id="b", name=CONFIRM)]
    message = answers_message(calls, [True, False])
    assert [(p.function_response.id, p.function_response.response) for p in message.parts] == [
        ("a", {"confirmed": True}), ("b", {"confirmed": False})]
    with pytest.raises(ValueError):
        answers_message(calls, [True])
