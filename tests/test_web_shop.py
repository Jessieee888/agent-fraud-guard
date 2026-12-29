"""The shop of the demo website (step 12.3): engine, profiles, review news and the page.

The agent runs for real through ADK with a scripted fake model instead of Gemini (no
quota), the stores run in memory inside the engine, and the fraud check goes to the real
fraud API app in memory (conftest's fraud_api). The buyer is the website login.
"""

import json
from pathlib import Path

import pytest
from google.adk.models import BaseLlm, LlmResponse
from google.genai import types
from streamlit.testing.v1 import AppTest

from agent_payments import buyer_profile, review_log, store_log, tools
from agent_payments.agent import root_agent
from web import auth, limits, notices, shop
from web.engine import Engine

HARBOR = "http://localhost:8081"
CONFIRM = "adk_request_confirmation"
APP = str(Path(__file__).resolve().parents[1] / "web" / "app.py")
SECRETS = {"reviewer": {"password": "review-pass-1"}, "buyers": {"maya": "maya-pass-1"}}
CATEGORIES = Path(__file__).resolve().parents[1] / "fraud_api" / "artifacts" / "categories.json"


def _call(name, **args):
    return LlmResponse(content=types.Content(role="model", parts=[
        types.Part(function_call=types.FunctionCall(name=name, args=args))]))


class BuyCoffee(BaseLlm):
    """Fake model: one 250 g coffee at Harbor Goods, then pay, then a sentence."""

    model: str = "scripted"

    async def generate_content_async(self, llm_request, stream=False):
        last = llm_request.contents[-1].parts[-1]
        response = last.function_response
        if response is None:
            reply = _call("create_checkout", merchant_url=HARBOR,
                          items=[{"variant_id": "coffee_250g", "quantity": 1}])
        elif response.name == "create_checkout":
            checkout = json.loads(response.response["result"])
            assert "id" in checkout, checkout
            reply = _call("check_fraud_risk", checkout_id=checkout["id"], merchant_url=HARBOR)
        elif response.name == "check_fraud_risk":
            check = json.loads(response.response["result"])
            if check.get("fraud_check") != "done":     # a failed check: just say so
                reply = LlmResponse(content=types.Content(
                    role="model", parts=[types.Part(text="I cannot pay right now.")]))
                yield reply
                return
            reply = _call("complete_purchase", checkout_id=check["checkout_id"],
                          merchant_url=HARBOR)
        else:
            reply = LlmResponse(content=types.Content(
                role="model", parts=[types.Part(text="All done.")]))
        yield reply


@pytest.fixture
def engine(fraud_api, monkeypatch):
    """A fresh engine with the fake model; the tools' UCP client is restored afterwards."""
    monkeypatch.setattr(tools, "_ucp", tools._ucp)
    monkeypatch.setitem(buyer_profile.PROFILES, "maya", buyer_profile.CHOICES["Visa debit, gmail.com"])
    return Engine(agent=root_agent.clone(update={"model": BuyCoffee()}))


def events(buyer):
    return [e["event"] for e in store_log.history(buyer, float("inf"))]


# ── engine ─────────────────────────────────────────────────

def test_engine_buys_after_the_buyer_says_yes(engine):
    sid = engine.new_session("maya")
    turn = engine.send("maya", sid, "buy one 250 g coffee from Harbor Goods")
    kinds = [s["kind"] for s in turn.steps]
    assert kinds[:2] == ["call", "tool"] and "fraud" in kinds
    check = next(s["check"] for s in turn.steps if s["kind"] == "fraud")
    assert check["fraud_check"] == "done" and check["action"] == "allow"
    assert len(turn.pending) == 1 and "$16.18" in turn.pending[0].question
    assert events("maya") == ["checkout_created"]          # nothing paid before the yes

    turn = engine.answer("maya", sid, turn.pending, [True])
    assert events("maya") == ["checkout_created", "completed"]
    assert {"kind": "text", "text": "All done."} in turn.steps
    assert not turn.pending


def test_engine_does_not_pay_after_no(engine):
    sid = engine.new_session("maya")
    turn = engine.send("maya", sid, "buy one 250 g coffee from Harbor Goods")
    engine.answer("maya", sid, turn.pending, [False])
    assert "completed" not in events("maya")


def test_engine_logs_the_session_buyer(engine, monkeypatch):
    monkeypatch.setitem(buyer_profile.PROFILES, "scott", buyer_profile.CHOICES["Visa debit, gmail.com"])
    for buyer in ("maya", "scott"):
        sid = engine.new_session(buyer)
        turn = engine.send(buyer, sid, "buy coffee")
        engine.answer(buyer, sid, turn.pending, [True])
    assert events("maya") == events("scott") == ["checkout_created", "completed"]


def test_buyer_without_profile_is_never_paid(engine):
    sid = engine.new_session("nobody")
    turn = engine.send("nobody", sid, "buy coffee")
    check = next(s["check"] for s in turn.steps if s["kind"] == "fraud")
    assert check["fraud_check"] != "done"
    assert not turn.pending
    assert "completed" not in events("nobody")


# ── profiles ───────────────────────────────────────────────

def test_profile_choices_use_only_values_the_model_learned():
    known = json.loads(CATEGORIES.read_text(encoding="utf-8"))
    for profile in buyer_profile.CHOICES.values():
        assert profile.card_network in known["card_network"]
        assert profile.card_type in known["card_type"]
        assert profile.email_domain in known["email_domain"]


def test_set_profile_and_label(monkeypatch):
    monkeypatch.setattr(buyer_profile, "PROFILES", dict(buyer_profile.PROFILES))
    assert buyer_profile.profile_label("maya") is None
    buyer_profile.set_profile("maya", "Mastercard credit, yahoo.com")
    assert buyer_profile.get_profile("maya")["card_network"] == "mastercard"
    assert buyer_profile.profile_label("maya") == "Mastercard credit, yahoo.com"
    with pytest.raises(KeyError):
        buyer_profile.set_profile("maya", "Real card 4111")


# ── review news ────────────────────────────────────────────

def _review(action="hold", buyer="maya"):
    return review_log.open_review(
        buyer_id=buyer, merchant_url=HARBOR, checkout_id=f"chk_{action}", items=[
            {"variant_id": "headphones_black", "product": "Wireless Headphones", "quantity": 1}],
        amount=8638, score=0.19, api_action=action, rule_hits=[], action=action)["ref"]


def test_news_lists_waiting_then_approved():
    ref = _review()
    news = notices.updates("maya")
    assert [i["review_ref"] for i in news["waiting"]] == [ref]
    review_log.decide(ref, "approved", note="known customer")
    news = notices.updates("maya")
    assert [i["review_ref"] for i in news["approved"]] == [ref] and not news["waiting"]
    assert "note" not in json.dumps(news) and "0.19" not in json.dumps(news)
    assert notices.updates("maya")["approved"]               # still there until used


def test_rejection_is_shown_once_also_for_the_agent():
    ref = _review()
    review_log.decide(ref, "rejected", note="burst of carts")
    assert [i["review_ref"] for i in notices.updates("maya")["rejected"]] == [ref]
    assert notices.updates("maya")["rejected"] == []
    assert review_log.get(ref)["notified_at"]                # the agent's tool skips it too


def test_blocked_order_can_be_appealed_and_news_is_per_buyer():
    ref = _review("block")
    assert [i["review_ref"] for i in notices.updates("maya")["blocked"]] == [ref]
    assert notices.updates("scott") == {"approved": [], "rejected": [], "waiting": [],
                                        "blocked": []}
    review_log.appeal(ref, "maya")
    news = notices.updates("maya")
    assert not news["blocked"] and news["waiting"][0]["status"] == "appealed"


def test_shop_page_refuses_a_reviewer_login():
    with pytest.raises(auth.NotAllowed):
        shop.page(auth.Login("reviewer", "reviewer"))


# ── the page ───────────────────────────────────────────────

@pytest.fixture
def page(engine, monkeypatch):
    monkeypatch.setattr(shop, "ENGINE", engine)
    monkeypatch.setattr(shop, "USAGE", limits.Usage())        # fresh daily counts
    monkeypatch.delitem(buyer_profile.PROFILES, "maya")       # starts without a profile
    at = AppTest.from_file(APP, default_timeout=60)
    for key, value in SECRETS.items():
        at.secrets[key] = value
    at.run()
    at.text_input(key="username").input("maya")
    at.text_input(key="password").input("maya-pass-1")
    at.button[0].click()
    return at.run()


def test_page_asks_for_a_profile_first(page):
    assert not page.exception
    assert page.title[0].value == "Shop"
    assert page.selectbox(key="profile_choice").options == list(buyer_profile.CHOICES)
    assert not page.chat_input


def test_page_buys_after_approve(page):
    page.selectbox(key="profile_choice").select("Visa debit, gmail.com")
    page.button(key="profile_save").click()
    page.run()
    assert buyer_profile.profile_label("maya") == "Visa debit, gmail.com"

    page.chat_input(key="chat_text").set_value("buy one 250 g coffee from Harbor Goods")
    page.run()
    assert not page.exception
    assert any("Fraud check: allow" in s.value for s in page.success)
    assert any("$16.18" in w.value for w in page.warning)      # the payment question
    assert events("maya") == ["checkout_created"]

    approve = next(b for b in page.button if b.label == "Approve payment")
    approve.click()
    page.run()
    assert not page.exception
    assert events("maya") == ["checkout_created", "completed"]
    assert any("All done." in m.value for m in page.markdown)
    assert any("Approved payment" in m.value for m in page.markdown)   # the answer stays
    assert any("$16.18" in c.value for c in page.caption)              # with its question


def test_page_shows_review_news_and_appeals(page):
    page.selectbox(key="profile_choice").select("Visa debit, gmail.com")
    page.button(key="profile_save").click()
    page.run()
    ref = _review("block")
    page.run()
    assert any(ref in w.value and "Blocked" in w.value for w in page.warning)
    page.button(key=f"appeal_{ref}").click()
    page.run()
    assert review_log.get(ref)["status"] == "appealed"
    assert any("Appeal sent" in s.value for s in page.success)


class Busy(Exception):
    code = 503


def test_failed_answer_turn_does_not_break_the_page(page, monkeypatch):
    """Gemini fails right after Approve (seen live: 503 high demand): the page must not
    keep waiting for an answer, and nothing is paid."""
    page.selectbox(key="profile_choice").select("Visa debit, gmail.com")
    page.button(key="profile_save").click()
    page.run()
    page.chat_input(key="chat_text").set_value("buy one 250 g coffee from Harbor Goods")
    page.run()

    def busy(*args, **kwargs):
        raise Busy("503 UNAVAILABLE")
    monkeypatch.setattr(shop.ENGINE, "answer_stream", busy)
    next(b for b in page.button if b.label == "Approve payment").click()
    page.run()
    assert not page.exception
    assert any("Gemini is busy" in e.value and "Nothing was paid" in e.value for e in page.error)
    assert page.session_state["pending"] == []
    assert not page.chat_input(key="chat_text").disabled
    assert "completed" not in events("maya")


@pytest.mark.parametrize("error, words", [
    (Busy(), "Gemini is busy"),
    (type("Quota", (Exception,), {"code": 429})(), "quota is used up"),
    (TimeoutError(), "took too long"),
    (ValueError("x"), "could not answer (ValueError)"),
])
def test_failure_text(error, words):
    text = shop.failure_text(error)
    assert words in text and "Nothing was paid" in text


# ── live steps and Gemini times ────────────────────────────

def test_send_stream_gives_steps_in_order_then_the_question(engine):
    sid = engine.new_session("maya")
    items = list(engine.send_stream("maya", sid, "buy coffee"))
    kinds = [i["kind"] if isinstance(i, dict) else "question" for i in items]
    assert kinds[0] == "call"
    assert kinds.index("fraud") < kinds.index("question")      # never asked before the check


def test_send_stream_raises_the_turn_error(engine, monkeypatch):
    async def broken(**kwargs):
        raise Busy("503")
        yield  # noqa: unreachable, makes this an async generator
    monkeypatch.setattr(engine.runner, "run_async", broken)
    sid = engine.new_session("maya")
    with pytest.raises(Busy):
        list(engine.send_stream("maya", sid, "buy coffee"))


def test_every_gemini_call_is_timed(engine, monkeypatch, tmp_path):
    from web import gemini_log
    monkeypatch.setenv("GEMINI_LOG_PATH", str(tmp_path / "gemini.jsonl"))
    sid = engine.new_session("maya")
    started = __import__("time").time()
    engine.send("maya", sid, "buy coffee")
    calls = gemini_log.calls_since(sid, started)
    assert len(calls) >= 3                       # at least one per tool call the model made
    assert all(c["outcome"] == "ok" and c["duration_ms"] >= 0 and c["buyer_id"] == "maya"
               for c in calls)
    lines = (tmp_path / "gemini.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(calls)
    assert "coffee" not in "".join(lines)        # no prompt or reply text in the log
    assert gemini_log.summary(calls).startswith(f"Gemini: {len(calls)} calls, ")


def test_gemini_summary_text():
    from web import gemini_log
    calls = [{"duration_ms": 2000, "outcome": "ok"}, {"duration_ms": 6100, "outcome": "error"}]
    assert gemini_log.summary(calls) == "Gemini: 2 calls, 8.1 s (slowest 6.1 s), 1 failed"
    assert gemini_log.summary([]) is None


def test_page_shows_the_gemini_time_of_each_turn(page):
    page.selectbox(key="profile_choice").select("Visa debit, gmail.com")
    page.button(key="profile_save").click()
    page.run()
    page.chat_input(key="chat_text").set_value("buy one 250 g coffee from Harbor Goods")
    page.run()
    assert any(c.value.startswith("⏱ Gemini: ") and " calls, " in c.value for c in page.caption)
