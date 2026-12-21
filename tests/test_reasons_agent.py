"""Model reasons in the agent (step 8.3).

- fraud_client keeps the API's reasons, and a bad reasons field never fails the check
- the buyer sees behavior reasons as sentences, profile reasons only as one summary line
- confirm question, hold reply, review log and tool log carry them
- reasons never change the action
"""

import json
import math

import httpx
import pytest
from test_decision_actions import fake_api, flow

from agent_payments import fraud_client, review_log, tools
from agent_payments.fraud_client import FraudResult, expected_model_sha, expected_thresholds_sha

BEHAVIOR = {"feature": "mean_prev_amount", "value": 53.98, "push": 1.27, "kind": "behavior",
            "text": "This buyer's earlier checkouts average $53.98."}
PROFILE = {"feature": "email_domain", "value": "gmail.com", "push": 0.31, "kind": "profile",
           "text": "Email domain: gmail.com."}
AMOUNT = {"feature": "amount", "value": 14.02, "push": 0.29, "kind": "behavior",
          "text": "The order total is $14.02."}
REASONS = [BEHAVIOR, PROFILE, AMOUNT]


def api_with_reasons(monkeypatch, action, reasons, score=0.13):
    async def fake_score(fields, **kwargs):
        return FraudResult(ok=True, score=score, action=action, model_sha=expected_model_sha(),
                           reasons=tuple(reasons))
    monkeypatch.setattr(fraud_client, "score", fake_score)


# --- the client --------------------------------------------------------------------------------

def reply(reasons, drop=False):
    body = {"score": 0.13, "action": "hold", "model": "model_a", "model_sha": expected_model_sha(),
            "thresholds_sha": expected_thresholds_sha()}
    if not drop:
        body["reasons"] = reasons
    return fraud_client._read_reply(httpx.Response(200, json=body))


def test_client_keeps_good_reasons():
    result = reply(REASONS)
    assert result.ok and result.action == "hold"
    assert [r["feature"] for r in result.reasons] == ["mean_prev_amount", "email_domain", "amount"]


@pytest.mark.parametrize("bad", [
    "not a list", [BEHAVIOR] * 6, [{**BEHAVIOR, "text": ""}], [{**BEHAVIOR, "text": "x" * 301}],
    [{**BEHAVIOR, "kind": "secret"}], [{**BEHAVIOR, "push": "big"}], [{**BEHAVIOR, "push": True}],
    [{k: v for k, v in BEHAVIOR.items() if k != "feature"}], [BEHAVIOR, "oops"],
])
def test_bad_reasons_are_dropped_but_the_check_still_counts(bad):
    result = reply(bad)
    assert result.ok and result.action == "hold" and result.reasons == ()


def test_nan_push_is_dropped():
    assert fraud_client.read_reasons([{**BEHAVIOR, "push": math.nan}]) == ()


def test_old_api_without_reasons_still_works():
    result = reply(None, drop=True)
    assert result.ok and result.reasons == ()


# --- the sentence for the buyer -------------------------------------------------------------------

def test_behavior_reasons_and_one_profile_summary():
    text = tools._model_sentence(0.13, REASONS)
    assert text == ("The fraud model rated this order as unusual (risk score 0.130). Main reasons: "
                    "This buyer's earlier checkouts average $53.98. The order total is $14.02. "
                    + tools.PROFILE_REASON)
    assert "gmail" not in text


def test_profile_only_and_no_reasons():
    assert tools._model_sentence(0.13, [PROFILE]) == (
        "The fraud model rated this order as unusual (risk score 0.130). "
        "Main reason: details of the payment profile (card or email).")
    assert tools._model_sentence(0.13, []) == tools.MODEL_REASON.format(score=0.13)
    assert tools._model_sentence(0.13, [BEHAVIOR]).endswith("average $53.98.")


# --- through the tools ------------------------------------------------------------------------------

def test_hold_reply_and_review_log_carry_the_reasons(monkeypatch):
    api_with_reasons(monkeypatch, "hold", REASONS)
    check, (refused,), _, sold, _, checkout_id = flow(answers=(None,))
    assert check["action"] == "hold" and sold == 0
    [sentence] = check["reasons"]
    assert "Main reasons: This buyer's earlier checkouts average $53.98." in sentence
    assert "gmail" not in json.dumps(check)                     # Gemini never sees profile values
    review = review_log.get(check["review_ref"])
    assert review["model_reasons"] == REASONS                      # the reviewer sees all of them
    assert "Payment refused" in refused["error"]


def test_confirm_question_shows_the_reasons(monkeypatch):
    api_with_reasons(monkeypatch, "confirm", REASONS, score=0.06)
    check, _, asked, _, _, _ = flow(answers=(None, False))
    assert check["action"] == "confirm"
    [question] = asked
    assert "Main reasons: This buyer's earlier checkouts average $53.98. The order total is $14.02." in question
    assert tools.PROFILE_REASON in question and "gmail" not in question


def test_allow_shows_no_reasons_but_logs_them(monkeypatch, tool_call_log):
    api_with_reasons(monkeypatch, "allow", REASONS, score=0.01)
    check, _, asked, sold, _, checkout_id = flow(answers=(None, True))
    assert check["action"] == "allow" and check["reasons"] == [] and sold == 1
    assert "Main reasons" not in asked[0]
    notes = [json.loads(line) for line in tool_call_log.read_text(encoding="utf-8").splitlines()
             if json.loads(line)["outcome"] == "model_reasons"]
    assert [n["result"] for n in notes] == [{"checkout_id": checkout_id, "score": 0.01,
                                             "action": "allow", "reasons": REASONS}]


def test_rule_reason_alone_when_a_rule_decides(monkeypatch):
    api_with_reasons(monkeypatch, "allow", REASONS, score=0.01)
    check, _, asked, _, _, _ = flow(quantity=11, answers=(None, False))
    assert check["action"] == "confirm"                              # large quantity rule
    assert all("Main reasons" not in r for r in check["reasons"])  # the model did not raise it


def test_reasons_never_change_the_action(monkeypatch):
    for action in ("allow", "confirm", "hold"):
        api_with_reasons(monkeypatch, action, REASONS)
        assert flow(answers=(None,))[0]["action"] == action
        fake_api(monkeypatch, action)
        assert flow(answers=(None,))[0]["action"] == action


def test_prompt_tells_gemini_to_use_only_the_given_reasons():
    from agent_payments.agent import root_agent
    assert "Explain a fraud check only with the reasons it returned" in root_agent.instruction
    assert "If the reasons\n  list is empty, say there was no specific reason given" in root_agent.instruction
