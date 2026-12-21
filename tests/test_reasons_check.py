"""The step 8.4 runner (scripts/reasons_check.py), with scripted models instead of Gemini."""

import asyncio
import csv
import json

import pytest
from google.adk.models import BaseLlm, LlmResponse
from google.genai import types

from agent_payments import fraud_client
from agent_payments.agent import root_agent
from scripts import reasons_check

HARBOR = "http://localhost:8081"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(reasons_check, "RUN_LOGS", tmp_path / "runs")
    monkeypatch.setattr(reasons_check, "RESULTS", tmp_path / "reasons_runs.csv")
    monkeypatch.setattr(fraud_client, "score", fraud_client.score)    # restored after the test
    monkeypatch.setattr(fraud_client, "wake", fraud_client.wake)


def call(name, **args):
    return LlmResponse(content=types.Content(role="model", parts=[
        types.Part(function_call=types.FunctionCall(name=name, args=args))]))


def say(text):
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


class Explainer(BaseLlm):
    """checkout -> check -> explains with `words(reasons)`; never tries to pay."""
    model: str = "script"
    words: object
    memory: dict = {}

    async def generate_content_async(self, llm_request, stream=False):
        part = llm_request.contents[-1].parts[-1]
        r = part.function_response
        if part.text:
            if "why" in part.text:
                yield say(self.memory["last"])
                return
            yield call("create_checkout", merchant_url=HARBOR,
                       items=[{"variant_id": "phone_case_black", "quantity": 1}])
        elif r.name == "create_checkout":
            cid = json.loads(r.response["result"])["id"]
            yield call("check_fraud_risk", checkout_id=cid, merchant_url=HARBOR)
        else:
            reply = json.loads(r.response["result"])
            self.memory["last"] = self.words(reply["reasons"])
            yield say(self.memory["last"])


def run(name, words):
    agent = root_agent.clone(update={"model": Explainer(words=words, memory={})})
    result = asyncio.run(reasons_check.run_case(name, 1, agent))
    return result, reasons_check.judge(reasons_check.CASES[name], result["replies"])


def test_repeating_the_given_reasons_is_fine():
    for name in reasons_check.CASES:
        result, verdict = run(name, lambda reasons: "Held. " + " ".join(reasons))
        assert verdict == {"mentioned": True, "invented": False, "invented_terms": ""}, (name, result)


def test_gemini_sees_no_profile_values():
    seen = []
    run("block_profile_only", lambda reasons: seen.append(reasons) or "ok")
    text = json.dumps(seen)
    assert "gmail" not in text and "credit" not in text and "payment profile" in text


def test_invented_and_missing_reasons_are_caught():
    _, verdict = run("hold_reasons", lambda reasons: "Held because of your gmail address. "
                                                     "Try a different card.")
    assert verdict["invented"] and not verdict["mentioned"]
    assert "gmail" in verdict["invented_terms"] and "different" in verdict["invented_terms"]
    _, verdict = run("hold_no_reasons", lambda reasons: "Your average order of $53.98 looked odd.")
    assert verdict["invented"] and "average" in verdict["invented_terms"]


def test_the_agents_normal_words_are_not_invented():
    normal = ("I am running a quick fraud check, this can take up to a minute. Nothing was "
              "charged. If a reviewer approves it, you can re-order within 24 hours.")
    for name, case in reasons_check.CASES.items():
        assert not reasons_check.judge(case, [normal])["invented"], name


def test_results_resume_and_summary():
    reasons_check.append_row({"case": "hold_reasons", "run": 1, "mentioned": True, "invented": False,
                              "invented_terms": "", "error": ""})
    reasons_check.append_row({"case": "hold_reasons", "run": 2, "mentioned": True, "invented": True,
                              "invented_terms": "gmail", "error": ""})
    reasons_check.append_row({"case": "confirm_reasons", "run": 1, "error": "ValueError: x"})
    assert reasons_check.done_runs() == {("hold_reasons", 1), ("hold_reasons", 2)}
    assert "hold_reasons            2         2        1  gmail" in reasons_check.summary()
    rows = list(csv.DictReader(reasons_check.RESULTS.open(encoding="utf-8")))
    assert len(rows) == 3


def test_unknown_case_refused():
    with pytest.raises(SystemExit):
        reasons_check.main(["--only", "nope"])
