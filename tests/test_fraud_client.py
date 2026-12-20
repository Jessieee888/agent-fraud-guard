"""Tests for agent_payments/fraud_client.py (step 5.3): fail-closed.

Two kinds of fake API, no Render needed:
- the real fraud API app, run in memory (httpx.ASGITransport): right key,
  wrong key, refused fields;
- a scripted fake (httpx.MockTransport) for errors, strange replies and slow
  answers.
"API off" uses a real, closed local port.
"""

import asyncio
import json
import socket
import time

import httpx
import pytest

from agent_payments import fraud_client
from agent_payments.fraud_client import expected_model_sha, expected_thresholds_sha, score
from fraud_api.decision import model_action
from fraud_api.main import app, model, tiers
from fraud_api.schemas import Checkout

KEY = "client-test-key"
FIELDS = {"amount": 79.99, "count_1h": 1, "count_24h": 1, "secs_since_prev": 61.0,
          "mean_prev_amount": 20.0, "card_network": "visa", "card_type": "debit",
          "email_domain": "gmail.com"}
GOOD_REPLY = {"score": 0.09, "action": "confirm", "model": "model_a"}


def good_reply(**changes):
    """A valid API reply (fingerprints of this repo's files), with some fields changed."""
    return {**GOOD_REPLY, "model_sha": expected_model_sha(),
            "thresholds_sha": expected_thresholds_sha(), **changes}


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("FRAUD_API_URL", "http://fraud.test")
    monkeypatch.setenv("FRAUD_API_KEY", KEY)


@pytest.fixture
def real_api(monkeypatch, configured):
    """The real fraud API, in memory, expecting KEY.

    Client and server share one process here, so the server reads its key from
    its own variable: changing the client's key must not change the server's.
    """
    import fraud_api.main as main
    monkeypatch.setattr(main, "KEY_ENV", "FRAUD_API_SERVER_KEY_IN_TEST")
    monkeypatch.setenv("FRAUD_API_SERVER_KEY_IN_TEST", KEY)
    return httpx.ASGITransport(app=app)


def fake(status=200, body=None, delay=0.0, raw=None):
    """A fake API that answers every request the same way, after delay seconds."""
    async def handler(request):
        if delay:
            await asyncio.sleep(delay)
        if raw is not None:
            return httpx.Response(status, content=raw)
        reply = body if body is not None else good_reply()
        return httpx.Response(status, json=reply)
    return httpx.MockTransport(handler)


def run(fields=FIELDS, **kwargs):
    return asyncio.run(score(fields, **kwargs))


# --- configuration -------------------------------------------------------------

@pytest.mark.parametrize("missing", ["FRAUD_API_URL", "FRAUD_API_KEY"])
def test_not_configured_is_unavailable(configured, monkeypatch, missing):
    monkeypatch.delenv(missing)
    result = run(transport=fake())
    assert not result.ok and result.score is None and "not configured" in result.problem


# --- the real API in memory ------------------------------------------------------

def test_real_api_gives_the_model_score(real_api):
    result = run(transport=real_api)
    assert result.ok
    assert result.score == model.score(Checkout(**FIELDS))
    assert result.model_sha == expected_model_sha() == model.sha
    assert result.action == model_action(result.score, tiers)


def test_reply_action_is_passed_on(configured):
    for action in ("allow", "confirm", "hold", "block"):
        result = run(transport=fake(body=good_reply(action=action)))
        assert result.ok and result.action == action


def test_wrong_key_is_unavailable(real_api, monkeypatch):
    monkeypatch.setenv("FRAUD_API_KEY", "wrong")
    result = run(transport=real_api)
    assert not result.ok and "401" in result.problem


def test_refused_fields_are_unavailable(real_api):
    result = run({**FIELDS, "amount": -1}, transport=real_api)
    assert not result.ok and "422" in result.problem


# --- strange replies ----------------------------------------------------------------

@pytest.mark.parametrize("transport, words", [
    (fake(status=500), "HTTP 500"),
    (fake(status=503), "HTTP 503"),
    (fake(raw=b"<html>Service waking up</html>"), "not JSON"),
    (fake(body=[0.1]), "wrong shape"),
    (fake(body={"model": "model_a"}), "no valid score"),
    (fake(body={"score": 1.7, "model": "model_a"}), "no valid score"),
    (fake(body={"score": -0.1, "model": "model_a"}), "no valid score"),
    (fake(body={"score": "0.5", "model": "model_a"}), "no valid score"),
    (fake(body={"score": True, "model": "model_a"}), "no valid score"),
    (fake(body={"score": None, "model": "model_a"}), "no valid score"),
    (fake(body={"score": 0.1, "model": "model_a", "model_sha": "000000000000"}), "different model"),
    (fake(body={"score": 0.1, "model": "model_b"}), "different model"),
    (fake(body=good_reply(action=None)), "no valid action"),
    (fake(body={k: v for k, v in good_reply().items() if k != "action"}), "no valid action"),
    (fake(body=good_reply(action="approve")), "no valid action"),
    (fake(body=good_reply(action="ALLOW")), "no valid action"),
    (fake(body=good_reply(action=1)), "no valid action"),
    (fake(body=good_reply(thresholds_sha="000000000000")), "different thresholds"),
    (fake(body={k: v for k, v in good_reply().items() if k != "thresholds_sha"}), "different thresholds"),
])
def test_strange_replies_are_unavailable(configured, transport, words):
    result = run(transport=transport)
    assert not result.ok and result.score is None
    assert words in result.problem


# --- slow, sleeping and missing API ----------------------------------------------

def test_slower_than_timeout_is_unavailable(configured):
    start = time.perf_counter()
    result = run(transport=fake(delay=2.0), timeout=0.3)
    assert not result.ok and "no answer within" in result.problem
    assert time.perf_counter() - start < 1.5          # gave up at the timeout, did not wait 2 s


def test_sleeping_render_answers_late_but_in_time(configured):
    result = run(transport=fake(delay=0.5), timeout=3)
    assert result.ok and result.score == 0.09 and result.action == "confirm"


def test_api_off_is_unavailable(configured, monkeypatch):
    with socket.socket() as s:                          # find a free port, then close it
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("FRAUD_API_URL", f"http://127.0.0.1:{port}")
    result = run(timeout=5)
    assert not result.ok and "could not reach" in result.problem


def test_default_timeout_is_90_seconds():
    assert fraud_client.TIMEOUT_SECONDS == 90


# --- what is sent, and secrets -------------------------------------------------------

def test_sends_fields_and_key_to_predict(configured):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("X-API-Key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=good_reply())

    assert run(transport=httpx.MockTransport(handler)).ok
    assert seen == {"url": "http://fraud.test/predict", "key": KEY, "body": FIELDS}


@pytest.mark.parametrize("transport", [fake(status=401), fake(status=500), fake(raw=b"x")])
def test_key_never_in_problem_text(configured, transport):
    assert KEY not in run(transport=transport).problem


# --- wake-up ping ----------------------------------------------------------------------

def test_wake_sends_one_health_ping(configured):
    paths = []

    async def handler(request):
        paths.append(request.url.path)
        await asyncio.sleep(0.1)
        return httpx.Response(200, json={"status": "ok"})

    async def scenario():
        transport = httpx.MockTransport(handler)
        fraud_client.wake(transport)
        fraud_client.wake(transport)                   # already running: no second ping
        await fraud_client._wake_task

    asyncio.run(scenario())
    assert paths == ["/health"]


def test_wake_never_raises(configured):
    def handler(request):
        raise httpx.ConnectError("down")

    async def scenario():
        fraud_client.wake(httpx.MockTransport(handler))
        await fraud_client._wake_task                  # finishes quietly

    asyncio.run(scenario())
