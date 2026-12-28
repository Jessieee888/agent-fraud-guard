"""Shared test setup."""

import httpx
import pytest


@pytest.fixture(autouse=True)
def purchase_log(tmp_path, monkeypatch):
    """Every test writes the purchase log to its own temporary file,
    never to the real logs/purchases.jsonl."""
    path = tmp_path / "purchases.jsonl"
    monkeypatch.setenv("PURCHASE_LOG_PATH", str(path))
    return path


@pytest.fixture(autouse=True)
def tool_call_log(tmp_path, monkeypatch):
    """Every test writes the tool-call log to its own temporary file,
    never to the real logs/tool_calls.jsonl."""
    path = tmp_path / "tool_calls.jsonl"
    monkeypatch.setenv("TOOL_LOG_PATH", str(path))
    return path


@pytest.fixture(autouse=True)
def review_log_file(tmp_path, monkeypatch):
    """Every test writes the review log to its own temporary file,
    never to the real logs/reviews.jsonl."""
    path = tmp_path / "reviews.jsonl"
    monkeypatch.setenv("REVIEW_LOG_PATH", str(path))
    return path


@pytest.fixture(autouse=True)
def check_log_file(tmp_path, monkeypatch):
    """Every test writes the fraud-check log to its own temporary file,
    never to the real logs/fraud_checks.jsonl."""
    path = tmp_path / "fraud_checks.jsonl"
    monkeypatch.setenv("CHECK_LOG_PATH", str(path))
    return path


@pytest.fixture(autouse=True)
def watch_log_file(tmp_path, monkeypatch):
    """Every test writes watchlist verdicts to its own temporary file,
    never to the real logs/watchlist.jsonl."""
    path = tmp_path / "watchlist.jsonl"
    monkeypatch.setenv("WATCH_LOG_PATH", str(path))
    return path


@pytest.fixture(autouse=True)
def no_real_fraud_api(monkeypatch):
    """Tests never call the real fraud API on Render: its URL and key are
    removed unless a test sets its own (fake) ones."""
    monkeypatch.delenv("FRAUD_API_URL", raising=False)
    monkeypatch.delenv("FRAUD_API_KEY", raising=False)


TEST_FRAUD_KEY = "test-fraud-key"


@pytest.fixture
def fraud_api(monkeypatch):
    """Route the agent's fraud check to the real fraud API app, run in memory.

    Client and server share one process, so the server reads its key from its
    own variable. Also gives the test buyers buyer_a and buyer_b a profile.
    Returns the list of field dicts sent to the API.
    """
    import fraud_api.main as api_main
    from agent_payments import fraud_client
    from agent_payments.buyer_profile import PROFILES, BuyerProfile

    monkeypatch.setenv("FRAUD_API_URL", "http://fraud.test")
    monkeypatch.setenv("FRAUD_API_KEY", TEST_FRAUD_KEY)
    monkeypatch.setattr(api_main, "KEY_ENV", "FRAUD_API_SERVER_KEY_IN_TEST")
    monkeypatch.setenv("FRAUD_API_SERVER_KEY_IN_TEST", TEST_FRAUD_KEY)
    for buyer in ("buyer_a", "buyer_b"):
        monkeypatch.setitem(PROFILES, buyer, BuyerProfile("visa", "credit", "gmail.com"))

    sent, original = [], fraud_client.score

    async def score_in_memory(fields, **kwargs):
        sent.append(fields)
        return await original(fields, transport=httpx.ASGITransport(app=api_main.app), **kwargs)

    monkeypatch.setattr(fraud_client, "score", score_in_memory)
    return sent


@pytest.fixture
def api_allows_all(fraud_api, monkeypatch):
    """The in-memory fraud API with tiers so high that every real score is "allow".

    For tests about something else (the stale rule, logging) whose checkouts come
    seconds apart: the real model holds those (repeats within a minute are risky in
    IEEE-CIS). The model, the fields and the fingerprints stay real.
    """
    import fraud_api.main as api_main
    monkeypatch.setattr(api_main, "tiers", {"confirm": 0.97, "hold": 0.98, "block": 0.99})
    return fraud_api
