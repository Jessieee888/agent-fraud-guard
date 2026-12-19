"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def purchase_log(tmp_path, monkeypatch):
    """Every test writes the purchase log to its own temporary file,
    never to the real logs/purchases.jsonl."""
    path = tmp_path / "purchases.jsonl"
    monkeypatch.setenv("PURCHASE_LOG_PATH", str(path))
    return path


@pytest.fixture(autouse=True)
def no_real_fraud_api(monkeypatch):
    """Tests never call the real fraud API on Render: its URL and key are
    removed unless a test sets its own (fake) ones."""
    monkeypatch.delenv("FRAUD_API_URL", raising=False)
    monkeypatch.delenv("FRAUD_API_KEY", raising=False)
