"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def purchase_log(tmp_path, monkeypatch):
    """Every test writes the purchase log to its own temporary file,
    never to the real logs/purchases.jsonl."""
    path = tmp_path / "purchases.jsonl"
    monkeypatch.setenv("PURCHASE_LOG_PATH", str(path))
    return path
