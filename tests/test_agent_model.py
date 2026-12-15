"""Which Gemini model the agent uses (AGENT_MODEL setting)."""

from agent_payments import agent


def test_default_model_when_not_set(monkeypatch):
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    assert agent.model_name() == "gemini-3.8-flash"


def test_empty_value_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "  ")
    assert agent.model_name() == "gemini-3.8-flash"


def test_env_overrides_model(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "some-lighter-model")
    assert agent.model_name() == "some-lighter-model"
