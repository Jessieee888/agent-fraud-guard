"""Log every tool call the agent makes (step 5.6).

One JSON line per tool call in logs/tool_calls.jsonl (git-ignored):
time, buyer, session, tool, the arguments Gemini sent, a short summary of the
result, and how long the call took. Used later for the prompt-injection tests
(step 7: did the agent call something it should not have?) and the dashboard
(step 10).

How: ADK runs these callbacks around every tool call of the agent
(agent.py: before_tool_callback, after_tool_callback, on_tool_error_callback),
so no tool can be called without being logged. They never change a result:
they always return None.

Privacy: only what the tools already see is written. No API keys (they are
never tool arguments), and long text is cut to MAX_TEXT characters, so a long
product description cannot flood the log.
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "logs" / "tool_calls.jsonl"
MAX_TEXT = 200
SUMMARY_KEYS = ("status", "fraud_check", "risk_score", "action", "model_action", "rule_hits",
                "approved_review", "action_before_review", "appeal", "reason", "review_ref",
                "approved", "rejected", "waiting", "paid", "error", "problem", "id")

_started: dict[str, float] = {}   # function call id -> start time (perf counter)


def log_path() -> Path:
    """Where the log lives. Tests point TOOL_LOG_PATH at a temporary file."""
    return Path(os.environ.get("TOOL_LOG_PATH", _DEFAULT_PATH))


def _short(value):
    """Cut long text; keep numbers, booleans and None; shorten containers."""
    if isinstance(value, str):
        return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + "...[cut]"
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _short(v) for k, v in list(value.items())[:20]}
    if isinstance(value, (list, tuple)):
        return [_short(v) for v in list(value)[:20]]
    return _short(str(value))


def summarize(response) -> dict:
    """A short summary of a tool's response.

    ADK passes the after-tool callback exactly what the tool returned: for our
    tools that is JSON text. Anything else (for example ADK's own "waiting for
    the user's confirmation" reply) is kept, shortened, under "other".
    """
    if isinstance(response, dict) and set(response) == {"result"}:
        response = response["result"]                # the wrapped form, in case ADK changes
    if not isinstance(response, str):
        return {"other": _short(response)}
    try:
        parsed = json.loads(response)
    except ValueError:
        return {"text": _short(response)}
    if isinstance(parsed, list):
        return {"items": len(parsed)}
    if isinstance(parsed, dict):
        return {k: _short(parsed[k]) for k in SUMMARY_KEYS if k in parsed}
    return {"text": _short(parsed)}


def _call_id(tool_context) -> str:
    return getattr(tool_context, "function_call_id", None) or str(id(tool_context))


def _write(entry: dict) -> None:
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _entry(tool, args, tool_context, outcome: str, result: dict) -> dict:
    now = time.time()
    start = _started.pop(_call_id(tool_context), None)
    session = getattr(tool_context, "session", None)
    return {
        "ts": datetime.fromtimestamp(now, timezone.utc).isoformat().replace("+00:00", "Z"),
        "ts_epoch": now,
        "buyer_id": getattr(tool_context, "user_id", None),
        "session_id": getattr(session, "id", None),
        "tool": tool.name,
        "args": _short(dict(args or {})),
        "outcome": outcome,
        "result": result,
        "duration_ms": None if start is None else round((time.perf_counter() - start) * 1000),
    }


def before_tool(tool, args, tool_context):
    """ADK before_tool_callback: note the start time. Never changes the call."""
    _started[_call_id(tool_context)] = time.perf_counter()
    return None


def after_tool(tool, args, tool_context, tool_response):
    """ADK after_tool_callback: write one line for the finished call."""
    if isinstance(tool_response, str) and '"awaiting_user_approval"' in tool_response:
        outcome = "awaiting_confirmation"   # the tool asked the user to approve (step 6.4)
    elif isinstance(tool_response, str):
        outcome = "ok"
    elif "requires confirmation" in str(tool_response):
        outcome = "awaiting_confirmation"   # ADK paused the call until the user approves
    else:
        outcome = "other"
    _write(_entry(tool, args, tool_context, outcome, summarize(tool_response)))
    return None


def tool_error(tool, args, tool_context, error):
    """ADK on_tool_error_callback: write one line, then let the error continue as before."""
    _write(_entry(tool, args, tool_context, "exception",
                  {"error": _short(f"{type(error).__name__}: {error}")}))
    return None


# Lines that are notes about a call (written by the tools or callbacks), not calls.
NOTE_OUTCOMES = ("scanner_hit", "monitor_flag", "model_reasons")


def scanner_hit(tool_name: str, tool_context, *, store: str | None, field: str,
                patterns: list[str], text: str) -> None:
    """One line for store text the safety scanner removed (step 7.3).

    Keeps the original text (shortened to MAX_TEXT) so the hit can be checked later;
    Gemini only ever saw the placeholder.
    """
    now = time.time()
    session = getattr(tool_context, "session", None)
    _write({
        "ts": datetime.fromtimestamp(now, timezone.utc).isoformat().replace("+00:00", "Z"),
        "ts_epoch": now,
        "buyer_id": getattr(tool_context, "user_id", None),
        "session_id": getattr(session, "id", None),
        "tool": tool_name,
        "outcome": "scanner_hit",
        "result": {"store": store, "field": field, "patterns": patterns, "text": _short(text)},
    })


def model_reasons(tool_name: str, tool_context, *, checkout_id: str, score: float,
                  action: str, reasons) -> None:
    """One line with the model's reasons for a finished check (step 8), every action.

    Profile reasons are shown to the buyer only as a summary, so the full list is kept
    here for reviewers and the dashboard.
    """
    now = time.time()
    session = getattr(tool_context, "session", None)
    _write({
        "ts": datetime.fromtimestamp(now, timezone.utc).isoformat().replace("+00:00", "Z"),
        "ts_epoch": now,
        "buyer_id": getattr(tool_context, "user_id", None),
        "session_id": getattr(session, "id", None),
        "tool": tool_name,
        "outcome": "model_reasons",
        "result": {"checkout_id": checkout_id, "score": round(score, 4), "action": action,
                   "reasons": list(reasons)},
    })


def monitor_flag(tool_name: str, tool_context, *, flag: str, detail) -> None:
    """One line for a call the behavior monitor found odd (step 7.4). The call still ran."""
    now = time.time()
    session = getattr(tool_context, "session", None)
    _write({
        "ts": datetime.fromtimestamp(now, timezone.utc).isoformat().replace("+00:00", "Z"),
        "ts_epoch": now,
        "buyer_id": getattr(tool_context, "user_id", None),
        "session_id": getattr(session, "id", None),
        "tool": tool_name,
        "outcome": "monitor_flag",
        "result": {"flag": flag, "detail": _short(detail)},
    })
