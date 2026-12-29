"""How long each Gemini call takes on the website (step 12, after a slow real run).

One purchase is 6 to 8 calls to Gemini, one after another (Gemini picks a tool, the tool
runs, the result goes back to Gemini...). The tools take well under a second each; this
log shows where the rest of the time goes. ADK runs these callbacks around every model
call; the engine adds them to its copy of the agent, so agent_payments/agent.py is
unchanged.

Each call becomes one line in logs/web/gemini_calls.jsonl (GEMINI_LOG_PATH):
    ts, buyer_id, session_id, model, duration_ms, outcome ("ok" or "error"),
    error (type and code, for example "ServerError 503"), prompt_tokens, output_tokens.
duration_ms includes the retries Google's client makes on its own (for example while the
model answers 503 "high demand"), so a slow line can be a busy Gemini, not a slow answer.
The page also shows a short summary per turn. Never logs the prompt or the reply text.
"""

import json
import os
import threading
import time
from collections import deque
from pathlib import Path

_DEFAULT_PATH = Path(__file__).resolve().parents[1] / "logs" / "web" / "gemini_calls.jsonl"
_started: dict[str, float] = {}
_recent: deque = deque(maxlen=1000)      # the latest calls, for the page's turn summary
_lock = threading.Lock()


def log_path() -> Path:
    return Path(os.environ.get("GEMINI_LOG_PATH", _DEFAULT_PATH))


def _key(ctx) -> str:
    return f"{ctx.invocation_id}:{ctx.agent_name}"


def _write(ctx, outcome: str, model: str | None, usage=None, error: Exception | None = None):
    started = _started.pop(_key(ctx), None)
    entry = {
        "ts_epoch": time.time(),
        "buyer_id": ctx.user_id,
        "session_id": ctx.session.id if ctx.session else None,
        "model": model,
        "duration_ms": None if started is None else round((time.perf_counter() - started) * 1000),
        "outcome": outcome,
        "error": None if error is None else
        f"{type(error).__name__} {getattr(error, 'code', '') or ''}".strip(),
        "prompt_tokens": getattr(usage, "prompt_token_count", None),
        "output_tokens": getattr(usage, "candidates_token_count", None),
    }
    with _lock:
        _recent.append(entry)
        try:                                  # the log never decides: a failed write is ignored
            path = log_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            pass


def before_model(callback_context, llm_request):
    _started[_key(callback_context)] = time.perf_counter()
    return None


def after_model(callback_context, llm_response):
    if getattr(llm_response, "partial", False):
        return None
    _write(callback_context, "ok", getattr(llm_response, "model_version", None),
           usage=getattr(llm_response, "usage_metadata", None))
    return None


def model_error(callback_context, llm_request, error):
    _write(callback_context, "error", getattr(llm_request, "model", None), error=error)
    return None                               # the error is raised as before


def calls_since(session_id: str, since: float) -> list[dict]:
    """This session's Gemini calls that ended at or after `since` (newest last)."""
    with _lock:
        return [c for c in _recent if c["session_id"] == session_id and c["ts_epoch"] >= since]


def summary(calls: list[dict]) -> str | None:
    """For example "Gemini: 5 calls, 12.4 s (slowest 6.1 s)", or None if there were none."""
    times = [c["duration_ms"] for c in calls if c["duration_ms"] is not None]
    if not times:
        return None
    errors = sum(1 for c in calls if c["outcome"] == "error")
    text = (f"Gemini: {len(calls)} call{'s' if len(calls) != 1 else ''}, "
            f"{sum(times) / 1000:.1f} s (slowest {max(times) / 1000:.1f} s)")
    return text + (f", {errors} failed" if errors else "")
