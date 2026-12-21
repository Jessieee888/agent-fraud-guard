"""Client for the fraud API on Render (step 5.3). Fail-closed.

    result = await score(fields)      # fields from fraud_features.request_fields
    result.ok        -> True only with a valid score and action from the right model
    result.score     -> 0 to 1 (None when not ok)
    result.action    -> allow, confirm, hold or block (None when not ok)
    result.problem   -> short reason when not ok (for the log; never the key)
    result.reasons   -> up to 3 model reasons (step 8): {feature, value, push, kind, text};
                        empty when the API sent none or sent them in a wrong shape.
                        Reasons explain only: a bad reasons field never fails the check.

Every problem gives ok=False ("unavailable"), never a guessed score:
no URL or key configured, no answer within TIMEOUT_SECONDS (90 s, covers
Render waking up: measured 28-37 s), connection error, wrong key (401),
refused input (422), server error, a reply that is not JSON, a score that is
missing, not a number, or outside 0-1, an action that is missing or unknown,
a model fingerprint that differs from fraud_api/artifacts/model_a.txt in this
repo (Render runs another model), or a thresholds fingerprint that differs
from fraud_api/artifacts/thresholds.json (Render decides with other thresholds).

Configuration (environment, from agent_payments/.env): FRAUD_API_URL, FRAUD_API_KEY.

wake() sends one background GET /health so a sleeping Render starts waking
while the user is still shopping. Its result is ignored: only score() decides.
"""

import asyncio
import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path

import httpx

from fraud_api.decision import ACTIONS, THRESHOLDS_FILE, file_sha

URL_ENV = "FRAUD_API_URL"
KEY_ENV = "FRAUD_API_KEY"
TIMEOUT_SECONDS = 90
MODEL_FILE = Path(__file__).resolve().parent.parent / "fraud_api" / "artifacts" / "model_a.txt"
THRESHOLDS_PATH = MODEL_FILE.parent / THRESHOLDS_FILE
EXPECTED_MODEL = "model_a"


@dataclass(frozen=True)
class FraudResult:
    ok: bool
    score: float | None = None
    action: str | None = None
    model_sha: str | None = None
    problem: str | None = None
    reasons: tuple = ()


MAX_REASONS = 5
MAX_REASON_TEXT = 300
REASON_KINDS = ("behavior", "profile")


def read_reasons(value) -> tuple:
    """The API's reasons if every one is well formed, else () (the agent then uses the
    plain model sentence). Never raises."""
    if not isinstance(value, list) or len(value) > MAX_REASONS:
        return ()
    out = []
    for r in value:
        if not (isinstance(r, dict) and isinstance(r.get("feature"), str)
                and isinstance(r.get("text"), str) and 0 < len(r["text"]) <= MAX_REASON_TEXT
                and r.get("kind") in REASON_KINDS
                and isinstance(r.get("push"), (int, float)) and not isinstance(r.get("push"), bool)
                and math.isfinite(r["push"])):
            return ()
        out.append({"feature": r["feature"], "value": r.get("value"), "push": float(r["push"]),
                    "kind": r["kind"], "text": r["text"]})
    return tuple(out)


def _unavailable(problem: str) -> FraudResult:
    return FraudResult(ok=False, problem=problem)


def expected_model_sha() -> str:
    """Fingerprint of the model file in this repo (same as the API computes)."""
    return hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest()[:12]


def expected_thresholds_sha() -> str:
    """Fingerprint of thresholds.json in this repo (same as the API computes)."""
    return file_sha(THRESHOLDS_PATH)


def _config():
    url = os.environ.get(URL_ENV, "").strip().rstrip("/")
    key = os.environ.get(KEY_ENV, "").strip()
    return url, key


def _read_reply(response: httpx.Response) -> FraudResult:
    if response.status_code == 401:
        return _unavailable("fraud API refused the API key (401)")
    if response.status_code == 422:
        return _unavailable("fraud API refused the request fields (422)")
    if response.status_code != 200:
        return _unavailable(f"fraud API answered HTTP {response.status_code}")
    try:
        body = response.json()
    except ValueError:
        return _unavailable("fraud API reply is not JSON")
    if not isinstance(body, dict):
        return _unavailable("fraud API reply has the wrong shape")
    score = body.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or \
            not math.isfinite(score) or not 0 <= score <= 1:
        return _unavailable("fraud API reply has no valid score")
    if body.get("model") != EXPECTED_MODEL or body.get("model_sha") != expected_model_sha():
        return _unavailable("fraud API runs a different model than this repo")
    action = body.get("action")
    if not isinstance(action, str) or action not in ACTIONS:
        return _unavailable("fraud API reply has no valid action")
    if body.get("thresholds_sha") != expected_thresholds_sha():
        return _unavailable("fraud API uses different thresholds than this repo")
    return FraudResult(ok=True, score=float(score), action=action, model_sha=body["model_sha"],
                       reasons=read_reasons(body.get("reasons")))


async def score(fields: dict, *, timeout: float | None = None,
                transport: httpx.AsyncBaseTransport | None = None) -> FraudResult:
    """Ask the fraud API for a score. Never raises: problems give ok=False.

    timeout is the total time allowed for the whole call (connect, send, wait,
    read); it defaults to TIMEOUT_SECONDS, read at call time so tests can
    shorten it. transport is for tests only (a fake API in memory).
    """
    timeout = TIMEOUT_SECONDS if timeout is None else timeout
    url, key = _config()
    if not url or not key:
        return _unavailable(f"{URL_ENV} or {KEY_ENV} is not configured")
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
            response = await asyncio.wait_for(
                client.post(f"{url}/predict", json=fields, headers={"X-API-Key": key}),
                timeout=timeout)
    except (asyncio.TimeoutError, httpx.TimeoutException):
        return _unavailable(f"fraud API gave no answer within {timeout:g} s")
    except httpx.HTTPError as e:
        return _unavailable(f"could not reach the fraud API ({type(e).__name__})")
    return _read_reply(response)


_wake_task: asyncio.Task | None = None


async def _ping_health(transport=None):
    url, _ = _config()
    if not url:
        return
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS, transport=transport) as client:
            await client.get(f"{url}/health")
    except Exception:   # wake-up is best effort; score() reports real problems
        pass


def wake(transport=None) -> None:
    """Start one background /health ping, at most one at a time. Needs a running event loop."""
    global _wake_task
    if _wake_task is not None and not _wake_task.done():
        return
    _wake_task = asyncio.get_running_loop().create_task(_ping_health(transport))
