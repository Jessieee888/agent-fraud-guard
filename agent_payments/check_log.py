"""Fraud-check log (step 10.1): one line per fraud check, for the feedback loop and dashboard.

logs/fraud_checks.jsonl (git-ignored), one JSON line per call of check_fraud_risk,
never rewritten:

    {"ts", "ts_epoch", "buyer_id", "merchant_url", "checkout_id",
     "fraud_check": "done" | "refused" | "unavailable" | "blocked_store",
     "items", "amount",                       # the store's cart and total (cents)
     "score", "model_action", "rule_hits",    # what Model A and the rules said
     "action",                                # the final action (allow/confirm/hold/block)
     "reasons", "model_reasons",              # the sentences shown, and Model A's SHAP reasons
     "review_ref", "approval_ref", "action_before_review",
     "fields",                                # the request fields sent to the fraud API
     "model_sha", "problem"}                  # problem: why a check was refused or unavailable

Why a separate log: the review log only has held and blocked orders, and the tool log
cuts values to 200 characters. Flag rates need every check (allowed ones too), and the
Model B watchlist (step 10.3) needs the exact fields Model A saw.

Rules, as for the other logs:
- Written only by tool code (tools.check_fraud_risk), never by Gemini.
- The buyer comes from the ADK session; the time from store_log's clock.
- No card or payment data: "fields" holds amounts, counts and the buyer profile's card
  network, card type and email domain (the same values the API receives).
- It never decides anything: a write that fails does not stop a purchase (the decision
  is already in the guard record and, for held orders, in the review log).
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from . import store_log

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "logs" / "fraud_checks.jsonl"
OUTCOMES = ("done", "refused", "unavailable", "blocked_store")
FIELDS = ("items", "amount", "score", "model_action", "rule_hits", "action", "reasons",
          "model_reasons", "review_ref", "approval_ref", "action_before_review", "fields",
          "model_sha", "problem")


def log_path() -> Path:
    """Where the log lives. Tests point CHECK_LOG_PATH at a temporary file."""
    return Path(os.environ.get("CHECK_LOG_PATH", _DEFAULT_PATH))


def record(*, buyer_id: str, merchant_url: str, checkout_id: str, fraud_check: str,
           **details) -> dict:
    """Append one fraud check and return it. details: any of FIELDS (missing ones are None)."""
    if fraud_check not in OUTCOMES:
        raise ValueError(f"unknown fraud_check outcome: {fraud_check!r}")
    unknown = set(details) - set(FIELDS)
    if unknown:
        raise ValueError(f"unknown fields: {sorted(unknown)}")
    ts = store_log._now()
    entry = {
        "ts": datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z"),
        "ts_epoch": ts,
        "buyer_id": buyer_id,
        "merchant_url": merchant_url,
        "checkout_id": checkout_id,
        "fraud_check": fraud_check,
        **{key: details.get(key) for key in FIELDS},
    }
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def checks() -> list[dict]:
    """Every logged check, oldest first. A missing log is an empty list.

    Raises ValueError on a line that is not valid JSON (a broken log is never read as
    "no checks").
    """
    path = log_path()
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path.name} line {number} is not valid JSON") from e
    return rows
