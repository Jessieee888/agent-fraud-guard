"""Code-level enforcement: no payment without a valid fraud check (step 5).

The fraud check record lives in ADK session state, which Gemini can neither
see nor change: only tool code writes it. Gemini can be talked into skipping
check_fraud_risk, but it cannot fake a record.

Step 5.4 (this part): check_fraud_risk saves a record per checkout after a
successful check, and removes it after a failed one.
Step 5.5: complete_purchase refuses unless the record is valid.
"""

from . import store_log

CHECKS_KEY = "fraud_checks"   # session state: {"<merchant_url>|<checkout_id>": record}


def _key(merchant_url: str, checkout_id: str) -> str:
    return f"{merchant_url}|{checkout_id}"


def latest_checkout_ts(buyer_id: str) -> float | None:
    """Time of this buyer's most recent created checkout (None if there is none)."""
    rows = store_log.history(buyer_id, before_ts=float("inf"), events=("checkout_created",))
    return rows[-1]["ts_epoch"] if rows else None


def created_by(buyer_id: str, checkout_id: str) -> bool:
    """Whether this buyer created this checkout (it is in their store_log)."""
    rows = store_log.history(buyer_id, before_ts=float("inf"), events=("checkout_created",))
    return any(row["checkout_id"] == checkout_id for row in rows)


def record_check(tool_context, *, merchant_url: str, checkout_id: str, total: int,
                 score: float, model_sha: str, latest_ts: float | None) -> dict:
    """Save a successful check for this checkout, replacing any earlier one.

    latest_ts: the buyer's latest created checkout when the history was read
    (step 5.5 refuses payment if a newer checkout appears afterwards).
    Assigns a new dict: ADK saves state changes made by assignment.
    """
    record = {"merchant_url": merchant_url, "checkout_id": checkout_id, "total": total,
              "score": score, "model_sha": model_sha, "latest_checkout_ts": latest_ts,
              "checked_at": store_log._now(), "used": False}
    checks = dict(tool_context.state.get(CHECKS_KEY, {}))
    checks[_key(merchant_url, checkout_id)] = record
    tool_context.state[CHECKS_KEY] = checks
    return record


def forget_check(tool_context, *, merchant_url: str, checkout_id: str) -> None:
    """Remove any check for this checkout (after a failed re-check: fail-closed)."""
    checks = dict(tool_context.state.get(CHECKS_KEY, {}))
    if checks.pop(_key(merchant_url, checkout_id), None) is not None:
        tool_context.state[CHECKS_KEY] = checks


def get_check(tool_context, *, merchant_url: str, checkout_id: str) -> dict | None:
    return tool_context.state.get(CHECKS_KEY, {}).get(_key(merchant_url, checkout_id))
