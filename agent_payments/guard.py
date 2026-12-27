"""Code-level enforcement: no payment without a valid fraud check (step 5).

The fraud check record lives in ADK session state, which Gemini can neither
see nor change: only tool code writes it. Gemini can be talked into skipping
check_fraud_risk, but it cannot fake a record.

check_fraud_risk saves a record per checkout after a successful check, and
removes it after a failed one. complete_purchase calls require_fresh_check
before anything is signed or paid, and refuses unless all of these hold:
1. a check exists for this checkout at this store ("missing")
2. it was not used for a payment attempt already ("used")
3. the store's total now equals the checked total ("total_changed")
4. the store's lines (items and quantities) equal the checked ones ("cart_changed",
   step 7.7: a store could swap lines and keep the total)
5. the buyer created no other checkout after the check ("stale")
(A failed check leaves no record, so it counts as "missing".)
A re-check fixes "stale". An older cart the buyer replaced at the same store can
then be paid, but only after a warned approval question (newer_checkout).
No time limit: with no new checkouts only time passes, which makes a buyer
look calmer, so an older check overestimates risk (docs/decisions.md).
"""

from . import store_log

CHECKS_KEY = "fraud_checks"   # session state: {"<merchant_url>|<checkout_id>": record}


def _key(merchant_url: str, checkout_id: str) -> str:
    return f"{merchant_url}|{checkout_id}"


def latest_checkout_ts(buyer_id: str) -> float | None:
    """Time of this buyer's most recent created checkout (None if there is none)."""
    rows = store_log.history(buyer_id, before_ts=float("inf"), events=("checkout_created",))
    return rows[-1]["ts_epoch"] if rows else None


def created_entry(buyer_id: str, checkout_id: str) -> dict | None:
    """This buyer's store_log entry for creating this checkout, or None if they did not create it.

    Its "amount" is the total the store showed when the checkout was created,
    which is what the user saw.
    """
    rows = store_log.history(buyer_id, before_ts=float("inf"), events=("checkout_created",))
    return next((row for row in rows if row["checkout_id"] == checkout_id), None)


def newer_checkout(buyer_id: str, merchant_url: str, checkout_id: str) -> dict | None:
    """The newest checkout this buyer created at this store after this one, or None.

    A replaced cart: the buyer changed the cart and a new checkout was made.
    Paying the old one is allowed, but complete_purchase warns the human in the
    approval question (decided after step 6.4, docs/decisions.md). Order in the
    log decides "after", not timestamps.
    """
    rows = store_log.history(buyer_id, before_ts=float("inf"), events=("checkout_created",))
    ids = [row["checkout_id"] for row in rows]
    if checkout_id not in ids:
        return None
    later = [row for row in rows[ids.index(checkout_id) + 1:]
             if row["merchant_url"] == merchant_url and row["checkout_id"] != checkout_id]
    return later[-1] if later else None


def record_check(tool_context, *, merchant_url: str, checkout_id: str, total: int,
                 score: float, model_sha: str, latest_ts: float | None,
                 action: str, api_action: str, rule_hits: list[dict],
                 review_ref: str | None = None, approval_ref: str | None = None,
                 model_reasons: list[dict] | None = None, cart: tuple | None = None) -> dict:
    """Save a successful check for this checkout, replacing any earlier one.

    latest_ts: the buyer's latest created checkout when the history was read
    (step 5.5 refuses payment if a newer checkout appears afterwards).
    action: the final action (strictest of api_action and the rule hits, step 6.3).
    review_ref: the review log entry of a held or blocked checkout (step 6.4).
    approval_ref: the reviewer's approval that turned this check into allow (6.5).
    model_reasons: the API's SHAP reasons (step 8), for the approval question.
    cart: the checked lines as rules.cart_key pairs (step 7.7).
    Assigns a new dict: ADK saves state changes made by assignment.
    """
    record = {"merchant_url": merchant_url, "checkout_id": checkout_id, "total": total,
              "score": score, "model_sha": model_sha, "latest_checkout_ts": latest_ts,
              "action": action, "api_action": api_action, "rule_hits": list(rule_hits),
              "review_ref": review_ref, "approval_ref": approval_ref,
              "model_reasons": list(model_reasons or []),
              "cart": [list(pair) for pair in cart] if cart is not None else None,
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


def require_fresh_check(tool_context, *, merchant_url: str, checkout_id: str,
                        total: int, cart: tuple | None = None) -> str | None:
    """None if payment may go ahead, else the reason it may not (see rules above).

    total and cart: the store's total and lines (rules.cart_key) for this checkout,
    read just now. A record without a cart (written by older code) cannot pass a cart.
    """
    record = get_check(tool_context, merchant_url=merchant_url, checkout_id=checkout_id)
    if record is None:
        return "missing"
    if record["used"]:
        return "used"
    if total != record["total"]:
        return "total_changed"
    if cart is not None and [list(pair) for pair in cart] != record.get("cart"):
        return "cart_changed"
    if latest_checkout_ts(tool_context.user_id) != record["latest_checkout_ts"]:
        return "stale"
    return None


def mark_used(tool_context, *, merchant_url: str, checkout_id: str) -> None:
    """One check allows one payment attempt: mark it used before paying."""
    checks = dict(tool_context.state.get(CHECKS_KEY, {}))
    key = _key(merchant_url, checkout_id)
    checks[key] = {**checks[key], "used": True}
    tool_context.state[CHECKS_KEY] = checks
