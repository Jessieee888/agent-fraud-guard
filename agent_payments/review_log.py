"""Review log for held and blocked orders (step 6.4), with reviews and appeals (6.5).

logs/reviews.jsonl (git-ignored), one JSON line per event, never rewritten:

    {"event": "opened",   "ref": "r_3f9a1c2e", "status": "pending" | "blocked", ...order...}
    {"event": "appealed", "ref": ..., "status": "appealed", "appealed_at": ...}
    {"event": "decided",  "ref": ..., "status": "approved" | "rejected", "note": ..., "decided_at": ...}
    {"event": "used",     "ref": ..., "status": "used", "used_checkout_id": ..., "used_at": ...}
    {"event": "released", "ref": ..., "status": "approved", "used_checkout_id": None, ...}
    {"event": "notified", "ref": ..., "notified_at": ...}

The current state of a review is its events applied in order. Statuses:

    hold  -> pending  --decide--> approved --re-order paid--> used
                               '-> rejected        '--24 h--> expired (computed, not written)
    block -> blocked  --buyer appeals--> appealed --decide--> approved / rejected

- Deciding is done by a person with scripts/review.py; Gemini has no tool for it.
  A block is decided only after the buyer appeals (no deadline to appeal).
- An approval lets the same buyer re-order the same items, quantities and total at
  the same store once, within APPROVAL_WINDOW of the decision, in a new checkout
  (not the held one). The fraud check still runs; the approval turns its result
  into allow (tools.check_fraud_risk).
- "Once" counts at payment: complete_purchase writes "used" just before paying and
  "released" if the payment then fails, so a "no" or a failed payment keeps it.
- The reviewer's note is internal: it is never shown to the buyer.

One review per checkout: a re-check of the same checkout that is held or
blocked again returns the existing review instead of opening a second one.
Written only by tool code and the review script (never by Gemini). No card or
payment data.
"""

import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

from . import store_log
from .rules import cart_key

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "logs" / "reviews.jsonl"
OPEN_STATUS = {"hold": "pending", "block": "blocked"}
DECISIONS = ("approved", "rejected")
NEEDS_DECISION = ("pending", "appealed")
APPROVAL_WINDOW = 24 * 3600     # seconds an approval can be used (an assumption)


class ReviewRefused(Exception):
    """A review change that is not allowed. .code says why (for tests and replies)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def log_path() -> Path:
    """Where the log lives. Tests point REVIEW_LOG_PATH at a temporary file."""
    return Path(os.environ.get("REVIEW_LOG_PATH", _DEFAULT_PATH))


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z")


def _events() -> list[dict]:
    """Every event, in file order. A malformed line raises (never skipped)."""
    path = log_path()
    if not path.exists():
        return []
    events = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}: line {n} is not valid JSON") from e
    return events


def _reviews() -> dict[str, dict]:
    """ref -> current state of that review (its events applied in order).

    Each review also gets "history": [(event, time)] for the review script.
    """
    reviews: dict[str, dict] = {}
    for event in _events():
        ref = event["ref"]
        fields = {k: v for k, v in event.items() if k != "event"}
        if event["event"] == "opened":
            reviews[ref] = {**fields, "history": [("opened", event.get("ts_epoch"))]}
        elif ref in reviews:
            when = next((v for k, v in event.items() if k.endswith("_at")), None)
            history = reviews[ref]["history"] + [(event["event"], when)]
            reviews[ref] = {**reviews[ref], **fields, "history": history}
    return reviews


def status(review: dict, now: float | None = None) -> str:
    """The review's status now: as written, except an approval older than the window is "expired"."""
    now = store_log._now() if now is None else now
    if review["status"] == "approved" and now - review["decided_at"] >= APPROVAL_WINDOW:
        return "expired"
    return review["status"]


def expires_at(review: dict) -> float | None:
    """When an approval stops working (None if not approved)."""
    if review.get("decided_at") is None or review.get("decision") != "approved":
        return None
    return review["decided_at"] + APPROVAL_WINDOW


def find(buyer_id: str, merchant_url: str, checkout_id: str) -> dict | None:
    """This buyer's review for this checkout, or None."""
    for review in _reviews().values():
        if (review["buyer_id"], review["merchant_url"], review["checkout_id"]) == \
                (buyer_id, merchant_url, checkout_id):
            return review
    return None


def get(ref: str) -> dict | None:
    return _reviews().get(ref)


def all_reviews() -> list[dict]:
    """Every review, oldest first (for the review script)."""
    return list(_reviews().values())


def for_buyer(buyer_id: str) -> list[dict]:
    """This buyer's reviews, oldest first."""
    return [r for r in _reviews().values() if r["buyer_id"] == buyer_id]


def _append(event: dict) -> None:
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def open_review(*, buyer_id: str, merchant_url: str, checkout_id: str, items: list[dict],
                amount: int, score: float, api_action: str, rule_hits: list[dict],
                action: str, model_reasons: list[dict] | None = None) -> dict:
    """Open a review for a held or blocked checkout, or return the existing one.

    action must be "hold" or "block". Returns the review (with its "ref").
    """
    if action not in OPEN_STATUS:
        raise ValueError(f"only hold and block open a review, not {action!r}")
    existing = find(buyer_id, merchant_url, checkout_id)
    if existing is not None:
        return existing
    ts = store_log._now()
    event = {
        "event": "opened",
        "ref": f"r_{secrets.token_hex(4)}",
        "ts": _iso(ts),
        "ts_epoch": ts,
        "status": OPEN_STATUS[action],
        "action": action,
        "buyer_id": buyer_id,
        "merchant_url": merchant_url,
        "checkout_id": checkout_id,
        "items": items,
        "amount": amount,
        "score": score,
        "api_action": api_action,
        "rule_hits": rule_hits,
        "model_reasons": list(model_reasons or []),   # step 8: all of them, for the reviewer
    }
    _append(event)
    return {k: v for k, v in event.items() if k != "event"}


def _own(ref: str, buyer_id: str) -> dict:
    """The review, if it exists and belongs to this buyer (else refused, same message)."""
    review = get(ref)
    if review is None or review["buyer_id"] != buyer_id:
        raise ReviewRefused("not_found", f"No review {ref!r} for this buyer.")
    return review


def appeal(ref: str, buyer_id: str) -> dict:
    """The buyer appeals a blocked order: blocked -> appealed. Returns the review."""
    review = _own(ref, buyer_id)
    now = store_log._now()
    current = status(review, now)
    if current == "pending":
        raise ReviewRefused("already_waiting", "This order is already waiting for a reviewer.")
    if current == "appealed":
        raise ReviewRefused("already_appealed", "This order was already appealed.")
    if current != "blocked":
        raise ReviewRefused("already_decided", f"This review was already decided ({current}).")
    _append({"event": "appealed", "ref": ref, "status": "appealed", "appealed_at": now})
    return get(ref)


def decide(ref: str, decision: str, note: str = "") -> dict:
    """A reviewer approves or rejects a pending hold or an appealed block. Returns the review."""
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}, not {decision!r}")
    review = get(ref)
    if review is None:
        raise ReviewRefused("not_found", f"No review {ref!r}.")
    current = status(review)
    if current == "blocked":
        raise ReviewRefused("not_appealed", "A block is decided only after the buyer appeals.")
    if current not in NEEDS_DECISION:
        raise ReviewRefused("already_decided", f"This review was already decided ({current}).")
    _append({"event": "decided", "ref": ref, "status": decision, "decision": decision,
             "note": note, "decided_at": store_log._now()})
    return get(ref)


def approval_for(*, buyer_id: str, merchant_url: str, checkout_id: str, items: list[dict],
                 amount: int, now: float) -> dict | None:
    """A usable approval for this re-order, or None.

    Same buyer, same store, same items and quantities (any order), same total,
    approved less than APPROVAL_WINDOW ago, not used, and not the held checkout
    itself (the re-order is a new checkout). If several match, the one that
    expires first. A malformed log raises (the caller fails closed).
    """
    matches = [r for r in _reviews().values()
               if r["buyer_id"] == buyer_id and r["merchant_url"] == merchant_url
               and r["checkout_id"] != checkout_id
               and status(r, now) == "approved"
               and r["amount"] == amount and cart_key(r["items"]) == cart_key(items)]
    return min(matches, key=lambda r: r["decided_at"]) if matches else None


def claim(ref: str, checkout_id: str) -> None:
    """Mark an approval used by this checkout, just before paying.

    Refused unless it is still approved (not used, not expired).
    """
    review = get(ref)
    if review is None or status(review) != "approved":
        raise ReviewRefused("approval_gone", "The approval was already used or has expired.")
    _append({"event": "used", "ref": ref, "status": "used", "used_checkout_id": checkout_id,
             "used_at": store_log._now()})


def release(ref: str, checkout_id: str) -> None:
    """The payment failed after claim: the approval can be used again."""
    review = get(ref)
    if review is None or review.get("used_checkout_id") != checkout_id:
        return
    _append({"event": "released", "ref": ref, "status": "approved", "used_checkout_id": None,
             "released_at": store_log._now()})


def mark_notified(ref: str) -> None:
    """The buyer was told about this decision (a rejection is shown once)."""
    _append({"event": "notified", "ref": ref, "notified_at": store_log._now()})
