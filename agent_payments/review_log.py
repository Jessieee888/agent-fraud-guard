"""Review log for held and blocked orders (step 6.4; reviews and appeals in 6.5).

logs/reviews.jsonl (git-ignored), one JSON line per event, never rewritten:

    {"event": "opened", "ref": "r_3f9a1c2e", "status": "pending" | "blocked", ...order...}

A hold opens a review with status "pending" (a reviewer will look at it). A
block opens one with status "blocked" (refused; the buyer can appeal, 6.5).
Later events for the same ref (appeal, approve, reject) are appended in 6.5;
the current state of a review is its events read in order.

One review per checkout: a re-check of the same checkout that is held or
blocked again returns the existing review instead of opening a second one.
Written only by tool code (never by Gemini). No card or payment data.
"""

import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

from . import store_log

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "logs" / "reviews.jsonl"
OPEN_STATUS = {"hold": "pending", "block": "blocked"}


def log_path() -> Path:
    """Where the log lives. Tests point REVIEW_LOG_PATH at a temporary file."""
    return Path(os.environ.get("REVIEW_LOG_PATH", _DEFAULT_PATH))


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
    """ref -> current state of that review (its events applied in order)."""
    reviews: dict[str, dict] = {}
    for event in _events():
        ref = event["ref"]
        if event["event"] == "opened":
            reviews[ref] = {k: v for k, v in event.items() if k != "event"}
        elif ref in reviews:
            reviews[ref] = {**reviews[ref], **{k: v for k, v in event.items() if k != "event"}}
    return reviews


def find(buyer_id: str, merchant_url: str, checkout_id: str) -> dict | None:
    """This buyer's review for this checkout, or None."""
    for review in _reviews().values():
        if (review["buyer_id"], review["merchant_url"], review["checkout_id"]) == \
                (buyer_id, merchant_url, checkout_id):
            return review
    return None


def get(ref: str) -> dict | None:
    return _reviews().get(ref)


def _append(event: dict) -> None:
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def open_review(*, buyer_id: str, merchant_url: str, checkout_id: str, items: list[dict],
                amount: int, score: float, api_action: str, rule_hits: list[dict],
                action: str) -> dict:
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
        "ts": datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z"),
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
    }
    _append(event)
    return {k: v for k, v in event.items() if k != "event"}
