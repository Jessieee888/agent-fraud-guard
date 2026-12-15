"""Per-buyer purchase history, kept on the agent side.

Every checkout the agent creates, and its outcome, is appended as one JSON line
to logs/purchases.jsonl (git-ignored). Step 5 reads this history to compute the
velocity features (purchases in the last 1 h / 24 h, seconds since previous...)
with the same function used in training.

Rules:
- The time always comes from this module's clock (`_now`), never from a value
  the model or the user sends.
- `buyer_id` comes from the ADK session (tool_context.user_id), never from a
  tool parameter Gemini fills in.
- No card or payment credential data is ever written here.
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

EVENTS = ("checkout_created", "completed", "failed")

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "logs" / "purchases.jsonl"


def log_path() -> Path:
    """Where the log lives. Tests point PURCHASE_LOG_PATH at a temporary file."""
    return Path(os.environ.get("PURCHASE_LOG_PATH", _DEFAULT_PATH))


def _now() -> float:
    """Current time as Unix epoch seconds (UTC). Replaced in tests only."""
    return time.time()


def record(
    event: str,
    *,
    buyer_id: str,
    merchant_url: str,
    checkout_id: str,
    variant_id: str,
    product: str,
    quantity: int,
    amount: int,
    detail: str | None = None,
) -> dict:
    """Append one event to the log and return it.

    amount is the checkout total in cents, tax included (what is charged,
    like IEEE-CIS TransactionAmt). detail holds an error message for "failed".
    """
    if event not in EVENTS:
        raise ValueError(f"unknown event: {event}")
    if not buyer_id:
        raise ValueError("buyer_id is required")
    ts = _now()
    entry = {
        "ts": datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z"),
        "ts_epoch": ts,
        "event": event,
        "buyer_id": buyer_id,
        "merchant_url": merchant_url,
        "checkout_id": checkout_id,
        "variant_id": variant_id,
        "product": product,
        "quantity": quantity,
        "amount": amount,
    }
    if detail is not None:
        entry["detail"] = detail
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def history(
    buyer_id: str, before_ts: float, events: tuple[str, ...] = EVENTS
) -> list[dict]:
    """This buyer's events strictly before before_ts, oldest first.

    "Strictly before" is the same no-leakage rule as training: the checkout
    being scored is never part of its own history.

    A malformed line raises an error instead of being skipped: silently
    dropping history would make a buyer look less active than they are.
    """
    path = log_path()
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}: line {n} is not valid JSON") from e
            if (row["buyer_id"] == buyer_id
                    and row["event"] in events
                    and row["ts_epoch"] < before_ts):
                rows.append(row)
    return sorted(rows, key=lambda r: r["ts_epoch"])
