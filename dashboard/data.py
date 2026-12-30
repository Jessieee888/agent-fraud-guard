"""What the reviewer dashboard shows (step 10.4), read from the logs on every refresh.

Nothing is kept in the dashboard itself: closing or restarting it loses nothing, and
every decision is written by the same functions the review script uses
(review_log.decide, watchlist.mark).
"""

import json
from datetime import datetime, timezone

import pandas as pd

from agent_payments import check_log, review_log, store_log
from agent_payments.tools import STORE_NAMES

ACTION_ORDER = ["allow", "confirm", "hold", "block"]


def when(ts) -> str:
    if ts is None:
        return "-"
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def store_name(url: str) -> str:
    return STORE_NAMES.get(url, url)


def items_text(items) -> str:
    if not items:
        return "-"
    return ", ".join(f"{i['quantity']} x {i.get('product') or i['variant_id']}" for i in items)


def _outcomes() -> dict[tuple, str]:
    """(buyer, store, checkout) -> "paid" or "failed", from the purchase log."""
    path = store_log.log_path()
    out: dict[tuple, str] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path.name} line {number} is not valid JSON") from e
            key = (row["buyer_id"], row["merchant_url"], row["checkout_id"])
            if row["event"] == "completed":
                out[key] = "paid"
            elif row["event"] == "failed" and out.get(key) != "paid":
                out[key] = "failed"
    return out


def checks() -> list[dict]:
    """The last check of each checkout, newest first, with payment and review status."""
    last: dict[tuple, dict] = {}
    for row in check_log.checks():
        last[(row["buyer_id"], row["merchant_url"], row["checkout_id"])] = row
    outcomes = _outcomes()
    reviews = {r["ref"]: r for r in review_log.all_reviews()}
    rows = []
    for key, row in last.items():
        review = reviews.get(row.get("review_ref"))
        rows.append({**row,
                     "store": store_name(row["merchant_url"]),
                     "paid": outcomes.get(key, "not paid"),
                     "review_status": review_log.status(review) if review else None})
    return sorted(rows, key=lambda r: -r["ts_epoch"])


def checks_frame(rows: list[dict]) -> pd.DataFrame:
    """One table row per checkout, for st.dataframe."""
    return pd.DataFrame([{
        "time": when(r["ts_epoch"]),
        "buyer": r["buyer_id"],
        "store": r["store"],
        "items": items_text(r["items"]),
        "amount": None if r["amount"] is None else r["amount"] / 100,
        "score": r["score"],
        "model": r["model_action"],
        "rules": ", ".join(h["rule"] for h in r["rule_hits"] or []) or "",
        "action": r["action"] or r["fraud_check"],
        "paid": r["paid"],
        "review": r["review_status"] or "",
        "checkout": r["checkout_id"],
    } for r in rows], columns=["time", "buyer", "store", "items", "amount", "score", "model",
                               "rules", "action", "paid", "review", "checkout"])


def tier_counts(rows: list[dict]) -> dict[str, int]:
    """How many checkouts ended in each action, plus checks that were not scored."""
    counts = {a: 0 for a in ACTION_ORDER}
    counts["not scored"] = 0
    for r in rows:
        if r["fraud_check"] == "done":
            counts[r["action"]] += 1
        else:
            counts["not scored"] += 1
    return counts


def queue() -> list[dict]:
    """Reviews that need a decision now (pending holds, appealed blocks), oldest first."""
    return [r for r in review_log.all_reviews() if review_log.status(r) in review_log.NEEDS_DECISION]


PATTERN_TITLES = {"reason": "B's top reason", "buyer": "Buyer type", "profile": "Profile"}
PATTERNS_CAPTION = (
    "Marked watchlist orders grouped three ways. B's top reason is the feature furthest "
    "from normal: Model B gives no reasons itself and may have isolated the order on a "
    "combination of features, so read it as a hint, not proof. Groups with fewer than "
    "10 marks are too small to trust. This shows where B's alarms were wrong, not the "
    "fraud B did not list.")


def patterns_frame(groups: dict) -> pd.DataFrame:
    """One feedback.watch_patterns() grouping as a table."""
    return pd.DataFrame([{
        "group": name, "marked": g["marked"], "fine": g["fine"], "fraud": g["fraud"],
        "share fraud": "-" if g["fraud_share"] is None else f"{g['fraud_share']:.0%}",
        "trust": "fewer than 10 marks" if g["few"] else "ok"}
        for name, g in groups.items()])
