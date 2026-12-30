"""Feedback numbers (step 10.2): flag rate and flag precision per day.

Reads the fraud-check log (step 10.1) and the review log (step 6.4). Writes nothing.

Flag rate (from logs/fraud_checks.jsonl): of the checkouts that were scored, the share
whose final action was confirm, hold or block.
- One checkout counts once: when the agent checks the same checkout again, the last
  scored check replaces the earlier ones (its day is the day of that last check).
- Only "done" checks are scored. Refused, unavailable and blocked-store checks are
  counted apart as "not scored" (no score, so no flag).
- A re-order that a reviewer's approval turned into allow is counted apart as
  "re-orders": the same order was already counted when it was first held.

Flag precision (from logs/reviews.jsonl): of the holds a reviewer decided, the share they
rejected, so "the flag was right". Grouped by the day the order was held, not the day it
was decided.
- Holds still waiting are counted as pending, never as right or wrong.
- Blocks are counted apart: a block is decided only when the buyer appeals, so most are
  never decided, and the appealed ones are not a fair sample.
- Each review also has a source: "model" if Model A alone asked for hold or block,
  "rules" if Model A said allow or confirm and a rule raised it. Only "model" flags say
  anything about Model A.

Model B watchlist (step 10.3, agent_payments/watchlist.py): per day of the check, how
many paid orders B looked at, how many passed its line, and of those the reviewer marked,
the share marked fraud ("did B find fraud that A let through?").

Why B was wrong (step 12.9): the marked watchlist orders grouped three ways, with fine,
fraud and share fraud per group:
- B's top reason: the order's feature furthest from normal (watchlist.reasons). Model B
  gives no reasons itself; an Isolation Forest isolates an order with random cuts, often
  on a combination of features. So this is what was most unusual about the order, a hint
  at what B reacted to, not proof.
- Buyer type: first purchase (no earlier order) or repeat.
- Profile: card network / card type / email domain sent to the fraud check.
Only marked orders on the list count. A group with fewer than MIN_MARKS marks is flagged
"few": too small to read anything into. It shows where B's alarms were wrong, never the
fraud B did not list (no recall).

In this project the reviewer is the demo user, so these numbers show how the loop works,
not how good the model is (Model A is judged on IEEE-CIS labels, docs/plan.md step 10).
"""

from datetime import datetime, timezone

from . import check_log, review_log, watchlist

FLAG_ACTIONS = ("confirm", "hold", "block")
ACTIONS = ("allow",) + FLAG_ACTIONS
ALL_DAYS = "all"
MIN_MARKS = 10       # fewer marks in a group: flagged "few" (too small to trust)


def day_of(ts: float) -> str:
    """The UTC date of an epoch time, as YYYY-MM-DD."""
    return datetime.fromtimestamp(ts, timezone.utc).date().isoformat()


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _checkout(row: dict) -> tuple:
    return row["buyer_id"], row["merchant_url"], row["checkout_id"]


def flag_rates(rows: list[dict] | None = None) -> dict[str, dict]:
    """Per day (and ALL_DAYS): counts of each final action, flag rates and set-aside counts.

    rows: fraud-check log lines (default: the real log). Days are sorted, ALL_DAYS last.
    """
    rows = check_log.checks() if rows is None else rows
    last_done: dict[tuple, dict] = {}
    not_scored: list[dict] = []
    for row in rows:
        if row["fraud_check"] == "done":
            last_done.pop(_checkout(row), None)        # keep insertion order = last check
            last_done[_checkout(row)] = row
        else:
            not_scored.append(row)

    def empty():
        return {"checks": 0, **{a: 0 for a in ACTIONS}, "reorders": 0, "not_scored": 0}

    days: dict[str, dict] = {}
    for row in last_done.values():
        for key in (day_of(row["ts_epoch"]), ALL_DAYS):
            day = days.setdefault(key, empty())
            if row.get("approval_ref"):
                day["reorders"] += 1
            else:
                day["checks"] += 1
                day[row["action"]] += 1
    for row in not_scored:
        for key in (day_of(row["ts_epoch"]), ALL_DAYS):
            days.setdefault(key, empty())["not_scored"] += 1

    for day in days.values():
        flagged = sum(day[a] for a in FLAG_ACTIONS)
        day["flagged"] = flagged
        day["flag_rate"] = _share(flagged, day["checks"])
        for action in FLAG_ACTIONS:
            day[f"{action}_rate"] = _share(day[action], day["checks"])
    return _sorted(days)


def source(review: dict) -> str:
    """"model" if Model A itself asked for hold or block, else "rules"."""
    return "model" if review["api_action"] in ("hold", "block") else "rules"


def _tally(reviews: list[dict], now: float | None) -> dict:
    t = {"holds": 0, "rejected": 0, "approved": 0, "pending": 0,
         "blocks": 0, "block_rejected": 0, "block_approved": 0,
         "block_appeal_pending": 0, "block_not_appealed": 0}
    for review in reviews:
        decision = review.get("decision")            # stays set after "used" or "expired"
        if review["action"] == "hold":
            t["holds"] += 1
            t[decision or "pending"] += 1
        else:
            t["blocks"] += 1
            if decision:
                t[f"block_{decision}"] += 1
            elif review_log.status(review, now) == "appealed":
                t["block_appeal_pending"] += 1
            else:
                t["block_not_appealed"] += 1
    t["decided"] = t["rejected"] + t["approved"]
    t["precision"] = _share(t["rejected"], t["decided"])
    t["block_decided"] = t["block_rejected"] + t["block_approved"]
    t["block_upheld"] = _share(t["block_rejected"], t["block_decided"])
    return t


def flag_precision(reviews: list[dict] | None = None, now: float | None = None) -> dict:
    """Flag precision per day of the hold, overall and per source.

    Returns {"days": {day: tally, ..., ALL_DAYS: tally}, "sources": {"model": tally,
    "rules": tally}}. reviews: review states (default: the real review log).
    """
    reviews = review_log.all_reviews() if reviews is None else reviews
    by_day: dict[str, list] = {}
    for review in reviews:
        by_day.setdefault(day_of(review["ts_epoch"]), []).append(review)
    days = {day: _tally(group, now) for day, group in by_day.items()}
    if reviews:
        days[ALL_DAYS] = _tally(reviews, now)
    sources = {name: _tally([r for r in reviews if source(r) == name], now)
               for name in ("model", "rules")}
    return {"days": _sorted(days), "sources": sources}


def _sorted(days: dict) -> dict:
    order = sorted(k for k in days if k != ALL_DAYS) + ([ALL_DAYS] if ALL_DAYS in days else [])
    return {k: days[k] for k in order}


def watch_summary(orders: list[dict] | None = None) -> dict[str, dict]:
    """Per day (and ALL_DAYS): B's watchlist counts and the share marked fraud.

    orders: watchlist.all_orders() output (default: built from the logs).
    """
    orders = watchlist.all_orders() if orders is None else orders
    days: dict[str, dict] = {}
    for order in orders:
        for key in (order["day"], ALL_DAYS):
            d = days.setdefault(key, {"scored": 0, "on_list": 0, "fraud": 0, "fine": 0,
                                      "unmarked": 0})
            d["scored"] += 1
            if order["on_list"]:
                d["on_list"] += 1
                d[order.get("verdict") or "unmarked"] += 1
    for d in days.values():
        d["list_rate"] = _share(d["on_list"], d["scored"])
        d["fraud_share"] = _share(d["fraud"], d["fraud"] + d["fine"])
    return _sorted(days)


def reason_label(feature: str, side: str) -> str:
    """B's top reason in plain words, for example "Order amount (high)"."""
    if feature == "is_new_card":
        return "First purchase" if side == "high" else "Repeat purchase"
    name = watchlist.PHRASES[feature][0]
    if feature.startswith("freq_"):
        return f"{name} (rare)" if side == "low" else f"{name} (common)"
    return f"{name} ({side})"


def buyer_type(fields: dict) -> str:
    return "First purchase" if fields.get("secs_since_prev") is None else "Repeat"


def profile(fields: dict) -> str:
    return " / ".join(str(fields.get(k) or "-")
                      for k in ("card_network", "card_type", "email_domain"))


def watch_patterns(orders: list[dict] | None = None) -> dict[str, dict]:
    """Marked watchlist orders grouped by B's top reason, buyer type and profile.

    Returns {"reason": {...}, "buyer": {...}, "profile": {...}}, each group a tally
    {marked, fine, fraud, fraud_share, few}, most marked first.
    orders: watchlist.all_orders() output (default: built from the logs).
    """
    orders = watchlist.all_orders() if orders is None else orders
    marked = [o for o in orders if o["on_list"] and o.get("verdict") in watchlist.VERDICTS]
    groupings = {
        "reason": lambda o: reason_label(o["reasons"][0]["feature"], o["reasons"][0]["side"]),
        "buyer": lambda o: buyer_type(o["fields"]),
        "profile": lambda o: profile(o["fields"]),
    }
    out = {}
    for name, key in groupings.items():
        groups: dict[str, dict] = {}
        for order in marked:
            g = groups.setdefault(key(order), {"marked": 0, "fine": 0, "fraud": 0})
            g["marked"] += 1
            g[order["verdict"]] += 1
        for g in groups.values():
            g["fraud_share"] = _share(g["fraud"], g["marked"])
            g["few"] = g["marked"] < MIN_MARKS
        out[name] = dict(sorted(groups.items(), key=lambda kv: (-kv[1]["marked"], kv[0])))
    return out
