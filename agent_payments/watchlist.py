"""Model B watchlist (step 10.3): paid orders Model A let through that B finds unusual.

Model B was not deployed (step 9), so it never stops an order. Here it looks at orders
that were already paid, offline, and points a reviewer at the unusual ones.

An order is on the watchlist when all of these hold:
- its last scored fraud check (logs/fraud_checks.jsonl) had final action allow or confirm
  (held and blocked orders already go to a reviewer; a rule that raised an order to hold
  or block shows in that final action too);
- it was not a re-order that a reviewer's approval turned into allow (already reviewed);
- it was paid ("completed" in logs/purchases.jsonl);
- its B score is at or above the line: the score only 3.5% of B's training orders reach
  (fraud_api/artifacts/model_b_reference.json, built once by training/watch_reference.py).
  No top N and no cap per buyer: every order over the line is listed.

B scores the same 8 request fields Model A received (saved in the check log), turned into
features by the same code as the API (fraud_api.scoring.ModelA.build_features), then into
B's 10 features with B's frozen spec. The frozen model_b.joblib is never refit.

B's reasons are "the features furthest from normal": for each of B's features, the share
of training orders that were as extreme or more, smallest first. This is a simple
description of the order, not how the forest itself decided (Isolation Forest has no exact
per-feature breakdown like SHAP). On a first purchase the three history features hold
filled-in values (step 9.1), so they are not used as reasons; "first purchase" is.

Verdicts: a reviewer marks a listed order "fraud" or "fine" (scripts/review.py watch mark),
written to logs/watchlist.jsonl (git-ignored, append only, once per order). A verdict is
recorded only: the order is already paid, and nothing is refunded or retrained.
"""

import hashlib
import json
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import check_log, store_log

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "fraud_api" / "artifacts"
REFERENCE_FILE = "model_b_reference.json"
_DEFAULT_PATH = ROOT / "logs" / "watchlist.jsonl"
VERDICTS = ("fraud", "fine")
WATCH_ACTIONS = ("allow", "confirm")
FILLED_ON_FIRST_PURCHASE = ("log_secs_since_prev", "log_mean_prev_amount", "log_amount_ratio")

# B feature -> (label, phrase for a high value, phrase for a low value)
PHRASES = {
    "log_amount": ("Order amount", "this large or larger", "this small or smaller"),
    "log_count_1h": ("Earlier orders by this buyer in the past hour",
                     "this many or more", "this few or fewer"),
    "log_count_24h": ("Earlier orders by this buyer in the past 24 hours",
                      "this many or more", "this few or fewer"),
    "log_secs_since_prev": ("Time since this buyer's previous order",
                            "this long or longer", "this short or shorter"),
    "log_mean_prev_amount": ("Average of this buyer's earlier orders",
                             "this large or larger", "this small or smaller"),
    "log_amount_ratio": ("This order compared with the buyer's average",
                         "this far above the buyer's average or further",
                         "this far below the buyer's average or further"),
    "is_new_card": ("First purchase by this buyer", "first purchases", "repeat purchases"),
    "freq_card_network": ("Card network", "with a card network this common or more common",
                          "with a card network this rare or rarer"),
    "freq_card_type": ("Card type", "with a card type this common or more common",
                       "with a card type this rare or rarer"),
    "freq_email_domain": ("Email domain", "with an email domain this common or more common",
                          "with an email domain this rare or rarer"),
}


def log_path() -> Path:
    """Where verdicts live. Tests point WATCH_LOG_PATH at a temporary file."""
    return Path(os.environ.get("WATCH_LOG_PATH", _DEFAULT_PATH))


@lru_cache(maxsize=1)
def _models(folder: str = str(ARTIFACTS)):
    """(Model B, its record, the reference, Model A for building features), loaded once.

    Refuses a reference built for another Model B file.
    """
    from fraud_api.scoring import ModelA
    from training import model_b

    folder = Path(folder)
    forest, record = model_b.load_model_b(folder)
    reference = json.loads((folder / REFERENCE_FILE).read_text(encoding="utf-8"))
    if reference["model_sha"] != record["model_sha"]:
        raise ValueError(f"{REFERENCE_FILE} was built for another model_b.joblib")
    return forest, record, reference, ModelA(folder)


def reference() -> dict:
    return _models()[2]


def ref_for(buyer_id: str, merchant_url: str, checkout_id: str) -> str:
    """A stable watchlist ref for one checkout."""
    key = f"{buyer_id}|{merchant_url}|{checkout_id}".encode()
    return "w_" + hashlib.sha256(key).hexdigest()[:8]


def day_of(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).date().isoformat()


def _paid() -> set[tuple]:
    """(buyer, store, checkout) of every paid checkout. A broken line raises."""
    path = store_log.log_path()
    if not path.exists():
        return set()
    paid = set()
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path.name} line {number} is not valid JSON") from e
            if row["event"] == "completed":
                paid.add((row["buyer_id"], row["merchant_url"], row["checkout_id"]))
    return paid


def eligible(rows: list[dict] | None = None) -> list[dict]:
    """The checks B looks at: last scored check per checkout, allow or confirm, paid,
    not an approved re-order, with the request fields saved."""
    rows = check_log.checks() if rows is None else rows
    last: dict[tuple, dict] = {}
    for row in rows:
        if row["fraud_check"] == "done":
            last[(row["buyer_id"], row["merchant_url"], row["checkout_id"])] = row
    paid = _paid()
    return [row for key, row in last.items()
            if row["action"] in WATCH_ACTIONS and not row.get("approval_ref")
            and row.get("fields") and key in paid]


def _share_at_or_above(grid, value) -> float:
    return float(np.mean(np.asarray(grid) >= value))


def _share_at_or_below(grid, value) -> float:
    return float(np.mean(np.asarray(grid) <= value))


def percent(share: float) -> str:
    return "under 0.1%" if share < 0.001 else f"{share:.1%}"


def _money(dollars: float) -> str:
    return f"${dollars:,.2f}"


def _duration(seconds: float) -> str:
    from training.explain import _duration as duration
    return duration(seconds)


def _value_text(column: str, X_row, fields: dict) -> str:
    if column == "log_amount":
        return _money(fields["amount"])
    if column == "log_count_1h":
        return str(fields["count_1h"])
    if column == "log_count_24h":
        return str(fields["count_24h"])
    if column == "log_secs_since_prev":
        return _duration(fields["secs_since_prev"])
    if column == "log_mean_prev_amount":
        return _money(fields["mean_prev_amount"])
    if column == "log_amount_ratio":
        return f"{fields['amount'] / fields['mean_prev_amount']:.1f} times"
    if column == "is_new_card":
        return "yes" if fields["secs_since_prev"] is None else "no"
    return str(X_row[column.removeprefix("freq_")])


def reasons(Xb_row, X_row, fields: dict, ref: dict) -> list[dict]:
    """Every usable B feature, furthest from normal first.

    Each: {"feature", "side": "high" | "low", "share" (training orders as extreme or
    more), "text"}.
    """
    first = fields["secs_since_prev"] is None
    out = []
    for column in Xb_row.index:
        if first and column in FILLED_ON_FIRST_PURCHASE:
            continue
        grid, value = ref["features"][column], float(Xb_row[column])
        above, below = _share_at_or_above(grid, value), _share_at_or_below(grid, value)
        side, share = ("high", above) if above <= below else ("low", below)
        label, high, low = PHRASES[column]
        share_text = percent(share)
        text = (f"{label}: {_value_text(column, X_row, fields)}. "
                f"{share_text[0].upper() + share_text[1:]} of training orders were "
                f"{high if side == 'high' else low}.")
        out.append({"feature": column, "side": side, "share": share, "text": text})
    return sorted(out, key=lambda r: (r["share"], r["feature"]))


def score_orders(rows: list[dict] | None = None) -> list[dict]:
    """Every eligible paid order with its B score; "on_list" says if it passed the line."""
    from fraud_api.schemas import Checkout
    from training import model_b

    checks = eligible(rows)
    if not checks:
        return []
    forest, record, ref, model_a = _models()
    X = pd.concat([model_a.build_features(Checkout(**row["fields"])) for row in checks],
                  ignore_index=True)
    Xb = model_b.b_features(X, record["spec"])
    scores = model_b.score_b(forest, Xb)
    orders = []
    for i, row in enumerate(checks):
        score = float(scores[i])
        orders.append({
            "ref": ref_for(row["buyer_id"], row["merchant_url"], row["checkout_id"]),
            "buyer_id": row["buyer_id"], "merchant_url": row["merchant_url"],
            "checkout_id": row["checkout_id"], "ts_epoch": row["ts_epoch"],
            "day": day_of(row["ts_epoch"]), "items": row["items"], "amount": row["amount"],
            "a_score": row["score"], "action": row["action"],
            "b_score": score, "b_share": _share_at_or_above(ref["score_grid"], score),
            "on_list": score >= ref["line"],
            "reasons": reasons(Xb.iloc[i], X.iloc[i], row["fields"], ref),
            "fields": row["fields"],
        })
    return orders


def _verdicts() -> dict[str, dict]:
    path = log_path()
    if not path.exists():
        return {}
    out = {}
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path.name} line {number} is not valid JSON") from e
            out.setdefault(event["ref"], event)       # once per order: the first one counts
    return out


def all_orders(rows: list[dict] | None = None) -> list[dict]:
    """Every eligible paid order with its B score and verdict (None if not marked)."""
    verdicts = _verdicts()
    orders = score_orders(rows)
    for order in orders:
        v = verdicts.get(order["ref"]) if order["on_list"] else None
        order.update(verdict=v["verdict"] if v else None, note=v["note"] if v else None,
                     marked_at=v["ts_epoch"] if v else None)
    return orders


def watchlist(rows: list[dict] | None = None) -> list[dict]:
    """Orders on the watchlist (at or above the line), most unusual first."""
    return sorted((o for o in all_orders(rows) if o["on_list"]), key=lambda o: -o["b_score"])


class WatchRefused(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def mark(refs: list[str], verdict: str, note: str = "") -> list[str]:
    """A reviewer marks listed orders fraud or fine (all or nothing). Returns the refs."""
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {VERDICTS}, not {verdict!r}")
    listed = {o["ref"]: o for o in watchlist()}
    for ref in refs:
        if ref not in listed:
            raise WatchRefused("not_found", f"No order {ref!r} on the watchlist.")
        if listed[ref]["verdict"] is not None:
            raise WatchRefused("already_marked",
                               f"{ref} was already marked {listed[ref]['verdict']}.")
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    now = store_log._now()
    with path.open("a", encoding="utf-8") as f:
        for ref in dict.fromkeys(refs):
            f.write(json.dumps({"event": "marked", "ref": ref, "verdict": verdict,
                                "note": note, "ts_epoch": now}) + "\n")
    return list(dict.fromkeys(refs))
