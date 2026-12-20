"""Deterministic rules (step 6.3), checked on every fraud check next to the model.

Scott's three rules. The numbers are fixed assumptions, not learned from data
(IEEE-CIS has no quantity data); see docs/decisions.md.

    duplicate       the buyer already paid for this exact cart in the last
                    10 minutes                                  -> confirm
    rapid_repeats   the buyer already has 10 paid purchases in the last hour
                    (so this would be the 11th)                 -> hold
    large_quantity  more than 10 of one item in the cart        -> confirm

"Paid" means a "completed" row in the purchase log (store_log). Only rows
strictly before the check time count, the same no-leakage rule as training.
Unpaid checkouts are ignored here (the model's history still counts them).

The final action is the strictest of the rule actions and the API's action
(fraud_api.decision.strictest), combined in tools.check_fraud_risk.
"""

from dataclasses import asdict, dataclass

from . import store_log

DUPLICATE_WINDOW = 600     # seconds: "the last 10 minutes"
RAPID_WINDOW = 3600        # seconds: "the last hour"
RAPID_MAX = 10             # this many paid purchases in the window -> hold
LARGE_QUANTITY = 10        # more than this of one item -> confirm


@dataclass(frozen=True)
class RuleHit:
    rule: str      # duplicate, rapid_repeats or large_quantity
    action: str    # confirm or hold
    reason: str    # one plain sentence for the user and the review log

    def as_dict(self) -> dict:
        return asdict(self)


def cart_key(items: list[dict]) -> tuple:
    """The cart as (variant, quantity) pairs in a fixed order: order of lines does not matter."""
    return tuple(sorted((item["variant_id"], item["quantity"]) for item in items))


def _minutes(seconds: float) -> str:
    whole = int(seconds // 60)
    if whole < 1:
        return "less than a minute"
    return "1 minute" if whole == 1 else f"{whole} minutes"


def check_rules(buyer_id: str, checkout_id: str, items: list[dict], now: float) -> list[RuleHit]:
    """Every rule this checkout triggers (an empty list: none).

    items: the checkout's lines as [{"variant_id", "product", "quantity"}] from the
    store, never from Gemini. A malformed purchase log raises (the caller then
    fails closed); it is never read as "no history".
    """
    if not items:
        raise ValueError("a checkout has at least one item")
    paid = [row for row in store_log.history(buyer_id, before_ts=now, events=("completed",))
            if row["checkout_id"] != checkout_id]
    hits = []

    this_cart = cart_key(items)
    recent_same = [row for row in paid
                   if now - row["ts_epoch"] < DUPLICATE_WINDOW and cart_key(row["items"]) == this_cart]
    if recent_same:
        ago = now - recent_same[-1]["ts_epoch"]
        hits.append(RuleHit("duplicate", "confirm",
                            f"You paid for exactly the same items {_minutes(ago)} ago."))

    last_hour = [row for row in paid if now - row["ts_epoch"] < RAPID_WINDOW]
    if len(last_hour) >= RAPID_MAX:
        hits.append(RuleHit("rapid_repeats", "hold",
                            f"{len(last_hour)} paid purchases in the last hour "
                            f"(more than {RAPID_MAX - 1} is reviewed)."))

    for item in items:
        if item["quantity"] > LARGE_QUANTITY:
            hits.append(RuleHit("large_quantity", "confirm",
                                f"{item['quantity']} x {item['product']} in one order "
                                f"(more than {LARGE_QUANTITY} of one item)."))
    return hits
