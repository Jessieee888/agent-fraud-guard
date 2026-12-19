"""The 8 request fields for the fraud API, built from the buyer's history (step 5.2).

    request_fields(buyer_id, checkout_id, amount_cents) ->
        {"amount", "count_1h", "count_24h", "secs_since_prev", "mean_prev_amount",
         "card_network", "card_type", "email_domain"}

How:
1. History = every checkout this buyer created before the check (store_log
   "checkout_created" events), paid or not, except the checkout being checked.
   Each one is a purchase attempt, like a row in IEEE-CIS. Completed or failed
   events are not counted again: they belong to a checkout already counted.
2. Amounts go from cents (the store) to dollars (what the model learned).
3. The velocity fields come from training.features.velocity_features, the
   same function used to train Model A, run on "history + this checkout".
4. Card network, card type and email domain come from the buyer profile. An
   unknown buyer raises buyer_profile.UnknownBuyer (the check then fails and
   nothing is paid).

Time: the training function works in whole seconds (IEEE-CIS TransactionDT).
Past checkouts keep their second (rounded down) and the check's time is the
next whole second after now (rounded up), so every checkout created before the
check, even one in the same second, counts as history.
"""

import math

import pandas as pd

from training.features import velocity_features

from . import store_log
from .buyer_profile import get_profile

HISTORY_EVENTS = ("checkout_created",)


def _dollars(cents) -> float:
    return cents / 100


def request_fields(buyer_id: str, checkout_id: str, amount_cents: int, now: float | None = None) -> dict:
    """The 8 fields for POST /predict for one checkout of this buyer.

    buyer_id comes from the ADK session; amount_cents is the store's total for
    the checkout (tax included); now defaults to store_log's clock.
    """
    profile = get_profile(buyer_id)                  # first: unknown buyer -> UnknownBuyer
    if not amount_cents or amount_cents <= 0:
        raise ValueError("amount_cents must be above 0")
    now = store_log._now() if now is None else now
    check_second = math.floor(now) + 1

    past = [row for row in store_log.history(buyer_id, before_ts=now, events=HISTORY_EVENTS)
            if row["checkout_id"] != checkout_id]
    table = pd.DataFrame({
        "card_id": [buyer_id] * (len(past) + 1),
        "ts": [math.floor(row["ts_epoch"]) for row in past] + [check_second],
        "amount": [_dollars(row["amount"]) for row in past] + [_dollars(amount_cents)],
    })
    v = velocity_features(table).iloc[-1]           # last row = this checkout

    def number_or_none(value):
        return None if pd.isna(value) else float(value)

    return {
        "amount": _dollars(amount_cents),
        "count_1h": int(v["count_1h"]),
        "count_24h": int(v["count_24h"]),
        "secs_since_prev": number_or_none(v["secs_since_prev"]),
        "mean_prev_amount": number_or_none(v["mean_prev_amount"]),
        **profile,
    }
