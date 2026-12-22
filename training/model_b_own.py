"""Each card against its own past: extra features for Model B (exploration after step 9).

Global B asks "is this checkout unusual compared with everyone?". These features ask
"is it unusual compared with this card's own earlier checkouts?". The combined B uses
both: B's 10 features plus these, in one Isolation Forest, so a checkout can stand out
either way (see docs/decisions.md for why both: a card that was fraud from its first
checkout makes fraud its own "normal").

A card's "usual" = all of its checkouts strictly earlier in time (same rule as
training.features.velocity_features: rows in the same second are not history for
each other; later rows and labels are never read). With fewer than MIN_HISTORY
earlier checkouts there is no usual: the own-past features are 0 and has_own_past
is 0, so the combined B relies on the global features alone.

    own_amount_z     (log amount - mean of earlier log amounts) / spread
    own_gap_z        (log gap to the previous checkout - mean of earlier log gaps) / spread
    own_count_ratio  log(1 + checkouts in the last 24 h) - log(1 + the card's usual per day)
    own_email_new    1 - share of earlier checkouts with this email domain (1 = never seen)
    has_own_past     1 when the card has at least MIN_HISTORY earlier checkouts

Spread = standard deviation of the earlier values, at least SPREAD_FLOOR, so a card
whose earlier amounts were all the same does not give an infinite distance.
"""

import numpy as np
import pandas as pd

from training.features import _history

OWN_COLUMNS = ["own_amount_z", "own_gap_z", "own_count_ratio", "own_email_new", "has_own_past"]
MIN_HISTORY = 3
SPREAD_FLOOR = 0.1      # in log units: about a 10% change
DAY = 86400


def _earlier_mean_std(values_sorted, start, end):
    """Mean and spread of values_sorted[start:end] for every row at once (prefix sums)."""
    c1 = np.concatenate([[0.0], np.cumsum(values_sorted)])
    c2 = np.concatenate([[0.0], np.cumsum(values_sorted ** 2)])
    n = np.maximum(end - start, 1)
    mean = (c1[end] - c1[start]) / n
    var = np.maximum((c2[end] - c2[start]) / n - mean ** 2, 0.0)
    return mean, np.maximum(np.sqrt(var), SPREAD_FLOOR)


def own_past_features(neutral: pd.DataFrame) -> pd.DataFrame:
    """OWN_COLUMNS for every row of the neutral table, same index and order."""
    h = _history(neutral, DAY)
    ts, key, sorted_key, sorted_ts = h["ts"], h["key"], h["sorted_key"], h["sorted_ts"]
    first, before, n_before = h["first_of_card"], h["before_now"], h["n_before"]
    order = np.argsort(key, kind="stable")                 # the same order _history sorted by
    card, _ = pd.factorize(neutral["card_id"])
    card_sorted = card[order]

    # amount: this checkout vs the card's earlier amounts (log scale)
    log_amount = np.log1p(neutral["amount"].to_numpy(dtype=float))
    mean_a, std_a = _earlier_mean_std(log_amount[order], first, before)
    amount_z = (log_amount - mean_a) / std_a

    # gap: this checkout's gap vs the gaps between the card's earlier checkouts
    same_card = np.concatenate([[False], card_sorted[1:] == card_sorted[:-1]])
    step = np.diff(sorted_ts, prepend=sorted_ts[0])
    gaps_sorted = np.log1p(np.where(same_card, step, 0))   # across two cards: no gap (0)
    gap_start = np.minimum(first + 1, before)              # earlier gaps: between earlier rows
    mean_g, std_g = _earlier_mean_std(gaps_sorted, gap_start, before)
    prev_ts = sorted_ts[np.maximum(before - 1, 0)]
    gap_now = np.where(n_before > 0, ts - prev_ts, 0)      # no earlier row: no gap (masked below)
    gap_z = (np.log1p(gap_now) - mean_g) / std_g

    # count: checkouts in the last 24 h vs the card's usual checkouts per day
    count_24h = before - np.searchsorted(sorted_key, key - DAY, side="left")
    days_known = np.maximum((ts - sorted_ts[first]) / DAY, 1.0)
    count_ratio = np.log1p(count_24h) - np.log1p(n_before / days_known)

    # email: how often the card's earlier checkouts used this email domain
    email = neutral["email_domain"].astype(object).where(neutral["email_domain"].notna(), "missing")
    pair = pd.DataFrame({"card_id": neutral["card_id"].astype(str) + "|" + email.astype(str),
                         "ts": neutral["ts"], "amount": neutral["amount"]}, index=neutral.index)
    same_email_before = _history(pair, DAY)["n_before"]
    email_new = 1.0 - same_email_before / np.maximum(n_before, 1)

    has = n_before >= MIN_HISTORY
    out = pd.DataFrame({
        "own_amount_z": np.where(has, amount_z, 0.0),
        "own_gap_z": np.where(has, gap_z, 0.0),
        "own_count_ratio": np.where(has, count_ratio, 0.0),
        "own_email_new": np.where(has, email_new, 0.0),
        "has_own_past": has.astype(float),
    }, index=neutral.index)[OWN_COLUMNS]
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("own-past features must all be finite")
    return out
