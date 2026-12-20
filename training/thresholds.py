"""Cost curve and decision tiers (step 6.1). Validation data only.

Cost of a threshold t (flag every row with score >= t):
    cost = missed fraud * miss_cost + false flags * false_flag_cost
with the plan's assumption miss_cost = 1 and false_flag_cost = 0.1, so flagging
a group of rows pays off when more than about 9% of them are fraud.
"""

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from training.evaluate import _check

MISS_COST = 1.0
FALSE_FLAG_COST = 0.1           # a real buyer held for review (plan default)
CONFIRM_FALSE_FLAG_COST = 0.05  # a real buyer asked one extra question (agreed 2026-12-21)
BLOCK_THRESHOLD = 0.5           # fixed by choice, not by cost (agreed 2026-12-21)
TIERS = ("allow", "confirm", "hold", "block")
THRESHOLDS_FILE = "thresholds.json"


def cost_curve(y_true, score, miss_cost=MISS_COST, false_flag_cost=FALSE_FLAG_COST):
    """Total cost for every threshold that changes the flagged rows.

    One row per distinct score t ("flag score >= t"), highest t first, plus a
    first row "flag nobody" with threshold +inf. Columns: threshold, flagged,
    flag_rate, fraud_caught, false_flags, missed_fraud, precision, recall, cost.
    """
    y, s = _check(y_true, score)
    if miss_cost <= 0 or false_flag_cost <= 0:
        raise ValueError("costs must be above 0")
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]
    caught = np.cumsum(y_sorted)
    false_flags = np.cumsum(1 - y_sorted)
    # Cut only after the last row of each run of equal scores: ">= t" flags all ties.
    last = np.r_[s_sorted[1:] != s_sorted[:-1], True]

    total_fraud = int(y.sum())
    flagged = np.r_[0, np.flatnonzero(last) + 1]
    caught = np.r_[0, caught[last]]
    false_flags = np.r_[0, false_flags[last]]
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(flagged > 0, caught / np.maximum(flagged, 1), np.nan)
    curve = pd.DataFrame({
        "threshold": np.r_[np.inf, s_sorted[last]],
        "flagged": flagged,
        "flag_rate": flagged / len(y),
        "fraud_caught": caught,
        "false_flags": false_flags,
        "missed_fraud": total_fraud - caught,
        "precision": precision,
        "recall": caught / total_fraud,
    })
    curve["cost"] = curve["missed_fraud"] * miss_cost + curve["false_flags"] * false_flag_cost
    return curve


def min_cost_threshold(curve):
    """The row of cost_curve with the lowest cost.

    Ties go to the highest threshold (fewest buyers flagged). Raises if the
    minimum is "flag nobody": then no threshold is worth using.
    """
    best = curve["cost"].min()
    row = curve[curve["cost"] == best].iloc[0]   # curve is sorted highest threshold first
    if np.isinf(row["threshold"]):
        raise ValueError("flagging nobody is cheapest: no useful threshold")
    return row


def at_threshold(y_true, score, threshold):
    """Headline numbers if every row with score >= threshold is flagged."""
    y, s = _check(y_true, score)
    flag = s >= threshold
    caught = int(y[flag].sum())
    return {
        "threshold": float(threshold),
        "flagged": int(flag.sum()),
        "flag_rate": float(flag.mean()),
        "fraud_caught": caught,
        "precision": caught / flag.sum() if flag.any() else float("nan"),
        "recall": caught / y.sum(),
    }


def tier_table(y_true, score, lower_bounds):
    """Rows, fraud and precision per tier.

    lower_bounds maps tier name to the lowest score in that tier, e.g.
    {"confirm": 0.05, "hold": 0.09, "block": 0.5}. A score exactly on a bound goes
    to the higher tier. Scores below every bound are "allow".
    """
    y, s = _check(y_true, score)
    bounds = sorted(lower_bounds.items(), key=lambda kv: kv[1])
    if len({b for _, b in bounds}) != len(bounds) or "allow" in lower_bounds:
        raise ValueError("bounds must be distinct and must not include 'allow'")
    edges = [("allow", -np.inf)] + bounds + [(None, np.inf)]

    rows = []
    for (name, lo), (_, hi) in zip(edges, edges[1:]):
        part = y[(s >= lo) & (s < hi)]
        rows.append({
            "tier": name,
            "lowest_score": lo,
            "rows": len(part),
            "share_of_rows": len(part) / len(y),
            "fraud": int(part.sum()),
            "precision": part.mean() if len(part) else np.nan,
            "share_of_fraud": part.sum() / y.sum(),
        })
    return pd.DataFrame(rows).set_index("tier")


def flat_range(curve, within=0.01):
    """Lowest and highest threshold whose cost is within `within` (1%) of the minimum.

    Shows how precise the optimum really is: a wide range means the exact
    threshold matters little.
    """
    best = curve["cost"].min()
    near = curve[(curve["cost"] <= best * (1 + within)) & np.isfinite(curve["threshold"])]
    return float(near["threshold"].min()), float(near["threshold"].max())


def pick_tiers(y_true, score, block=BLOCK_THRESHOLD,
               hold_cost=FALSE_FLAG_COST, confirm_cost=CONFIRM_FALSE_FLAG_COST):
    """Lowest score of each tier: {"confirm": c, "hold": h, "block": b}.

    hold = lowest-cost threshold with false flag cost hold_cost;
    confirm = the same with the cheaper confirm_cost; block = fixed.
    Refuses tiers that are not strictly increasing (confirm < hold < block).
    """
    hold = float(min_cost_threshold(cost_curve(y_true, score, false_flag_cost=hold_cost))["threshold"])
    confirm = float(min_cost_threshold(cost_curve(y_true, score, false_flag_cost=confirm_cost))["threshold"])
    tiers = {"confirm": confirm, "hold": hold, "block": float(block)}
    if not confirm < hold < block:
        raise ValueError(f"tiers must satisfy confirm < hold < block, got {tiers}")
    return tiers


def model_sha(model_path):
    """Fingerprint of a model file: same as fraud_api.scoring.ModelA.sha."""
    return hashlib.sha256(Path(model_path).read_bytes()).hexdigest()[:12]


def thresholds_record(y_true, score, tiers, sha):
    """Everything thresholds.json stores: tiers, the costs behind them, and the
    validation numbers that justify them (headline = everything stopped, i.e.
    score >= hold, which includes block)."""
    y, s = _check(y_true, score)
    hold_curve = cost_curve(y, s)
    table = tier_table(y, s, tiers)
    return {
        "model_sha": sha,
        "tiers": tiers,
        "rule": "a score exactly on a tier's lowest score belongs to that tier",
        "costs": {"missed_fraud": MISS_COST, "false_flag_hold": FALSE_FLAG_COST,
                  "false_flag_confirm": CONFIRM_FALSE_FLAG_COST,
                  "block": "fixed at 0.5 by choice, not by cost"},
        "computed_on": "validation split only (time split 70/15/15); test split untouched",
        "computed": date.today().isoformat(),
        "validation_rows": int(len(y)),
        "validation_fraud_rate": float(y.mean()),
        "headline_at_hold": at_threshold(y, s, tiers["hold"]),
        "hold_flat_range_within_1pct": flat_range(hold_curve),
        "tier_table": {name: {k: (None if isinstance(v, float) and not np.isfinite(v) else
                                  (int(v) if k in ("rows", "fraud") else float(v)))
                              for k, v in row.items()}
                       for name, row in table.iterrows()},
    }


def save_thresholds(record, out_dir):
    path = Path(out_dir) / THRESHOLDS_FILE
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def load_thresholds(out_dir, expected_sha=None):
    """Read thresholds.json and check it. Returns the record.

    Refuses: missing or extra tiers, tiers not strictly increasing, and (if
    expected_sha is given) thresholds computed for a different model file.
    """
    record = json.loads((Path(out_dir) / THRESHOLDS_FILE).read_text(encoding="utf-8"))
    tiers = record["tiers"]
    if list(tiers) != ["confirm", "hold", "block"]:
        raise ValueError(f"thresholds.json tiers must be confirm, hold, block; got {list(tiers)}")
    values = [tiers["confirm"], tiers["hold"], tiers["block"]]
    if not all(isinstance(v, (int, float)) and 0 < v < 1 for v in values) or not values[0] < values[1] < values[2]:
        raise ValueError(f"thresholds.json tiers must be in (0, 1) and confirm < hold < block; got {tiers}")
    if expected_sha is not None and record.get("model_sha") != expected_sha:
        raise ValueError(f"thresholds.json is for model {record.get('model_sha')}, not {expected_sha}")
    return record
