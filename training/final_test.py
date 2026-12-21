"""The one-time test evaluation (step 9.4).

Every model is frozen before the test split is touched: Model A, its tiers and
Model B are read from fraud_api/artifacts and must match the fingerprints in
FROZEN. The logistic baseline is refit on train rows (deterministic), the
distance baseline is learned from train rows, and B's line for the A+B variants
is picked on validation. Nothing here is tuned on the test split.

The same functions run first on validation (the dry run, which must reproduce
the saved validation numbers) and then once on test.

Bootstrap: rows are resampled with replacement (1,000 times, fixed seed) to show
how much each number could move with a different sample of checkouts. Rows of
one card are not independent and the split is by time, so these ranges are too
narrow if anything: read them as "at least this uncertain".
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from training import combine
from training.evaluate import at_flag_rates, evaluate

FROZEN = {"model_a.txt": "1bc8657b834a",
          "thresholds.json": "2414ab6c44f0",
          "model_b.joblib": "deb07737dc20"}
BOOTSTRAP_RUNS = 1000
BOOTSTRAP_SEED = 0


def file_sha(path) -> str:
    """First 12 characters of a file's SHA-256 (as fraud_api uses)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def check_frozen(artifacts, expected: dict = FROZEN) -> dict:
    """Fingerprint every frozen file; refuse to go on if any differs from expected."""
    found = {name: file_sha(Path(artifacts) / name) for name in expected}
    wrong = {n: (found[n], expected[n]) for n in expected if found[n] != expected[n]}
    if wrong:
        raise ValueError(f"frozen files changed (found, expected): {wrong}")
    return found


def score_summary(y, score, clean_id=None) -> dict:
    """Ranking numbers for one score: PR-AUC (with its random baseline), clean-ID
    PR-AUC, recall at precision 0.5, and precision/recall at the top 1/3.5/10%."""
    r = evaluate(y, score, clean_id=clean_id)
    top = at_flag_rates(y, score)
    return {
        "pr_auc": r["pr_auc"], "random": r["base_rate"], "lift": r["lift"],
        "pr_auc_clean_id": r["pr_auc_clean"], "random_clean_id": r["base_rate_clean"],
        "recall_at_precision_0.5": r["recall_at_p50"],
        "top": {label: {"flagged": int(row["flagged"]), "fraud": int(row["fraud"]),
                        "precision": float(row["precision"]), "recall": float(row["recall"])}
                for label, row in top.iterrows()},
    }


def action_summary(y, action) -> dict:
    """What a set of final actions does: rows per action, the "stopped" headline
    (hold or block) with its confusion matrix, and the 9.3 cost."""
    y = np.asarray(y).astype(bool)
    a = np.asarray(action)
    stopped = a >= combine.HOLD
    tp, fp = int((y & stopped).sum()), int((~y & stopped).sum())
    fn, tn = int((y & ~stopped).sum()), int((~y & ~stopped).sum())
    per_action = {}
    for code, name in enumerate(combine.ACTIONS):
        part = a == code
        per_action[name] = {"rows": int(part.sum()), "share_of_rows": float(part.mean()),
                            "fraud": int(y[part].sum()),
                            "precision": float(y[part].mean()) if part.any() else None,
                            "share_of_fraud": float(y[part].sum() / y.sum())}
    return {
        "stopped": {"flagged": tp + fp, "flag_rate": float(stopped.mean()),
                    "precision": tp / (tp + fp) if tp + fp else None,
                    "recall": tp / (tp + fn),
                    "confusion": {"fraud_stopped": tp, "real_buyers_stopped": fp,
                                  "fraud_let_through": fn, "real_buyers_let_through": tn}},
        "per_action": per_action,
        "cost": combine.cost(y, a),
    }


EXTRA_SHARES = (0.01, 0.02, 0.035)


def extra_flags(y, a_score, hold_line: float, pickers: dict, first, shares=EXTRA_SHARES) -> list:
    """The fair extra-flags test (step 9.2, repeated on test in 9.4).

    Every picker gets the same number of extra flags (share x all rows), taken only
    from the checkouts A lets through (A's score below its hold line), most suspicious
    first by the picker's own score. "A's next rows" means A's own score. Counts how
    much fraud each picker's extra flags catch, and how much of it is on first purchases.
    """
    y = np.asarray(y).astype(bool)
    first = np.asarray(first, dtype=bool)
    pool = np.flatnonzero(np.asarray(a_score, dtype=float) < hold_line)
    rows = []
    for share in shares:
        k = int(round(len(y) * share))
        for name, s in pickers.items():
            s = np.asarray(s, dtype=float)
            chosen = pool[np.argsort(-s[pool], kind="stable")[:k]]
            hit = y[chosen]
            rows.append({"extra_flags": f"+{share:.1%}", "k": k, "picked_by": name,
                         "fraud_caught": int(hit.sum()), "real_buyers_flagged": int((~hit).sum()),
                         "fraud_on_first_purchases": int((hit & first[chosen]).sum()),
                         "fraud_on_repeat_buyers": int((hit & ~first[chosen]).sum())})
    return rows


def _sorted_for_ap(score):
    """Row order (highest score first) and where each group of equal scores ends."""
    s = np.asarray(score, dtype=float)
    order = np.argsort(-s, kind="stable")
    ss = s[order]
    group_end = np.append(ss[1:] != ss[:-1], True)
    return order, group_end


def weighted_ap(y_sorted, w_sorted, group_end) -> float:
    """Average precision (as sklearn computes it, ties grouped) with row weights.

    Rows must already be sorted by score, highest first. A bootstrap sample is the
    same rows with weights = how often each was drawn, so every resample reuses
    one sort.
    """
    tp = np.cumsum(w_sorted * y_sorted)[group_end]
    fp = np.cumsum(w_sorted * (1 - y_sorted))[group_end]
    seen = tp + fp
    precision = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def _cost_parts(y, action):
    """Per-row cost of the final actions (sums to combine.cost)."""
    y = np.asarray(y).astype(bool)
    a = np.asarray(action)
    return (np.where(y & (a <= combine.CONFIRM), combine.MISS_COST, 0.0)
            + np.where(~y & (a == combine.CONFIRM), combine.ASK_COST, 0.0)
            + np.where(~y & (a >= combine.HOLD), combine.HOLD_COST, 0.0))


def bootstrap(y, scores: dict, actions: dict, base: str = "A",
              runs: int = BOOTSTRAP_RUNS, seed: int = BOOTSTRAP_SEED) -> dict:
    """95% ranges (2.5th to 97.5th percentile) over resamples of the rows.

    scores: name -> score array (PR-AUC each, and PR-AUC of scores[base] minus each other).
    actions: name -> final actions (stopped precision and recall, cost, and cost minus
    actions[base]). Every number in one resample uses the same drawn rows (paired).
    """
    y = np.asarray(y).astype("int64")
    n = len(y)
    rng = np.random.default_rng(seed)
    prepared = {name: _sorted_for_ap(s) for name, s in scores.items()}
    y_by = {name: y[order] for name, (order, _) in prepared.items()}
    row_cost = {name: _cost_parts(y, a) for name, a in actions.items()}
    stopped = {name: np.asarray(a) >= combine.HOLD for name, a in actions.items()}

    draws = {}
    for _ in range(runs):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        one = {}
        for name, (order, ends) in prepared.items():
            one[f"pr_auc {name}"] = weighted_ap(y_by[name], w[order], ends)
        for name in actions:
            caught = np.sum(w * y * stopped[name])
            flagged = np.sum(w * stopped[name])
            one[f"precision {name}"] = caught / flagged if flagged else np.nan
            one[f"recall {name}"] = caught / np.sum(w * y)
            one[f"cost {name}"] = float(np.sum(w * row_cost[name]))
        for name in scores:
            if name != base and base in scores:
                one[f"pr_auc {base} minus {name}"] = one[f"pr_auc {base}"] - one[f"pr_auc {name}"]
        for name in actions:
            if name != base and base in actions:
                one[f"cost {name} minus {base}"] = one[f"cost {name}"] - one[f"cost {base}"]
        for key, value in one.items():
            draws.setdefault(key, []).append(value)

    return {key: {"low": float(np.nanpercentile(v, 2.5)), "high": float(np.nanpercentile(v, 97.5))}
            for key, v in draws.items()}


def to_json(record: dict, path) -> Path:
    """Write a results record (NaN becomes null)."""
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (float, np.floating)):
            return None if not np.isfinite(x) else float(x)
        return x
    path = Path(path)
    path.write_text(json.dumps(clean(record), indent=2) + "\n", encoding="utf-8", newline="\n")
    return path
