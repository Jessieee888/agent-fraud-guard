"""One way to score any model (step 3.4). Every model in step 3 is judged with this.

Metrics (agreed in docs/plan.md, all on validation in step 3):
- pr_auc: average precision. The random baseline is the fraud rate of the rows
  evaluated (base_rate), so pr_auc is always reported next to it.
- recall_at_p50: the largest recall whose precision is still at least 0.5.
- pr_auc_clean: pr_auc on rows with a clean card ID (closest to the agent).
- band table: rows sorted by score, cut into top 1%, 1-3.5%, 3.5-10% and the rest.

Cost and decision thresholds are not here: they belong to step 6.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

BANDS = [("top 1%", 0.0, 0.01), ("1-3.5%", 0.01, 0.035),
         ("3.5-10%", 0.035, 0.10), ("rest", 0.10, 1.0)]


def _check(y_true, score):
    y = np.asarray(y_true)
    s = np.asarray(score, dtype="float64")
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError("y_true and score must be 1-D and the same length")
    if np.isnan(s).any():
        raise ValueError("score must not contain missing values")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1")
    if y.sum() == 0:
        raise ValueError("y_true has no fraud rows: PR-AUC is undefined")
    return y.astype("int64"), s


def recall_at_precision(y_true, score, min_precision=0.5):
    """Largest recall among thresholds whose precision is at least min_precision.

    Returns 0.0 if no threshold reaches that precision.
    """
    y, s = _check(y_true, score)
    precision, recall, _ = precision_recall_curve(y, s)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def band_table(y_true, score):
    """Rows, fraud, precision and share of all fraud per score band.

    Rows are sorted by score, highest first. Ties are kept in input order
    (stable sort), and bands are cut by row position: rows with equal scores
    on a band edge may fall on either side.
    """
    y, s = _check(y_true, score)
    n = len(y)
    order = np.argsort(-s, kind="stable")
    y_sorted = y[order]
    total_fraud = y.sum()

    rows = []
    for name, lo, hi in BANDS:
        a, b = int(round(n * lo)), int(round(n * hi))
        part = y_sorted[a:b]
        rows.append({
            "band": name,
            "rows": len(part),
            "fraud": int(part.sum()),
            "precision": part.mean() if len(part) else np.nan,
            "share_of_fraud": part.sum() / total_fraud,
            "min_score": s[order][b - 1] if b > a else np.nan,
        })
    return pd.DataFrame(rows).set_index("band")


def evaluate(y_true, score, clean_id=None):
    """All step 3 metrics for one model on one split.

    Returns a dict: pr_auc, base_rate, lift (pr_auc / base_rate), recall_at_p50,
    pr_auc_clean, base_rate_clean (both NaN if clean_id is None or clean rows have
    no fraud), and bands (a DataFrame from band_table).
    """
    y, s = _check(y_true, score)
    pr_auc = average_precision_score(y, s)
    base_rate = y.mean()

    pr_auc_clean = base_rate_clean = np.nan
    if clean_id is not None:
        clean = np.asarray(clean_id, dtype=bool)
        if clean.shape != y.shape:
            raise ValueError("clean_id must be the same length as y_true")
        if y[clean].sum() > 0:
            pr_auc_clean = average_precision_score(y[clean], s[clean])
            base_rate_clean = y[clean].mean()

    return {
        "pr_auc": float(pr_auc),
        "base_rate": float(base_rate),
        "lift": float(pr_auc / base_rate),
        "recall_at_p50": recall_at_precision(y, s, 0.5),
        "pr_auc_clean": float(pr_auc_clean),
        "base_rate_clean": float(base_rate_clean),
        "bands": band_table(y, s),
    }


FLAG_RATES = (0.01, 0.035, 0.10)


def at_flag_rates(y_true, score, rates=FLAG_RATES):
    """Precision and recall if we flag the top share of rows by score (step 3.9).

    For each rate (e.g. 0.01 = top 1%): flagged rows, fraud among them,
    precision (fraud / flagged) and recall (fraud / all fraud), plus the lowest
    score that is still flagged. Unlike band_table, each row counts everything
    above the cut (the whole top 3.5%, not 1-3.5%). Rows are sorted by score,
    highest first, ties kept in input order, cut by row position, as in band_table.
    """
    y, s = _check(y_true, score)
    n = len(y)
    order = np.argsort(-s, kind="stable")
    y_sorted, s_sorted = y[order], s[order]
    total_fraud = y.sum()

    rows = []
    for rate in rates:
        if not 0 < rate <= 1:
            raise ValueError("each rate must be above 0 and at most 1")
        k = max(int(round(n * rate)), 1)
        fraud = int(y_sorted[:k].sum())
        rows.append({
            "flag top": f"{rate:.1%}".replace(".0%", "%"),
            "flagged": k,
            "fraud": fraud,
            "precision": fraud / k,
            "recall": fraud / total_fraud,
            "min_score": s_sorted[k - 1],
        })
    return pd.DataFrame(rows).set_index("flag top")

