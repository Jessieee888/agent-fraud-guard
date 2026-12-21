"""Combining Model A and Model B into one action (step 9.3).

Rule: B can only make an action stricter. When B's score is at or above its line
(and the checkout is in scope: every checkout, or first purchases only), an allow
or confirm becomes hold. Hold and block stay as they are; B never causes a block.

Cost of a final action (the 9.3 table, docs/decisions.md):
    fraud:      allow or confirm 1 (a fraudster answers yes to the question),
                hold or block 0 (a person stops it)
    real buyer: allow 0, confirm 0.05 (one extra question), hold or block 0.1

Actions are handled as numbers in ACTIONS order (0 allow ... 3 block), so whole
validation or test arrays are scored at once.
"""

import numpy as np

ACTIONS = ("allow", "confirm", "hold", "block")
ALLOW, CONFIRM, HOLD, BLOCK = range(4)
MISS_COST = 1.0
ASK_COST = 0.05
HOLD_COST = 0.1


def a_actions(score, tiers: dict) -> np.ndarray:
    """Model A's action per row from its tiers (a score on a line belongs to that tier)."""
    s = np.asarray(score, dtype=float)
    out = np.full(len(s), ALLOW)
    out[s >= tiers["confirm"]] = CONFIRM
    out[s >= tiers["hold"]] = HOLD
    out[s >= tiers["block"]] = BLOCK
    return out


def combine(a_action, b_score, b_line: float, scope=None) -> np.ndarray:
    """Final action: A's, raised to hold where B >= b_line in scope (default: every row)."""
    a = np.asarray(a_action)
    b = np.asarray(b_score, dtype=float)
    scope = np.ones(len(a), dtype=bool) if scope is None else np.asarray(scope, dtype=bool)
    raise_it = scope & (b >= b_line) & (a < HOLD)
    return np.where(raise_it, HOLD, a)


def cost(y, action) -> float:
    """Total cost of the final actions (see the module text)."""
    y = np.asarray(y).astype(bool)
    action = np.asarray(action)
    missed = y & (action <= CONFIRM)
    asked = ~y & (action == CONFIRM)
    held = ~y & (action >= HOLD)
    return float(missed.sum() * MISS_COST + asked.sum() * ASK_COST + held.sum() * HOLD_COST)


def best_line(y, a_action, b_score, scope=None) -> dict:
    """B's line with the lowest total cost on these rows (searched exactly, all lines).

    Only in-scope rows that A allows or confirms can change. Lowering the line one row at
    a time (most unusual first) changes the cost by: fraud -1 (now stopped), real buyer
    allowed +0.1, real buyer confirmed +0.05 (hold instead of a question). The best line
    is where the running sum is lowest; "no line" (B never fires, change 0) is allowed.
    Returns {"line", "change" (cost change vs A alone, <= 0), "raised"}.
    """
    y = np.asarray(y).astype(bool)
    a = np.asarray(a_action)
    b = np.asarray(b_score, dtype=float)
    scope = np.ones(len(a), dtype=bool) if scope is None else np.asarray(scope, dtype=bool)
    can = np.flatnonzero(scope & (a < HOLD))
    if len(can) == 0:
        return {"line": float("inf"), "change": 0.0, "raised": 0}
    order = can[np.argsort(-b[can], kind="stable")]
    delta = np.where(y[order], -MISS_COST,
                     np.where(a[order] == CONFIRM, HOLD_COST - ASK_COST, HOLD_COST))
    running = np.cumsum(delta)
    sorted_b = b[order]
    # A line can only sit between different scores: keep the last row of each tie group.
    last_of_tie = np.append(sorted_b[1:] != sorted_b[:-1], True)
    running = np.where(last_of_tie, running, np.inf)
    k = int(np.argmin(running))
    if running[k] >= 0:
        return {"line": float("inf"), "change": 0.0, "raised": 0}
    return {"line": float(sorted_b[k]), "change": float(running[k]), "raised": k + 1}
