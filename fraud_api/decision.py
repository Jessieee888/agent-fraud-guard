"""Turn a Model A score into an action (step 6.2).

Plain Python only (no numpy, pandas or scikit-learn), so the same code runs on
Render, in the agent and in the training notebooks.

Actions, softest to strictest:
    allow    pay as normal (the user still approves the payment)
    confirm  ask the user one extra question first
    hold     do not pay; a reviewer looks at it
    block    do not pay; the buyer can appeal

thresholds.json (fraud_api/artifacts/, made in notebook 05) gives the lowest
score of each tier: {"confirm": c, "hold": h, "block": b} with 0 < c < h < b < 1.
A score exactly on a tier's lowest score belongs to that tier.
"""

import hashlib
import json
import math
from pathlib import Path

ACTIONS = ("allow", "confirm", "hold", "block")
TIER_NAMES = ("confirm", "hold", "block")
THRESHOLDS_FILE = "thresholds.json"


def file_sha(path) -> str:
    """Fingerprint of a file: first 12 characters of its SHA-256 (same as the model's)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_tiers(tiers) -> dict:
    """Return the tiers as {"confirm": float, "hold": float, "block": float}, or raise.

    Refuses: missing, extra or reordered tiers, values that are not numbers in
    (0, 1), and tiers that are not strictly increasing.
    """
    if not isinstance(tiers, dict) or list(tiers) != list(TIER_NAMES):
        raise ValueError(f"tiers must be exactly {list(TIER_NAMES)} in that order, got {tiers!r}")
    values = [tiers[name] for name in TIER_NAMES]
    if not all(_is_number(v) and 0 < v < 1 for v in values):
        raise ValueError(f"every tier must be a number between 0 and 1, got {tiers!r}")
    if not values[0] < values[1] < values[2]:
        raise ValueError(f"tiers must satisfy confirm < hold < block, got {tiers!r}")
    return {name: float(v) for name, v in zip(TIER_NAMES, values)}


def load_tiers(folder, model_sha: str) -> dict:
    """Read thresholds.json from folder and check it belongs to this model.

    Raises if the file is missing, the tiers are invalid, or the thresholds
    were computed for a different model file (model_sha differs).
    """
    record = json.loads((Path(folder) / THRESHOLDS_FILE).read_text(encoding="utf-8"))
    if record.get("model_sha") != model_sha:
        raise ValueError(f"{THRESHOLDS_FILE} is for model {record.get('model_sha')!r}, not {model_sha!r}")
    return check_tiers(record.get("tiers"))


def model_action(score, tiers: dict) -> str:
    """The action for one score. A score exactly on a tier's lowest score gets that tier."""
    if not _is_number(score) or not 0 <= score <= 1:
        raise ValueError(f"score must be a number from 0 to 1, got {score!r}")
    for name in reversed(TIER_NAMES):          # block, hold, confirm
        if score >= tiers[name]:
            return name
    return "allow"


def strictest(actions) -> str:
    """The strictest of several actions (block > hold > confirm > allow)."""
    actions = list(actions)
    if not actions:
        raise ValueError("need at least one action")
    unknown = [a for a in actions if a not in ACTIONS]
    if unknown:
        raise ValueError(f"unknown action(s): {unknown}")
    return max(actions, key=ACTIONS.index)
