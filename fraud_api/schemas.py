"""Request and response format of the fraud API (step 4).

The agent sends 8 fields. The API computes the other 3 model features itself
(log_amount, amount_ratio, is_new_card), so they can never disagree with the
fields they come from.

Every rule here mirrors how the features are built in training
(training/features.py). A request that breaks a rule is refused with 422, and
the agent then stops before payment (fail-closed).
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_AMOUNT = 100_000   # training maximum is about 32,000; above this is refused
MAX_COUNT = 10_000
MAX_TEXT = 100
HOUR, DAY = 3600, 86400


class Checkout(BaseModel):
    """One checkout, described by the buyer's history and profile.

    All 8 fields are required; send null for an empty value. A first purchase
    (no history) has secs_since_prev and mean_prev_amount null and both counts 0.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    amount: float = Field(gt=0, le=MAX_AMOUNT, allow_inf_nan=False)
    count_1h: int = Field(ge=0, le=MAX_COUNT)
    count_24h: int = Field(ge=0, le=MAX_COUNT)
    secs_since_prev: float | None = Field(gt=0, allow_inf_nan=False)
    mean_prev_amount: float | None = Field(gt=0, allow_inf_nan=False)
    card_network: str | None = Field(max_length=MAX_TEXT)
    card_type: str | None = Field(max_length=MAX_TEXT)
    email_domain: str | None = Field(max_length=MAX_TEXT)

    @field_validator("card_network", "card_type", "email_domain")
    @classmethod
    def clean_text(cls, value):
        """Trim and lowercase, as the training values are. Empty text -> null ("missing")."""
        if value is None:
            return None
        value = value.strip().lower()
        return value or None

    @model_validator(mode="after")
    def history_is_consistent(self):
        """The history fields must describe one possible purchase history.

        In training, the window counts include every earlier purchase within
        1 h / 24 h, and secs_since_prev is the gap to the latest one. So the
        latest purchase is inside a window exactly when that count is above 0.
        """
        new_card = self.secs_since_prev is None
        if new_card != (self.mean_prev_amount is None):
            raise ValueError("secs_since_prev and mean_prev_amount must both be null (first purchase) or both be set")
        if self.count_24h < self.count_1h:
            raise ValueError("count_24h cannot be smaller than count_1h")
        if new_card:
            if self.count_1h or self.count_24h:
                raise ValueError("a first purchase must have count_1h = count_24h = 0")
        else:
            if (self.count_1h > 0) != (self.secs_since_prev <= HOUR):
                raise ValueError("count_1h must be above 0 exactly when the previous purchase was within 1 hour")
            if (self.count_24h > 0) != (self.secs_since_prev <= DAY):
                raise ValueError("count_24h must be above 0 exactly when the previous purchase was within 24 hours")
        return self


class Reason(BaseModel):
    """One feature that pushed this score up (step 8, SHAP; see training/explain.py).

    push is on the model's raw output (log-odds), for logs and reviewers, not buyers.
    kind "profile" = card network, card type or email domain; "behavior" = the rest.
    """

    feature: str
    value: bool | int | float | str | None
    push: float
    kind: Literal["behavior", "profile"]
    text: str


class Score(BaseModel):
    """Model A's risk score (0 to 1, higher = riskier), the action it leads to (step 6.2)
    and up to 3 reasons that pushed it up (step 8). Reasons never change score or action.
    """

    score: float
    action: Literal["allow", "confirm", "hold", "block"]   # fraud_api.decision.ACTIONS
    model: str
    model_sha: str        # first 12 characters of the SHA-256 of model_a.txt
    thresholds_sha: str   # the same for thresholds.json
    reasons: list[Reason] = []   # biggest push first; empty when nothing pushed up much
