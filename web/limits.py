"""Daily limits for the demo website (step 12.4), so visitors stay inside the free Gemini quota.

Gemini's free tier for flash-lite allows about 500 requests a day and 15 a minute; one
agent turn (a message, or the answer to a payment question) uses about 2 to 10. Limits
per UTC day, the same for every visitor:

    daily_messages        messages to the agent, all buyers together      default 40
    buyer_daily_messages  messages to the agent, per buyer                default 15
    daily_purchases       paid orders, all buyers together                default 15
    max_chars             longest message                                 default 500

Answers to payment questions are counted too, but never refused: a buyer must always be
able to say no to a payment. Approve is refused once the purchase limit is reached.

The defaults can be changed in Streamlit Secrets without code:

    [limits]
    daily_messages = 40

Counts are kept in the app's memory (messages) and read from the purchase log (paid
orders), so a restart of the website starts the day's counts again. Enough for an
invite-only demo; a real shop would keep them in a database.
"""

import json
import threading
import time
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone

from agent_payments import store_log

RESET_TEXT = "The limits reset at 00:00 UTC."


@dataclass(frozen=True)
class Limits:
    daily_messages: int = 40
    buyer_daily_messages: int = 15
    daily_purchases: int = 15
    max_chars: int = 500


def load_limits(secrets) -> Limits:
    """Limits from the [limits] table in Secrets; missing ones keep their default.

    A value that is not a whole number of at least 1 raises ValueError.
    """
    try:
        table = dict(secrets.get("limits", {}) or {})
    except (AttributeError, TypeError):
        table = {}
    known = {f.name for f in fields(Limits)}
    unknown = set(table) - known
    if unknown:
        raise ValueError(f"unknown [limits] settings: {', '.join(sorted(unknown))}")
    values = {}
    for name, value in table.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"[limits] {name} must be a whole number of at least 1")
        values[name] = value
    return Limits(**values)


def day_of(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def purchases_today(now: float | None = None) -> int:
    """Paid orders today (UTC), all buyers, from the purchase log. A broken log raises."""
    now = store_log._now() if now is None else now
    today = day_of(now)
    path = store_log.log_path()
    if not path.exists():
        return 0
    count = 0
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as e:
                raise ValueError(f"{path.name} line {number} is not valid JSON") from e
            if row.get("event") == "completed" and day_of(row["ts_epoch"]) == today:
                count += 1
    return count


@dataclass
class Usage:
    """Messages to the agent today, for the whole site and per buyer. Thread-safe.

    clock is for tests.
    """
    clock: callable = time.time
    day: str = ""
    site: int = 0
    buyers: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _roll(self) -> None:
        today = day_of(self.clock())
        if today != self.day:
            self.day, self.site, self.buyers = today, 0, {}

    def _refusal(self, buyer_id: str, limits: Limits) -> str | None:
        """Why a new message is refused now (the caller holds the lock), or None."""
        if self.site >= limits.daily_messages:
            return (f"The website reached today's limit of {limits.daily_messages} messages "
                    f"for all visitors (to stay inside the free Gemini quota). {RESET_TEXT}")
        if self.buyers.get(buyer_id, 0) >= limits.buyer_daily_messages:
            return (f"You reached today's limit of {limits.buyer_daily_messages} messages. "
                    f"{RESET_TEXT}")
        return None

    def refusal(self, buyer_id: str, limits: Limits) -> str | None:
        """Why a new message would be refused now, or None if it may be sent."""
        with self._lock:
            self._roll()
            return self._refusal(buyer_id, limits)

    def take(self, buyer_id: str, limits: Limits, *, answer: bool = False) -> str | None:
        """Count one agent turn, or return why it is refused (then nothing is counted).

        answer=True (a payment question's yes or no) is always counted and never refused.
        """
        with self._lock:
            self._roll()
            refusal = None if answer else self._refusal(buyer_id, limits)
            if refusal is None:
                self.site += 1
                self.buyers[buyer_id] = self.buyers.get(buyer_id, 0) + 1
            return refusal

    def left(self, buyer_id: str, limits: Limits) -> dict:
        """Messages left today: {"buyer": n, "site": n}."""
        with self._lock:
            self._roll()
            return {"buyer": max(0, limits.buyer_daily_messages - self.buyers.get(buyer_id, 0)),
                    "site": max(0, limits.daily_messages - self.site)}


def purchase_refusal(limits: Limits, now: float | None = None) -> str | None:
    """Why Approve is refused now (the day's paid orders reached the limit), or None."""
    if purchases_today(now) >= limits.daily_purchases:
        return (f"The website reached today's limit of {limits.daily_purchases} paid orders. "
                f"You can still reject this payment. {RESET_TEXT}")
    return None


def message_refusal(text: str, limits: Limits) -> str | None:
    """Why this message is refused before it reaches the agent, or None."""
    if len(text) > limits.max_chars:
        return f"Messages can be at most {limits.max_chars} characters."
    return None
