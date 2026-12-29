"""Review news for a website buyer (step 12.3), read straight from the review log (no Gemini).

Same rules as the agent's get_review_updates tool:
- approved: shown while it can still be used (once, at that store, before it expires);
- rejected: shown once, then marked notified, so neither the page nor the agent repeats it;
- waiting: held or appealed orders a reviewer has not decided yet;
- blocked: blocked orders not appealed yet (the page offers an Appeal button; the agent's
  tool does not list them, it only appeals when the buyer asks).
The buyer never sees the reviewer's note or the risk score.
"""

from agent_payments import review_log, store_log
from agent_payments.tools import _review_summary


def updates(buyer_id: str, now: float | None = None) -> dict:
    """{"approved", "rejected", "waiting", "blocked"}: lists of orders for this buyer.

    Rejections in the result are marked notified, so they appear here only once.
    A broken review log raises (the page then says the news cannot be read).
    """
    now = store_log._now() if now is None else now
    approved, rejected, waiting, blocked = [], [], [], []
    for review in review_log.for_buyer(buyer_id):
        current = review_log.status(review, now)
        summary = _review_summary(review)
        if current == "approved":
            approved.append({**summary, "expires_at": review_log.expires_at(review)})
        elif current == "rejected" and not review.get("notified_at"):
            rejected.append(summary)
        elif current in review_log.NEEDS_DECISION:
            waiting.append({**summary, "status": current})
        elif current == "blocked":
            blocked.append(summary)
    for item in rejected:
        review_log.mark_notified(item["review_ref"])
    return {"approved": approved, "rejected": rejected, "waiting": waiting, "blocked": blocked}


def items_text(summary: dict) -> str:
    return ", ".join(f"{i['quantity']} x {i['product']}" for i in summary["items"])

