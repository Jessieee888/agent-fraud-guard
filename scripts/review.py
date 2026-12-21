"""Review held and appealed orders (step 6.5). Run by a person, never by the agent.

    uv run python scripts/review.py list              # what needs a decision
    uv run python scripts/review.py list --all        # every review
    uv run python scripts/review.py show r_1a2b3c4d   # one review in full
    uv run python scripts/review.py approve r_1a2b3c4d --note "known customer"
    uv run python scripts/review.py reject  r_1a2b3c4d --note "card looks stolen"

Reads and appends to logs/reviews.jsonl (agent_payments/review_log.py). Holds can
be decided right away; a block only after the buyer appealed. An approval lets
the buyer re-order exactly the same items, quantities and total at the same store
once within 24 hours. The note stays internal: the buyer never sees it.
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_payments import review_log  # noqa: E402
from agent_payments.tools import STORE_NAMES  # noqa: E402


def _when(ts) -> str:
    if ts is None:
        return "-"
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _items(review: dict) -> str:
    return ", ".join(f"{i['quantity']} x {i['product']}" for i in review["items"])


def _line(review: dict) -> str:
    store = STORE_NAMES.get(review["merchant_url"], review["merchant_url"])
    return (f"{review['ref']}  {review_log.status(review):<9} {review['buyer_id']:<8} "
            f"${review['amount'] / 100:,.2f} at {store}: {_items(review)}")


def cmd_list(show_all: bool) -> int:
    reviews = review_log.all_reviews()
    if not show_all:
        reviews = [r for r in reviews if review_log.status(r) in review_log.NEEDS_DECISION]
    if not reviews:
        print("Nothing needs a decision." if not show_all else "No reviews yet.")
        return 0
    for review in reviews:
        print(_line(review))
    return 0


def cmd_show(ref: str) -> int:
    review = review_log.get(ref)
    if review is None:
        print(f"No review {ref}.")
        return 1
    print(_line(review))
    print(f"  opened     {_when(review['ts_epoch'])}  checkout {review['checkout_id']}")
    print(f"  action     {review['action']} (model said {review['api_action']}, "
          f"score {review['score']:.3f})")
    for hit in review["rule_hits"]:
        print(f"  rule       {hit['rule']} -> {hit['action']}: {hit['reason']}")
    for reason in review.get("model_reasons", []):
        print(f"  model      {reason['text']} ({reason['kind']}, push +{reason['push']:.2f})")
    if review.get("note"):
        print(f"  note       {review['note']}")
    end = review_log.expires_at(review)
    if end is not None:
        print(f"  approval   usable until {_when(end)}")
    for event, ts in review["history"]:
        print(f"  history    {_when(ts)}  {event}")
    return 0


def cmd_decide(ref: str, decision: str, note: str) -> int:
    try:
        review = review_log.decide(ref, decision, note)
    except review_log.ReviewRefused as e:
        print(f"Refused: {e}")
        return 1
    print(f"{ref} {decision}.")
    if decision == "approved":
        print(f"The buyer can re-order exactly this once until "
              f"{_when(review_log.expires_at(review))}: {_items(review)}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Review held and appealed orders.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_list = sub.add_parser("list", help="reviews that need a decision")
    p_list.add_argument("--all", action="store_true", help="every review")
    p_show = sub.add_parser("show", help="one review in full")
    p_show.add_argument("ref")
    for name in ("approve", "reject"):
        p = sub.add_parser(name, help=f"{name} a pending hold or an appealed block")
        p.add_argument("ref")
        p.add_argument("--note", default="", help="internal note (never shown to the buyer)")
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            return cmd_list(args.all)
        if args.command == "show":
            return cmd_show(args.ref)
        return cmd_decide(args.ref, "approved" if args.command == "approve" else "rejected",
                          args.note)
    except ValueError as e:      # a broken review log: say so, never guess
        print(f"Cannot read the review log: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
