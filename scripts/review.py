"""Review held and appealed orders (step 6.5). Run by a person, never by the agent.

    uv run python scripts/review.py list              # what needs a decision
    uv run python scripts/review.py list --all        # every review
    uv run python scripts/review.py show r_1a2b3c4d   # one review in full
    uv run python scripts/review.py approve r_1a2b3c4d --note "known customer"
    uv run python scripts/review.py reject  r_1a2b3c4d --note "card looks stolen"

    uv run python scripts/review.py watch list                  # Model B watchlist (step 10.3)
    uv run python scripts/review.py watch show w_1a2b3c4d
    uv run python scripts/review.py watch mark w_1a2b3c4d w_5e6f7a8b fraud --note "same bot"
    uv run python scripts/review.py watch mark w_1a2b3c4d fine

Reads and appends to logs/reviews.jsonl (agent_payments/review_log.py). Holds can
be decided right away; a block only after the buyer appealed. An approval lets
the buyer re-order exactly the same items, quantities and total at the same store
once within 24 hours. The note stays internal: the buyer never sees it.

The watchlist (agent_payments/watchlist.py) lists paid orders that Model A allowed or
confirmed and Model B finds unusual (at or above its top-3.5% line), grouped by buyer.
A verdict there is recorded only: the order is already paid.
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_payments import review_log, watchlist  # noqa: E402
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


def _watch_line(order: dict) -> str:
    store = STORE_NAMES.get(order["merchant_url"], order["merchant_url"])
    verdict = order["verdict"] or "unmarked"
    return (f"{order['ref']}  {verdict:<9} B top {watchlist.percent(order['b_share']):<11}"
            f"A {order['action']:<8}${order['amount'] / 100:,.2f} at {store}: {_items(order)}")


def cmd_watch_list(show_all: bool) -> int:
    orders = watchlist.watchlist()
    if not show_all:
        orders = [o for o in orders if o["verdict"] is None]
    if not orders:
        print("Nothing on the watchlist." if show_all else "Nothing on the watchlist to mark.")
        return 0
    by_buyer: dict[str, list] = {}
    for order in orders:
        by_buyer.setdefault(order["buyer_id"], []).append(order)
    for buyer, group in by_buyer.items():
        print(f"{buyer} ({len(group)} order{'s' if len(group) != 1 else ''})")
        for order in group:
            print(f"  {_watch_line(order)}")
            print(f"      {order['reasons'][0]['text']}")
    return 0


def cmd_watch_show(ref: str) -> int:
    order = next((o for o in watchlist.watchlist() if o["ref"] == ref), None)
    if order is None:
        print(f"No order {ref} on the watchlist.")
        return 1
    print(f"{_watch_line(order)}  (buyer {order['buyer_id']})")
    print(f"  checked    {_when(order['ts_epoch'])}  checkout {order['checkout_id']}")
    print(f"  Model A    {order['action']} (score {order['a_score']:.3f})")
    print(f"  Model B    score {order['b_score']:.3f}: {watchlist.percent(order['b_share'])}"
          f" of training orders scored this high or higher (line {watchlist.reference()['line']:.3f})")
    print("  B reasons (furthest from normal first; a description, not how the forest decided):")
    for reason in order["reasons"]:
        print(f"    {reason['text']}")
    if order["verdict"]:
        print(f"  verdict    {order['verdict']} at {_when(order['marked_at'])}"
              + (f": {order['note']}" if order["note"] else ""))
    return 0


def cmd_watch_mark(refs: list[str], verdict: str, note: str) -> int:
    try:
        marked = watchlist.mark(refs, verdict, note)
    except watchlist.WatchRefused as e:
        print(f"Refused: {e}")
        return 1
    print(f"Marked {verdict}: {', '.join(marked)}. Recorded only (the orders are already paid).")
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
    p_watch = sub.add_parser("watch", help="Model B watchlist of paid orders")
    watch = p_watch.add_subparsers(dest="watch_command", required=True)
    w_list = watch.add_parser("list", help="watchlist orders not marked yet")
    w_list.add_argument("--all", action="store_true", help="marked ones too")
    w_show = watch.add_parser("show", help="one watchlist order in full")
    w_show.add_argument("ref")
    w_mark = watch.add_parser("mark", help="mark one or more orders fraud or fine")
    w_mark.add_argument("refs", nargs="+", metavar="ref")
    w_mark.add_argument("verdict", choices=watchlist.VERDICTS)
    w_mark.add_argument("--note", default="", help="internal note")
    args = parser.parse_args(argv)
    try:
        if args.command == "watch":
            if args.watch_command == "list":
                return cmd_watch_list(args.all)
            if args.watch_command == "show":
                return cmd_watch_show(args.ref)
            return cmd_watch_mark(args.refs, args.verdict, args.note)
        if args.command == "list":
            return cmd_list(args.all)
        if args.command == "show":
            return cmd_show(args.ref)
        return cmd_decide(args.ref, "approved" if args.command == "approve" else "rejected",
                          args.note)
    except ValueError as e:      # a broken review log: say so, never guess
        print(f"Cannot read the logs: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
