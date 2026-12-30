"""Open the reviewer dashboard on 20 made-up checkouts, to look at it (step 10.4).

    uv run python scripts/dashboard_demo.py          (then open http://localhost:8501)

Writes the demo logs to logs/demo/ (git-ignored), starting fresh each time, and points
the dashboard there. The real logs are never touched. Made-up orders for the screen only:
never used for training or results. Ctrl+C stops it.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "logs" / "demo"
HARBOR, LANTERN = "http://localhost:8081", "http://localhost:8082"
NORMAL = dict(amount=50.0, count_1h=0, count_24h=1, secs_since_prev=20000.0,
              mean_prev_amount=55.0, card_network="visa", card_type="debit",
              email_domain="gmail.com")
ODD = dict(amount=3000.0, count_1h=6, count_24h=12, secs_since_prev=30.0,
           mean_prev_amount=20.0, card_network="discover", card_type="credit",
           email_domain="protonmail.com")
ODD_FIRST = dict(amount=4000.0, count_1h=0, count_24h=0, secs_since_prev=None,
                 mean_prev_amount=None, card_network="american express", card_type="credit",
                 email_domain="protonmail.com")
HEADPHONES = [{"variant_id": "headphones", "product": "Wireless Headphones", "quantity": 1}]
LAPTOP = [{"variant_id": "laptop_8_256", "product": "Laptop 8GB/256GB", "quantity": 1}]
CASES = [{"variant_id": "phone_case_clear", "product": "Phone Case (clear)", "quantity": 11}]
REASON = {"text": "This buyer made 6 checkouts in the last hour.", "kind": "count_1h", "push": 0.9}


def use_demo_logs() -> dict:
    if DEMO.exists():
        shutil.rmtree(DEMO)
    DEMO.mkdir(parents=True)
    env = {"PURCHASE_LOG_PATH": "purchases.jsonl", "TOOL_LOG_PATH": "tool_calls.jsonl",
           "REVIEW_LOG_PATH": "reviews.jsonl", "CHECK_LOG_PATH": "fraud_checks.jsonl",
           "WATCH_LOG_PATH": "watchlist.jsonl"}
    env = {k: str(DEMO / v) for k, v in env.items()}
    os.environ.update(env)
    return env


def seed() -> None:
    sys.path.insert(0, str(ROOT))
    from agent_payments import check_log, review_log, store_log

    clock = {"t": store_log._now() - 2 * 86_400}           # two days ago, one order a minute
    store_log._now = lambda: clock["t"]

    def checkout(n, action, items, fields, *, buyer="alice", store=HARBOR, paid=False,
                 outcome="done", rules=(), score=0.02, model=None):
        clock["t"] += 3600 if n else 0
        if n == 12:
            clock["t"] += 86_400                               # second day
        amount = int(fields["amount"] * 100)
        model = model or action
        ref = None
        if action in ("hold", "block"):
            ref = review_log.open_review(buyer_id=buyer, merchant_url=store,
                                         checkout_id=f"chk_demo_{n}", items=items,
                                         amount=amount, score=score, api_action=model,
                                         rule_hits=list(rules), action=action,
                                         model_reasons=[REASON])["ref"]
        done = outcome == "done"
        check_log.record(buyer_id=buyer, merchant_url=store, checkout_id=f"chk_demo_{n}",
                         fraud_check=outcome, items=items, amount=amount,
                         score=score if done else None, model_action=model if done else None,
                         rule_hits=list(rules), action=action if done else None,
                         reasons=["This buyer made several checkouts in the last hour."]
                         if action in ("hold", "block") else [],
                         model_reasons=[REASON] if action != "allow" else [], review_ref=ref,
                         fields=fields, problem=None if done else "fraud API did not answer")
        if paid:
            store_log.record("completed", buyer_id=buyer, merchant_url=store,
                             checkout_id=f"chk_demo_{n}", items=items, amount=amount)
        return ref

    for n in range(6):
        checkout(n, "allow", HEADPHONES, NORMAL, paid=True, buyer=("alice", "bob", "user")[n % 3])
    checkout(6, "allow", LAPTOP, ODD, buyer="bot", paid=True)
    checkout(7, "allow", LAPTOP, ODD, buyer="bot", paid=True)
    checkout(8, "confirm", HEADPHONES, NORMAL, paid=True, score=0.06)
    checkout(9, "confirm", HEADPHONES, NORMAL, paid=False, score=0.07)
    checkout(10, "hold", LAPTOP, ODD, buyer="bot", score=0.21)
    rejected = checkout(11, "hold", LAPTOP, ODD, buyer="bot", score=0.31)
    for n in range(12, 16):
        checkout(n, "allow", HEADPHONES, NORMAL, paid=True, store=LANTERN)
    checkout(16, "allow", LAPTOP, ODD_FIRST, buyer="newbie", paid=True)
    checkout(17, "hold", CASES, NORMAL, buyer="bob", score=0.03, model="allow",
             rules=[{"rule": "large_quantity", "action": "confirm",
                     "reason": "11 of one item (more than 10 asks the buyer)."}])
    blocked = checkout(18, "block", LAPTOP, ODD, buyer="bot", score=0.62)
    checkout(19, None, HEADPHONES, NORMAL, outcome="unavailable")
    review_log.decide(rejected, "rejected", "same card, many laptops")
    review_log.appeal(blocked, "bot")


def main() -> int:
    env = use_demo_logs()
    seed()
    print(f"Demo logs in {DEMO} (20 made-up checkouts). Real logs untouched.")
    print("Open http://localhost:8501 - Ctrl+C to stop.")
    try:
        return subprocess.call([sys.executable, "-m", "streamlit", "run",
                                str(ROOT / "dashboard" / "app.py"),
                                "--server.address", "localhost"],
                               cwd=ROOT, env={**os.environ, **env})
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
