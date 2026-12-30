"""Run the live demo (step 11.5) on its own logs, so the real logs are never touched.

    uv run python scripts/demo.py reset                 empty logs/demo_live/ (only that folder)
    uv run python scripts/demo.py chat --buyer alice    the real agent (scripts/chat.py)
    uv run python scripts/demo.py chat --buyer bob --api-down
                                                        same, but the fraud API is unreachable
                                                        (this terminal only): fail-closed
    uv run python scripts/demo.py dashboard             the reviewer dashboard on the demo logs
    uv run python scripts/demo.py summary               what happened, one line per fraud check

The presenter's steps are kept outside the repo (notes/, git-ignored). Every command here points the 5 log files
(purchases, tool calls, fraud checks, reviews, watchlist) at logs/demo_live/ (git-ignored)
through the same environment variables the tests use. Keys still come from
agent_payments/.env; --api-down only replaces FRAUD_API_URL for that one run, the .env
file is not changed.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "logs" / "demo_live"
LOG_FILES = {
    "PURCHASE_LOG_PATH": "purchases.jsonl",
    "TOOL_LOG_PATH": "tool_calls.jsonl",
    "CHECK_LOG_PATH": "fraud_checks.jsonl",
    "REVIEW_LOG_PATH": "reviews.jsonl",
    "WATCH_LOG_PATH": "watchlist.jsonl",
}
# Nothing listens on port 9 here, so the connection is refused at once (no 90 s wait).
DEAD_API = "http://127.0.0.1:9"


def demo_env(api_down: bool = False) -> dict:
    """The environment changes for a demo command (log paths, and the dead API if asked)."""
    env = {name: str(DEMO / file) for name, file in LOG_FILES.items()}
    if api_down:
        env["FRAUD_API_URL"] = DEAD_API
    return env


def reset() -> None:
    """Delete logs/demo_live/ and nothing else, then make it again, empty."""
    if DEMO.exists():
        shutil.rmtree(DEMO)
    DEMO.mkdir(parents=True)
    print(f"Demo logs emptied: {DEMO}")


def run(args: list[str], api_down: bool = False) -> int:
    DEMO.mkdir(parents=True, exist_ok=True)
    try:
        return subprocess.call(args, cwd=ROOT, env={**os.environ, **demo_env(api_down)})
    except KeyboardInterrupt:
        return 0


def _rows(name: str) -> list[dict]:
    path = DEMO / LOG_FILES[name]
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summary() -> list[str]:
    """One line per fraud check: time, buyer, cart, score, action, paid or not, review."""
    paid = {(r["buyer_id"], r["checkout_id"]) for r in _rows("PURCHASE_LOG_PATH")
            if r["event"] == "completed"}
    lines = []
    for c in _rows("CHECK_LOG_PATH"):
        cart = ", ".join(f"{i['quantity']} x {i['product']}" for i in c.get("items") or [])
        if c["fraud_check"] == "done":
            result = f"score {c['score']:.3f} -> {c['action']}"
            if c.get("approval_ref"):
                result += f" (approval {c['approval_ref']}, was {c.get('action_before_review')})"
        else:
            result = f"NOT SCORED: {c.get('problem')}"
        review = f", review {c['review_ref']}" if c.get("review_ref") else ""
        money = f"${c['amount'] / 100:,.2f}" if c.get("amount") else "?"
        state = "paid" if (c["buyer_id"], c["checkout_id"]) in paid else "not paid"
        lines.append(f"{c['ts'][11:19]}  {c['buyer_id']:<6} {cart} ({money}): {result}, "
                     f"{state}{review}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the live demo on logs/demo_live/.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("reset", help="empty logs/demo_live/")
    chat = sub.add_parser("chat", help="chat with the real agent on the demo logs")
    chat.add_argument("--buyer", default="alice")
    chat.add_argument("--api-down", action="store_true",
                      help="point FRAUD_API_URL at a dead address for this run only")
    sub.add_parser("dashboard", help="the reviewer dashboard on the demo logs")
    sub.add_parser("summary", help="one line per fraud check in the demo logs")
    args = parser.parse_args()

    if args.command == "reset":
        reset()
        return 0
    if args.command == "chat":
        if args.api_down:
            print(f"(fraud API set to {DEAD_API} for this chat only: nothing answers there)")
        return run([sys.executable, str(ROOT / "scripts" / "chat.py"), "--buyer", args.buyer],
                   api_down=args.api_down)
    if args.command == "dashboard":
        print("Dashboard on the demo logs: http://localhost:8501 (Ctrl+C to stop)")
        return run([sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard" / "app.py"),
                    "--server.address", "localhost"])
    lines = summary()
    print("\n".join(lines) if lines else f"No fraud checks yet in {DEMO}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
