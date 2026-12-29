"""Where the demo website keeps its logs (step 12.5): logs/web/, never the real logs/.

Run locally, the website would otherwise write its orders into the same files as the
terminal demo and scripts/chat.py, and the reviewer's Reset would delete them. Online
the folder is on Streamlit's server and is wiped when the website restarts.
"""

import os
from pathlib import Path

WEB_LOGS = Path(__file__).resolve().parents[1] / "logs" / "web"
LOG_FILES = {"PURCHASE_LOG_PATH": "purchases.jsonl", "TOOL_LOG_PATH": "tool_calls.jsonl",
             "CHECK_LOG_PATH": "fraud_checks.jsonl", "REVIEW_LOG_PATH": "reviews.jsonl",
             "WATCH_LOG_PATH": "watchlist.jsonl", "GEMINI_LOG_PATH": "gemini_calls.jsonl"}


def use_web_logs() -> None:
    """Point the 5 log files at logs/web/. A path already set (the tests) is kept."""
    for name, file in LOG_FILES.items():
        os.environ.setdefault(name, str(WEB_LOGS / file))
