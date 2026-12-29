"""Chat with the real agent in the terminal (step 5.7, part B).

    1. In one terminal, start the mock stores:
           uv run python -m agent_payments.merchants
    2. In another terminal:
           uv run python scripts/chat.py --buyer alice

Uses real Gemini (GOOGLE_API_KEY) and the real fraud API (FRAUD_API_URL,
FRAUD_API_KEY), all read from agent_payments/.env. Keys are never printed.
Each tool call is shown as it happens, and you approve or reject every
payment with y/n. Everything is also logged to logs/tool_calls.jsonl and
logs/purchases.jsonl. Type "quit" (or press Ctrl+C) to stop.
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIRM = "adk_request_confirmation"


def load_env(path: Path) -> None:
    """Load the .env BEFORE importing the agent: the model name and keys are read at import."""
    from dotenv import load_dotenv
    if path.exists():
        load_dotenv(path, override=False)
    else:
        print(f"(no {path.name} found at {path}; using the current environment only)")


def show_tool_result(name, response):
    from agent_payments.tool_log import summarize
    print(f"   [tool] {name} -> {summarize(response.get('result', response) if isinstance(response, dict) else response)}")


def approval_question(call) -> str:
    """The question complete_purchase asks (with the fraud warning, if any)."""
    hint = ((call.args or {}).get("toolConfirmation") or {}).get("hint")
    return hint or "Approve this payment?"


def answers_message(pending, answers):
    """One user message answering every open question (ADK re-runs each tool with its answer).

    pending: the open adk_request_confirmation calls, in order; answers: True/False each.
    """
    from google.genai import types
    return types.Content(role="user", parts=[
        types.Part(function_response=types.FunctionResponse(
            id=call.id, name=CONFIRM, response={"confirmed": answer}))
        for call, answer in zip(pending, answers, strict=True)])


async def chat(buyer: str) -> None:
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    from agent_payments import tools
    from agent_payments.agent import model_name, root_agent
    from agent_payments.buyer_profile import PROFILES

    if buyer not in PROFILES:
        print(f"Warning: '{buyer}' has no buyer profile, so every fraud check will refuse "
              f"(known buyers: {', '.join(sorted(PROFILES))}).")

    try:
        await tools.discover_stores()
    except Exception:
        sys.exit("Cannot reach the mock stores. Start them first in another terminal:\n"
                 "    uv run python -m agent_payments.merchants")

    runner = InMemoryRunner(agent=root_agent, app_name="chat")
    session = await runner.session_service.create_session(app_name="chat", user_id=buyer)
    print(f"Chatting as buyer '{buyer}' with model {model_name()}. Type 'quit' to stop.\n")

    async def send(content):
        """Send one message; print the agent's text and tool calls.

        Returns every open approval question. Usually one, but Gemini once called
        complete_purchase twice before the answer; each question is asked, none dropped.
        """
        pending = []
        async for event in runner.run_async(user_id=buyer, session_id=session.id, new_message=content):
            for part in (event.content.parts if event.content and event.content.parts else []):
                if part.function_call:
                    call = part.function_call
                    if call.name == CONFIRM:
                        pending.append(call)
                    else:
                        print(f"   [tool] calling {call.name}({dict(call.args or {})})")
                elif part.function_response and part.function_response.name != CONFIRM:
                    show_tool_result(part.function_response.name, part.function_response.response)
                elif part.text and event.author != "user":
                    print(f"agent> {part.text.strip()}")
        return pending

    while True:
        text = (await asyncio.to_thread(input, "you> ")).strip()   # keeps the wake-up ping running
        if text.lower() in ("quit", "exit"):
            break
        if not text:
            continue
        pending = await send(types.Content(role="user", parts=[types.Part(text=text)]))
        while pending:
            answers = []
            for number, call in enumerate(pending, 1):
                if len(pending) > 1:
                    print(f"\n(question {number} of {len(pending)})", end="")
                print(f"\n{approval_question(call)}")
                answers.append((await asyncio.to_thread(input, "[y/n] ")).strip().lower() == "y")
            pending = await send(answers_message(pending, answers))


def main():
    parser = argparse.ArgumentParser(description="Chat with the real agent in the terminal.")
    parser.add_argument("--buyer", default="alice", help="session buyer id (must be in buyer_profile.py)")
    parser.add_argument("--env-file", default=str(ROOT / "agent_payments" / ".env"))
    args = parser.parse_args()
    logging.disable(logging.WARNING)   # hide ADK's telemetry warnings; errors still raise
    load_env(Path(args.env_file))
    try:
        asyncio.run(chat(args.buyer))
    except (KeyboardInterrupt, EOFError):
        pass
    from agent_payments import store_log, tool_log
    print(f"\nBye. Tool calls: {tool_log.log_path()}, purchases: {store_log.log_path()}")


if __name__ == "__main__":
    main()
