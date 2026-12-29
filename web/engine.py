"""Runs the real agent for the website (step 12.3), without Streamlit, so it can be tested.

    engine = Engine()                         # stores in memory, the real agent (Gemini)
    sid = engine.new_session("maya")          # one ADK session per chat
    turn = engine.send("maya", sid, "buy 1 black phone case at Harbor Goods")
    turn.steps     # what happened: tool calls, fraud checks, agent text
    turn.pending   # payment questions waiting for the buyer's yes or no
    turn = engine.answer("maya", sid, turn.pending, [True])

    for item in engine.send_stream("maya", sid, "..."):   # the same, step by step as it
        ...                                               # happens (a dict or a Pending)

What is the same as scripts/chat.py: the agent, its tools, rules and guard are unchanged;
the buyer is the session's user_id (the website login), never something Gemini fills in;
every payment needs the buyer's yes (ADK's confirmation).

What is different: both mock stores run inside this process, in memory (each request
from the tools' UCP client goes straight to the store app; no ports, no server), and one
asyncio loop runs in a background thread, because Streamlit's script is not async.
All visitors share this one engine, so they share the stores and the log files.
Every Gemini call is timed (web/gemini_log.py), through callbacks on the engine's copy of
the agent; agent_payments/agent.py is unchanged.
"""

import asyncio
import json
import queue
import threading
import time
from dataclasses import dataclass, field

import httpx
from google.adk.runners import InMemoryRunner
from google.genai import types

from agent_payments import tools
from agent_payments.merchants import create_app
from agent_payments.ucp_client import UCPClient
from web import gemini_log

APP_NAME = "web_shop"
CONFIRM = "adk_request_confirmation"
TURN_TIMEOUT = 300      # seconds for one turn: Gemini plus a fraud check that may wake Render


class _Router(httpx.AsyncBaseTransport):
    """Deliver each request to the in-memory store app for its port (8081 or 8082)."""

    def __init__(self, apps):
        self.transports = {port: httpx.ASGITransport(app=app) for port, app in apps.items()}

    async def handle_async_request(self, request):
        return await self.transports[request.url.port].handle_async_request(request)


@dataclass(frozen=True)
class Pending:
    """One payment question: ADK's confirmation call and the question text."""
    call_id: str
    question: str


@dataclass
class Turn:
    steps: list[dict] = field(default_factory=list)
    pending: list[Pending] = field(default_factory=list)


def _result(response) -> str | None:
    if isinstance(response, dict):
        response = response.get("result", response)
    return response if isinstance(response, str) else None


def read_event(event) -> list:
    """One ADK event as items the page can show, in order: step dicts and Pending questions.

    Steps: {"kind": "call", "tool"}, {"kind": "fraud", "check": {...}} for a fraud
    check's reply, {"kind": "tool", "tool", "summary"} for other tool replies, and
    {"kind": "text", "text"} for what the agent says.
    """
    from agent_payments.tool_log import summarize
    items = []
    for part in (event.content.parts if event.content and event.content.parts else []):
        if part.function_call:
            call = part.function_call
            if call.name == CONFIRM:
                hint = ((call.args or {}).get("toolConfirmation") or {}).get("hint")
                items.append(Pending(call.id, hint or "Approve this payment?"))
            else:
                items.append({"kind": "call", "tool": call.name})
        elif part.function_response and part.function_response.name != CONFIRM:
            name, response = part.function_response.name, part.function_response.response
            text = _result(response)
            if name == "check_fraud_risk" and text:
                try:
                    items.append({"kind": "fraud", "check": json.loads(text)})
                    continue
                except ValueError:
                    pass
            items.append({"kind": "tool", "tool": name,
                          "summary": summarize(text if text is not None else response)})
        elif part.text and event.author != "user" and part.text.strip():
            items.append({"kind": "text", "text": part.text.strip()})
    return items


def read_events(events) -> Turn:
    """All events of a turn as one Turn (steps and open payment questions)."""
    turn = Turn()
    for event in events:
        for item in read_event(event):
            (turn.pending if isinstance(item, Pending) else turn.steps).append(item)
    return turn


class Engine:
    """The agent and the stores, on one background asyncio loop shared by all visitors.

    agent: the ADK agent to run (tests pass one with a scripted fake model).
    """

    def __init__(self, agent=None):
        if agent is None:
            from agent_payments.agent import root_agent
            agent = root_agent
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="web-engine").start()
        agent = agent.clone(update={"before_model_callback": gemini_log.before_model,
                                    "after_model_callback": gemini_log.after_model,
                                    "on_model_error_callback": gemini_log.model_error})
        self.runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
        self._run(self._install_stores())

    def _run(self, coro, timeout: float = TURN_TIMEOUT):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    async def _install_stores(self):
        """Fresh stores in memory, and point the tools' UCP client at them."""
        apps = {port: create_app(port) for port in (8081, 8082)}
        ucp = UCPClient(platform_keys=[tools._ap2.public_key])
        ucp.client = httpx.AsyncClient(transport=_Router(apps))
        tools._ucp = ucp
        await tools.discover_stores()      # like scripts/chat.py: the tools need it first

    def new_session(self, buyer_id: str) -> str:
        async def create():
            session = await self.runner.session_service.create_session(
                app_name=APP_NAME, user_id=buyer_id)
            return session.id
        return self._run(create())

    def _stream(self, buyer_id: str, session_id: str, content):
        """Yield the turn's items (steps and Pending questions) as soon as ADK produces them.

        The agent runs on the engine's loop; its events come back through a queue, so the
        page can show each step while the next Gemini call is still running. Raises the
        turn's error (for example Gemini's 503), or TimeoutError after TURN_TIMEOUT.
        """
        events: queue.Queue = queue.Queue()

        async def pump():
            try:
                async for event in self.runner.run_async(
                        user_id=buyer_id, session_id=session_id, new_message=content):
                    events.put(("event", event))
            except Exception as e:      # handed to the page's thread, raised there
                events.put(("error", e))
            finally:
                events.put(("done", None))

        asyncio.run_coroutine_threadsafe(pump(), self.loop)
        deadline = time.monotonic() + TURN_TIMEOUT
        while True:
            try:
                kind, item = events.get(timeout=max(0.1, deadline - time.monotonic()))
            except queue.Empty:
                raise TimeoutError(f"no answer within {TURN_TIMEOUT} s") from None
            if kind == "event":
                yield from read_event(item)
            elif kind == "error":
                raise item
            else:
                return

    @staticmethod
    def _text(text: str):
        return types.Content(role="user", parts=[types.Part(text=text)])

    @staticmethod
    def _answers(pending: list[Pending], answers: list[bool]):
        return types.Content(role="user", parts=[
            types.Part(function_response=types.FunctionResponse(
                id=p.call_id, name=CONFIRM, response={"confirmed": bool(a)}))
            for p, a in zip(pending, answers, strict=True)])

    def send_stream(self, buyer_id: str, session_id: str, text: str):
        return self._stream(buyer_id, session_id, self._text(text))

    def answer_stream(self, buyer_id: str, session_id: str, pending: list[Pending],
                      answers: list[bool]):
        """Answer every open payment question at once (ADK re-runs each tool with its answer)."""
        return self._stream(buyer_id, session_id, self._answers(pending, answers))

    def send(self, buyer_id: str, session_id: str, text: str) -> Turn:
        return _turn(self.send_stream(buyer_id, session_id, text))

    def answer(self, buyer_id: str, session_id: str, pending: list[Pending],
               answers: list[bool]) -> Turn:
        return _turn(self.answer_stream(buyer_id, session_id, pending, answers))


def _turn(items) -> Turn:
    turn = Turn()
    for item in items:
        (turn.pending if isinstance(item, Pending) else turn.steps).append(item)
    return turn
