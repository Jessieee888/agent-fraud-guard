"""Shared helper: run both mock stores in memory and point the agent tools at them.

A small router transport sends each HTTP request from the codelab's UCPClient
to the store app on the matching port, so the tools run unchanged and no
server is needed.
"""

from contextlib import asynccontextmanager

import httpx

from agent_payments import tools
from agent_payments.merchants import create_app
from agent_payments.ucp_client import UCPClient


class Router(httpx.AsyncBaseTransport):
    """Deliver each request to the in-memory store app for its port."""

    def __init__(self, apps):
        self.transports = {port: httpx.ASGITransport(app=app) for port, app in apps.items()}

    async def handle_async_request(self, request):
        return await self.transports[request.url.port].handle_async_request(request)


@asynccontextmanager
async def in_memory_stores(apps=None):
    """Fresh stores (8081, 8082) and a fresh UCP client for the tools.

    Restores the tools' original client afterwards.
    """
    apps = apps or {8081: create_app(8081), 8082: create_app(8082)}
    ucp = UCPClient(platform_keys=[tools._ap2.public_key])
    ucp.client = httpx.AsyncClient(transport=Router(apps))
    original, tools._ucp = tools._ucp, ucp
    try:
        yield ucp
    finally:
        tools._ucp = original
        await ucp.close()


class ToolCtx:
    """Stand-in for ADK's ToolContext in tests that call the tools directly.

    approved=True plays the second run of complete_purchase after the human said
    yes; False after they said no; None the first run (nothing answered yet), in
    which the question the tool asks is kept in .asked.
    """

    def __init__(self, user_id="buyer_a", approved=True):
        self.user_id = user_id
        self.state = {}
        self.asked = []
        self.approved = approved

    @property
    def tool_confirmation(self):
        if self.approved is None:
            return None
        return type("Answer", (), {"confirmed": self.approved})()

    def request_confirmation(self, *, hint=None, payload=None):
        self.asked.append(hint)
