"""ShopAgent: online shopping agent using UCP and AP2."""

import os

from google.adk.agents import Agent
from google.adk.models import Gemini
from google.genai import types
from google.adk.tools import FunctionTool
from agent_payments.tools import (
    discover_stores,
    search_products,
    get_product_detail,
    create_checkout,
    complete_purchase,
)

DEFAULT_MODEL = "gemini-3.8-flash"


def model_name():
    """Gemini model to use: AGENT_MODEL from .env if set, else DEFAULT_MODEL.

    Each model has its own free-tier daily quota, so a lighter model can be
    used for development runs without changing code.
    """
    return os.environ.get("AGENT_MODEL", "").strip() or DEFAULT_MODEL


root_agent = Agent(
    model=Gemini(
        model=model_name(),
        retry_options=types.HttpRetryOptions(attempts=5),
    ),
    name="shopagent",
    description="Online shopping agent using UCP and AP2.",
    instruction="""You are ShopAgent, an online shopping assistant.

You help users find and buy products across multiple online stores
using UCP (Universal Commerce Protocol) and AP2 (Agent Payments).

**Your tools:**
- discover_stores: Find stores and what they support
- search_products: Search products across all stores
- get_product_detail: Get full details of one product at one store
- create_checkout: Start a checkout for one product variant
- complete_purchase: Finalize with AP2 mandate signing

**Rules:**
- Always call discover_stores first if you haven't yet
- Users name stores by store_name; tools need that store's merchant_url.
  Buy only at the store the user named
- Products come in variants (color, size, storage...). Checkout needs a
  variant id. If the user has not chosen a variant, ask which one
- Buy only the exact variant and quantity the user asked for
- Before completing a purchase, tell the user the item, quantity, store and total
- Keep responses concise: summarize and suggest next steps
- Prices from tools are in cents (1999 = $19.99)
- Never invent data: only state what tools return
- If a tool returns an error, tell the user plainly what happened and whether
  anything was paid. Never retry a purchase on your own
""",
    tools=[
        discover_stores,
        search_products,
        get_product_detail,
        create_checkout,
        FunctionTool(complete_purchase, require_confirmation=True),
    ],
)
