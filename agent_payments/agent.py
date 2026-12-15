"""ShopAgent: online shopping agent using UCP and AP2."""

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

root_agent = Agent(
    model=Gemini(
        model="gemini-3.8-flash",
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
- Stores are identified by their URL (merchant_url)
- Products come in variants (color, size, storage...). Checkout needs a
  variant id. If the user has not chosen a variant, ask which one
- Buy only the exact variant and quantity the user asked for
- Before completing a purchase, tell the user the item, quantity, store and total
- Keep responses concise: summarize and suggest next steps
- Prices from tools are in cents (1999 = $19.99)
- Never invent data: only state what tools return
""",
    tools=[
        discover_stores,
        search_products,
        get_product_detail,
        create_checkout,
        FunctionTool(complete_purchase, require_confirmation=True),
    ],
)
