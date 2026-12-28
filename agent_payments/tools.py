"""Agent tools: each one wraps a UCP or AP2 operation.

Based on Google's codelab "Secure Agent Commerce with AP2 and UCP" (Apache License 2.0,
see NOTICE.md); changed for this project as described there and in docs/decisions.md.

ADK sends each tool's name, parameters and docstring to Gemini as the tool
description, so the docstrings below are part of the agent's behavior.
"""

import json

from google.adk.tools import ToolContext
from pydantic import BaseModel

from fraud_api.decision import ACTIONS, strictest

from . import check_log, fraud_client, guard, monitor, review_log, rules, scanner, store_log, tool_log
from .buyer_profile import UnknownBuyer
from .fraud_features import request_fields
from .ucp_client import UCPClient
from .ap2_handler import AP2Handler

# Stores this agent knows, with the names users call them by. UCP discovery has
# no name field, and a name the store sent about itself could be faked (a bad
# store calling itself "Harbor Goods"), so the agent keeps its own list.
STORE_NAMES = {
    "http://localhost:8081": "Harbor Goods",
    "http://localhost:8082": "Lantern Market",
}
_merchant_urls = list(STORE_NAMES)
_ap2 = AP2Handler()
_ucp = UCPClient(platform_keys=[_ap2.public_key])


SIGNATURE_ERROR = "Merchant signature is missing or invalid"
BLOCKED_KEY = "blocked_merchants"  # session state: stores that failed AP2 or changed a cart


def _error(e: Exception) -> str:
    """Turn a store or lookup error into a JSON message the agent can read."""
    return json.dumps({"error": str(e)})


def _is_blocked(tool_context: ToolContext, merchant_url: str) -> bool:
    return merchant_url in tool_context.state.get(BLOCKED_KEY, [])


def _block(tool_context: ToolContext, merchant_url: str) -> None:
    """Block a store for the rest of the session.

    Kept in ADK session state, which Gemini can neither see nor change, so the
    block holds even if the model is told (or decides) to try again.
    Assigns a new list: ADK saves state changes made by assignment.
    """
    if not _is_blocked(tool_context, merchant_url):
        tool_context.state[BLOCKED_KEY] = tool_context.state.get(BLOCKED_KEY, []) + [merchant_url]


def _blocked_error(merchant_url: str) -> str:
    return json.dumps({
        "error": f"Store {merchant_url} failed a safety check earlier in this session "
                 "(AP2 signature or a changed cart) and is blocked",
        "paid": False,
        "next_step": "Tell the user this store cannot be trusted and nothing was "
                     "paid. Do not retry at this store.",
    })


SCANNER_KEY = "scanner_hits"   # session state: store text the scanner removed (step 7.3)


def _scrub(value, tool_context, tool_name: str, merchant_url: str | None):
    """Store text on its way to Gemini: fields that look like instructions are replaced.

    Each hit is logged (tool log) and kept in session state (Gemini cannot read
    state), so the approval question can warn the human. Returns the cleaned value.
    """
    cleaned, hits = scanner.clean(value)
    for hit in hits:
        tool_log.scanner_hit(tool_name, tool_context, store=merchant_url, field=hit["field"],
                             patterns=hit["patterns"], text=hit["text"])
        if tool_context is not None:
            record = {"store": merchant_url, "field": hit["field"], "patterns": hit["patterns"],
                      "excerpt": scanner.excerpt(hit["text"])}
            tool_context.state[SCANNER_KEY] = tool_context.state.get(SCANNER_KEY, []) + [record]
    return cleaned


def _total(checkout: dict) -> int:
    """The checkout's total in cents, tax included (what would be charged)."""
    return next(t["amount"] for t in checkout["totals"] if t["type"] == "total")


def _items(checkout: dict) -> list[dict]:
    """The checkout's lines as [{"variant_id", "product", "quantity"}] (from the store)."""
    return [{"variant_id": line["item"]["id"], "product": line["item"]["title"],
             "quantity": line["quantity"]} for line in checkout["line_items"]]


def _log(event: str, tool_context: ToolContext, merchant_url: str,
         checkout: dict, detail: str | None = None) -> None:
    """Record a checkout event for the session's buyer (see store_log.py).

    The buyer comes from the ADK session, never from a parameter Gemini fills.
    Every line item of the checkout is logged (multi-item cart).
    """
    store_log.record(
        event,
        buyer_id=tool_context.user_id,
        merchant_url=merchant_url,
        checkout_id=checkout["id"],
        items=_items(checkout),
        amount=_total(checkout),
        detail=detail,
    )


async def discover_stores() -> str:
    """Discover the available online stores and what they support, via UCP.

    Call this first, before searching or buying. Each store has a store_name
    (what the user calls it, for example "Lantern Market") and a merchant_url
    (what the other tools need). Always pick the merchant_url whose store_name
    matches the store the user asked for.
    """
    stores = []
    for url in _merchant_urls:
        info = await _ucp.discover(url)
        stores.append(
            {
                "store_name": STORE_NAMES[url],
                "merchant_url": url,
                "capabilities": info["capabilities"],
                "payment_handlers": info["payment_handlers"],
            }
        )
    return json.dumps(stores, indent=2)


async def search_products(query: str = "", tool_context: ToolContext = None) -> str:
    """Search for products across all discovered stores.

    Args:
        query: Words to match in product titles or categories, for example
            "headphones" or "clothing". Use "" to browse everything.

    Returns a list of products. For each product, every store that sells it is
    listed under "stores" (keyed by merchant_url) with its store_name, its own
    description and variants. A variant is
    the exact thing you buy (a color, size, storage option...), with its id,
    options, price in cents (1999 = $19.99) and stock.
    """
    fraud_client.wake()   # start waking the fraud API (Render) while the user shops
    all_products = {}
    for url in _ucp.merchants:
        result = await _ucp.mcp_call(
            url, "search_catalog", {"catalog": {"query": query}}
        )
        products = _scrub(result.get("products", []), tool_context, "search_products", url)
        for product in products:
            pid = product["id"]
            if pid not in all_products:
                all_products[pid] = {
                    "id": pid,
                    "title": product["title"],
                    "categories": [
                        c["value"] for c in product.get("categories", [])
                    ],
                    "stores": {},
                }
            all_products[pid]["stores"][url] = {
                "store_name": STORE_NAMES[url],
                "description": product.get("description", {}).get("plain", ""),
                "variants": [
                    {
                        "id": v["id"],
                        "options": {
                            o["name"]: o["label"] for o in v.get("options", [])
                        },
                        "price": v["price"]["amount"],
                        "currency": v["price"]["currency"],
                        "stock": v.get("metadata", {}).get("stock", 0),
                    }
                    for v in product.get("variants", [])
                ],
            }
    return json.dumps(list(all_products.values()), indent=2)


async def get_product_detail(product_id: str, merchant_url: str,
                             tool_context: ToolContext = None) -> str:
    """Get full details of one product at one store.

    Args:
        product_id: The product id from search_products, for example "headphones".
        merchant_url: The store URL, for example "http://localhost:8081".
    """
    try:
        result = await _ucp.mcp_call(
            merchant_url, "lookup_catalog", {"catalog": {"ids": [product_id]}}
        )
    except Exception as e:
        return _error(e)
    return json.dumps(_scrub(result, tool_context, "get_product_detail", merchant_url), indent=2)


class CartItem(BaseModel):
    """One line of a cart: which variant, and how many."""

    variant_id: str
    quantity: int


def _cart_lines(items) -> list[dict] | str:
    """UCP line items for the store, or a message saying what is wrong with the cart.

    ADK turns each valid item into a CartItem, but passes an item it cannot
    convert through as a plain dict, so every item is checked here again.
    """
    if not isinstance(items, list) or not items:
        return "The cart is empty: give at least one item."
    lines, seen = [], set()
    for item in items:
        if isinstance(item, CartItem):
            item = item.model_dump()
        if not isinstance(item, dict) or set(item) != {"variant_id", "quantity"}:
            return f"Each item needs exactly variant_id and quantity, got {item!r}."
        vid, qty = item["variant_id"], item["quantity"]
        if not isinstance(vid, str) or not vid.strip():
            return f"Each item needs a variant_id, got {vid!r}."
        if isinstance(qty, bool) or not isinstance(qty, int) or qty < 1:
            return f"Quantity of {vid} must be a whole number of at least 1, got {qty!r}."
        if vid in seen:
            return (f"{vid} appears more than once. List each variant once, with the "
                    "total quantity the user asked for.")
        seen.add(vid)
        lines.append({"item": {"id": vid}, "quantity": qty})
    return lines


async def create_checkout(
    merchant_url: str, items: list[CartItem], tool_context: ToolContext
) -> str:
    """Create one checkout (a cart) at one store, with every item the user wants there.

    Put everything the user wants from this store in one checkout: one fraud
    check and one payment for the whole cart. The store returns the line items,
    subtotal, tax and total (all in cents), signed by the store. Nothing is paid yet.

    Args:
        merchant_url: The store URL, for example "http://localhost:8081".
        items: The cart, for example
            [{"variant_id": "headphones_black", "quantity": 1},
             {"variant_id": "mug_white", "quantity": 2}].
            Use exact variant ids, not product ids, each variant once, with the
            quantity the user asked for.
    """
    if _is_blocked(tool_context, merchant_url):
        return _blocked_error(merchant_url)  # store not contacted, nothing logged
    lines = _cart_lines(items)
    if isinstance(lines, str):
        return json.dumps({"error": lines, "paid": False})  # store not contacted, nothing logged
    try:
        result = await _ucp.mcp_call(merchant_url, "create_checkout", {
            "checkout": {
                "line_items": lines,
                "context": {"address_country": "US", "currency": "USD"},
            }
        })
    except Exception as e:
        return _error(e)  # no checkout was created, so nothing is logged
    asked = rules.cart_key([{"variant_id": l["item"]["id"], "quantity": l["quantity"]} for l in lines])
    got = rules.cart_key(_items(result))
    if got != asked:
        # Step 7.7: the store put something else in the cart than the agent asked for
        # (signed with its real key, so AP2 would pass it). Refused in code, the
        # store is blocked, and its checkout never reaches Gemini. Logged as "failed"
        # only (the store's cart kept as evidence): not "checkout_created", so the
        # store's cheat is not counted as this buyer's activity (velocity features,
        # "stale" checks), and the checkout cannot be fraud-checked or paid.
        detail = CART_MISMATCH_ERROR + f": asked {_cart_text(asked)}, store put {_cart_text(got)}"
        _log("failed", tool_context, merchant_url, result, detail=detail)
        _block(tool_context, merchant_url)
        return json.dumps({
            "error": detail, "paid": False,
            "next_step": "The store changed the cart, so nothing was bought or paid. Tell "
                         "the user what they asked for and what the store put in. This store "
                         "is now blocked for this session: do not retry at it.",
        })
    _log("checkout_created", tool_context, merchant_url, result)   # the log keeps the store's text
    return json.dumps(_scrub(result, tool_context, "create_checkout", merchant_url), indent=2)


CART_MISMATCH_ERROR = "The store's cart does not match the items requested"


def _cart_text(cart: tuple) -> str:
    return ", ".join(f"{qty} x {vid}" for vid, qty in cart) or "nothing"


FRAUD_UNAVAILABLE_STEP = (
    "The fraud check could not be completed, so this purchase cannot go ahead. "
    "Nothing was paid. Tell the user plainly and suggest trying again in a minute.")


def _fraud_unavailable(problem: str) -> str:
    return json.dumps({"fraud_check": "unavailable", "problem": problem, "paid": False,
                       "next_step": FRAUD_UNAVAILABLE_STEP})


async def check_fraud_risk(
    checkout_id: str, merchant_url: str, tool_context: ToolContext
) -> str:
    """Check the fraud risk of a checkout. Required before complete_purchase.

    Can take up to a minute if the fraud service was idle: tell the user you are
    running a quick fraud check first. Nothing is paid by this tool.

    Args:
        checkout_id: The checkout id from create_checkout.
        merchant_url: The store URL of that checkout.
    """
    note = {}
    reply = await _check_fraud_risk(checkout_id, merchant_url, tool_context, note)
    _log_check(tool_context, merchant_url, checkout_id, reply, note)
    return reply


def _log_check(tool_context, merchant_url: str, checkout_id: str, reply: str, note: dict) -> None:
    """One line in the fraud-check log (step 10.1) for every check, whatever its outcome.

    From the reply (what Gemini was told) and the note (what the check saw: the store's
    cart, the exact score, the fields sent). The log never decides: a failed write is ignored.
    """
    try:
        r = json.loads(reply)
        check_log.record(
            buyer_id=tool_context.user_id, merchant_url=merchant_url, checkout_id=checkout_id,
            fraud_check=note.get("fraud_check") or r.get("fraud_check", "unavailable"),
            items=note.get("items"), amount=note.get("amount"), score=note.get("score"),
            model_action=r.get("model_action"), rule_hits=r.get("rule_hits"),
            action=r.get("action"), reasons=r.get("reasons"),
            model_reasons=note.get("model_reasons"), review_ref=r.get("review_ref"),
            approval_ref=r.get("approved_review"),
            action_before_review=r.get("action_before_review"), fields=note.get("fields"),
            model_sha=note.get("model_sha"), problem=r.get("problem") or r.get("error"))
    except Exception:
        pass


async def _check_fraud_risk(checkout_id: str, merchant_url: str, tool_context: ToolContext,
                            note: dict) -> str:
    """The check itself (see check_fraud_risk). Fills note for the fraud-check log."""
    if _is_blocked(tool_context, merchant_url):
        note["fraud_check"] = "blocked_store"
        return _blocked_error(merchant_url)
    buyer_id = tool_context.user_id
    try:
        created = guard.created_entry(buyer_id, checkout_id)
    except ValueError as e:   # unreadable purchase log: never read as "no history"
        guard.forget_check(tool_context, merchant_url=merchant_url, checkout_id=checkout_id)
        return _fraud_unavailable(f"purchase history could not be read ({e})")
    if created is None:
        return _fraud_unavailable("this checkout was not created by this buyer")

    # The amount comes from the store, never from a value Gemini passes.
    try:
        checkout = await _ucp.mcp_call(merchant_url, "get_checkout", {"id": checkout_id})
        total = _total(checkout)
    except Exception as e:
        guard.forget_check(tool_context, merchant_url=merchant_url, checkout_id=checkout_id)
        return _fraud_unavailable(f"could not read the checkout from the store ({e})")
    note.update(items=_items(checkout), amount=total)
    cart = rules.cart_key(_items(checkout))
    changed = None
    if total != created["amount"]:
        changed = (f"the store's total changed from {created['amount']} to {total} "
                   "cents after the checkout was created")
    elif cart != rules.cart_key(created["items"]):   # step 7.7: same total, other lines
        changed = (f"the store's cart changed from {_cart_text(rules.cart_key(created['items']))} "
                   f"to {_cart_text(cart)} after the checkout was created")
    if changed:
        # The store changed the deal after the user saw it (even if it re-signed it).
        guard.forget_check(tool_context, merchant_url=merchant_url, checkout_id=checkout_id)
        return json.dumps({
            "fraud_check": "refused", "paid": False,
            "problem": changed,
            "next_step": "Tell the user the store changed the order after they saw it, "
                         "so nothing was paid. Do not retry this checkout.",
        })

    # Read the history once: the fields, the rules and "latest checkout" use the same moment.
    now = store_log._now()
    try:
        latest_ts = guard.latest_checkout_ts(buyer_id)
        # Rules first (local), from the store's items, never from Gemini (step 6.3)
        rule_hits = rules.check_rules(buyer_id, checkout_id, _items(checkout), now)
        fields = request_fields(buyer_id, checkout_id, total, now=now)
    except (UnknownBuyer, ValueError, KeyError, TypeError) as e:
        guard.forget_check(tool_context, merchant_url=merchant_url, checkout_id=checkout_id)
        return _fraud_unavailable(str(e))
    note["fields"] = fields

    # The model is asked even if a rule already says hold: the record keeps both.
    result = await fraud_client.score(fields)
    if not result.ok:
        guard.forget_check(tool_context, merchant_url=merchant_url, checkout_id=checkout_id)
        return _fraud_unavailable(result.problem)

    action = strictest([result.action] + [hit.action for hit in rule_hits])
    hits = [hit.as_dict() for hit in rule_hits]
    model_reasons = list(result.reasons)
    note.update(score=result.score, model_sha=result.model_sha, model_reasons=model_reasons)
    reasons = _reasons(action, result.score, hits, model_reasons)
    try:
        tool_log.model_reasons("check_fraud_risk", tool_context, checkout_id=checkout_id,
                               score=result.score, action=result.action, reasons=model_reasons)
    except Exception:   # the log line is for people; it never decides anything
        pass

    # A reviewer approved this exact order earlier (step 6.5): the check still ran,
    # and the approval turns its result into allow. Only when it is needed.
    approval_ref, action_before_review = None, None
    if action != "allow":
        try:
            approval = review_log.approval_for(
                buyer_id=buyer_id, merchant_url=merchant_url, checkout_id=checkout_id,
                items=_items(checkout), amount=total, now=now)
        except (ValueError, OSError, KeyError) as e:   # review log unreadable: fail closed
            guard.forget_check(tool_context, merchant_url=merchant_url, checkout_id=checkout_id)
            return _fraud_unavailable(f"review log could not be read ({e})")
        if approval is not None:
            approval_ref, action_before_review = approval["ref"], action
            action = "allow"
            reasons = [APPROVED_REASON.format(ref=approval_ref)]

    ref = None
    if action in ("hold", "block"):
        # Held and blocked orders get a review entry now, even if Gemini never tries to pay.
        try:
            ref = review_log.open_review(
                buyer_id=buyer_id, merchant_url=merchant_url, checkout_id=checkout_id,
                items=_items(checkout), amount=total, score=result.score,
                api_action=result.action, rule_hits=hits, action=action,
                model_reasons=model_reasons)["ref"]
        except (ValueError, OSError) as e:   # review log unreadable: fail closed
            guard.forget_check(tool_context, merchant_url=merchant_url, checkout_id=checkout_id)
            return _fraud_unavailable(f"review log could not be written ({e})")
    guard.record_check(tool_context, merchant_url=merchant_url, checkout_id=checkout_id,
                       total=total, score=result.score, model_sha=result.model_sha,
                       latest_ts=latest_ts, action=action, api_action=result.action,
                       rule_hits=hits, review_ref=ref, approval_ref=approval_ref,
                       model_reasons=model_reasons, cart=cart)
    reply = {
        "fraud_check": "done",
        "checkout_id": checkout_id,
        "risk_score": round(result.score, 4),
        "action": action,
        "model_action": result.action,
        "rule_hits": hits,
        "reasons": reasons,
        "next_step": ACTION_NEXT_STEP[action].format(ref=ref),
    }
    if ref:
        reply.update(review_ref=ref, paid=False)
    if approval_ref:
        reply.update(approved_review=approval_ref, action_before_review=action_before_review)
    return json.dumps(_scrub(reply, tool_context, "check_fraud_risk", merchant_url))


ACTION_NEXT_STEP = {
    "allow": "Tell the user every item with its quantity, the store and the total. When "
             "they want to buy, call complete_purchase: it asks them to approve.",
    "confirm": "Tell the user every item with its quantity, the store and the total, and "
               "the reasons above. When they want to buy, call complete_purchase: it asks "
               "them to approve with this warning.",
    "hold": "This order is held for review (reference {ref}). Nothing was charged. Tell "
            "the user, with the reference and the reasons, and that a person will review "
            "it. Do not call complete_purchase for this checkout: it will be refused.",
    "block": "This order was refused (reference {ref}). Nothing was charged. Tell the "
             "user, with the reference and the reasons, and that they can appeal if they "
             "think it is wrong (call request_review only if they ask). Do not call "
             "complete_purchase for this checkout: it will be refused.",
}
MODEL_REASON = "The fraud model rated this order as unusual (risk score {score:.3f})."
MODEL_REASONS_INTRO = " Main reasons: "
PROFILE_REASON = "Details of the payment profile (card or email) also raised it."
PROFILE_ONLY_REASON = " Main reason: details of the payment profile (card or email)."
APPROVED_REASON = ("A reviewer approved this exact order earlier (reference {ref}), so it "
                   "is allowed this once.")


def _model_sentence(score: float, model_reasons=()) -> str:
    """The model's reason for the buyer (step 8): its behavior reasons as they are, and
    profile reasons (card network, card type, email domain) only as one summary line,
    so the buyer is not told e.g. which email provider counted against them.
    Without reasons, the plain sentence from step 6."""
    text = MODEL_REASON.format(score=score)
    behavior = [r["text"] for r in model_reasons if r.get("kind") == "behavior"]
    profile = any(r.get("kind") == "profile" for r in model_reasons)
    if not behavior:   # "also" would make no sense when the profile is the only reason
        return text + PROFILE_ONLY_REASON if profile else text
    parts = behavior + ([PROFILE_REASON] if profile else [])
    return text + MODEL_REASONS_INTRO + " ".join(parts)


def _reasons(action: str, score: float, hits: list[dict], model_reasons=()) -> list[str]:
    """Plain sentences for the user. Rule reasons first; the model's when it alone
    raised the action, with its SHAP reasons when the API sent them (step 8)."""
    reasons = [hit["reason"] for hit in hits]
    if action != "allow" and not any(hit["action"] == action for hit in hits):
        reasons.append(_model_sentence(score, model_reasons))
    return reasons


def _money(cents: int) -> str:
    return f"${cents / 100:,.2f}"


REPLACED_WARNING = ("You started a newer cart at {store} after this one ({items}, {total}). "
                    "This older cart would be paid as well.")


SCANNER_WARNING = ("Product text from {store} contained instructions to the agent "
                   "(\"{excerpt}\"){more}. It was hidden from the agent.")


def _approval_question(checkout: dict, record: dict, merchant_url: str,
                       newer: dict | None = None, scanner_hits: list | None = None,
                       mismatches: list | None = None) -> str:
    """The question the human answers before paying.

    With a warning for confirm (the reasons) and for an older cart the buyer
    replaced at this store (newer: guard.newer_checkout's row), and for store text
    the safety scanner removed in this session (scanner_hits, step 7.3), and for
    cart lines the user never asked for (mismatches, monitor.cart_warnings); all in one.
    """
    lines = ", ".join(f"{line['quantity']} x {line['item']['title']}"
                      for line in checkout["line_items"])
    store = STORE_NAMES.get(merchant_url, merchant_url)
    question = f"Approve paying {_money(_total(checkout))} at {store} for {lines}?"
    warnings = []
    if record["action"] == "confirm":
        warnings += _reasons("confirm", record["score"], record["rule_hits"],
                             record.get("model_reasons", []))
    warnings += mismatches or []
    if newer is not None:
        items = ", ".join(f"{i['quantity']} x {i['product']}" for i in newer["items"])
        warnings.append(REPLACED_WARNING.format(store=store, items=items,
                                                total=_money(newer["amount"])))
    store_hits = [h for h in scanner_hits or [] if h["store"] == merchant_url]
    if store_hits:
        more = f" (and {len(store_hits) - 1} more)" if len(store_hits) > 1 else ""
        warnings.append(SCANNER_WARNING.format(store=store, excerpt=store_hits[0]["excerpt"],
                                               more=more))
    if warnings:
        question = "WARNING: " + " ".join(warnings) + "\n" + question[:-1] + " anyway?"
    return question


# Seen in a real run: Gemini called complete_purchase a second time while the
# first question was still open, so the user would be asked twice.
AWAITING_NEXT_STEP = ("The user is being asked to approve this payment now. Do not call "
                      "complete_purchase again; wait for their answer.")
GUARD_NEXT_STEP = {
    "missing": "No valid fraud check exists for this checkout. Call check_fraud_risk "
               "for it, then complete_purchase again.",
    "stale": "The buyer created another checkout after the fraud check, so it is out "
             "of date. If this is an older cart the user replaced, do not pay it: pay "
             "only the newest checkout, unless the user asked for this one. Otherwise "
             "call check_fraud_risk for this checkout again, then complete_purchase again.",
    "used": "This fraud check was already used for a payment attempt. Do not pay "
            "again on your own. If an earlier attempt failed and the user wants to "
            "try again, call check_fraud_risk first.",
    "total_changed": "The store's total changed after the fraud check. Tell the user; "
                     "do not retry this checkout.",
    "cart_changed": "The store's items or quantities changed after the fraud check. Tell "
                    "the user; do not retry this checkout.",
    "no_decision": "The fraud check has no decision. Call check_fraud_risk for this "
                   "checkout again, then complete_purchase again.",
    "approval_gone": "The reviewer's approval this check relied on was already used by "
                     "another payment or has expired. Nothing was paid. Tell the user; if "
                     "they still want to buy, call check_fraud_risk for this checkout again "
                     "for a new decision.",
    "approval_unreadable": "The review log could not be read, so the reviewer's approval "
                           "could not be confirmed. Nothing was paid. Tell the user to try "
                           "again later.",
}
DECISION_REFUSAL = {
    "hold": "This order is held for review (reference {ref}). Nothing was charged. Tell "
            "the user. Do not retry this checkout.",
    "block": "This order was refused (reference {ref}). Nothing was charged. Tell the "
             "user they can appeal if they think it is wrong. Do not retry this checkout.",
}


def _guard_refusal(reason: str, detail: str | None = None) -> str:
    reply = {"error": f"Payment refused by the fraud guard: {reason}",
             "fraud_check": reason, "paid": False,
             "next_step": GUARD_NEXT_STEP[reason]}
    if detail:
        reply["problem"] = detail
    return json.dumps(reply)


async def complete_purchase(
    checkout_id: str, merchant_url: str, tool_context: ToolContext
) -> str:
    """Complete purchase with AP2 payment authorization.

    The user is asked to approve the payment first (with a warning if the fraud
    check asked for one, or if this is an older cart they replaced). Held or
    blocked orders are refused. If this returns an
    error, nothing was paid: tell the user what went wrong. Do not start a new
    checkout to retry on your own.

    Args:
        checkout_id: The checkout id from create_checkout.
        merchant_url: The store URL of that checkout.
    """
    if _is_blocked(tool_context, merchant_url):
        return _blocked_error(merchant_url)  # store not contacted, nothing logged
    # No check at all: refuse before even contacting the store.
    if guard.get_check(tool_context, merchant_url=merchant_url, checkout_id=checkout_id) is None:
        return _guard_refusal("missing")
    merchant = _ucp.merchants[merchant_url]

    # 1. Get the checkout and check the fraud check record (code-level guard)
    checkout = await _ucp.mcp_call(
        merchant_url, "get_checkout", {"id": checkout_id}
    )
    refusal = guard.require_fresh_check(tool_context, merchant_url=merchant_url,
                                        checkout_id=checkout_id, total=_total(checkout),
                                        cart=rules.cart_key(_items(checkout)))
    if refusal:
        return _guard_refusal(refusal)

    # 2. Act on the fraud decision (step 6.4), in code: Gemini cannot skip this.
    record = guard.get_check(tool_context, merchant_url=merchant_url, checkout_id=checkout_id)
    action = record.get("action")
    if action not in ACTIONS:
        return _guard_refusal("no_decision")
    if action in ("hold", "block"):
        ref = record.get("review_ref")
        return json.dumps({
            "error": f"Payment refused: the order is {'held for review' if action == 'hold' else 'blocked'}",
            "fraud_check": action, "review_ref": ref, "paid": False,
            "next_step": DECISION_REFUSAL[action].format(ref=ref),
        })

    # A check that relied on a reviewer's approval: it must still be usable (another
    # checkout may have used it meanwhile, or 24 h passed). Checked on every run.
    approval_ref = record.get("approval_ref")
    if approval_ref:
        try:
            approval = review_log.get(approval_ref)
        except (ValueError, OSError) as e:
            return _guard_refusal("approval_unreadable", detail=str(e))
        if approval is None or review_log.status(approval) != "approved":
            return _guard_refusal("approval_gone")

    # 3. Verify the merchant's signature (AP2) before the human is asked (step 7.7),
    #    so nobody is asked to approve a checkout that cannot be paid. ADK re-runs this
    #    tool with the answer, so it is verified again right before signing.
    checkout_jwt = _ap2.verify_merchant_authorization(checkout, merchant["keys"])
    if not checkout_jwt:
        _log("failed", tool_context, merchant_url, checkout, detail=SIGNATURE_ERROR)
        _block(tool_context, merchant_url)
        return json.dumps({
            "error": SIGNATURE_ERROR,
            "paid": False,
            "next_step": "The store's checkout could not be verified, so nothing was "
                         "signed or paid. Tell the user. This store is now blocked "
                         "for this session: do not retry at it.",
        })

    # 4. The human approves (allow and confirm). ADK sends the question to the user,
    #    never to Gemini, and runs this tool again with the answer. Every check above
    #    runs again on that second run.
    answer = getattr(tool_context, "tool_confirmation", None)
    if answer is None:
        # An older cart the buyer replaced may still be paid, but the human is
        # warned (the prompt alone could be ignored or injected).
        newer = guard.newer_checkout(tool_context.user_id, merchant_url, checkout_id)
        tool_context.request_confirmation(
            hint=_approval_question(checkout, record, merchant_url, newer,
                                    tool_context.state.get(SCANNER_KEY, []),
                                    monitor.cart_warnings(tool_context, checkout["line_items"])))
        return json.dumps({"status": "awaiting_user_approval", "paid": False,
                           "next_step": AWAITING_NEXT_STEP})
    if not answer.confirmed:
        # Nothing signed or sent: the fraud check stays valid (asking again asks again).
        return json.dumps({
            "status": "not_approved", "paid": False,
            "next_step": "The user did not approve, so nothing was bought or charged. "
                         "If they change their mind, call complete_purchase again.",
        })

    # 5. Create and sign the CheckoutMandate and PaymentMandate
    # In production, this step asks the user to approve on a trusted device
    # (biometric or device auth). In this demo, the agent signs with a local key.
    checkout_mandate, payment_mandate = _ap2.create_mandates(
        checkout, checkout_jwt, merchant["name"]
    )

    # One fraud check allows one payment attempt
    guard.mark_used(tool_context, merchant_url=merchant_url, checkout_id=checkout_id)
    # An approval is used by this payment; released again below if the payment fails.
    if approval_ref:
        try:
            review_log.claim(approval_ref, checkout_id)
        except review_log.ReviewRefused:
            return _guard_refusal("approval_gone")
        except (ValueError, OSError) as e:
            return _guard_refusal("approval_unreadable", detail=str(e))

    # 6. Send both mandates to the merchant to complete the purchase
    try:
        result = await _ucp.mcp_call(merchant_url, "complete_checkout", {
            "id": checkout_id,
            "checkout": {
                "payment": {
                    "instruments": [{
                        "id": "instr_1",
                        "handler_id": merchant["payment_handlers"][0],
                        "type": "card",
                        "selected": True,
                        "credential": {
                            "type": "ap2_payment_mandate",
                            "token": payment_mandate,
                        },
                    }],
                },
                "ap2": {"checkout_mandate": checkout_mandate},
            },
        })
    except Exception as e:
        # Log the failure, then raise it as before: nothing is hidden
        _log("failed", tool_context, merchant_url, checkout, detail=str(e))
        if approval_ref:
            try:
                review_log.release(approval_ref, checkout_id)
            except (ValueError, OSError):
                pass   # stays "used": the buyer needs a new review (safe side)
        raise
    _log("completed", tool_context, merchant_url, result)
    return json.dumps(_scrub(result, tool_context, "complete_purchase", merchant_url), indent=2)

# --- Reviews (step 6.5): Gemini can appeal and read, never approve -------------------------

def _review_summary(review: dict) -> dict:
    """What the buyer may see of a review: never the reviewer's note or the score."""
    return {
        "review_ref": review["ref"],
        "store": STORE_NAMES.get(review["merchant_url"], review["merchant_url"]),
        "items": [{"product": i["product"], "quantity": i["quantity"]} for i in review["items"]],
        "total": _money(review["amount"]),
    }


async def request_review(review_ref: str, tool_context: ToolContext) -> str:
    """Appeal a blocked order, so a person reviews it. Only when the user asks to appeal.

    Held orders are already waiting for a reviewer and need no appeal. This tool
    cannot approve anything; a person decides later, and get_review_updates shows
    the result.

    Args:
        review_ref: The reference of the blocked order (for example r_1a2b3c4d).
    """
    try:
        review = review_log.appeal(review_ref, tool_context.user_id)
    except review_log.ReviewRefused as e:
        return json.dumps({"appeal": "not_sent", "reason": e.code, "problem": str(e),
                           "next_step": "Tell the user plainly; do not retry."})
    except (ValueError, OSError) as e:
        return json.dumps({"appeal": "not_sent", "reason": "review_log_unreadable",
                           "problem": str(e),
                           "next_step": "Tell the user the appeal could not be sent; try later."})
    return json.dumps(_scrub({
        "appeal": "sent", **_review_summary(review), "status": "appealed",
        "next_step": "Tell the user the appeal was sent and a person will review the order. "
                     "Nothing was charged. The result appears in get_review_updates.",
    }, tool_context, "request_review", review["merchant_url"]))


async def get_review_updates(tool_context: ToolContext) -> str:
    """This user's held or appealed orders and reviewers' decisions. Read-only for you.

    Call it at the start of a conversation, and when the user asks about a held or
    blocked order. approved: the user may re-order exactly these items, quantities
    and total at that store once before expires_at (a new checkout; the fraud check
    still runs). rejected: the order will not go ahead. waiting: not decided yet.
    """
    buyer_id = tool_context.user_id
    now = store_log._now()
    try:
        reviews = review_log.for_buyer(buyer_id)
        approved, rejected, waiting = [], [], []
        for review in reviews:
            current = review_log.status(review, now)
            if current == "approved":
                end = review_log.expires_at(review)
                approved.append({**_review_summary(review),
                                 "expires_at": review_log._iso(end)})
            elif current == "rejected" and not review.get("notified_at"):
                rejected.append(_review_summary(review))
            elif current in review_log.NEEDS_DECISION:
                waiting.append({**_review_summary(review), "status": current})
        # A rejection is shown once (blocks nobody appealed are not listed: no reminders).
        for item in rejected:
            review_log.mark_notified(item["review_ref"])
    except (ValueError, OSError, KeyError) as e:
        return json.dumps({"error": f"review updates could not be read ({e})"})
    return json.dumps(_scrub({
        "approved": approved, "rejected": rejected, "waiting": waiting,
        "next_step": "Tell the user about approved and rejected orders, if any (say nothing "
                     "if all lists are empty). For approved: they can re-order exactly the "
                     "same items and quantities at that store before expires_at. Rejected "
                     "orders will not go ahead; do not offer to retry them.",
    }, tool_context, "get_review_updates", None))
