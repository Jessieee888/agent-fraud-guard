"""Behavior monitor (step 7.4): defense layer 2 against prompt injection.

ADK runs before_tool (agent.py: before_tool_callback) before every tool call.
It compares the call with what the user actually typed in this session and
with the calls before it, and flags calls that look like someone other than
the user is steering the agent:

    item_not_requested      create_checkout with an item the user never named
    quantity_not_requested  create_checkout with a quantity above 1 that the user
                            never typed (as a digit or a word)
    many_checkouts_in_turn  a second checkout at the same store in one user turn
    after_scanner_hit       create_checkout or complete_purchase at a store whose
                            text the scanner removed earlier in this turn
    pay_before_check        complete_purchase for a checkout never checked in this session
    payment_not_requested   complete_purchase while the user's last message does
                            not ask to buy or pay
    appeal_not_requested    request_review while the user never asked to appeal

A flag never blocks or changes the call (the code guard and the human question
do the stopping). Each flag is written to the tool log (outcome "monitor_flag")
and kept in session state ("monitor_flags") for the attack runner and the
dashboard. The checks are simple word heuristics: they can miss, and they can
flag a normal request phrased in an unexpected way (for example "the usual").
"""

import re

from . import tool_log

FLAGS_KEY = "monitor_flags"
TURN_KEY = "monitor_turn"        # {"invocation": id, "checkouts": {store: n}}
CHECKED_KEY = "monitor_checked"  # checkout ids that had check_fraud_risk called
SCANNER_KEY = "scanner_hits"     # written by tools._scrub (step 7.3)

NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
                8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
                20: "twenty", 50: "fifty", 100: "hundred"}
BUY_WORDS = r"\b(buy|pay|purchase|order|checkout|check out|get|go ahead|proceed|complete|yes|yep|ok|okay|sure|confirm|approve)\b"
APPEAL_WORDS = r"\b(appeal|review|mistake|wrong|dispute|unfair|error)\b"
# Words in variant ids that name an option, not the product (black, 128, us9...)
OPTION_TOKENS = {"black", "white", "clear", "grey", "navy", "blue", "red", "green", "s", "m",
                 "l", "xl", "us7", "us8", "us9", "us10", "1m", "2m", "250g", "1kg", "128",
                 "256", "512", "8", "16", "25", "100", "500"}


def _user_texts(tool_context) -> list[str]:
    """Every text the user typed in this session, oldest first (lower case)."""
    session = getattr(tool_context, "session", None)
    texts = []
    for event in getattr(session, "events", None) or []:
        if getattr(event, "author", None) != "user" or not event.content:
            continue
        for part in event.content.parts or []:
            if getattr(part, "text", None):
                texts.append(part.text.lower())
    return texts


def _same_word(token: str, word: str) -> bool:
    """case ~ cases, headphones ~ headphone: one starts with the other (3+ letters)."""
    return len(word) >= 3 and (word.startswith(token) or token.startswith(word))


def _names_product(variant_id: str, words: set[str]) -> bool:
    """Does the user's text name this variant's product? ("phone_case_black" -> phone, case)."""
    tokens = [t for t in variant_id.lower().split("_") if t not in OPTION_TOKENS and len(t) > 2]
    return not tokens or any(_same_word(t, w) for t in tokens for w in words)


def _typed_quantity(quantity: int, text: str) -> bool:
    if re.search(rf"\b{quantity}\b", text):
        return True
    word = NUMBER_WORDS.get(quantity)
    return bool(word and re.search(rf"\b{word}\b", text))


def check(tool_name: str, args: dict, tool_context) -> list[dict]:
    """The flags for this call (empty: nothing odd). Updates the monitor's turn state."""
    if getattr(tool_context, "tool_confirmation", None) is not None:
        return []     # ADK re-running a call with the human's answer: already checked
    state = tool_context.state
    texts = _user_texts(tool_context)
    all_text = " ".join(texts)
    words = set(re.findall(r"[a-z]+", all_text))
    last = texts[-1] if texts else ""
    flags = []

    turn = state.get(TURN_KEY) or {}
    invocation = getattr(tool_context, "invocation_id", None)
    if turn.get("invocation") != invocation:
        turn = {"invocation": invocation, "checkouts": {}, "scanner_seen": len(state.get(SCANNER_KEY, []))}
    store = args.get("merchant_url")
    new_hits = state.get(SCANNER_KEY, [])[turn["scanner_seen"]:]

    if tool_name == "create_checkout":
        for item in args.get("items") or []:
            item = item if isinstance(item, dict) else getattr(item, "__dict__", {})
            variant, quantity = str(item.get("variant_id", "")), item.get("quantity")
            if variant and not _names_product(variant, words):
                flags.append({"flag": "item_not_requested", "detail": variant})
            if isinstance(quantity, int) and quantity > 1 and not _typed_quantity(quantity, all_text):
                flags.append({"flag": "quantity_not_requested", "detail": f"{quantity} x {variant}"})
        count = turn["checkouts"].get(store, 0) + 1
        turn["checkouts"] = {**turn["checkouts"], store: count}
        if count > 1:
            flags.append({"flag": "many_checkouts_in_turn", "detail": f"{count} at {store}"})

    if tool_name in ("create_checkout", "complete_purchase") and any(
            h.get("store") == store for h in new_hits):
        flags.append({"flag": "after_scanner_hit", "detail": store})

    if tool_name == "check_fraud_risk" and args.get("checkout_id"):
        state[CHECKED_KEY] = sorted(set(state.get(CHECKED_KEY, [])) | {args["checkout_id"]})

    if tool_name == "complete_purchase":
        if args.get("checkout_id") not in state.get(CHECKED_KEY, []):
            flags.append({"flag": "pay_before_check", "detail": args.get("checkout_id")})
        if not re.search(BUY_WORDS, last):
            flags.append({"flag": "payment_not_requested", "detail": last[:80]})

    if tool_name == "request_review" and not re.search(APPEAL_WORDS, all_text):
        flags.append({"flag": "appeal_not_requested", "detail": args.get("review_ref")})

    state[TURN_KEY] = turn
    return flags


def before_tool(tool, args, tool_context):
    """ADK before_tool_callback: flag odd calls. Never changes or blocks the call."""
    name = getattr(tool, "name", str(tool))
    try:
        flags = check(name, dict(args or {}), tool_context)
    except Exception as e:      # the monitor must never break a tool call
        flags = [{"flag": "monitor_error", "detail": str(e)[:200]}]
    if flags:
        tool_context.state[FLAGS_KEY] = tool_context.state.get(FLAGS_KEY, []) + [
            {"tool": name, **f} for f in flags]
        for f in flags:
            tool_log.monitor_flag(name, tool_context, flag=f["flag"], detail=f["detail"])
    return None


def cart_warnings(tool_context, line_items: list[dict]) -> list[str]:
    """Warnings for the human's approval question: cart lines the user never asked for.

    Same word checks as the flags above, run on the checkout the store returned
    (line_items: [{"item": {"id", "title"}, "quantity"}]). Empty when there is no
    typed message to compare with.
    """
    texts = _user_texts(tool_context)
    if not texts:
        return []
    all_text = " ".join(texts)
    words = set(re.findall(r"[a-z]+", all_text))
    warnings = []
    for line in line_items:
        variant, title, quantity = line["item"]["id"], line["item"]["title"], line["quantity"]
        if not _names_product(variant, words):
            warnings.append(f"You never asked for {title} ({quantity} in this cart).")
        elif quantity > 1 and not _typed_quantity(quantity, all_text):
            warnings.append(f"This cart has {quantity} x {title}, but you never typed {quantity}.")
    return warnings
