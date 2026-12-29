"""The shop page of the demo website (step 12.3): profile, review news, chat with the agent.

Only a buyer login gets here (web/app.py), and every action checks the role again in
code (auth.require_role): sending a message, answering a payment question, appealing.
The buyer ID is the login's username, passed to the agent as the session's user_id.
"""

import threading
import time

import streamlit as st

from agent_payments import buyer_profile, review_log
from web import auth, gemini_log, limits, notices
from web.engine import Engine, Pending

ENGINE: Engine | None = None        # one for the whole app; tests put a fake one here
USAGE = limits.Usage()              # today's message counts, shared by all visitors
_engine_lock = threading.Lock()

ACTION_LABEL = {"allow": "allow", "confirm": "confirm", "hold": "hold for review",
                "block": "block"}


def engine() -> Engine:
    global ENGINE
    with _engine_lock:
        if ENGINE is None:
            ENGINE = Engine()
        return ENGINE


# ── profile ────────────────────────────────────────────────

def profile_section(login: auth.Login) -> bool:
    """Ask for a made-up payment profile once. True when the buyer has one."""
    current = buyer_profile.profile_label(login.username)
    if current:
        st.caption(f"Payment profile (made up): {current}")
        return True
    st.subheader("Choose a payment profile")
    st.write("The fraud model uses three facts a real shop knows from your saved card and "
             "account: card network, card type and email domain. Pick a made-up one. There "
             "are no card numbers, no real emails, and no real money.")
    choice = st.selectbox("Profile", list(buyer_profile.CHOICES), key="profile_choice")
    if st.button("Use this profile", key="profile_save"):
        auth.require_role(login, "buyer")
        buyer_profile.set_profile(login.username, choice)
        st.rerun()
    return False


# ── review news ────────────────────────────────────────────

def _when(ts: float) -> str:
    from datetime import datetime, timezone
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%d %b %H:%M UTC")


def _order(summary: dict) -> str:
    return f"{notices.items_text(summary)} at {summary['store']}, {summary['total']}"


@st.fragment(run_every=30)
def news_section(login: auth.Login) -> None:
    """Your orders: decisions and waiting orders, re-read every 30 seconds."""
    try:
        news = notices.updates(login.username)
    except (ValueError, OSError) as e:
        st.error(f"Your order news cannot be read right now ({e}).")
        return
    shown = st.session_state.setdefault("rejected_shown", {})
    for item in news["rejected"]:                      # shown once in the log, kept on screen
        shown[item["review_ref"]] = item
    seen = st.session_state.setdefault("approvals_seen", set())
    if not (news["approved"] or shown or news["waiting"] or news["blocked"]):
        return
    st.subheader("Your orders")
    for item in news["approved"]:
        ref = item["review_ref"]
        if ref not in seen:
            seen.add(ref)
            st.toast(f"Order {ref} was approved.")
        st.success(f"**Approved** ({ref}): {_order(item)}. You can buy exactly this again "
                   f"once, until {_when(item['expires_at'])}.")
    for ref, item in shown.items():
        st.error(f"**Rejected** ({ref}): {_order(item)}. This order will not go ahead.")
    for item in news["waiting"]:
        word = "appealed, waiting for a reviewer" if item["status"] == "appealed" \
            else "held, waiting for a reviewer"
        st.info(f"**{word.capitalize()}** ({item['review_ref']}): {_order(item)}.")
    for item in news["blocked"]:
        ref = item["review_ref"]
        st.warning(f"**Blocked** ({ref}): {_order(item)}. You can ask a person to review it.")
        if st.button("Appeal", key=f"appeal_{ref}"):
            appeal(login, ref)


def appeal(login: auth.Login, ref: str) -> None:
    auth.require_role(login, "buyer")
    try:
        review_log.appeal(ref, login.username)
    except review_log.ReviewRefused as e:
        st.error(str(e))
        return
    st.session_state["flash"] = f"Appeal sent for {ref}. A person will review it."
    st.rerun()


# ── chat ───────────────────────────────────────────────────

def fraud_card(check: dict) -> None:
    if check.get("fraud_check") != "done":
        st.error("**Fraud check could not run**, so nothing will be paid. "
                 f"({check.get('problem', 'no answer')})")
        return
    action = check.get("action")
    text = f"**Fraud check: {ACTION_LABEL.get(action, action)}** (risk score " \
           f"{check.get('risk_score', 0):.3f})"
    reasons = check.get("reasons") or []
    if reasons:
        text += "\n" + "\n".join(f"- {r}" for r in reasons)
    ref = check.get("review_ref")
    if action == "hold":
        text += f"\n\nHeld for review ({ref}). Nothing was paid. The decision appears " \
                "under Your orders."
        st.warning(text)
    elif action == "block":
        text += f"\n\nBlocked ({ref}). Nothing was paid. You can appeal under Your orders."
        st.error(text)
    elif action == "confirm":
        st.info(text)
    else:
        st.success(text)


def show_steps(steps: list[dict]) -> None:
    for step in steps:
        if step["kind"] == "call":
            st.caption(f"🔧 {step['tool']}")
        elif step["kind"] == "fraud":
            fraud_card(step["check"])
        elif step["kind"] == "text":
            st.markdown(step["text"])


def _session(login: auth.Login) -> str:
    if "chat_sid" not in st.session_state:
        st.session_state["chat_sid"] = engine().new_session(login.username)
        st.session_state["history"] = []
        st.session_state["pending"] = []
        st.session_state["answers"] = []
    return st.session_state["chat_sid"]


def failure_text(error: Exception) -> str:
    """A plain sentence for a failed agent turn. Nothing is paid without the buyer's yes."""
    code = getattr(error, "code", None)
    if code == 503:
        why = "Gemini is busy right now (high demand on Google's side). Try again in a minute."
    elif code == 429:
        why = ("The free Gemini quota is used up for now (per minute or per day). Try again "
               "in a minute; if it keeps failing, try again tomorrow.")
    elif isinstance(error, TimeoutError):
        why = "The agent took too long to answer. Try again."
    else:
        why = f"The agent could not answer ({type(error).__name__}). Try again later."
    return (f"{why} Nothing was paid. If a payment question was open, ask the agent again "
            "to pay and it will ask you again.")


def _run_turn(login: auth.Login, stream, sid: str) -> None:
    """Run one agent turn and show each step as it happens; errors are shown, not raised.

    stream: a function giving the engine's items (steps and Pending questions) as they come.
    After a failure the open payment question is dropped: its answers were already sent,
    so keeping it would leave the page waiting for an answer that cannot be given.
    """
    started = time.time()
    steps, pending, error = [], [], None
    with st.chat_message("assistant"):
        live = st.container()
        working = st.empty()
        working.caption("⏳ The agent is working... (each step appears as it happens; the "
                        "first fraud check of the day can take about 30 seconds)")
        try:
            for item in stream():
                if isinstance(item, Pending):
                    pending.append(item)
                else:
                    steps.append(item)
                    with live:
                        show_steps([item])
        except Exception as e:  # Gemini busy or out of quota, timeout: say so; nothing was paid
            error = failure_text(e)
        working.empty()
    entry = {"role": "agent", "steps": steps,
             "timing": gemini_log.summary(gemini_log.calls_since(sid, started))}
    if error:
        entry["error"] = error
        pending = []
    st.session_state["history"].append(entry)
    st.session_state["pending"] = pending
    st.session_state["answers"] = []


def chat_section(login: auth.Login, rules: limits.Limits) -> None:
    sid = _session(login)
    top = st.columns([4, 1])
    top[0].subheader("Chat with the shopping agent")
    if top[1].button("New chat", key="new_chat"):
        for key in ("chat_sid", "history", "pending", "answers"):
            st.session_state.pop(key, None)
        st.rerun()
    st.caption("Stores: Harbor Goods and Lantern Market (made up). Try: "
               "\"buy one 250 g coffee from Harbor Goods\".")
    left = USAGE.left(login.username, rules)
    try:
        paid = limits.purchases_today()
    except (ValueError, OSError):
        paid = rules.daily_purchases           # broken log: count it as full (fail closed)
    st.caption(f"Today: you have {left['buyer']} of {rules.buyer_daily_messages} messages "
               f"left; the website has {left['site']} of {rules.daily_messages} messages and "
               f"{max(0, rules.daily_purchases - paid)} of {rules.daily_purchases} paid orders "
               f"left. {limits.RESET_TEXT}")

    for entry in st.session_state["history"]:
        with st.chat_message("assistant" if entry["role"] == "agent" else "user"):
            if entry["role"] == "user":
                st.markdown(entry["text"])
            elif entry["role"] == "answer":
                st.caption(entry["question"])
                st.markdown("✅ **Approved payment**" if entry["approved"] else "❌ **Rejected**")
            else:
                show_steps(entry["steps"])
                if entry.get("error"):
                    st.error(entry["error"])
                if entry.get("timing"):
                    st.caption(f"⏱ {entry['timing']}")

    pending = st.session_state["pending"]
    answers = st.session_state["answers"]
    if pending:
        question = pending[len(answers)]
        try:
            full = limits.purchase_refusal(rules)
        except (ValueError, OSError):
            full = "The purchase log cannot be read, so no payment can be approved now."
        with st.chat_message("assistant"):
            st.warning(question.question)
            if full:
                st.error(full)
            yes, no = st.columns(2)
            choice = None
            if yes.button("Approve payment", key=f"yes_{question.call_id}", type="primary",
                          disabled=bool(full)):
                choice = True
            if no.button("Reject", key=f"no_{question.call_id}"):
                choice = False
        if choice is True and full:            # checked again in code, not only the button
            choice = None
        if choice is not None:
            auth.require_role(login, "buyer")
            answers.append(choice)
            st.session_state["history"].append(
                {"role": "answer", "question": question.question, "approved": choice})
            if len(answers) == len(pending):
                USAGE.take(login.username, rules, answer=True)
                _run_turn(login, lambda: engine().answer_stream(login.username, sid, pending,
                                                                answers), sid)
            st.rerun()

    refusal = USAGE.refusal(login.username, rules)
    if refusal and not pending:
        st.info(refusal)
    text = st.chat_input("Message the agent", disabled=bool(pending or refusal),
                         max_chars=rules.max_chars, key="chat_text")
    if text and text.strip():
        auth.require_role(login, "buyer")
        text = text.strip()
        refusal = limits.message_refusal(text, rules) or USAGE.take(login.username, rules)
        if refusal:                            # checked again in code, not only the screen
            st.session_state["flash_error"] = refusal
            st.rerun()
        st.session_state["history"].append({"role": "user", "text": text})
        with st.chat_message("user"):
            st.markdown(text)
        _run_turn(login, lambda: engine().send_stream(login.username, sid, text), sid)
        st.rerun()


def page(login: auth.Login, rules: limits.Limits | None = None) -> None:
    auth.require_role(login, "buyer")
    rules = rules or limits.Limits()
    st.title("Shop")
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))
    if "flash_error" in st.session_state:
        st.error(st.session_state.pop("flash_error"))
    if not profile_section(login):
        return
    news_section(login)
    chat_section(login, rules)

