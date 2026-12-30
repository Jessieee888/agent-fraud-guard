"""The private demo website (step 12): login, then the shop or the review queue.

    Locally:  uv run streamlit run web/app.py --server.address localhost   (needs .streamlit/secrets.toml, git-ignored;
              copy web/secrets.example.toml and change the passwords)
    Online:   Streamlit Community Cloud, entrypoint web/app.py, accounts in its Secrets box.

Who sees what is decided by the login (web/auth.py): a buyer sees only the shop, the
"reviewer" sees only the review queue. The pages are web/shop.py and web/review.py.
"""

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web import auth, paths  # noqa: E402

st.set_page_config(page_title="Agent fraud guard: demo shop", page_icon="🛒")

KEYS = ("GOOGLE_API_KEY", "FRAUD_API_URL", "FRAUD_API_KEY", "AGENT_MODEL")
paths.use_web_logs()


def load_keys() -> None:
    """Keys for the agent, before it is imported (the model name is read at import).

    Online they come from Streamlit Secrets; locally from agent_payments/.env, like
    scripts/chat.py. A value already in the environment is never replaced. Never shown.
    """
    try:
        for key in KEYS:
            if key in st.secrets:
                os.environ.setdefault(key, str(st.secrets[key]))
    except FileNotFoundError:
        pass
    from dotenv import load_dotenv
    load_dotenv(ROOT / "agent_payments" / ".env", override=False)


@st.cache_resource
def login_guard() -> auth.LoginGuard:
    """One guard for the whole app: every visitor shares the wrong-password counts."""
    return auth.LoginGuard()


def accounts() -> auth.Accounts | None:
    try:
        return auth.load_accounts(st.secrets)
    except (auth.AccountsError, FileNotFoundError) as e:
        st.error(f"The website's accounts are not set up correctly: {e}")
        return None


BANNER = ("**Demo only.** Made-up stores, products and payment profiles; no real money "
          "and no real cards. Each purchase is checked for fraud risk before payment. "
          "Orders, histories and reviews are kept only until the website restarts.")


def login_page() -> None:
    st.title("Demo shop")
    known = accounts()
    if known is None:
        return
    with st.form("login_form"):
        username = st.text_input("Username", key="username")
        password = st.text_input("Password", type="password", key="password")
        submitted = st.form_submit_button("Log in")
    if not submitted:
        return
    try:
        login = login_guard().check(known, username, password)
    except auth.NotAllowed as e:
        st.error(str(e))
        return
    if login is None:
        st.error("Wrong username or password.")
        return
    st.session_state["login"] = login
    st.rerun()


def header(login: auth.Login) -> None:
    left, right = st.columns([4, 1])
    role = "Reviewer" if login.role == "reviewer" else "Buyer"
    left.caption(f"Logged in as **{login.username}** ({role})")
    if right.button("Log out", key="logout"):
        st.session_state.clear()
        st.rerun()


def shop_page(login: auth.Login) -> None:
    auth.require_role(login, "buyer")
    from web import limits
    try:
        rules = limits.load_limits(st.secrets)
    except FileNotFoundError:
        rules = limits.Limits()
    except ValueError as e:
        st.error(f"The website's limits are not set up correctly: {e}")
        return
    load_keys()
    from web import shop
    shop.page(login, rules)


def reviewer_page(login: auth.Login) -> None:
    auth.require_role(login, "reviewer")
    from web import review
    review.page(login)


def main() -> None:
    st.info(BANNER)
    login = st.session_state.get("login")
    if login is None:
        login_page()
        return
    header(login)
    if login.role == "buyer":
        shop_page(login)
    else:
        reviewer_page(login)


main()
