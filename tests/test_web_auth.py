"""Logins and roles for the demo website (step 12.2): web/auth.py and the login page."""

import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from web import auth

APP = str(Path(__file__).resolve().parents[1] / "web" / "app.py")
SECRETS = {"reviewer": {"password": "review-pass-1"},
           "buyers": {"maya": "maya-pass-1", "Scott": "scott-pass-1"}}


def accounts():
    return auth.load_accounts(SECRETS)


class Clock:
    def __init__(self):
        self.t = 1_000.0

    def __call__(self):
        return self.t


# ── the account list ───────────────────────────────────────

def test_accounts_load_with_case_folded_usernames():
    a = accounts()
    assert a.reviewer_password == "review-pass-1"
    assert a.buyers == {"maya": "maya-pass-1", "scott": "scott-pass-1"}


@pytest.mark.parametrize("secrets, message", [
    ({}, "need a [reviewer] password"),
    ({"reviewer": {"password": "review-pass-1"}}, "need a [reviewer] password"),
    ({"reviewer": {"password": "short"}, "buyers": {"maya": "maya-pass-1"}}, "reviewer password"),
    ({"reviewer": {"password": "review-pass-1"}, "buyers": {}}, "no accounts"),
    ({"reviewer": {"password": "review-pass-1"}, "buyers": {"reviewer": "other-pass-1"}},
     'called "reviewer"'),
    ({"reviewer": {"password": "review-pass-1"}, "buyers": {"Reviewer ": "other-pass-1"}},
     'called "reviewer"'),
    ({"reviewer": {"password": "review-pass-1"}, "buyers": {"maya": "m1", }}, "password for 'maya'"),
    ({"reviewer": {"password": "review-pass-1"}, "buyers": {"maya lee": "maya-pass-1"}},
     "lowercase letters"),
    ({"reviewer": {"password": "review-pass-1"},
      "buyers": {"maya": "maya-pass-1", "MAYA": "maya-pass-2"}}, "listed twice"),
])
def test_bad_account_lists_are_refused(secrets, message):
    with pytest.raises(auth.AccountsError, match=re.escape(message)):
        auth.load_accounts(secrets)


# ── checking a login ───────────────────────────────────────

def test_buyer_and_reviewer_get_their_own_role():
    guard = auth.LoginGuard()
    assert guard.check(accounts(), "maya", "maya-pass-1") == auth.Login("maya", "buyer")
    assert guard.check(accounts(), " SCOTT ", "scott-pass-1") == auth.Login("scott", "buyer")
    assert guard.check(accounts(), "Reviewer", "review-pass-1") == auth.Login("reviewer", "reviewer")


@pytest.mark.parametrize("username, password", [
    ("maya", "scott-pass-1"),          # another buyer's password
    ("maya", "review-pass-1"),         # the reviewer password does not open a buyer account
    ("reviewer", "maya-pass-1"),       # a buyer password does not open the reviewer
    ("nobody", "maya-pass-1"),
    ("maya", ""),
    ("", ""),
])
def test_wrong_logins_are_refused(username, password):
    assert auth.LoginGuard().check(accounts(), username, password) is None


def test_too_many_wrong_passwords_lock_that_username_only():
    clock = Clock()
    guard = auth.LoginGuard(clock=clock)
    for _ in range(auth.MAX_FAILURES):
        assert guard.check(accounts(), "maya", "wrong-pass") is None
    with pytest.raises(auth.NotAllowed, match="Too many wrong passwords"):
        guard.check(accounts(), "maya", "maya-pass-1")          # even the right password
    assert guard.check(accounts(), "scott", "scott-pass-1").role == "buyer"
    clock.t += auth.LOCK_SECONDS
    assert guard.check(accounts(), "maya", "maya-pass-1").role == "buyer"


def test_a_good_login_clears_earlier_failures():
    guard = auth.LoginGuard()
    for _ in range(auth.MAX_FAILURES - 1):
        guard.check(accounts(), "maya", "wrong-pass")
    guard.check(accounts(), "maya", "maya-pass-1")
    assert guard.check(accounts(), "maya", "wrong-pass") is None   # 1 failure, not locked
    assert guard.locked_for("maya") == 0


def test_require_role_refuses_the_other_role():
    buyer, reviewer = auth.Login("maya", "buyer"), auth.Login("reviewer", "reviewer")
    assert auth.require_role(buyer, "buyer") is buyer
    assert auth.require_role(reviewer, "reviewer") is reviewer
    for login, role in ((buyer, "reviewer"), (reviewer, "buyer"), (None, "buyer")):
        with pytest.raises(auth.NotAllowed):
            auth.require_role(login, role)


def test_example_secrets_file_is_a_valid_account_list():
    import tomllib
    path = Path(APP).parent / "secrets.example.toml"
    assert auth.load_accounts(tomllib.loads(path.read_text(encoding="utf-8"))).buyers


# ── the login page ─────────────────────────────────────────

def app(secrets=SECRETS):
    at = AppTest.from_file(APP, default_timeout=30)
    for key, value in secrets.items():
        at.secrets[key] = value
    return at.run()


def log_in(at, username, password):
    at.text_input(key="username").input(username)
    at.text_input(key="password").input(password)
    at.button[0].click()
    return at.run()


def test_page_starts_at_the_login_form():
    at = app()
    assert not at.exception
    assert [t.label for t in at.text_input] == ["Username", "Password"]
    assert at.title[0].value == "Demo shop"


def test_buyer_sees_only_the_shop():
    at = log_in(app(), "maya", "maya-pass-1")
    assert not at.exception
    assert at.title[0].value == "Shop"
    assert "Review queue" not in [t.value for t in at.title]
    assert "**maya** (Buyer)" in at.caption[0].value


def test_reviewer_sees_only_the_review_queue():
    at = log_in(app(), "reviewer", "review-pass-1")
    assert not at.exception
    assert at.title[0].value == "Review queue"
    assert "Shop" not in [t.value for t in at.title]


def test_wrong_password_shows_an_error_and_stays_logged_out():
    at = log_in(app(), "maya", "nope-nope")
    assert at.error[0].value == "Wrong username or password."
    assert "login" not in at.session_state


def test_log_out_goes_back_to_the_login_form():
    at = log_in(app(), "maya", "maya-pass-1")
    at.button(key="logout").click()
    at.run()
    assert "login" not in at.session_state
    assert at.title[0].value == "Demo shop"


def test_missing_accounts_refuse_every_login():
    at = app(secrets={"buyers": {"maya": "maya-pass-1"}})
    assert "accounts are not set up correctly" in at.error[0].value
    assert not at.text_input


def test_password_is_not_kept_after_login():
    at = log_in(app(), "maya", "maya-pass-1")
    assert "password" not in at.session_state
    assert at.session_state["login"] == auth.Login("maya", "buyer")
