"""Daily limits of the demo website (step 12.4): web/limits.py and the shop page."""

import pytest
from streamlit.testing.v1 import AppTest
from test_web_shop import APP, SECRETS, events
from test_web_shop import engine  # noqa: F401  (the fixture)

from agent_payments import store_log
from web import limits, shop

DAY = 1_800_000_000.0          # 2027-01-15, 08:00 UTC


class Clock:
    def __init__(self, t=DAY):
        self.t = t

    def __call__(self):
        return self.t


# ── settings ───────────────────────────────────────────────

def test_defaults_and_overrides():
    assert limits.load_limits({}) == limits.Limits(40, 15, 15, 500)
    assert limits.load_limits({"limits": {"daily_purchases": 3}}).daily_purchases == 3


@pytest.mark.parametrize("table, message", [
    ({"daily_messages": 0}, "at least 1"),
    ({"daily_messages": "40"}, "whole number"),
    ({"daily_messages": True}, "whole number"),
    ({"daily_mesages": 40}, "unknown"),
])
def test_bad_limit_settings_are_refused(table, message):
    with pytest.raises(ValueError, match=message):
        limits.load_limits({"limits": table})


# ── message counts ─────────────────────────────────────────

def test_buyer_limit_then_site_limit():
    rules = limits.Limits(daily_messages=3, buyer_daily_messages=2)
    usage = limits.Usage(clock=Clock())
    assert usage.take("maya", rules) is None
    assert usage.take("maya", rules) is None
    assert "You reached today's limit of 2" in usage.take("maya", rules)
    assert usage.left("maya", rules) == {"buyer": 0, "site": 1}
    assert usage.take("scott", rules) is None
    assert "all visitors" in usage.take("lee", rules)              # site full
    assert usage.site == 3                                          # refusals not counted


def test_answers_are_counted_but_never_refused():
    rules = limits.Limits(daily_messages=1, buyer_daily_messages=1)
    usage = limits.Usage(clock=Clock())
    usage.take("maya", rules)
    assert usage.take("maya", rules, answer=True) is None          # saying no must work
    assert usage.site == 2 and usage.refusal("maya", rules)


def test_counts_start_again_the_next_utc_day():
    rules = limits.Limits(buyer_daily_messages=1)
    clock = Clock()
    usage = limits.Usage(clock=clock)
    usage.take("maya", rules)
    assert usage.refusal("maya", rules)
    clock.t += 86_400
    assert usage.refusal("maya", rules) is None


def test_message_length():
    rules = limits.Limits(max_chars=10)
    assert limits.message_refusal("x" * 10, rules) is None
    assert "at most 10" in limits.message_refusal("x" * 11, rules)


# ── paid orders ────────────────────────────────────────────

def _paid(buyer, ts, event="completed", n=1):
    store_log._now = lambda: ts
    store_log.record(event, buyer_id=buyer, merchant_url="http://localhost:8081",
                     checkout_id=f"c{n}_{buyer}_{event}", amount=1618,
                     items=[{"variant_id": "coffee_250g", "product": "coffee", "quantity": 1}])


def test_purchases_today_counts_paid_orders_of_every_buyer_today_only(monkeypatch):
    monkeypatch.setattr(store_log, "_now", store_log._now)
    _paid("maya", DAY)
    _paid("scott", DAY + 60)
    _paid("maya", DAY + 120, event="checkout_created")             # not paid
    _paid("maya", DAY - 86_400, n=2)                               # yesterday
    assert limits.purchases_today(DAY + 300) == 2
    rules = limits.Limits(daily_purchases=2)
    assert "limit of 2 paid orders" in limits.purchase_refusal(rules, DAY + 300)
    assert limits.purchase_refusal(limits.Limits(daily_purchases=3), DAY + 300) is None


# ── the page ───────────────────────────────────────────────

@pytest.fixture
def open_page(engine, monkeypatch):  # noqa: F811
    """Log in as maya with a profile, with the given [limits] in Secrets."""
    monkeypatch.setattr(shop, "ENGINE", engine)
    monkeypatch.setattr(shop, "USAGE", limits.Usage())

    def make(table=None):
        at = AppTest.from_file(APP, default_timeout=60)
        for key, value in {**SECRETS, **({"limits": table} if table else {})}.items():
            at.secrets[key] = value
        at.run()
        at.text_input(key="username").input("maya")
        at.text_input(key="password").input("maya-pass-1")
        at.button[0].click()
        return at.run()
    return make


def test_page_shows_the_banner_and_what_is_left(open_page):
    at = open_page()
    assert "Demo only" in at.info[0].value
    assert any("you have 15 of 15 messages left" in c.value for c in at.caption)


def test_page_stops_messages_at_the_buyer_limit(open_page):
    at = open_page({"buyer_daily_messages": 1})
    at.chat_input(key="chat_text").set_value("buy one 250 g coffee from Harbor Goods")
    at.run()
    next(b for b in at.button if b.label == "Reject").click()     # answer: still allowed
    at.run()
    assert not at.exception
    assert any("You reached today's limit of 1 messages" in i.value for i in at.info)
    assert at.chat_input(key="chat_text").disabled


def test_page_box_cuts_messages_at_max_chars(open_page):
    """Streamlit's box keeps only max_chars characters; limits.message_refusal is the
    code check behind it (tested above)."""
    at = open_page({"max_chars": 20})
    assert at.chat_input(key="chat_text").proto.max_chars == 20
    at.chat_input(key="chat_text").set_value("x" * 21)
    at.run()
    assert "x" * 20 in [m.value for m in at.markdown]
    assert "x" * 21 not in [m.value for m in at.markdown]


def test_page_disables_approve_at_the_purchase_limit(open_page, monkeypatch):
    at = open_page({"daily_purchases": 1})
    at.chat_input(key="chat_text").set_value("buy one 250 g coffee from Harbor Goods")
    at.run()
    next(b for b in at.button if b.label == "Approve payment").click()
    at.run()
    assert events("maya") == ["checkout_created", "completed"]
    at.chat_input(key="chat_text").set_value("buy one 250 g coffee from Harbor Goods")
    at.run()
    approve = next(b for b in at.button if b.label == "Approve payment")
    assert approve.disabled
    assert any("limit of 1 paid orders" in e.value for e in at.error)
    reject = next(b for b in at.button if b.label == "Reject")
    assert not reject.disabled
