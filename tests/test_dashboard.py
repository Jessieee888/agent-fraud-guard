"""Step 10.4: the reviewer dashboard, on 20 known checkouts (Streamlit AppTest, no browser)."""

import pytest
from streamlit.testing.v1 import AppTest

from agent_payments import check_log, review_log, store_log, watchlist

from pathlib import Path

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")
T0 = 1_798_000_000.0                       # 2026-12-23 (UTC)
HARBOR = "http://localhost:8081"
ITEMS = [{"variant_id": "headphones", "product": "Headphones", "quantity": 1}]
NORMAL = dict(amount=50.0, count_1h=0, count_24h=1, secs_since_prev=20000.0,
              mean_prev_amount=55.0, card_network="visa", card_type="debit",
              email_domain="gmail.com")
ODD = dict(amount=3000.0, count_1h=6, count_24h=12, secs_since_prev=30.0,
           mean_prev_amount=20.0, card_network="discover", card_type="credit",
           email_domain="protonmail.com")
REASON = {"text": "Order amount: $79.99.", "kind": "amount", "push": 0.4}


class Clock:
    t = T0


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    Clock.t = T0
    monkeypatch.setattr(store_log, "_now", lambda: Clock.t)


def checkout(n, action, *, fields=NORMAL, paid=False, buyer="alice", outcome="done",
             rule_hits=()):
    """Checkout chk_<n>: its fraud check, its review if held or blocked, its payment."""
    Clock.t = T0 + n * 60
    ref = None
    if action in ("hold", "block"):
        ref = review_log.open_review(
            buyer_id=buyer, merchant_url=HARBOR, checkout_id=f"chk_{n}", items=ITEMS,
            amount=int(fields["amount"] * 100), score=0.2, api_action=action,
            rule_hits=list(rule_hits), action=action, model_reasons=[REASON])["ref"]
    check_log.record(buyer_id=buyer, merchant_url=HARBOR, checkout_id=f"chk_{n}",
                     fraud_check=outcome, items=ITEMS, amount=int(fields["amount"] * 100),
                     score=None if outcome != "done" else 0.2,
                     model_action=None if outcome != "done" else action,
                     rule_hits=list(rule_hits), action=None if outcome != "done" else action,
                     reasons=["The amount is higher than usual."], model_reasons=[REASON],
                     review_ref=ref, fields=fields, problem=None if outcome == "done" else "down")
    if paid:
        store_log.record("completed", buyer_id=buyer, merchant_url=HARBOR,
                         checkout_id=f"chk_{n}", items=ITEMS, amount=int(fields["amount"] * 100))
    return ref


def seed_20():
    """12 allow (11 paid, 1 of them odd), 3 confirm (2 paid), 3 hold, 1 block, 1 unavailable."""
    refs = {}
    for n in range(11):
        checkout(n, "allow", paid=True)
    checkout(11, "allow", paid=True, fields=ODD, buyer="bot")
    checkout(12, "confirm", paid=True)
    checkout(13, "confirm", paid=True)
    checkout(14, "confirm", paid=False)
    refs["hold_a"] = checkout(15, "hold")
    refs["hold_b"] = checkout(16, "hold", buyer="bob",
                              rule_hits=[{"rule": "large_quantity", "action": "confirm",
                                          "reason": "11 of one item."}])
    refs["hold_c"] = checkout(17, "hold")
    refs["block"] = checkout(18, "block")
    checkout(19, None, outcome="unavailable")
    review_log.decide(refs["hold_c"], "rejected")
    return refs


def app():
    at = AppTest.from_file(APP, default_timeout=120)
    return at.run()


def metrics(at):
    return {m.label: int(m.value) for m in at.metric}


def test_empty_logs_show_empty_states():
    at = app()
    assert not at.exception and not at.error
    infos = " ".join(i.value for i in at.info)
    assert "No fraud checks logged yet" in infos
    assert "Nothing needs a decision" in infos
    assert "Nothing on the watchlist" in infos
    assert "No reviews yet" in infos


def test_counts_per_tier_and_default_filter_on_20_known_checkouts():
    seed_20()
    at = app()
    assert not at.exception
    assert metrics(at) == {"allow": 12, "confirm": 3, "hold": 3, "block": 1, "not scored": 1}
    table = at.dataframe[0].value
    assert len(table) == 7                                  # confirm + hold + block by default
    assert set(table["action"]) == {"confirm", "hold", "block"}
    assert "Review queue (2)" in [t.label for t in at.tabs]   # 2 pending holds; the block is not appealed


def test_filters_change_the_table():
    seed_20()
    at = app()
    at.multiselect(key="f_action").set_value(["allow", "not scored"]).run()
    table = at.dataframe[0].value
    assert len(table) == 13
    at.multiselect(key="f_buyer").set_value(["bot"]).run()
    table = at.dataframe[0].value
    assert list(table["buyer"]) == ["bot"]
    assert table["paid"].iloc[0] == "paid"


def test_detail_view_shows_reasons_rules_and_review():
    seed_20()
    at = app()
    at.multiselect(key="f_buyer").set_value(["bob"]).run()
    text = " ".join(m.value for m in at.markdown)
    assert "large_quantity" in text and "Order amount: $79.99." in text
    assert "The amount is higher than usual." in text and "pending" in text


def test_approve_and_reject_from_the_queue():
    refs = seed_20()
    at = app()
    at.text_input(key=f"note_{refs['hold_a']}").set_value("known buyer")
    at.button(key=f"approved_{refs['hold_a']}").click().run()
    at.button(key=f"rejected_{refs['hold_b']}").click().run()
    assert review_log.status(review_log.get(refs["hold_a"])) == "approved"
    assert review_log.get(refs["hold_a"])["note"] == "known buyer"
    assert review_log.status(review_log.get(refs["hold_b"])) == "rejected"
    assert "Nothing needs a decision." in " ".join(i.value for i in at.info)


def test_block_needs_an_appeal_before_it_is_in_the_queue():
    refs = seed_20()
    at = app()
    assert f"approved_{refs['block']}" not in [b.key for b in at.button]
    review_log.appeal(refs["block"], "alice")
    at = app()
    assert f"approved_{refs['block']}" in [b.key for b in at.button]


def test_watchlist_lists_the_odd_paid_order_and_marks_it():
    seed_20()
    [listed] = watchlist.watchlist()
    assert listed["buyer_id"] == "bot"
    at = app()
    assert "bot (1 order)" in [s.value for s in at.subheader]
    at.button(key=f"fraud_{listed['ref']}").click().run()
    [marked] = watchlist.watchlist()
    assert marked["verdict"] == "fraud"
    assert "Every listed order is marked." in " ".join(i.value for i in at.info)


def test_feedback_tab_numbers():
    refs = seed_20()
    review_log.decide(refs["hold_a"], "approved")
    at = app()
    frames = [d.value for d in at.dataframe]
    rates = next(f for f in frames if "flag rate" in f.columns)
    total = rates[rates["day"] == "all"].iloc[0]
    assert total["checks"] == 19 and total["flag rate"] == "37%"      # 7 of 19
    precision = next(f for f in frames if "precision" in f.columns)
    total = precision[precision[""] == "all"].iloc[0]
    assert (total["rejected"], total["approved"], total["pending"]) == (1, 1, 1)
    assert total["precision"] == "50%"
    watch = next(f for f in frames if "share fraud" in f.columns)
    assert watch[watch["day"] == "all"].iloc[0]["on list"] == 1


def test_feedback_tab_shows_why_b_was_wrong():
    seed_20()
    [listed] = watchlist.watchlist()
    watchlist.mark([listed["ref"]], "fine", "real buyer")
    at = app()
    assert not at.exception
    assert "Why B was wrong" in [s.value for s in at.subheader]
    groups = [d.value for d in at.dataframe if "trust" in d.value.columns]
    assert len(groups) == 3                                   # reason, buyer type, profile
    assert all(g.iloc[0]["fine"] == 1 and g.iloc[0]["trust"] == "fewer than 10 marks"
               for g in groups)


def test_restart_keeps_everything():
    refs = seed_20()
    at = app()
    at.button(key=f"rejected_{refs['hold_a']}").click().run()
    restarted = app()                                         # a new session
    assert f"approved_{refs['hold_a']}" not in [b.key for b in restarted.button]
    assert metrics(restarted)["hold"] == 3


def test_broken_log_shows_an_error_not_an_empty_page(check_log_file):
    check_log_file.write_text("{oops\n", encoding="utf-8")
    at = app()
    assert any("Cannot read the logs" in e.value for e in at.error)
    assert not at.dataframe
