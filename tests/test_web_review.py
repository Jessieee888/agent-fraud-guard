"""The reviewer page of the demo website (step 12.5) and the website's own log folder."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from agent_payments import check_log, review_log, store_log, watchlist
from web import auth, limits, notices, paths, review, shop

APP = str(Path(__file__).resolve().parents[1] / "web" / "app.py")
SECRETS = {"reviewer": {"password": "review-pass-1"}, "buyers": {"maya": "maya-pass-1"}}
HARBOR = "http://localhost:8081"
REVIEWER = auth.Login("reviewer", "reviewer")
BUYER = auth.Login("maya", "buyer")


def held(buyer="maya", checkout="chk_1", action="hold"):
    items = [{"variant_id": "headphones_black", "product": "Wireless Headphones", "quantity": 1}]
    ref = review_log.open_review(
        buyer_id=buyer, merchant_url=HARBOR, checkout_id=checkout, items=items, amount=8638,
        score=0.19, api_action=action, rule_hits=[], action=action,
        model_reasons=[{"feature": "count_1h", "text": "2 earlier orders in the last hour.",
                        "push": 0.9, "kind": "behavior", "value": 2}])["ref"]
    store_log.record("checkout_created", buyer_id=buyer, merchant_url=HARBOR,
                     checkout_id=checkout, items=items, amount=8638)
    check_log.record(buyer_id=buyer, merchant_url=HARBOR, checkout_id=checkout,
                     fraud_check="done", items=items, amount=8638, score=0.19,
                     model_action=action, rule_hits=[], action=action,
                     reasons=["The fraud model rated this order as unusual."],
                     model_reasons=[], review_ref=ref, fields={"amount": 86.38}, problem=None)
    return ref


ODD = dict(amount=3000.0, count_1h=6, count_24h=12, secs_since_prev=30.0,
           mean_prev_amount=20.0, card_network="discover", card_type="credit",
           email_domain="protonmail.com")


def paid_unusual(buyer="maya", checkout="chk_9"):
    """A paid order Model A allowed that Model B finds unusual (on the watchlist)."""
    items = [{"variant_id": "phone", "product": "Phone", "quantity": 3}]
    check_log.record(buyer_id=buyer, merchant_url=HARBOR, checkout_id=checkout,
                     fraud_check="done", items=items, amount=300000, score=0.03,
                     model_action="allow", rule_hits=[], action="allow", fields=ODD)
    store_log.record("completed", buyer_id=buyer, merchant_url=HARBOR,
                     checkout_id=checkout, items=items, amount=300000)
    return watchlist.ref_for(buyer, HARBOR, checkout)


def reviewer_page():
    at = AppTest.from_file(APP, default_timeout=30)
    for key, value in SECRETS.items():
        at.secrets[key] = value
    at.run()
    at.text_input(key="username").input("reviewer")
    at.text_input(key="password").input("review-pass-1")
    at.button[0].click()
    return at.run()


# ── the page ───────────────────────────────────────────────

def test_empty_page():
    at = reviewer_page()
    assert not at.exception
    assert at.title[0].value == "Review queue"
    assert [t.label for t in at.tabs] == ["Waiting (0)", "Fraud checks", "Watchlist (0)",
                                          "Feedback"]
    assert any(i.value == "Nothing needs a decision." for i in at.info)


def test_approve_reaches_the_buyer_without_the_note():
    ref = held()
    at = reviewer_page()
    assert at.tabs[0].label == "Waiting (1)"
    assert any(ref in m.value and "maya" in m.value for m in at.markdown)
    at.text_input(key=f"note_{ref}").input("known customer, called her")
    at.button(key=f"approved_{ref}").click()
    at.run()
    assert not at.exception
    assert review_log.get(ref)["status"] == "approved"
    assert review_log.get(ref)["note"] == "known customer, called her"
    assert any("approved" in s.value for s in at.success)
    news = notices.updates("maya")
    assert [i["review_ref"] for i in news["approved"]] == [ref]
    assert "called her" not in str(news)


def test_reject():
    ref = held()
    at = reviewer_page()
    at.button(key=f"rejected_{ref}").click()
    at.run()
    assert review_log.get(ref)["status"] == "rejected"
    assert at.tabs[0].label == "Waiting (0)"


def test_unappealed_block_is_not_in_the_queue():
    held(action="block")
    assert reviewer_page().tabs[0].label == "Waiting (0)"


def test_fraud_checks_and_feedback_tabs_show_the_check():
    held()
    at = reviewer_page()
    assert not at.exception
    assert any(m.label == "hold" and m.value == "1" for m in at.metric)
    assert at.dataframe                                        # checks, flag rate, precision


def test_watchlist_tab_lists_the_paid_unusual_order_and_marks_it():
    ref = paid_unusual()
    at = reviewer_page()
    assert not at.exception
    assert at.tabs[2].label == "Watchlist (1)"
    assert any(ref in m.value and "maya" in m.value for m in at.markdown)
    at.text_input(key=f"wnote_{ref}").input("3 phones, checked with buyer")
    at.button(key=f"fraud_{ref}").click()
    at.run()
    assert not at.exception
    marked = {o["ref"]: o for o in watchlist.watchlist()}[ref]
    assert (marked["verdict"], marked["note"]) == ("fraud", "3 phones, checked with buyer")
    assert at.tabs[2].label == "Watchlist (0)"
    assert any(f"{ref} marked fraud" in s.value for s in at.success)


def test_a_marked_order_cannot_be_marked_again():
    ref = paid_unusual()
    watchlist.mark([ref], "fine")
    at = reviewer_page()
    at.toggle(key="w_marked").set_value(True)
    at.run()
    assert not at.exception
    assert not [b for b in at.button if b.key in (f"fraud_{ref}", f"fine_{ref}")]
    with pytest.raises(watchlist.WatchRefused):
        watchlist.mark([ref], "fraud")
    review.mark(REVIEWER, ref, "fraud", "")      # the page's call: refused, nothing written
    assert {o["ref"]: o for o in watchlist.watchlist()}[ref]["verdict"] == "fine"
    assert len(watchlist.log_path().read_text(encoding="utf-8").splitlines()) == 1


def test_feedback_tab_shows_the_watchlist_numbers_and_why_b_was_wrong():
    watchlist.mark([paid_unusual()], "fine")
    at = reviewer_page()
    assert not at.exception
    headings = [h.value for h in at.subheader]
    assert "Model B watchlist" in headings and "Why B was wrong" in headings
    assert any(m.value == "**B's top reason**" for m in at.markdown)


def test_reset_needs_the_checkbox_and_deletes_only_the_logs():
    held()
    watchlist.mark([paid_unusual()], "fine")
    shop.USAGE.take("maya", limits.Limits())
    used = shop.USAGE.left("maya", limits.Limits())
    at = reviewer_page()
    assert at.button(key="reset").disabled
    at.checkbox(key="reset_sure").check()
    at.run()
    at.button(key="reset").click()
    at.run()
    assert not at.exception
    assert not review_log.log_path().exists() and not store_log.log_path().exists()
    assert not watchlist.log_path().exists()
    assert any("Demo reset" in s.value for s in at.success)
    assert shop.USAGE.left("maya", limits.Limits()) == used    # limits are not reset


def test_download_zip_holds_the_website_logs():
    import io
    import zipfile
    held()
    names = zipfile.ZipFile(io.BytesIO(review.logs_zip(REVIEWER))).namelist()
    assert sorted(names) == ["fraud_checks.jsonl", "purchases.jsonl", "reviews.jsonl"]
    at = reviewer_page()
    assert at.get("download_button")                           # the button is on the page


# ── roles in code ──────────────────────────────────────────

def test_a_buyer_cannot_review_or_reset():
    ref = held()
    with pytest.raises(auth.NotAllowed):
        review.page(BUYER)
    with pytest.raises(auth.NotAllowed):
        review.reset_logs(BUYER)
    with pytest.raises(auth.NotAllowed):
        review.logs_zip(BUYER)
    with pytest.raises(auth.NotAllowed):
        review.decide(BUYER, ref, "approved", "")
    assert review_log.get(ref)["status"] == "pending"
    watched = paid_unusual()
    with pytest.raises(auth.NotAllowed):
        review.mark(BUYER, watched, "fine", "")
    assert not watchlist.log_path().exists()


# ── the website's own log folder ───────────────────────────

def test_website_logs_go_to_logs_web(monkeypatch):
    for name in paths.LOG_FILES:
        monkeypatch.delenv(name, raising=False)
    paths.use_web_logs()
    for name, file in paths.LOG_FILES.items():
        assert Path(os.environ[name]) == paths.WEB_LOGS / file
    assert paths.WEB_LOGS.parent.name == "logs"                 # git-ignored folder


def test_a_path_already_set_is_kept(monkeypatch, tmp_path):
    monkeypatch.setenv("PURCHASE_LOG_PATH", str(tmp_path / "p.jsonl"))
    paths.use_web_logs()
    assert os.environ["PURCHASE_LOG_PATH"] == str(tmp_path / "p.jsonl")
