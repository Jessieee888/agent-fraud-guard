"""Step 10.3: Model B watchlist of paid orders, B reasons, verdicts and the report."""

import json

import numpy as np
import pandas as pd
import pytest

from agent_payments import check_log, feedback, store_log, watchlist
from fraud_api.schemas import Checkout
from scripts import feedback_report
from scripts import review as review_script
from training import model_b

DAY1 = 1_798_000_000.0                       # 2026-12-23 (UTC)
DAY2 = DAY1 + 86_400
STORE = "http://localhost:8081"
ITEMS = [{"variant_id": "headphones", "product": "Headphones", "quantity": 1}]

NORMAL = dict(amount=50.0, count_1h=0, count_24h=1, secs_since_prev=20000.0,
              mean_prev_amount=55.0, card_network="visa", card_type="debit",
              email_domain="gmail.com")
ODD = dict(amount=3000.0, count_1h=6, count_24h=12, secs_since_prev=30.0,
           mean_prev_amount=20.0, card_network="discover", card_type="credit",
           email_domain="protonmail.com")
ODD_FIRST = dict(amount=4000.0, count_1h=0, count_24h=0, secs_since_prev=None,
                 mean_prev_amount=None, card_network="american express", card_type="credit",
                 email_domain="protonmail.com")


class Clock:
    t = DAY1


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    Clock.t = DAY1
    monkeypatch.setattr(store_log, "_now", lambda: Clock.t)


def order(n, fields, *, action="allow", paid=True, buyer="alice", at=DAY1,
          approval_ref=None, outcome="done"):
    """A logged fraud check for checkout chk_<n>, and its payment if paid."""
    Clock.t = at
    check_log.record(buyer_id=buyer, merchant_url=STORE, checkout_id=f"chk_{n}",
                     fraud_check=outcome, items=ITEMS, amount=int(fields["amount"] * 100),
                     score=0.01, model_action=action, rule_hits=[], action=action,
                     fields=fields, approval_ref=approval_ref)
    if paid:
        Clock.t = at + 30
        store_log.record("completed", buyer_id=buyer, merchant_url=STORE,
                         checkout_id=f"chk_{n}", items=ITEMS, amount=int(fields["amount"] * 100))
    return watchlist.ref_for(buyer, STORE, f"chk_{n}")


def refs(orders):
    return {o["ref"] for o in orders}


# ---- the reference file -------------------------------------------------------

def test_reference_belongs_to_the_frozen_model_b_and_its_train_rows():
    forest, record, ref, _ = watchlist._models()
    assert ref["model_sha"] == record["model_sha"]
    assert ref["rows"] == record["train_rows_used"]
    assert ref["watch_rate"] == 0.035
    grid = ref["score_grid"]
    assert len(grid) == 1001 and grid == sorted(grid)
    # the line sits at the 96.5th percentile of train scores (grid step 0.1%)
    assert grid[965] == pytest.approx(ref["line"], abs=1e-12)
    assert set(ref["features"]) == set(model_b.B_COLUMNS)


def test_reference_for_another_model_b_is_refused(tmp_path):
    import shutil
    for name in ("model_b.joblib", "model_b.json", "model_b_reference.json",
                 "model_a.txt", "feature_list.json", "categories.json"):
        shutil.copy(watchlist.ARTIFACTS / name, tmp_path / name)
    ref = json.loads((tmp_path / "model_b_reference.json").read_text(encoding="utf-8"))
    ref["model_sha"] = "000000000000"
    (tmp_path / "model_b_reference.json").write_text(json.dumps(ref), encoding="utf-8")
    with pytest.raises(ValueError, match="another model_b.joblib"):
        watchlist._models.__wrapped__(str(tmp_path))


# ---- who is on the list ------------------------------------------------------

def test_unusual_paid_order_is_listed_and_a_normal_one_is_not():
    odd = order(1, ODD)
    normal = order(2, NORMAL)
    scored = {o["ref"]: o for o in watchlist.all_orders()}
    assert set(scored) == {odd, normal}             # B looked at both
    assert refs(watchlist.watchlist()) == {odd}
    assert scored[odd]["b_score"] >= watchlist.reference()["line"] > scored[normal]["b_score"]


def test_b_score_is_exactly_model_b_on_the_fields_model_a_saw():
    order(1, ODD)
    forest, record, _, model_a = watchlist._models()
    X = model_a.build_features(Checkout(**ODD))
    expected = model_b.score_b(forest, model_b.b_features(X, record["spec"]))[0]
    [scored] = watchlist.all_orders()
    assert scored["b_score"] == expected


@pytest.mark.parametrize("kwargs", [
    {"action": "hold"},                       # a reviewer sees it already
    {"action": "block"},
    {"action": "confirm", "paid": False},     # the buyer said no: never paid
    {"action": "allow", "paid": False},
    {"approval_ref": "r_00000001"},           # an approved re-order: already reviewed
], ids=["hold", "block", "confirm_unpaid", "allow_unpaid", "approved_reorder"])
def test_orders_b_does_not_look_at(kwargs):
    order(1, ODD, **kwargs)
    assert watchlist.all_orders() == []


def test_confirmed_and_paid_order_is_looked_at():
    odd = order(1, ODD, action="confirm")
    assert refs(watchlist.watchlist()) == {odd}


def test_unscored_checks_are_never_looked_at():
    for n, outcome in enumerate(("refused", "unavailable", "blocked_store")):
        order(n, ODD, outcome=outcome)
    assert watchlist.all_orders() == []


def test_the_last_check_of_a_checkout_decides():
    order(1, ODD, action="allow", paid=False)
    order(1, ODD, action="hold", paid=True, at=DAY1 + 60)   # checked again, now held
    assert watchlist.all_orders() == []


def test_every_order_over_the_line_is_listed_no_cap_per_buyer():
    listed = {order(n, ODD, buyer="bot") for n in range(7)}
    assert refs(watchlist.watchlist()) == listed


def test_list_is_most_unusual_first():
    order(1, ODD_FIRST)
    order(2, ODD)
    scores = [o["b_score"] for o in watchlist.watchlist()]
    assert scores == sorted(scores, reverse=True) and len(scores) == 2


# ---- B reasons -----------------------------------------------------------------

def test_reasons_cover_every_feature_furthest_from_normal_first():
    order(1, ODD)
    [o] = watchlist.watchlist()
    shares = [r["share"] for r in o["reasons"]]
    assert len(o["reasons"]) == len(model_b.B_COLUMNS)
    assert shares == sorted(shares)
    top = o["reasons"][0]
    assert top["feature"] in ("log_amount", "log_amount_ratio") and top["side"] == "high"
    assert top["text"].startswith(("Order amount: $3,000.00.", "This order compared"))
    assert "Under 0.1% of training orders" in top["text"]


def test_first_purchase_reasons_skip_the_filled_history_features():
    order(1, ODD_FIRST)
    [o] = watchlist.watchlist()
    features = [r["feature"] for r in o["reasons"]]
    assert not set(features) & set(watchlist.FILLED_ON_FIRST_PURCHASE)
    first = next(r for r in o["reasons"] if r["feature"] == "is_new_card")
    assert first["text"].startswith("First purchase by this buyer: yes.")
    assert first["side"] == "high"


def test_reason_share_matches_the_training_percentiles():
    order(1, ODD)
    [o] = watchlist.watchlist()
    grid = np.asarray(watchlist.reference()["features"]["log_count_1h"])
    reason = next(r for r in o["reasons"] if r["feature"] == "log_count_1h")
    assert reason["share"] == pytest.approx(np.mean(grid >= np.log1p(6)))
    assert reason["text"].startswith("Earlier orders by this buyer in the past hour: 6.")


# ---- verdicts -------------------------------------------------------------------

def test_mark_fraud_and_fine():
    a, b, c = order(1, ODD, buyer="bot"), order(2, ODD, buyer="bot"), order(3, ODD_FIRST)
    assert watchlist.mark([a, b], "fraud", "same bot") == [a, b]
    watchlist.mark([c], "fine")
    got = {o["ref"]: (o["verdict"], o["note"]) for o in watchlist.watchlist()}
    assert got == {a: ("fraud", "same bot"), b: ("fraud", "same bot"), c: ("fine", "")}


def test_marking_twice_or_an_unlisted_order_is_refused_and_writes_nothing(watch_log_file):
    odd, normal = order(1, ODD), order(2, NORMAL)
    watchlist.mark([odd], "fine")
    before = watch_log_file.read_text(encoding="utf-8")
    with pytest.raises(watchlist.WatchRefused) as e:
        watchlist.mark([odd], "fraud")
    assert e.value.code == "already_marked"
    third = order(3, ODD)
    with pytest.raises(watchlist.WatchRefused) as e:
        watchlist.mark([third, normal], "fraud")        # one bad ref: nothing is written
    assert e.value.code == "not_found"
    assert watch_log_file.read_text(encoding="utf-8") == before
    with pytest.raises(ValueError):
        watchlist.mark([third], "maybe")


def test_broken_watch_log_raises(watch_log_file):
    order(1, ODD)
    watch_log_file.write_text("{oops\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        watchlist.watchlist()


# ---- feedback numbers and scripts -------------------------------------------------

def test_watch_summary_per_day():
    a = order(1, ODD, buyer="bot")
    b = order(2, ODD, buyer="bot")
    order(3, NORMAL)
    order(4, ODD_FIRST, at=DAY2)
    watchlist.mark([a], "fraud")
    watchlist.mark([b], "fine")
    days = feedback.watch_summary()
    assert list(days) == ["2026-12-23", "2026-12-24", "all"]
    d1 = days["2026-12-23"]
    assert (d1["scored"], d1["on_list"], d1["fraud"], d1["fine"], d1["unmarked"]) == (3, 2, 1, 1, 0)
    assert d1["list_rate"] == pytest.approx(2 / 3)
    assert d1["fraud_share"] == pytest.approx(0.5)
    d2 = days["2026-12-24"]
    assert (d2["unmarked"], d2["fraud_share"]) == (1, None)
    assert days["all"]["on_list"] == 3


def test_feedback_report_shows_the_watchlist(capsys):
    a = order(1, ODD)
    watchlist.mark([a], "fraud")
    assert feedback_report.main([]) == 0
    out = capsys.readouterr().out
    assert "Model B watchlist" in out and "100%" in out


def test_feedback_report_without_paid_orders(capsys):
    assert feedback_report.main([]) == 0
    assert "No paid orders for B to look at yet." in capsys.readouterr().out


def test_review_watch_commands(capsys):
    a, b = order(1, ODD, buyer="bot"), order(2, ODD, buyer="bot")
    c = order(3, ODD_FIRST)
    assert review_script.main(["watch", "list"]) == 0
    out = capsys.readouterr().out
    assert "bot (2 orders)" in out and "alice (1 order)" in out and a in out and c in out
    assert review_script.main(["watch", "show", a]) == 0
    out = capsys.readouterr().out
    assert "B reasons" in out and "Model A    allow" in out
    assert review_script.main(["watch", "mark", a, b, "fraud", "--note", "bot"]) == 0
    assert "Marked fraud" in capsys.readouterr().out
    assert review_script.main(["watch", "list"]) == 0
    out = capsys.readouterr().out
    assert a not in out and c in out                    # marked ones leave the default list
    assert review_script.main(["watch", "list", "--all"]) == 0
    assert a in capsys.readouterr().out
    assert review_script.main(["watch", "mark", a, "fine"]) == 1
    assert "already marked" in capsys.readouterr().out
    assert review_script.main(["watch", "show", "w_nothere"]) == 1


def test_review_watch_list_when_empty(capsys):
    assert review_script.main(["watch", "list"]) == 0
    assert "Nothing on the watchlist" in capsys.readouterr().out


# ---- through the real tools (stores and fraud API in memory, no Gemini) ------------

def test_a_paid_order_through_the_tools_reaches_b_with_the_fields_the_api_got(fraud_api):
    import asyncio

    from store_fixtures import ToolCtx, in_memory_stores

    from agent_payments import tools

    ctx = ToolCtx("alice")

    async def main():
        async with in_memory_stores():
            await tools.discover_stores()
            co = json.loads(await tools.create_checkout(
                STORE, [{"variant_id": "laptop_8_256", "quantity": 1}], ctx))["id"]
            await tools.check_fraud_risk(co, STORE, ctx)
            paid = json.loads(await tools.complete_purchase(co, STORE, ctx))
            return co, paid

    co, paid = asyncio.run(main())
    [o] = watchlist.all_orders()               # listed only if the store log says paid
    assert o["checkout_id"] == co and o["buyer_id"] == "alice"
    forest, record, _, model_a = watchlist._models()
    X = model_a.build_features(Checkout(**fraud_api[0]))
    assert o["b_score"] == model_b.score_b(forest, model_b.b_features(X, record["spec"]))[0]


# ---- why B was wrong (step 12.9) ----------------------------------------------

FIRST_FIELDS = dict(secs_since_prev=None, card_network="visa", card_type="debit",
                    email_domain="gmail.com")
REPEAT_FIELDS = dict(secs_since_prev=600.0, card_network="discover", card_type="credit",
                     email_domain="protonmail.com")


def marked(top, side, verdict, fields, on_list=True):
    """A hand-made watchlist order whose top B reason is (top, side)."""
    return {"on_list": on_list, "verdict": verdict, "fields": fields,
            "reasons": [{"feature": top, "side": side, "share": 0.001, "text": "..."}]}


def test_patterns_group_marked_orders_by_top_reason_buyer_and_profile():
    orders = ([marked("is_new_card", "high", "fine", FIRST_FIELDS)] * 3
              + [marked("is_new_card", "high", "fraud", FIRST_FIELDS)]
              + [marked("log_amount_ratio", "high", "fraud", REPEAT_FIELDS)])
    p = feedback.watch_patterns(orders)
    first = p["reason"]["First purchase"]
    assert (first["marked"], first["fine"], first["fraud"]) == (4, 3, 1)
    assert first["fraud_share"] == 0.25 and first["few"]
    ratio = p["reason"]["This order compared with the buyer's average (high)"]
    assert (ratio["marked"], ratio["fraud"], ratio["fraud_share"]) == (1, 1, 1.0)
    assert list(p["reason"]) == ["First purchase",                      # most marked first
                                 "This order compared with the buyer's average (high)"]
    assert p["buyer"]["First purchase"]["marked"] == 4 and p["buyer"]["Repeat"]["marked"] == 1
    assert p["profile"]["discover / credit / protonmail.com"]["fraud"] == 1


def test_patterns_skip_unmarked_and_unlisted_orders():
    orders = [marked("log_amount", "high", None, REPEAT_FIELDS),
              marked("log_amount", "high", "fine", REPEAT_FIELDS, on_list=False)]
    assert feedback.watch_patterns(orders) == {"reason": {}, "buyer": {}, "profile": {}}


def test_patterns_trust_a_group_only_from_ten_marks():
    orders = [marked("log_amount", "high", "fine", REPEAT_FIELDS)] * feedback.MIN_MARKS
    assert not feedback.watch_patterns(orders)["reason"]["Order amount (high)"]["few"]
    assert feedback.watch_patterns(orders[:-1])["reason"]["Order amount (high)"]["few"]


def test_reason_labels_are_plain_words():
    assert feedback.reason_label("is_new_card", "low") == "Repeat purchase"
    assert feedback.reason_label("freq_email_domain", "low") == "Email domain (rare)"
    assert feedback.reason_label("freq_card_network", "high") == "Card network (common)"
    assert feedback.reason_label("log_count_1h", "high") == \
        "Earlier orders by this buyer in the past hour (high)"
    for feature in watchlist.PHRASES:                    # every B feature has a label
        assert feedback.reason_label(feature, "high")


def test_patterns_from_the_real_logs_and_model_b():
    odd = order(1, ODD)
    watchlist.mark([odd], "fine", "big but real")
    p = feedback.watch_patterns()
    top = watchlist.watchlist()[0]["reasons"][0]
    label = feedback.reason_label(top["feature"], top["side"])
    assert p["reason"] == {label: {"marked": 1, "fine": 1, "fraud": 0, "fraud_share": 0.0,
                                   "few": True}}
    assert list(p["buyer"]) == ["Repeat"]
    assert list(p["profile"]) == ["discover / credit / protonmail.com"]
    text = feedback_report.report()
    assert "Why B was wrong" in text and label in text and "fewer than 10 marks" in text
