"""Step 10.2: flag rate and flag precision, on made-up logs with known answers."""

import pytest

from agent_payments import check_log, feedback, review_log, store_log
from scripts import feedback_report

DAY1 = 1_798_000_000.0                       # 2026-12-23 (UTC)
DAY2 = DAY1 + 86_400
STORE = "http://localhost:8081"
ITEMS = [{"variant_id": "headphones", "product": "Headphones", "quantity": 1}]


class Clock:
    t = DAY1


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    Clock.t = DAY1
    monkeypatch.setattr(store_log, "_now", lambda: Clock.t)


def check(n, action, *, at=DAY1, outcome="done", buyer="alice", approval_ref=None):
    Clock.t = at
    if outcome != "done":
        return check_log.record(buyer_id=buyer, merchant_url=STORE, checkout_id=f"chk_{n}",
                                fraud_check=outcome, problem="x")
    return check_log.record(buyer_id=buyer, merchant_url=STORE, checkout_id=f"chk_{n}",
                            fraud_check="done", action=action, model_action=action,
                            score=0.1, approval_ref=approval_ref)


def held(n, *, action="hold", api_action=None, at=DAY1):
    Clock.t = at
    return review_log.open_review(buyer_id="alice", merchant_url=STORE, checkout_id=f"chk_{n}",
                                  items=ITEMS, amount=7999, score=0.2,
                                  api_action=api_action or action, rule_hits=[],
                                  action=action)["ref"]


def test_ten_checks_two_holds_one_rejected_one_approved():
    for n in range(8):
        check(n, "allow")
    check(8, "hold")
    check(9, "hold")
    review_log.decide(held(8), "rejected")
    review_log.decide(held(9), "approved")

    day = feedback.flag_rates()["2026-12-23"]
    assert (day["checks"], day["hold"], day["flagged"]) == (10, 2, 2)
    assert day["flag_rate"] == pytest.approx(0.2)
    assert day["hold_rate"] == pytest.approx(0.2)
    holds = feedback.flag_precision()["days"]["2026-12-23"]
    assert (holds["rejected"], holds["approved"], holds["pending"]) == (1, 1, 0)
    assert holds["precision"] == pytest.approx(0.5)


def test_rates_per_tier_and_per_day_with_a_total():
    check(1, "allow")
    check(2, "confirm")
    check(3, "block")
    check(4, "allow", at=DAY2)
    rates = feedback.flag_rates()
    assert list(rates) == ["2026-12-23", "2026-12-24", "all"]
    d1 = rates["2026-12-23"]
    assert d1["confirm_rate"] == pytest.approx(1 / 3)
    assert d1["block_rate"] == pytest.approx(1 / 3)
    assert d1["flag_rate"] == pytest.approx(2 / 3)
    assert rates["2026-12-24"]["flag_rate"] == 0
    assert rates["all"]["checks"] == 4
    assert rates["all"]["flag_rate"] == pytest.approx(0.5)


def test_a_checkout_checked_twice_counts_once_with_its_last_result():
    check(1, "confirm")
    check(1, "allow", at=DAY2)                  # same checkout, checked again next day
    rates = feedback.flag_rates()
    assert "2026-12-23" not in rates
    assert rates["2026-12-24"]["checks"] == 1
    assert rates["2026-12-24"]["allow"] == 1


def test_same_checkout_id_for_another_buyer_is_another_checkout():
    check(1, "allow", buyer="alice")
    check(1, "hold", buyer="bob")
    assert feedback.flag_rates()["all"]["checks"] == 2


def test_unscored_checks_and_approved_reorders_are_set_apart():
    check(1, "allow")
    check(2, None, outcome="unavailable")
    check(3, None, outcome="refused")
    check(4, None, outcome="blocked_store")
    check(5, "allow", approval_ref="r_00000001")   # re-order turned into allow by a reviewer
    day = feedback.flag_rates()["2026-12-23"]
    assert (day["checks"], day["not_scored"], day["reorders"]) == (1, 3, 1)
    assert day["flag_rate"] == 0


def test_a_day_with_only_unscored_checks_has_no_rate():
    check(1, None, outcome="unavailable")
    day = feedback.flag_rates()["2026-12-23"]
    assert day["checks"] == 0
    assert day["flag_rate"] is None


def test_pending_holds_are_not_counted_as_right_or_wrong():
    review_log.decide(held(1), "rejected")
    held(2)
    t = feedback.flag_precision()["days"]["all"]
    assert (t["holds"], t["decided"], t["pending"]) == (2, 1, 1)
    assert t["precision"] == 1.0


def test_precision_is_grouped_by_the_day_of_the_hold_not_of_the_decision():
    ref = held(1, at=DAY1)
    Clock.t = DAY2
    review_log.decide(ref, "rejected")
    days = feedback.flag_precision()["days"]
    assert days["2026-12-23"]["rejected"] == 1
    assert "2026-12-24" not in days


def test_used_and_expired_approvals_still_count_as_approved():
    used = held(1)
    review_log.decide(used, "approved")
    review_log.claim(used, "chk_reorder")
    review_log.decide(held(2), "approved")
    Clock.t = DAY1 + 3 * 86_400                 # the second approval has expired
    t = feedback.flag_precision(now=Clock.t)["days"]["all"]
    assert (t["approved"], t["rejected"], t["precision"]) == (2, 0, 0.0)


def test_blocks_are_counted_apart_from_holds():
    held(1, action="block")                                    # never appealed
    appealed = held(2, action="block")
    review_log.appeal(appealed, "alice")                       # waiting
    upheld = held(3, action="block")
    review_log.appeal(upheld, "alice")
    review_log.decide(upheld, "rejected")
    t = feedback.flag_precision()["days"]["all"]
    assert t["holds"] == 0 and t["precision"] is None
    assert (t["blocks"], t["block_not_appealed"], t["block_appeal_pending"]) == (3, 1, 1)
    assert (t["block_decided"], t["block_upheld"]) == (1, 1.0)


def test_source_splits_model_flags_from_rule_flags():
    review_log.decide(held(1, api_action="hold"), "rejected")      # Model A held it
    review_log.decide(held(2, api_action="allow"), "approved")     # a rule held it
    review_log.decide(held(3, api_action="confirm"), "approved")   # a rule held it
    sources = feedback.flag_precision()["sources"]
    assert (sources["model"]["decided"], sources["model"]["precision"]) == (1, 1.0)
    assert (sources["rules"]["decided"], sources["rules"]["precision"]) == (2, 0.0)


def test_empty_logs():
    assert feedback.flag_rates() == {}
    assert feedback.flag_precision() == {
        "days": {}, "sources": {"model": feedback._tally([], None),
                                "rules": feedback._tally([], None)}}


def test_report_prints_both_tables_and_the_note(capsys):
    check(1, "allow")
    check(2, "hold")
    review_log.decide(held(2), "rejected")
    assert feedback_report.main([]) == 0
    out = capsys.readouterr().out
    assert "2026-12-23" in out and "50%" in out and "100%" in out
    assert "By source" in out
    assert feedback_report.NOTE in out


def test_report_on_empty_logs(capsys):
    assert feedback_report.main([]) == 0
    out = capsys.readouterr().out
    assert "No fraud checks logged yet." in out and "No reviews yet." in out


def test_report_on_a_broken_log_says_so(check_log_file, capsys):
    check_log_file.write_text("{not json\n", encoding="utf-8")
    assert feedback_report.main([]) == 2
    assert "Cannot read the logs" in capsys.readouterr().out
