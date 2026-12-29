"""The live demo (step 11.5): the staged orders still give the planned results.

The demo's hold is staged: holds are rare by design (hold line 0.093), so the orders
in the demo were chosen by scoring them with the saved Model A against an empty
history, the same way the agent builds its fields (no IEEE-CIS data). These tests
replay that plan offline, so a change to the model, the thresholds or the velocity
code that would break the live demo fails here first.
"""

import json

import pytest

from agent_payments import fraud_features, store_log, watchlist
from agent_payments.merchants import STORES
from fraud_api import decision
from fraud_api.scoring import ARTIFACTS, ModelA
from fraud_api.schemas import Checkout

from scripts import demo

HARBOR = "http://localhost:8081"
START = 1_800_000_000.0


def harbor_total(variant_id: str, quantity: int = 1) -> int:
    """What Harbor Goods charges in cents: price x quantity, plus 8% tax rounded down."""
    for product in STORES[8081]["products"]:
        for variant in product["variants"]:
            if variant["id"] == variant_id:
                subtotal = variant["price"] * quantity
                return subtotal + int(subtotal * 0.08)
    raise KeyError(variant_id)


@pytest.fixture(scope="module")
def model():
    return ModelA()


@pytest.fixture(scope="module")
def tiers(model):
    return decision.load_tiers(ARTIFACTS, model.sha)


class Shop:
    """Creates checkouts in the purchase log at chosen times and scores them like the agent."""

    def __init__(self, model, tiers, monkeypatch, buyer="alice"):
        self.model, self.tiers, self.buyer = model, tiers, buyer
        self.t, self.n = START, 0
        monkeypatch.setattr(store_log, "_now", lambda: self.t)

    def order(self, variant_id, *, after: float, paid: bool):
        self.t += after
        self.n += 1
        checkout_id = f"chk_demo_{self.n}"
        amount = harbor_total(variant_id)
        items = [{"variant_id": variant_id, "product": variant_id, "quantity": 1}]
        store_log.record("checkout_created", buyer_id=self.buyer, merchant_url=HARBOR,
                         checkout_id=checkout_id, items=items, amount=amount)
        fields = fraud_features.request_fields(self.buyer, checkout_id, amount, now=self.t + 2)
        score = self.model.score(Checkout(**fields))
        if paid:
            self.t += 10
            store_log.record("completed", buyer_id=self.buyer, merchant_url=HARBOR,
                             checkout_id=checkout_id, items=items, amount=amount)
        return decision.model_action(score, self.tiers), score, fields


def test_part1_first_coffee_is_allowed(model, tiers, monkeypatch):
    action, score, fields = Shop(model, tiers, monkeypatch).order("coffee_250g", after=0, paid=True)
    assert action == "allow"
    assert fields["count_24h"] == 0 and fields["secs_since_prev"] is None   # first purchase


@pytest.mark.parametrize("gap", [20, 40, 60, 90, 120])
def test_part2_quick_headphones_after_a_case_is_held(model, tiers, monkeypatch, gap):
    shop = Shop(model, tiers, monkeypatch)
    shop.order("coffee_250g", after=0, paid=True)
    case, _, _ = shop.order("phone_case_black", after=300, paid=True)
    headphones, score, _ = shop.order("headphones_black", after=gap, paid=False)
    assert case == "allow"
    assert headphones == "hold", f"{gap} s after the case: score {score:.3f}"


def test_part2_limit_three_minutes_is_too_slow(model, tiers, monkeypatch):
    """Recorded limit, told to the presenter: wait 3 minutes and it is only a confirm."""
    shop = Shop(model, tiers, monkeypatch)
    shop.order("coffee_250g", after=0, paid=True)
    shop.order("phone_case_black", after=300, paid=True)
    action, _, _ = shop.order("headphones_black", after=180, paid=False)
    assert action == "confirm"


def test_part6_bob_first_case_is_allowed(model, tiers, monkeypatch):
    action, _, _ = Shop(model, tiers, monkeypatch, buyer="bob").order(
        "phone_case_black", after=0, paid=True)
    assert action == "allow"


def test_part7_watchlist_lists_the_first_coffee_not_the_case(model, tiers, monkeypatch):
    shop = Shop(model, tiers, monkeypatch)
    _, _, coffee = shop.order("coffee_250g", after=0, paid=True)
    _, _, case = shop.order("phone_case_black", after=300, paid=True)
    forest, record, ref, model_a = watchlist._models()
    from training import model_b
    for fields, on_list in ((coffee, True), (case, False)):
        Xb = model_b.b_features(model_a.build_features(Checkout(**fields)), record["spec"])
        assert (float(model_b.score_b(forest, Xb)[0]) >= ref["line"]) is on_list


def test_demo_env_points_every_log_into_demo_live():
    env = demo.demo_env()
    assert set(env) == {"PURCHASE_LOG_PATH", "TOOL_LOG_PATH", "CHECK_LOG_PATH",
                        "REVIEW_LOG_PATH", "WATCH_LOG_PATH"}
    assert all(value.startswith(str(demo.DEMO)) for value in env.values())
    assert "FRAUD_API_URL" not in env
    assert demo.demo_env(api_down=True)["FRAUD_API_URL"] == demo.DEAD_API


def test_reset_empties_only_the_demo_folder(tmp_path, monkeypatch):
    folder = tmp_path / "logs" / "demo_live"
    folder.mkdir(parents=True)
    (folder / "purchases.jsonl").write_text("{}\n")
    real = tmp_path / "logs" / "purchases.jsonl"
    real.write_text("{}\n")
    monkeypatch.setattr(demo, "DEMO", folder)
    demo.reset()
    assert folder.exists() and not any(folder.iterdir())
    assert real.exists()


def test_summary_line_per_check(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "DEMO", tmp_path)
    items = [{"variant_id": "headphones_black", "product": "Wireless Headphones", "quantity": 1}]
    checks = [
        {"ts": "2027-01-15T10:00:05Z", "buyer_id": "alice", "checkout_id": "c1",
         "fraud_check": "done", "items": items, "amount": 8638, "score": 0.192,
         "action": "hold", "review_ref": "r_1"},
        {"ts": "2027-01-15T10:09:00Z", "buyer_id": "bob", "checkout_id": "c2",
         "fraud_check": "unavailable", "items": items, "amount": 8638,
         "problem": "could not reach the fraud API (ConnectError)"},
    ]
    (tmp_path / "fraud_checks.jsonl").write_text("\n".join(json.dumps(c) for c in checks) + "\n")
    lines = demo.summary()
    assert lines[0] == ("10:00:05  alice  1 x Wireless Headphones ($86.38): score 0.192 -> hold, "
                        "not paid, review r_1")
    assert "NOT SCORED: could not reach the fraud API" in lines[1]
