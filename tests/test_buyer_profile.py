"""Tests for agent_payments/buyer_profile.py (step 5.1)."""

import dataclasses
import json
from pathlib import Path

import pytest

from agent_payments.buyer_profile import PROFILES, BuyerProfile, UnknownBuyer, get_profile

CATEGORIES = json.loads(
    (Path(__file__).resolve().parents[1] / "fraud_api" / "artifacts" / "categories.json")
    .read_text(encoding="utf-8"))


def test_known_buyer():
    assert get_profile("alice") == {"card_network": "visa", "card_type": "debit",
                                    "email_domain": "gmail.com"}


def test_adk_web_default_user_has_a_profile():
    assert "user" in PROFILES


@pytest.mark.parametrize("buyer_id", ["nobody", "", "Alice", " alice"])
def test_unknown_buyer_refused(buyer_id):
    with pytest.raises(UnknownBuyer):
        get_profile(buyer_id)


def test_only_the_three_model_facts():
    # no card numbers, full emails or credentials can sneak in
    assert [f.name for f in dataclasses.fields(BuyerProfile)] == [
        "card_network", "card_type", "email_domain"]


@pytest.mark.parametrize("buyer_id", sorted(PROFILES))
def test_every_value_was_learned_in_training(buyer_id):
    profile = get_profile(buyer_id)
    for field, value in profile.items():
        assert value in CATEGORIES[field], (buyer_id, field, value)
        assert value not in ("missing", "other"), (buyer_id, field)   # real values only
    assert "@" not in profile["email_domain"]


def test_profile_cannot_be_changed():
    with pytest.raises(dataclasses.FrozenInstanceError):
        PROFILES["alice"].card_type = "credit"
    get_profile("alice")["card_type"] = "credit"           # changing the returned copy...
    assert get_profile("alice")["card_type"] == "debit"     # ...does not change the profile
