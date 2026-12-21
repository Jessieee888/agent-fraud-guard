"""Tests for the fraud API (step 4): key, validation, category mapping, parity.

Uses the real saved Model A (fraud_api/artifacts/). The parity test with the
5 real samples is skipped when data/artifacts/samples_a.json is absent
(fresh clone: data/ is git-ignored).
"""

import json
import re
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import shutil

from fraud_api.decision import file_sha, model_action
from fraud_api.main import KEY_ENV, app, load_service, model, tiers
from fraud_api.scoring import ARTIFACTS
from training.features import CATEGORY_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "artifacts" / "samples_a.json"
KEY = "test-key-123"
GOOD = {"amount": 120.0, "count_1h": 2, "count_24h": 5, "secs_since_prev": 600.0,
        "mean_prev_amount": 40.0, "card_network": "visa", "card_type": "credit",
        "email_domain": "gmail.com"}
FIRST_PURCHASE = {**GOOD, "count_1h": 0, "count_24h": 0, "secs_since_prev": None,
                  "mean_prev_amount": None}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv(KEY_ENV, KEY)
    return TestClient(app)


def predict(client, body, key=KEY):
    headers = {} if key is None else {"X-API-Key": key}
    return client.post("/predict", json=body, headers=headers)


# --- key ---------------------------------------------------------------------

def test_health_needs_no_key_and_says_little(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model": "model_a"}


def test_predict_with_key(client):
    r = predict(client, GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["score"] <= 1
    assert body["model"] == "model_a" and body["model_sha"] == model.sha
    assert body["action"] == model_action(body["score"], tiers)
    assert body["thresholds_sha"] == file_sha(ARTIFACTS / "thresholds.json")


@pytest.mark.parametrize("key", [None, "", "wrong", KEY + "x", b"t\xebst"])   # last: non-ASCII bytes
def test_missing_or_wrong_key_refused(client, key):
    assert predict(client, GOOD, key=key).status_code == 401


def test_server_without_key_refuses_everything(monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    r = predict(TestClient(app), GOOD)
    assert r.status_code == 503


def test_wrong_key_refused_before_body_is_checked(client):
    assert predict(client, {"amount": -1}, key="wrong").status_code == 401


def test_docs_are_hidden(client):
    for path in ["/docs", "/redoc", "/openapi.json"]:
        assert client.get(path).status_code == 404


# --- validation ----------------------------------------------------------------

@pytest.mark.parametrize("change", [
    {"amount": 0}, {"amount": -5}, {"amount": 100_001}, {"amount": "120"},
    {"count_1h": -1}, {"count_1h": 1.5}, {"count_1h": True}, {"count_24h": 10_001},
    {"count_1h": 6},                                      # more in 1 h than in 24 h
    {"secs_since_prev": 0}, {"mean_prev_amount": 0},
    {"mean_prev_amount": None},                           # half a history
    {"count_1h": 0},                                      # previous purchase 10 min ago but 0 in last hour
    {"secs_since_prev": 7200.0},                          # 2 h ago but count_1h = 2
    {"card_network": "x" * 101},
    {"extra_field": 1},
])
def test_invalid_input_refused(client, change):
    assert predict(client, {**GOOD, **change}).status_code == 422


def test_every_field_is_required(client):
    for field in GOOD:
        body = {k: v for k, v in GOOD.items() if k != field}
        assert predict(client, body).status_code == 422, field


def test_first_purchase_accepted_and_needs_zero_counts(client):
    assert predict(client, FIRST_PURCHASE).status_code == 200
    assert predict(client, {**FIRST_PURCHASE, "count_24h": 1}).status_code == 422


def test_amount_as_whole_number_is_fine(client):
    assert predict(client, {**GOOD, "amount": 120}).json()["score"] == predict(client, GOOD).json()["score"]


# --- features built like training ------------------------------------------------

def checkout(body):
    from fraud_api.schemas import Checkout
    return Checkout(**body)


def test_computed_features():
    row = model.build_features(checkout(GOOD)).iloc[0]
    assert row["log_amount"] == np.log1p(120.0)
    assert row["amount_ratio"] == 3.0
    assert row["is_new_card"] == 0
    first = model.build_features(checkout(FIRST_PURCHASE)).iloc[0]
    assert first["is_new_card"] == 1
    assert np.isnan(first["amount_ratio"]) and np.isnan(first["secs_since_prev"])


def test_category_mapping_like_training():
    row = model.build_features(checkout({**GOOD, "card_network": " Visa ", "card_type": None,
                                         "email_domain": "newmail.example"})).iloc[0]
    assert row["card_network"] == "visa"           # trimmed and lowercased
    assert row["card_type"] == "missing"           # null -> missing
    assert row["email_domain"] == "other"          # unknown domain -> other
    empty = model.build_features(checkout({**GOOD, "email_domain": "  "})).iloc[0]
    assert empty["email_domain"] == "missing"      # empty text -> missing
    unknown = model.build_features(checkout({**GOOD, "card_network": "jcb"})).iloc[0]
    assert pd.isna(unknown["card_network"])        # never seen in train -> empty, like training


def test_category_columns_carry_saved_categories():
    row = model.build_features(checkout(GOOD))
    for col in CATEGORY_COLUMNS:
        assert list(row[col].cat.categories) == model.categories[col]


def test_unknown_card_network_still_scores(client):
    assert predict(client, {**GOOD, "card_network": "jcb"}).status_code == 200


# --- pinned versions (CLAUDE.md rule 9) -----------------------------------------

def test_requirements_match_training_environment():
    lines = (ROOT / "fraud_api" / "requirements.txt").read_text(encoding="utf-8").splitlines()
    pins = dict(re.fullmatch(r"([A-Za-z0-9_.-]+)==(\S+)", line).groups()
                for line in lines if line.strip() and not line.startswith("#"))
    assert {"lightgbm", "numpy", "pandas", "scipy", "fastapi", "pydantic", "uvicorn"} <= set(pins)
    for name, pinned in pins.items():
        assert version(name) == pinned, name
    metadata = json.loads((ROOT / "fraud_api" / "artifacts" / "metadata.json").read_text())
    for name in ["lightgbm", "numpy", "pandas"]:
        assert pins[name] == metadata["libraries"][name], name


# --- parity with the saved model -------------------------------------------------

def sample_to_request(features):
    """The 8 fields the agent sends, from a saved 11-feature sample."""
    return {k: features[k] for k in ["amount", "count_1h", "count_24h", "secs_since_prev",
                                     "mean_prev_amount", *CATEGORY_COLUMNS]} | {
        "count_1h": int(features["count_1h"]), "count_24h": int(features["count_24h"])}


@pytest.mark.skipif(not SAMPLES.exists(), reason="real samples are local only (data/ is git-ignored)")
def test_parity_on_saved_samples(client):
    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
    assert len(samples) == 5
    for s in samples:
        f = s["features"]
        assert all(f[col] is not None for col in CATEGORY_COLUMNS)   # null would mean "unknown", not sendable
        body = predict(client, sample_to_request(f)).json()
        assert abs(body["score"] - s["expected_score"]) <= 1e-9
        assert body["action"] == model_action(s["expected_score"], tiers)
        row = model.build_features(checkout(sample_to_request(f))).iloc[0]
        for col in ["log_amount", "amount_ratio", "is_new_card"]:   # computed by the API
            assert row[col] == pytest.approx(f[col], rel=0, abs=1e-12) or (
                np.isnan(row[col]) and f[col] is None), col


# --- thresholds (step 6.2) ------------------------------------------------------

def test_service_uses_saved_thresholds():
    saved = json.loads((ARTIFACTS / "thresholds.json").read_text(encoding="utf-8"))
    assert saved["model_sha"] == model.sha
    assert tiers == saved["tiers"]


def _artifact_copy(tmp_path):
    folder = tmp_path / "artifacts"
    shutil.copytree(ARTIFACTS, folder)
    return folder


def test_service_loads_from_a_good_copy(tmp_path):
    loaded_model, loaded_tiers, sha = load_service(_artifact_copy(tmp_path))
    assert loaded_model.sha == model.sha and loaded_tiers == tiers
    assert sha == file_sha(ARTIFACTS / "thresholds.json")


@pytest.mark.parametrize("change, words", [
    (lambda r: r.update(model_sha="000000000000"), "not"),          # thresholds of another model
    (lambda r: r["tiers"].update(hold=0.6), "confirm < hold < block"),
    (lambda r: r["tiers"].pop("block"), "exactly"),
])
def test_service_refuses_to_start_with_bad_thresholds(tmp_path, change, words):
    folder = _artifact_copy(tmp_path)
    record = json.loads((folder / "thresholds.json").read_text(encoding="utf-8"))
    change(record)
    (folder / "thresholds.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=words):
        load_service(folder)


def test_service_refuses_to_start_without_thresholds(tmp_path):
    folder = _artifact_copy(tmp_path)
    (folder / "thresholds.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_service(folder)


def test_thresholds_file_has_unix_line_endings():
    # Render gets the file from git with LF endings; a CRLF copy here would give a different
    # thresholds_sha and the agent would refuse every check (see .gitattributes).
    assert b"\r\n" not in (ARTIFACTS / "thresholds.json").read_bytes()


# --- reasons (step 8.2) ---------------------------------------------------------------------

from fraud_api.schemas import Checkout as _Checkout   # noqa: E402
from training import explain as _explain               # noqa: E402

ALICE_HELD = {"amount": 14.02, "count_1h": 0, "count_24h": 9, "secs_since_prev": 7200.0,
              "mean_prev_amount": 53.98, "card_network": "visa", "card_type": "debit",
              "email_domain": "gmail.com"}


def local_reasons(body):
    X = model.build_features(_Checkout(**body))
    return _explain.top_reasons(_explain.contributions(model.booster, X).iloc[0], X.iloc[0])


def test_predict_returns_the_same_reasons_as_training_code(client):
    for body in (GOOD, FIRST_PURCHASE, ALICE_HELD):
        got = predict(client, body).json()["reasons"]
        assert got == local_reasons(body)
        assert len(got) <= _explain.TOP_N
        assert all(set(r) == {"feature", "value", "push", "kind", "text"} for r in got)


def test_alice_held_reasons_through_the_api(client):
    body = predict(client, ALICE_HELD).json()
    assert body["action"] == "hold"
    assert [r["feature"] for r in body["reasons"]] == ["mean_prev_amount", "email_domain", "amount"]
    assert body["reasons"][0]["text"] == "This buyer's earlier checkouts average $53.98."
    assert [r["kind"] for r in body["reasons"]] == ["behavior", "profile", "behavior"]


def test_reasons_do_not_change_score_or_action(client):
    for body in (GOOD, FIRST_PURCHASE, ALICE_HELD):
        reply = predict(client, body).json()
        assert reply["score"] == model.score(_Checkout(**body))
        assert reply["action"] == model_action(reply["score"], tiers)


def test_check_api_compares_reasons():
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_api", ROOT / "scripts" / "check_api.py")
    check_api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check_api)
    expected = local_reasons(ALICE_HELD)
    assert check_api.same_reasons(json.loads(json.dumps(expected)), expected)
    assert not check_api.same_reasons(expected[:2], expected)
    assert not check_api.same_reasons([{**expected[0], "push": expected[0]["push"] + 0.01},
                                       *expected[1:]], expected)
    assert not check_api.same_reasons(None, expected)


@pytest.mark.skipif(not SAMPLES.exists(), reason="real samples are local only (data/ is git-ignored)")
def test_saved_samples_get_reasons(client):
    for s in json.loads(SAMPLES.read_text(encoding="utf-8")):
        body = sample_to_request(s["features"])
        assert predict(client, body).json()["reasons"] == local_reasons(body)
