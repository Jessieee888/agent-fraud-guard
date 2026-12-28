"""Check the deployed fraud API against the saved model (step 4.7).

    uv run python scripts/check_api.py --url https://<your-service>.onrender.com
    uv run python scripts/check_api.py --url https://... --wake-only

1. Times GET /health (the first call after about 15 idle minutes wakes Render).
2. Sends one request with a wrong key: must be refused (401).
3. Sends the 5 local samples (data/artifacts/samples_a.json) and compares each
   score with the saved expected score, each action with the action the local
   thresholds.json gives for that expected score (step 6.2), and the model and
   thresholds fingerprints with the local model_a.txt and thresholds.json.
4. Compares each sample's reasons (step 8) with the reasons the local model gives:
   same features in the same order, same sentences, pushes within 1e-6.

The key comes from FRAUD_API_KEY in the environment, else from
agent_payments/.env. It is never printed. Exit code 0 only if every check passes.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fraud_api.decision import file_sha, load_tiers, model_action  # noqa: E402
from fraud_api.schemas import Checkout  # noqa: E402
from fraud_api.scoring import ModelA  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "artifacts" / "samples_a.json"
ARTIFACTS = ROOT / "fraud_api" / "artifacts"
MODEL_FILE = ARTIFACTS / "model_a.txt"
THRESHOLDS_FILE = ARTIFACTS / "thresholds.json"
ENV_FILE = ROOT / "agent_payments" / ".env"
FIELDS = ["amount", "count_1h", "count_24h", "secs_since_prev", "mean_prev_amount",
          "card_network", "card_type", "email_domain"]
TOLERANCE = 1e-9
PUSH_TOLERANCE = 1e-6


def same_reasons(got, expected):
    """Same features, order and sentences; pushes within PUSH_TOLERANCE."""
    return (isinstance(got, list) and len(got) == len(expected)
            and all(g.get("feature") == e["feature"] and g.get("text") == e["text"]
                    and abs(g.get("push", 1e9) - e["push"]) <= PUSH_TOLERANCE
                    for g, e in zip(got, expected)))


def api_key():
    key = os.environ.get("FRAUD_API_KEY")
    if not key and ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "FRAUD_API_KEY":
                key = value.strip().strip('"').strip("'")
    if not key:
        sys.exit("FRAUD_API_KEY not found in the environment or agent_payments/.env")
    return key


def request_body(features):
    body = {name: features[name] for name in FIELDS}
    body["count_1h"], body["count_24h"] = int(body["count_1h"]), int(body["count_24h"])
    return body


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True, help="base URL of the API, e.g. https://x.onrender.com")
    parser.add_argument("--wake-only", action="store_true", help="only time GET /health")
    args = parser.parse_args()
    url = args.url.rstrip("/")
    ok = True

    with httpx.Client(timeout=180) as client:
        start = time.perf_counter()
        r = client.get(f"{url}/health")
        print(f"/health: {r.status_code} in {time.perf_counter() - start:.1f} s")
        if r.status_code != 200:
            sys.exit(1)
        if args.wake_only:
            return

        key = api_key()
        if not SAMPLES.exists():
            print(f"No samples at {SAMPLES.relative_to(ROOT)}: they are 5 real IEEE-CIS rows, kept"
                  " out of git. Make them with notebooks/03_model_a_supervised.ipynb (needs the"
                  " Kaggle data), or use --wake-only to check only that the API is up.")
            sys.exit(2)
        samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
        wrong = client.post(f"{url}/predict", json=request_body(samples[0]["features"]),
                            headers={"X-API-Key": "wrong-key"})
        print(f"wrong key refused: {wrong.status_code == 401} ({wrong.status_code})")
        ok &= wrong.status_code == 401

        local_sha = hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest()[:12]
        local_thresholds_sha = file_sha(THRESHOLDS_FILE)
        tiers = load_tiers(ARTIFACTS, local_sha)
        local_model = ModelA(ARTIFACTS)
        for i, sample in enumerate(samples, start=1):
            start = time.perf_counter()
            r = client.post(f"{url}/predict", json=request_body(sample["features"]),
                            headers={"X-API-Key": key})
            seconds = time.perf_counter() - start
            if r.status_code != 200:
                print(f"sample {i}: HTTP {r.status_code}")
                ok = False
                continue
            body = r.json()
            _, expected_reasons = local_model.score_and_reasons(
                Checkout(**request_body(sample["features"])))
            reasons_ok = same_reasons(body.get("reasons"), expected_reasons)
            diff = abs(body["score"] - sample["expected_score"])
            expected_action = model_action(sample["expected_score"], tiers)
            same_model = body.get("model_sha") == local_sha
            same_thresholds = body.get("thresholds_sha") == local_thresholds_sha
            same = (diff <= TOLERANCE and same_model and same_thresholds
                    and body.get("action") == expected_action and reasons_ok)
            print(f"sample {i}: expected {sample['expected_score']:.6f} {expected_action:<7}  "
                  f"got {body['score']:.6f} {str(body.get('action')):<7}  diff {diff:.1e}  "
                  f"same model {same_model}  same thresholds {same_thresholds}  "
                  f"same reasons {reasons_ok} [{', '.join(e['feature'] for e in expected_reasons)}]  "
                  f"{'OK' if same else 'MISMATCH'}  ({seconds:.2f} s)")
            ok &= same

    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
