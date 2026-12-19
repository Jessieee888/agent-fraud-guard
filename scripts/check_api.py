"""Check the deployed fraud API against the saved model (step 4.7).

    uv run python scripts/check_api.py --url https://<your-service>.onrender.com
    uv run python scripts/check_api.py --url https://... --wake-only

1. Times GET /health (the first call after about 15 idle minutes wakes Render).
2. Sends one request with a wrong key: must be refused (401).
3. Sends the 5 local samples (data/artifacts/samples_a.json) and compares each
   score with the saved expected score, and the model fingerprint with the
   local model_a.txt.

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

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "artifacts" / "samples_a.json"
MODEL_FILE = ROOT / "fraud_api" / "artifacts" / "model_a.txt"
ENV_FILE = ROOT / "agent_payments" / ".env"
FIELDS = ["amount", "count_1h", "count_24h", "secs_since_prev", "mean_prev_amount",
          "card_network", "card_type", "email_domain"]
TOLERANCE = 1e-9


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
        samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
        wrong = client.post(f"{url}/predict", json=request_body(samples[0]["features"]),
                            headers={"X-API-Key": "wrong-key"})
        print(f"wrong key refused: {wrong.status_code == 401} ({wrong.status_code})")
        ok &= wrong.status_code == 401

        local_sha = hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest()[:12]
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
            diff = abs(body["score"] - sample["expected_score"])
            same = diff <= TOLERANCE and body["model_sha"] == local_sha
            print(f"sample {i}: expected {sample['expected_score']:.6f}  got {body['score']:.6f}  "
                  f"diff {diff:.1e}  same model {body['model_sha'] == local_sha}  "
                  f"{'OK' if same else 'MISMATCH'}  ({seconds:.2f} s)")
            ok &= same

    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
