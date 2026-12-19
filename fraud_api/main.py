"""Fraud API (step 4): FastAPI service for Render.

Run locally (repo root):  uv run uvicorn fraud_api.main:app --port 8000
Needs FRAUD_API_KEY in the environment. Without it, /predict refuses every
request (fail-closed): the service never scores for anyone without a key.

GET  /health   no key; only says the service is up (also used to wake Render)
POST /predict  header X-API-Key; body = schemas.Checkout; returns schemas.Score
"""

import hmac
import os

from fastapi import Depends, FastAPI, Header, HTTPException

from fraud_api.schemas import Checkout, Score
from fraud_api.scoring import MODEL_NAME, ModelA

KEY_ENV = "FRAUD_API_KEY"

model = ModelA()   # loaded once at startup; a broken artifact stops the service from starting

# No /docs, /redoc or /openapi.json: strangers should not be able to browse the API.
app = FastAPI(title="agent-fraud-guard fraud API", docs_url=None, redoc_url=None, openapi_url=None)


def require_key(x_api_key: str | None = Header(default=None)):
    """Allow the request only with the right X-API-Key (constant-time comparison)."""
    expected = os.environ.get(KEY_ENV, "")
    if not expected:
        raise HTTPException(status_code=503, detail="service has no API key configured")
    if x_api_key is None or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="missing or wrong API key")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/predict", response_model=Score, dependencies=[Depends(require_key)])
def predict(checkout: Checkout):
    return Score(score=model.score(checkout), model=MODEL_NAME, model_sha=model.sha)
