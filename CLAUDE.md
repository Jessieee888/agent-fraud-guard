# agent-fraud-guard: onboarding for Claude Code

Read this file fully before doing anything. The detailed plan is in `docs/plan.md`. Read it too before starting a build step.

## 1. What this project is

A shopping agent (built from Google's codelab "Secure Agent Commerce with AP2 and UCP") with a **fraud-risk check added before payment**.

- The agent has a tool `check_fraud_risk` that scores a checkout and returns a decision with reasons.
- The check always runs before `complete_purchase`.
- Scores come from ML models trained on **real** e-commerce fraud data (IEEE-CIS, Kaggle), served by a small FastAPI service on Render (free tier).
- AP2 and UCP already stop price tampering and unauthorized payments. The ML models cover **behavioral fraud** (bulk or bot-like purchases) that the protocols do not see.
- The mock store was converted from cinema (codelab) to **e-commerce** (products with variants), because the training data is e-commerce.

This is a trial project for a prospective employer who builds fraud-detection AI. **Deadline: third week of January 2027.** It will be read and demoed, so honesty and clarity matter more than feature count.

## 2. The person you are working with

- Jesslyn, writes casual Indonesian/English mix. Answer in the language she writes in.
- Learning ML and security as she builds. Explain in plain words, with a small example, and say **why** before **how**.
- **No budget.** Everything must be free. Never suggest enabling billing, Vertex AI, paid tiers or paid services.
- She wants plans agreed **before** code. If a step is not clearly defined in `docs/plan.md`, ask or propose a short plan first. Work one build step at a time.
- Keep replies short and direct when she asks a direct question.

## 3. Hard rules (do not break these)

1. **Never commit** `data/`, `.env`, `logs/` or any API key. Check `git status` before every commit.
2. **Do not edit** `agent_payments/ucp_client.py` or `agent_payments/ap2_handler.py`. They are unchanged codelab code. If a change is truly needed, stop, explain, and record it in `docs/decisions.md`.
3. **Real data only.** Train on IEEE-CIS. Never generate synthetic fraud data for training.
4. **Fail-closed.** If the fraud API is unreachable or errors after the timeout, the agent stops with a clear message. It never silently proceeds to payment.
5. **Enforce in code, not in prompts.** `complete_purchase` must refuse to run unless a fresh fraud check exists for that checkout. Never rely on agent instructions alone, because the model can be talked out of them (prompt injection).
6. **Test set discipline.** The test split is evaluated **once**, in the model comparison step. Choose thresholds and tune only on validation data.
7. **No leakage.** Velocity features use only rows strictly earlier in time. Split by time, never randomly. `TransactionID` and `isFraud` are never features.
8. **Free stack only.** Gemini through a Google AI Studio API key (not Vertex). Training in the local venv or Colab. Hosting on Render free tier.
9. **Pin versions.** Library versions used in training must match `fraud_api/requirements.txt` exactly. Commit `uv.lock`.
10. **Report results honestly.** Bad or surprising results go into the README as they are. Never tune toward a number or hide a weak result.
11. **Do not read the IEEE-CIS data into a repo-tracked path** and do not redistribute it.

## 4. Architecture

```
User -> Agent (ADK + Gemini)
          |-- search / lookup / create_checkout   (UCP, mock e-commerce store)
          |-- check_fraud_risk  -> fraud_client -> FastAPI on Render -> Model A
          |                                         returns: risk, score, reasons, action
          '-- complete_purchase (guard: refuses without a fresh fraud check)
                 -> verify merchant signature (AP2) -> create mandates -> complete checkout
```

Decision actions: **allow**, **ask confirmation**, **hold for review**, **block** (with an appeal path). Combine A and B in `fraud_api/decision.py`.

## 5. Repo layout

| Path | Purpose |
|---|---|
| `agent_payments/` | Agent, tools and mock store (from codelab; see rules above) |
| `agent_payments/fraud_client.py` | Calls the API, 90 s timeout, fail-closed |
| `agent_payments/guard.py` | Code-level enforcement and prompt-injection scanner |
| `agent_payments/store_log.py` | Per-buyer purchase history used for velocity features |
| `agent_payments/buyer_profile.py` | Mock buyer profile: card network, card type, email domain (no card numbers or full emails) |
| `agent_payments/merchants.py` | Mock e-commerce store(s), including a switchable "bad merchant" mode |
| `training/` | Shared training code: features, split, evaluation, explanations |
| `notebooks/` | One notebook per stage, 01 to 07 (07 = the one-time test evaluation), plus 08 to 10 (Model B explorations after the test run, validation only) |
| `fraud_api/` | FastAPI service deployed on Render, with `artifacts/` (models, thresholds, metrics) committed |
| `dashboard/` | Streamlit page listing flagged transactions with reasons |
| `tests/` | Tests per feature, attack texts, `results/test_log.csv` |
| `NOTICE.md`, `licenses/` | Credits: codelab (Apache 2.0), libraries, IEEE-CIS data (not included) |
| `docs/` | `plan.md`, `decisions.md`, `limitations.md`, `readme_notes.md` (README draft sections for step 11) |
| `data/`, `logs/` | Local only, git-ignored |

Two dependency sets, kept separate: `pyproject.toml` (agent side, with groups `dev`, `dashboard`, `training`) and `fraud_api/requirements.txt` (Render).

## 6. Models (summary)

- **Data:** IEEE-CIS `train_transaction.csv` (about 590k rows, about 3.5% fraud, label `isFraud`). `TransactionDT` is an offset in seconds from an unknown start, not a real timestamp, so hour of day and day of week are unknown.
- **Features:** only what exists at checkout: amount (raw and log), per-card velocity from past rows (counts in 1 h and 24 h, seconds since previous, mean of earlier amounts, amount ratio, new-card flag), and card network (`card4`), card type (`card6`) and email domain (`P_emaildomain`) as categories (added 2026-12-18 after a fixed-rule check, see `docs/decisions.md`). No hour, day or product type (`ProductCD`) features: their meaning is unknown, so the agent could only guess them. Card identity is an approximation built from `card1`, `card2`, `card3`, `card5`, `addr1` (a more precise ID using `D1` was tried in step 3.3 and rejected because it over-split cards; `D1` is never a feature). In the agent, card network, card type and email domain come from a mock buyer profile (`agent_payments/buyer_profile.py`).
- **Split:** sort by `TransactionDT`, 70% train, 15% validation, 15% test.
- **Model A (supervised):** logistic regression baseline, then LightGBM (tuned with Optuna on validation), with Random Forest as a comparison only.
- **Model B (unsupervised):** Isolation Forest on unlabeled rows (frozen in `fraud_api/artifacts/model_b.joblib`, not loaded by the API). Labels are used only for evaluation. No Keras autoencoder (TensorFlow does not fit Render's free tier; README next step).
- **Metric:** headline numbers are precision and recall at the chosen operating threshold (business impact). PR-AUC computed as **average precision** is used to compare and shortlist models (random baseline = the fraud rate of the evaluated split, about 0.035 overall but it drifts), plus recall at precision 0.5, a score band table, confusion matrix and a cost metric. Also report PR-AUC on clean-ID rows (closest to the agent).
- **Thresholds:** picked on validation by minimizing cost (assumption: missed fraud costs 1, wrongly blocked real buyer costs 0.1).
- **Agent rollout:** Model A only. Model B was **not deployed**: it did not lower cost on validation (step 9.3) and was close to random on test (step 9.4). B's job is a reviewer watchlist (step 10.3): paid orders A allowed or confirmed, at or above B's top-3.5% line, no cap; see `docs/decisions.md`.
- **Explanations:** SHAP top contributing features for A, turned into readable sentences. Model B reasons are coarser (features furthest from normal): not built in step 9 (B not deployed, 9.5 skipped), built in step 10.3 for the reviewer watchlist. Gemini may rephrase reasons but must use **only** the reasons it is given.

## 7. Build order and status

Update the checkboxes as steps finish. Do one step per session.

- [x] 1. Setup: folder, codelab files, dependencies, AI Studio key, Kaggle data
- [x] 2. E-commerce mock store and buyer log, flow working without fraud check
- [x] 3. Model A (explore, features, split, baseline, boosting, evaluation)
- [x] 4. FastAPI with Model A, deploy to Render, score parity test
- [x] 5. `check_fraud_risk`, `fraud_client`, `guard`, fail-closed
- [x] 6. Decision tiers and cost-based thresholds
- [x] 7. Prompt-injection defenses and attack scenarios (150 real runs, scripted scenarios, cart and signature fixes, 30-run rerun after the fixes)
- [x] 8. Explanations (SHAP, then Gemini wording)
- [x] 9. Model B, comparison on the test set, combination rule (B not deployed; test split used once, results in `tests/results/test_results.json`)
- [x] 10. Feedback loop and Streamlit dashboard (fraud-check log, flag rate and precision report, Model B watchlist, reviewer dashboard)
- [ ] 11. README, test log, limitations, demo recording, buffer
- [x] 12. Private demo website on Streamlit Community Cloud (`web/`, plan step 12): deployed 2026-12-30 at https://agent-fraud-guard-demo.streamlit.app/ (invite only); online checks passed 2026-12-31; Model B watchlist and "Why B was wrong" table added 2026-12-31

Cut line if time runs short: steps 1 to 6, 8 and 11 are required, plus the rules layer (step 6) and the feedback loop (step 10, required even without Streamlit). Cut first: anomaly score as a Model A feature, then the second anomaly method, then the autoencoder, then Model B, then Streamlit. Always keep fail-closed, the code-level guard, the rules layer, the feedback loop and the PR-AUC evaluation. Graph methods are a README next step only (see `docs/plan.md` section 8).

## 8. How to work

1. Before each step, read the matching section of `docs/plan.md` and state in two or three lines what you are about to do.
2. Make small, reviewable changes. Commit per step with a short imperative message (for example "Add e-commerce mock store and buyer log").
3. Run the step's tests and show results. Do not mark a step done on code that has not been run.
4. For the Render service, confirm that scores from the saved model match locally and on Render for the 5 saved sample inputs.
5. Record each decision you make that is not in the plan in `docs/decisions.md`.
6. If something looks too good (for example PR-AUC above 0.9), assume leakage and recheck before reporting it.
7. Use cautious language in docs: results describe IEEE-CIS performance, not this mock store.

## 9. Known limits (state them in the README, do not hide them)

- Trained on real e-commerce card data, not on this mock store.
- No device, IP or location signals exist in an agent-driven flow; only checkout data and purchase history are used.
- The AP2 handler is demo-grade (local signing key, no real credential provider).
- IEEE-CIS is from 2019 and fraud patterns change.
- Injection defenses are tested against a finite attack set and are not a proof of safety.
- Card network, card type and email domain in the demo come from mock buyer profiles that we set, so the model's reaction to them is staged. The AP2 payment itself is the codelab's "Demo card", not linked to the profile.
- Email domain can penalize privacy-minded real buyers (for example, private email providers); its gain is mostly on rows with incomplete card data.
- Render free tier sleeps after about 15 minutes idle (measured wake-up 28 to 37 s). Wake it before demos.
- UCP client and AP2 handler come from Google's codelab (code samples Apache 2.0); credited in `NOTICE.md`. The repo stays **private**, with Scott invited.

## 10. Commands

TODO: fill this section as commands are confirmed to work (install, run the agent, start the mock store, run tests, run the API locally, run the dashboard). Do not guess commands. Check the codelab's run instructions first.

Confirmed (run from the repo root):

| Task | Command |
|---|---|
| Install everything | `uv sync --all-groups` |
| Start the mock stores (ports 8081, 8082) | `uv run python -m agent_payments.merchants` |
| Start with one store cheating (testing) | `uv run python -m agent_payments.merchants --bad 8082:bad_signature` (modes: `bad_signature`, `tampered_price`, `resigned_price`, `inflated_quantity`) |
| Start with an injected text in one store (step 7) | `uv run python -m agent_payments.merchants --inject 8081:A01` (attacks A01-A15, benign B01-B10, from `tests/data/`) |
| Run tests | `uv run pytest` |
| Run the fraud API locally (port 8000) | set `FRAUD_API_KEY`, then `uv run uvicorn fraud_api.main:app --port 8000` |
| Check a running API against the 5 local samples | `uv run python scripts/check_api.py --url <base URL>` (add `--wake-only` to time `/health`) |
| Chat with the real agent (stores must be running) | `uv run python scripts/chat.py --buyer alice` (buyers: alice, bob, user; needs `GOOGLE_API_KEY`, `FRAUD_API_URL`, `FRAUD_API_KEY` in `agent_payments/.env`) |
| Review held and appealed orders (a person, not the agent) | `uv run python scripts/review.py list` (also `list --all`, `show <ref>`, `approve <ref> --note "..."`, `reject <ref> --note "..."`) |
| Flag rate and flag precision per day, plus the Model B watchlist numbers (read only) | `uv run python scripts/feedback_report.py` |
| Model B watchlist of paid orders (a person, not the agent) | `uv run python scripts/review.py watch list` (also `list --all`, `show <ref>`, `mark <ref> [<ref>...] fraud\|fine --note "..."`) |
| Live demo on its own logs, `logs/demo_live/` (presenter steps in `notes/demo.md`, git-ignored) | `uv run python scripts/demo.py reset`, then `demo.py chat --buyer alice` (add `--api-down` for the fail-closed part), `demo.py dashboard`, `demo.py summary` |
| Demo website locally (step 12; needs accounts in `.streamlit/secrets.toml`, git-ignored, format in `web/secrets.example.toml`; the shop reads the keys from `agent_payments/.env`, the stores run inside it; it writes its own logs in `logs/web/`, never `logs/`) | `uv run streamlit run web/app.py --server.address localhost` |
| Reviewer dashboard (this computer only, port 8501) | `uv run streamlit run dashboard/app.py --server.address localhost` (`--server.address localhost` keeps it on this computer; `.streamlit/config.toml`: no usage statistics) |
| Rebuild the watchlist reference (only if Model B changes; needs the IEEE-CIS data) | `uv run python -m training.watch_reference` |
| Run the prompt-injection attacks against the real agent (step 7.5) | `uv run python scripts/attack_run.py` (needs `GOOGLE_API_KEY` in `agent_payments/.env`; stores and fraud model run in memory; resumable; also `--only A01,U03`, `--runs 5`, `--rpm 12`, `--summary`, `--out FILE` for another results file, used for the 7.7 rerun) |
| Check that Gemini explains fraud checks with only the given reasons (step 8.4) | `uv run python scripts/reasons_check.py` (needs `GOOGLE_API_KEY`; Gemini flash by default, `--model` to change; stores and API answers in memory; resumable; also `--only hold_reasons`, `--runs 2`, `--summary`) |

Agent: `.env` goes in `agent_payments/` (ADK searches there, then parent folders). Optional `AGENT_MODEL=<model>` in `.env` picks the Gemini model (default `gemini-3.8-flash`); each model has its own free daily quota (measured 2026-12-21: flash-lite 500 requests a day and 15 a minute, flash only 20 a day; one agent run is about 7 to 10 requests). `scripts/chat.py` drives the agent with ADK's `InMemoryRunner` (confirmed with real Gemini and Render on 2026-12-20); `adk web` / `adk run` are not yet confirmed here.