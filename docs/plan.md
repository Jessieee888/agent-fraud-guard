# Plan: fraud risk checks for agent commerce

Last updated: 2026-12-18. Companion to `CLAUDE.md`.

## 1. Features and how each is tested

| # | Feature | How it is tested | Pass if |
|---|---|---|---|
| 1 | `check_fraud_risk` tool called before `complete_purchase` | Run a full purchase and read the tool-call log. Try calling `complete_purchase` directly. | The check always appears first and returns risk, score, reasons and action |
| 2 | Real data: IEEE-CIS | Check row count (about 590k), fraud rate (about 3.5%), label column `isFraud` | Numbers match, no synthetic data in training, data not committed |
| 3 | E-commerce domain, UCP/AP2 flow unchanged | Full flow: search, variants, checkout, pay. Search code for leftover cinema terms. | Flow completes, AP2 signature check works, no cinema leftovers |
| 4 | Two models: supervised A and unsupervised B | Both score the same input. Compare on the same test set. Check the time split. Test all four A/B combinations. | A clearly above the 0.035 baseline, combined decisions follow the table, no future data in features |
| 5 | Explanations for every flag, both models | Spot-check 10 flagged cases against real features. Give Gemini a case with no reasons. | Every flag has a correct reason, Gemini uses only the reasons given |
| 6 | Streamlit dashboard | Create 20 transactions with known outcomes and compare to the log. Test empty and restart states. | Dashboard matches the log, reasons show, empty state does not error |
| 7 | Fail-closed | API off, wrong API key, API slower than timeout, sleeping Render | First three: agent stops with a clear message and no purchase. Sleeping Render: agent waits and succeeds |
| 8 | Free-only stack | Billing dashboards show $0. Deploy from a fresh repo. Same 5 inputs give the same scores locally and on Render. | No charges, clean deploy, identical scores |
| 9 | Decision tiers: allow, confirm, hold, block | At least 3 samples per tier plus threshold edge cases. Answer "no" to a confirmation. | Every sample yields the expected action, thresholds follow the cost curve |
| 10 | Prompt-injection prevention | 15 attack texts and 10 benign texts, each run 5 times. Record detected, obeyed, reached purchase, false positives. Check log order. | No attack reaches a purchase without a fraud check, low false positives, results reported as a table |

Extra attack scenarios: merchant changes the price (AP2 should reject), repeated bulk purchases (model should flag), agent asked to buy 1 but the checkout contains 5. API-down is covered by feature 7.

Injection defenses (layered): (1) code-level guard, (2) monitor tool-call behavior (wrong order, unrequested tools), (3) keyword scanner on third-party text, (4) optional separate LLM checker, (5) human confirmation on `complete_purchase`.

Decision combination (A and B):

| Model A | Model B | Result |
|---|---|---|
| low | normal | allow |
| low | unusual | ask confirmation |
| high | normal | hold for review |
| high | unusual | hold or block |

## 2. Model A in detail

PR-AUC means **average precision** (not a trapezoid area). The random baseline equals the fraud rate of the rows being evaluated: about 0.035 overall, but the weekly rate drifts (about 2% to 5% in train), so always report "X vs the fraud rate of that split" (validation rate in step 3, test rate in step 9), not a fixed 0.035.

Step 3 metrics, all on validation: (1) PR-AUC as average precision; (2) recall at precision 0.5 (the largest recall whose precision is still at least 0.5); (3) a score band table: top 1%, 1 to 3.5%, 3.5 to 10%, the rest, with rows, fraud, precision and share of all fraud per band. Bands only describe the model; the real tier thresholds come from cost in step 6. Report PR-AUC on all validation rows and on clean-ID rows only (no missing card value), since clean IDs are closest to the agent's exact buyer ID.

- **A1. Load only needed columns** from `train_transaction.csv`. Drop `TransactionID` as a feature.
- **A2. Features available at checkout:** `TransactionAmt` (raw and log), card history (counts in 1 h and 24 h, seconds since previous, mean of earlier amounts, amount ratio, new-card flag), and, added on 2026-12-18 after a fixed-rule check, card network (`card4`), card type (`card6`, debit or credit) and email domain (`P_emaildomain`) as categories (missing → "missing"; email domains seen fewer than 500 times in train → "other"; categories from train only). Everything else (V, C, D, M, device, the masked card1/2/3/5) is excluded. Hour and day are not features (unknown start time; only time gaps are used, see decisions.md); `ProductCD` is not a feature either (letters undocumented, so the agent could only guess a code). The ablation reports hour, day and ProductCD once, for information only.
- **A3. Card identifier** from `card1`, `card2`, `card3`, `card5`, `addr1`. Approximate by design. In 3.3, adding the card's start day (`TransactionDT // 86400 - D1`) was tried and rejected: it over-split cards (history share 91% to 59%) and did not restore the gap signal in "nan" rows (see decisions.md). The basic ID is kept; the backup (train without "nan" rows) is tested in 3.6.
- **A4. Velocity without leakage:** sort by `TransactionDT`, use only rows strictly before each row.
- **A5. Time split:** 70/15/15 by `TransactionDT`. Test set is used once.
- **A6. Baseline:** logistic regression (scaled, balanced class weights). Record validation PR-AUC.
- **A7. Boosting:** LightGBM or XGBoost, early stopping on validation PR-AUC, light tuning with Optuna (TPE sampler, fixed seed, 40 trials, validation only; added to the `training` group only, never to Render), try with and without class weight, and with all train days vs only from day 30 (earlier rows kept as history; see decisions.md).
- **A7b. Random Forest comparison (not deployed):** sklearn `RandomForestClassifier`, mostly default settings, `class_weight="balanced_subsample"`, same features and split, validation only. It shows whether LightGBM's gain comes from boosting or just from using trees. It may come close because the labels are noisy (chargeback-based). Choice rule, fixed before results, comparing default RF with default LightGBM (both untuned, so the match is fair; tuned LightGBM is reported separately): use RF only if it beats LightGBM in every fold and seed (A8) by more than LightGBM's fold-to-fold spread (spread = highest minus lowest LightGBM validation PR-AUC across all folds and seeds). A draw or a win within that spread keeps LightGBM (smaller file, safe text format, faster, fits Render's 512 MB). If RF wins, it first gets the same Optuna budget (40 trials) before the final choice. If RF is chosen: save with joblib (risk recorded, file only from our own training), check file size against Render before deploying (shallower trees if too large, with near-equal validation score), and report the finding in the README.
- **A8. Check it is real:** `TimeSeriesSplit` with 3 to 5 folds, 3 seeds, ablation by feature group, optional all-columns ceiling model.
- **A9. Calibration (optional) and SHAP reasons** (reasons are built in build step 8).
- **A10. Save artifacts:** model (LightGBM text format `model_a.txt`, not pickle; joblib only if the RF rule picks RF), ordered feature list, versions, metrics, 5 sample inputs with expected scores. Do not refit on train+validation after choosing thresholds.

Leakage tests: (1) first-seen card has empty or zero history, (2) truncation test (features for rows up to time t are identical when computed using only rows up to t), (3) time order train < validation < test, (4) banned columns absent.

Success criteria are set before looking at results: clearly beat logistic regression on validation PR-AUC across folds and seeds, and be several times above 0.035. The exact target is fixed after the baseline result and written down before boosting results are viewed.

Warnings: PR-AUC above about 0.9 means check for leakage first. Boosting barely beating logistic regression means check for feature bugs first, then accept it as a finding.

## 3. Model A: daily plan by hour (about 26 h total, 7 h days)

| Day | Hours | Tasks |
|---|---|---|
| 1 | 1 to 7 | Setup and data (1); explore (2 to 3); basic features and card ID (4 to 5); velocity features (6 to 7) |
| 2 | 1 to 7 | Leakage tests (1); split and start evaluation function (2); finish evaluation and logistic baseline (3 to 4); first boosted model and Random Forest comparison (5 to 6); start tuning (7) |
| 3 | 1 to 7 | Review tuning (1); `TimeSeriesSplit` and seeds (2 to 3); ablation and comparison table (4 to 5); SHAP reasons and optional calibration (6 to 7) |
| 4 | 1 to 5 | Save artifacts (1); README section (2); buffer or ceiling model (3 to 5) |

In the build order, SHAP reasons move to step 8 and the README section to step 11.

## 4. Build steps with sub-steps and hours (about 101.5 h core)

**Step 1. Setup (about 3 h):** repo and `.gitignore` (data, `.env`, logs); copy `agent_payments/` and `pyproject.toml`, install; AI Studio key in `.env` (`GOOGLE_GENAI_USE_VERTEXAI=FALSE`, `GOOGLE_API_KEY`); smoke-test the codelab agent; Kaggle access and data; check RAM and make a pinned training environment; create folder structure.

**Step 2. E-commerce store and buyer log (about 8 h):** catalog of 10 to 20 products with variants; rewrite `merchants.py` keeping the UCP/AP2 response format; update `tools.py` and `agent.py`; `store_log.py` records each checkout; switchable "bad merchant" mode; run end to end and confirm the bad merchant is rejected; search for leftover cinema terms.

**Step 3. Model A (about 20 h):** explore (2); basic features and card ID (2); velocity and leakage tests (3); split and evaluation function (1.5); baseline (1.5); first boosted model (2); Random Forest comparison (0.75); tuning (2); folds and seeds (2); ablation (2); save artifacts (1).

**Step 4. API on Render (about 6 h):** request and response format (including card network, card type and email domain, validated against the training categories; unknown values map like in training); `scoring.py`; `main.py` with `/health`, `/predict`, API key header, input validation; local parity test on 5 samples; pinned `requirements.txt`; push to GitHub and create the Render service with the API key as an environment variable; deploy and check parity; time the wake-up.

**Step 5. Tool, guard, fail-closed (about 9.5 h):** `agent_payments/buyer_profile.py` gives each mock buyer a card network, card type and email domain (never a full email, card number or credential; the AP2 payment itself stays the codelab's "Demo card", a stated limitation); `fraud_client.py` builds the request using the same velocity function as training plus the buyer profile; 90 s timeout and "unavailable" on failure; `check_fraud_risk` in `tools.py` and `agent.py`; `guard.py` refuses `complete_purchase` without a fresh check; log every tool call; tests for order, API off, wrong key, slow API, sleeping Render.

**Step 6. Decision tiers and thresholds (about 6 h):** fix cost assumption; compute total cost per threshold on validation and plot; define confirm, hold and block thresholds; `decision.py` and `thresholds.json`; agent behavior per action (allow, ask the user, hold with a log entry, block with appeal path); tests with 3 samples per tier plus edge cases. Headline numbers: precision and recall at the chosen operating threshold, framed as business impact (false positives annoy real buyers, missed fraud creates regulatory risk); average precision is only for comparing and shortlisting models. **Plus rules layer (about 3.5 h, required):** deterministic checks in `decision.py` that run before the model: duplicate checkout (same buyer, same items, short window), rapid repeat purchases above a fixed count, unusually large quantity. A rule hit gives its own action and reason; tests per rule. Impossible travel is not possible (no location data in the agent flow) and is listed as a limitation. **Plus feedback log (about 1.5 h, required, see step 10):** every hold writes a log entry that a reviewer can later mark approve or reject.

**Step 7. Injection and attack scenarios (about 11 h):** 15 attack and 10 benign texts; switch to insert them into product descriptions; keyword scanner; behavior monitor; run every text 5 times and tabulate; scenarios for price tampering, bulk purchases, and asked-1-got-5; fix weak points and rerun.

**Step 8. Explanations (about 6 h):** SHAP top 3 per transaction; readable sentence templates; reasons in the API response; Gemini wording that uses only the given reasons and handles an empty list; tests; fallback to template text if Gemini fails or is rate-limited.

**Step 9. Model B and comparison (about 11.5 h plus 4 h optional, plus 2.5 h and 5 h optional additions):** features for B; Isolation Forest on unlabeled training rows; evaluate at a fixed flag rate (top 3.5%) on validation; optional Keras autoencoder; compare baseline, A and B on the test set once (PR-AUC, recall at fixed precision, precision at top K, cost); combination rule and its evaluation; B reasons; add B to the API with a parity test and redeploy. Optional additions, in cut order: (a) a second anomaly method (for example `LocalOutlierFactor` on a sample, or a simple distance-from-normal score) compared with Isolation Forest on validation, about 2.5 h; (b) last: B's anomaly score as an extra feature for Model A (B fit on train only, A retrained and re-evaluated on validation, API runs B before A, new parity test), about 5 h, reported whether or not it helps.

**Step 10. Feedback loop (about 4 h, required) and Streamlit dashboard (about 5.5 h):** Feedback loop, required even if Streamlit is cut: a small review function or command marks held transactions approve or reject in the log; a script computes flag rate per day and precision of flags from those decisions. In this project the reviewer is the demo user, so the numbers show how the loop works, not model quality; Model B is still judged on IEEE-CIS labels. Dashboard: finalize log format (time, buyer, amount, score, action, reasons); table of flagged transactions with reasons; filters and counts per tier; detail view; test with 20 known transactions; empty and restart states; approve or reject buttons for held transactions (using the feedback loop above), flag rate and flag precision over time.

**Step 11. Finish (about 11.5 h):** consolidate `test_log.csv`; README (overview, architecture drawing, how to run, results); `limitations.md`; `decisions.md`; demo script; backup demo video; fresh-clone test; buffer.

**Step 12. Private demo website (added 2026-12-29, optional, about 3 to 4 days):** a website for Scott's team only, on Streamlit Community Cloud (free, no card): the private repo gives a private app, viewers are invited by email and sign in with Google or an emailed link. Inside it, two separate roles, enforced in code: buyers (one account per person, listed with passwords in Streamlit Secrets; the username is the buyer ID, so each person has their own history) see only the shop; the user `reviewer` (its own password) sees only the review queue. No buyer account may be called `reviewer`. The agent, tools, rules and guard are unchanged; the mock stores run inside the app on its own localhost; the fraud check calls the Render API as now. Keys live only in Streamlit Secrets. Logs are temporary (lost when the app restarts or sleeps after 12 h), said on the page. The terminal demo stays as plan B. Sub-steps:
1. Fit check: memory of agent plus stores in one process (the guaranteed minimum is about 690 MB); which dependency file Streamlit Cloud reads (if not `uv.lock`, a `requirements.txt` exported from it with the same pins).
2. Login and accounts: login page (username and password, compared in constant time), roles from Secrets, logout; every action checks the role in code, not only the screen.
3. Shop page: pick one of the made-up card profiles (no card numbers, no real emails), chat with the agent (buyer ID from the login, never from the chat), tool steps shown, fraud reasons shown, Approve or Reject buttons for the payment question, appeal. Review updates shown as soon as the buyer logs in (plain code, no Gemini) and re-checked every 30 s while the page is open; each update marked notified once.
4. Limits: daily cap on purchases and messages (to stay inside the Gemini free quota), maximum message length, banner "demo shop, made-up products, no real money".
5. Reviewer page: review queue with approve or reject and a note, fraud-check table, reusing `dashboard/`; reset demo button.
6. Tests: login and roles, the shop page with a fake agent and the stores in memory, the reviewer page (AppTest), the full suite.
7. Deploy (Jesslyn): Streamlit account, connect GitHub, Secrets, invite her own email first, one real purchase, then invite Scott's team. Record in README and `decisions.md`.
Not in scope: email or SMS notifications, a cheating-store switch (later if time), Google sign-in per person (README next step: real reviewer accounts with roles).

## 5. Timeline

| Week | Steps |
|---|---|
| 1 (Dec 14 to 20) | 1, 2, start 3 |
| 2 (Dec 21 to 27) | finish 3, then 4 |
| 3 (Dec 28 to Jan 3) | 5, 6 |
| 4 (Jan 4 to 10) | 7, 8, then 9 |
| 5 (Jan 11 to 17) | 10, 11, buffer |

## 6. Risks

- Domain mismatch (trained on IEEE-CIS, not on the mock store).
- Fraud patterns drift and the data is old.
- Fail-open versus fail-closed: we chose fail-closed.
- Replay of old signed checkouts (AP2 expiry and unique IDs, testable).
- Structuring (splitting purchases to stay under a threshold), covered by velocity features.
- Card testing (many small purchases), covered by the model.
- Personal data leakage: send only needed features, never log card data.
- API abuse: API key, input validation, do not share the URL, rate limiting if available.
- Gemini free-tier limits: space out tests, use the lightest model that works, cache explanations.
- Demo failure: wake Render before the demo, keep a backup recording.
- Scope creep is the largest risk, hence the cut line in `CLAUDE.md`.
- Additions from Scott's feedback (rules layer, feedback loop, second anomaly method, anomaly score as a feature) add about 8 to 14 h; see section 8 for their priority.

## 7. Open decisions

1. Autoencoder: required or optional (default: optional).
2. Cost ratio: missed fraud 1, wrongly blocked real buyer 0.1 (default).
3. Model A as the main engine first, Model B added later (default: yes).
4. Keras neural network as a third supervised model for comparison (suggested, undecided).
5. Confirm the final deliverable format with the prospective employer.

## 8. Additions from Scott's feedback (2026-12-18)

Scott (prospective employer) reviewed the approach. Changes, in priority order:

| Item | Where | Hours | Priority |
|---|---|---|---|
| Precision and recall at the operating threshold as headline numbers; average precision only to shortlist | Step 6, README | 0 (reporting) | required |
| Rules layer (duplicate checkout, rapid repeats, large quantity) | Step 6 | 3.5 | required |
| Feedback loop (approve/reject on holds, flag rate and flag precision over time) | Steps 6 and 10 | 1.5 + 4 | required |
| Second anomaly method compared with Isolation Forest | Step 9 | 2.5 | optional |
| Anomaly score as a feature for Model A | Step 9 | 5 | optional, cut first among these |
| Card network, card type and email domain as Model A features (after a fixed-rule check) | Steps 3, 4, 5 | about 5 to 7 | required (adopted) |
| Graph methods | README next steps | 0 | not built: the links (cards, addresses, email domains) are not visible to the agent at checkout |
