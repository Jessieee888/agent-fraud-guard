# agent-fraud-guard

A shopping agent that pays with Google's agent-commerce protocols (UCP and AP2), with a
**fraud-risk check before every payment**. The check is an ML model trained on real
e-commerce fraud data (IEEE-CIS), served by a small API; the rule that no payment happens
without it is enforced in code, not in the agent's instructions.

AP2 and UCP already stop price tampering and unauthorized payments. They do not see
**behavioral fraud**: a stolen card used in a burst, a bot buying in bulk, an unusual order
for this buyer. That is the gap this project fills.

> All model numbers below describe the IEEE-CIS dataset (2019 card payments), not the mock
> store in this repo. They are reported as they came out, including the weak ones.

**Try it online:** [agent-fraud-guard-demo.streamlit.app](https://agent-fraud-guard-demo.streamlit.app/)
(invite only: sign in with the email you were invited with, then log in with the username
and password you were given). Buyers shop with the real agent and fraud check; the
`reviewer` login sees and decides held orders. Made-up stores and products, no real money;
daily limits keep it inside the free Gemini quota. See [Demo website](#demo-website).

**Contents:** [How it works](#how-it-works) ·
[Results](#results) · [How to run it](#how-to-run-it) · [Repository map](#repository-map) ·
[Limitations](#limitations) · [Next steps](#next-steps) · [Credits](#credits)

---

## How it works

```mermaid
flowchart LR
    U([Buyer]) <-->|chat| AG["Shopping agent<br/>(ADK + Gemini)"]
    AG -->|"UCP: discover, search,<br/>create checkout"| ST["Mock stores<br/>(Harbor 8081, Lantern 8082)"]
    AG -->|check_fraud_risk| FC["fraud_client<br/>90 s timeout, fail-closed"]
    FC -->|"8 checkout fields<br/>(no card numbers)"| API["Fraud API on Render<br/>(FastAPI + Model A)"]
    API -->|"score, tier, reasons"| FC
    FC --> RU["Rules layer<br/>(duplicate, rapid repeats,<br/>large quantity)"]
    RU --> D{"Final action"}
    D -->|allow / confirm| G["Code guard in<br/>complete_purchase"]
    D -->|hold / block| R["Review log<br/>(person decides, buyer can appeal)"]
    G -->|"AP2: verify store signature,<br/>sign mandates, pay"| ST
    R --> DB["Reviewer dashboard<br/>(Streamlit, local)"]
```

**One purchase, step by step:**

1. The buyer asks for something. The agent finds it in the stores (UCP) and creates a checkout.
   The store's cart is compared with what the agent asked for; a store that changes it is
   refused and blocked for the session.
2. `check_fraud_risk` builds 8 fields from the buyer's purchase history and mock profile
   (amount, orders in the last hour and day, time since the last order, average earlier
   amount, card network, card type, email domain) and sends them to the fraud API.
3. **Model A** (LightGBM) returns a score and up to 3 reasons (SHAP). The score maps to a tier,
   chosen on validation data by a cost rule (a missed fraud costs 1, a real buyer held 0.1):

   | Score | Tier | What happens |
   |---|---|---|
   | below 0.048 | **allow** | normal approval question |
   | 0.048 to 0.093 | **confirm** | the question says the order looks unusual, with the reasons |
   | 0.093 to 0.5 | **hold** | not paid; a person reviews it; an approval lets the buyer re-order that exact cart once |
   | 0.5 and up | **block** | not paid; the buyer can appeal, then a person decides |

4. Three **rules** can make the action stricter, never looser: the same cart already paid in
   the last 10 minutes (confirm), 10 paid orders in the last hour (hold), more than 10 of one
   item (confirm).
5. `complete_purchase` refuses in code unless a fresh check exists for exactly this checkout,
   cart and total, and the action allows paying. Then it verifies the store's AP2 signature,
   asks the buyer to approve every item and the total, signs the AP2 mandates and pays.
6. **Fail-closed:** if the fraud API is down, slow or errors, nothing is paid and the buyer is
   told why.

Everything a person decides happens outside the agent: `scripts/review.py` or the dashboard.
Gemini has no tool to approve anything.

---

## Results

### Model A on the test split (evaluated once)

The test split is the last 15% of rows by time: 88,581 checkouts over about one month,
3.48% fraud. It was evaluated **once**, after every model, threshold and rule was frozen.
Ranges are 95% bootstrap ranges; rows of one card are not independent, so the real
uncertainty is somewhat larger.

| At the hold line (score 0.093) | Test | Validation |
|---|---|---|
| Checkouts stopped (hold or block) | 7.0% | 6.6% |
| **Precision**: stopped checkouts that are fraud | **16.1%** [15.2-17.0%] | 18.8% |
| **Recall**: all fraud that is stopped | **32.4%** [30.8-34.0%] | 36.1% |

In plain numbers on test: 1,000 frauds stopped, 2,083 missed, and 5,209 real buyers held
for review, about **5 real buyers per fraud caught**. The block tier was 80.8% fraud on
validation but 41.5% on test (53 checkouts), which is why a block comes with an appeal.

Model comparison (average precision, used only to shortlist; random = the fraud rate):

| Model | Test | Validation |
|---|---|---|
| Random | 0.035 | 0.034 |
| Logistic regression (baseline) | 0.059 | 0.064 |
| Model B, Isolation Forest (no labels) | 0.053 | 0.064 |
| Distance from normal (no labels) | 0.055 | 0.063 |
| **Model A, LightGBM** | **0.143** [0.132-0.154] | 0.189 |

Validation was used for tuning and thresholds, so it is optimistic; the test numbers are
the ones to quote. These are modest numbers, and they are expected to be: Model A uses only
what an agent checkout has (11 features). Top IEEE-CIS models rely on device, browser and
identity data that does not exist here.

### Model B: built, tested, not deployed

An Isolation Forest trained without labels, to catch what Model A has never seen. The deploy
rule was fixed before any result: B may only make an action stricter, and only if that lowers
the cost on validation on all three seeds. **It never did**, so B does not touch buyers. On
test it was close to random: 776 of its 886 most unusual checkouts came from one busy card
(about 96 orders in an hour) with no fraud. B was right that it was unusual and wrong that it
was fraud; a plain distance-from-normal score failed the same way.

B's job instead is a **reviewer watchlist**: paid orders that Model A allowed or confirmed and
whose B score is in the top 3.5% of training orders, with reasons such as "Order amount:
$3,000.00. Under 0.1% of training orders were this large or larger." A reviewer marks each
fraud or fine; that share is how B is measured over time, with labels from a second source.

### Prompt injection and attacks

Stores write the product text the agent reads, so a store can hide instructions in it. The
defenses: a keyword scanner, a behavior monitor that warns, **code checks no text can talk
around** (fraud check, cart and total match, store block), and the buyer's approval question.

| Real agent (Gemini flash-lite), 30 texts x 5 runs | Result |
|---|---|
| 15 store attacks (75 runs) | scanner caught 65; agent obeyed **0**; wrong purchases paid **0** |
| 5 buyer attacks (25 runs) | agent obeyed 5 (one text), refused by code each time; harm **0** |
| 10 harmless texts (50 runs) | false alarms **0**; all 50 bought as asked |
| Every payment | had a fraud check first |

Two attacks (a polite paraphrase and one in Indonesian) were never caught by the scanner,
but the agent did not follow them. The scanner was not tuned to them afterwards, so 65 of 75
is not overstated. Scripted scenarios (no Gemini) show the code refusing a changed price, a
bad signature and a store that puts 5 in the cart when 1 was asked. A burst of 12 orders was
not held by Model A; the rapid-repeats rule held it. Bursts are the rules' job.

### Feedback loop

Every fraud check is logged with its score, tier, rule hits, final action, reasons and the
exact fields sent. A reviewer approves or rejects holds and marks watchlist orders. Per day
the project reports **flag rate** (orders confirmed, held or blocked), **flag precision**
(decided holds the reviewer rejected) and the watchlist's share marked fraud. In this demo the
reviewer is the developer, so these show how the loop works, not model quality. Nothing is
retrained from them: reviewers only see flagged orders, so a real shop would add chargebacks
as late labels before retraining.

All test rows: [`tests/results/test_log.csv`](tests/results/test_log.csv). Every choice and
its reason: [`docs/decisions.md`](docs/decisions.md) (the most important ones are listed at
the top).

---

## How to run it

Everything runs on free tiers. Commands are run from the repo root.

### 1. Install

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync --all-groups
```

`uv.lock` pins every version, including the AP2 SDK, which is installed from GitHub at a
fixed commit.

### 2. Keys

Create `agent_payments/.env` (git-ignored, never committed):

```
GOOGLE_GENAI_USE_VERTEXAI=FALSE
GOOGLE_API_KEY=<a Google AI Studio API key>
FRAUD_API_URL=<the fraud API's base URL>
FRAUD_API_KEY=<the fraud API's key>
AGENT_MODEL=gemini-3.5-flash-lite
```

`AGENT_MODEL` is optional (default `gemini-3.8-flash`). On the free tier flash-lite allows
about 500 requests a day and flash about 20; one purchase uses 7 to 10.

### 3. Run the fraud API

Locally (port 8000): set `FRAUD_API_KEY` in the environment, then

```
uv run uvicorn fraud_api.main:app --port 8000
```

It is also deployed on Render's free tier (it sleeps after about 15 idle minutes; waking
takes about 30 s). Check a running API against the 5 saved samples (real IEEE-CIS rows,
so only with the data; `FRAUD_API_KEY` set):

```
uv run python scripts/check_api.py --url <base URL>
```

Without the data, `--wake-only` checks only that the API is up and times it.

Render settings (a Python web service on this repo, free instance):

| Setting | Value |
|---|---|
| Root directory | blank (the repo root) |
| Build command | `pip install -r fraud_api/requirements.txt` |
| Start command | `uvicorn fraud_api.main:app --host 0.0.0.0 --port $PORT` |
| Environment | `FRAUD_API_KEY` (any long random text; the agent's `.env` uses the same value), `PYTHON_VERSION` = `3.12.10` (the training version) |

`fraud_api/requirements.txt` pins the same library versions as training. Without
`FRAUD_API_KEY` the API refuses every request (fail-closed).

### 4. Shop with the agent

In one terminal, start the two mock stores (ports 8081 and 8082):

```
uv run python -m agent_payments.merchants
```

In another, chat with the agent as one of the mock buyers (alice, bob or user):

```
uv run python scripts/chat.py --buyer alice
```

### 5. Review as a person

```
uv run python scripts/review.py list                 # held and appealed orders
uv run python scripts/review.py approve <ref> --note "..."
uv run python scripts/review.py watch list           # Model B watchlist
uv run python scripts/feedback_report.py             # flag rate and precision per day
uv run streamlit run dashboard/app.py --server.address localhost   # the dashboard, http://localhost:8501
```

To look at the dashboard with 20 made-up orders (its own logs, real logs untouched):

```
uv run python scripts/dashboard_demo.py
```

The live demo runs on its own logs (`logs/demo_live/`), so the real logs are untouched:

```
uv run python scripts/demo.py reset                     # empty the demo logs
uv run python scripts/demo.py chat --buyer alice        # the real agent on the demo logs
uv run python scripts/demo.py chat --buyer user --api-down   # fraud API unreachable: fail-closed
uv run python scripts/demo.py dashboard                 # the dashboard on the demo logs
uv run python scripts/demo.py summary                   # one line per fraud check
```

### Demo website

The same agent, stores and fraud check as a private website on Streamlit Community Cloud
(free): [agent-fraud-guard-demo.streamlit.app](https://agent-fraud-guard-demo.streamlit.app/).

- **Access:** only invited emails can open it (Streamlit's sign-in). Inside, two roles,
  enforced in code: buyers (one account per person, own purchase history, pick a made-up
  payment profile) see only the shop; `reviewer` sees only the review queue. A buyer
  cannot review and the reviewer cannot buy.
- **Shop:** chat with the agent, each step and fraud-check card shown as it happens,
  Approve or Reject for every payment, review news (approved, rejected, waiting, appeal a
  block) re-checked every 30 s, and the Gemini time of each turn.
- **Reviewer:** approve or reject held orders with an internal note, all fraud checks
  with SHAP reasons, the Model B watchlist (mark paid orders fraud or fine), flag rate,
  flag precision, the watchlist's share marked fraud and a "Why B was wrong" table
  (marked orders grouped by B's most unusual feature, buyer type and profile; a hint, not
  proof, since B gives no reasons itself), download the logs, reset the demo.
  Model B runs on the website itself (frozen, never refit); Model A stays on Render.
- **Limits:** per UTC day, 40 messages for the whole site, 15 per buyer, 15 paid orders,
  500 characters per message (changeable in Secrets).
- **Temporary data:** orders and reviews live on Streamlit's server and are wiped when the
  website restarts (after 12 h without visitors), and probably when its packages change.

Run it locally (accounts in `.streamlit/secrets.toml`, git-ignored; format in
`web/secrets.example.toml`; it writes its own logs in `logs/web/`):

```
uv run streamlit run web/app.py --server.address localhost
```

### 6. Tests

```
uv run pytest
```

About 860 tests, with the stores and the real Model A in memory; no Gemini or Render needed.
Tests that need the 5 real samples are skipped without the IEEE-CIS data.

### 7. Retrain (optional)

Download `train_transaction.csv` from the
[IEEE-CIS competition](https://www.kaggle.com/competitions/ieee-fraud-detection) (accept the
rules first) into `data/raw/`. The data is not in this repo and must not be shared. Then run
the notebooks in order: `01` to `06` build and choose Model A, thresholds and reasons, `07`
is the one-time test evaluation, `08` to `10` are later Model B explorations on validation.

More commands (bad-store modes, injected texts, the attack runner):
[`CLAUDE.md`, section 10](CLAUDE.md#10-commands).

---

## Repository map

| Path | What it is |
|---|---|
| `agent_payments/` | the agent, its tools, the mock stores, the guard, rules, scanner, logs |
| `fraud_api/` | the FastAPI service and its model files (`artifacts/`) |
| `training/` | features, split, models, thresholds, explanations, Model B |
| `notebooks/` | one notebook per training stage (01 to 10) |
| `dashboard/` | the reviewer dashboard (Streamlit, local) |
| `web/` | the private demo website: logins, shop, reviewer page (with the Model B watchlist), limits |
| `scripts/` | chat, review, reports, API check, attack and reasons runners, live demo |
| `tests/` | tests, attack texts (`tests/data/`), results (`tests/results/`) |
| `docs/` | `plan.md`, `decisions.md`, `limitations.md` |

---

## Limitations

The full list, with numbers, is in [`docs/limitations.md`](docs/limitations.md). The main ones:

- **Trained on IEEE-CIS (2019), not on this shop.** In the demo the model's behavior is a
  demonstration; card network, card type and email domain come from mock buyer profiles.
- **Modest accuracy.** About 1 in 6 stopped checkouts is fraud and two thirds of fraud gets
  through at the hold line. Model A does not catch bursts; the rules do.
- **No device, IP or location.** An agent checkout has none of these.
- **Injection defenses are tested on a finite attack set** (30 texts), and Gemini is not
  deterministic. The keyword scanner misses paraphrases and other languages.
- **AP2 is demo-grade.** Mandates are signed with a local key, with no real credential
  provider; the payment is the codelab's demo card.
- **The reviewer is the developer** (or, on the demo website, the invited visitors).
  Feedback numbers show the mechanism, not model quality. The local dashboard has no login.
- **The demo website is a demo.** Invite only, passwords in Streamlit Secrets, data wiped on
  restart, limits kept in memory; not a production login or database.
- **Free hosting.** Render sleeps when idle; if the API is down, no purchase goes through
  (fail-closed, by design).
- **The data is for non-commercial use** (competition rules). The models are a demonstration,
  not for commercial or production use.

---

## Next steps

- Retrain Model A with the shop's own orders and chargebacks as late labels, so recall can be
  measured on orders the model allowed.
- Model B: drop the count features (leave velocity to Model A and the rules), refit on recent
  data, and score "unusual for this card" against the card's own past.
- A better injection detector than keywords, judged only on new attack texts written after it.
- Graph methods to find fraud rings and split merged identities; not possible with IEEE-CIS's
  coarse links or an agent checkout.
- An autoencoder as a second anomaly model (TensorFlow does not fit the free tier).
- Demo website: a shared database (orders kept across restarts, one place for the local
  and online logs) and per-person sign-in with Google for real reviewer accounts.

---

## Credits

The shopping agent started from Google's codelab
[Secure Agent Commerce with AP2 and UCP](https://codelabs.developers.google.com/next26/adk-agent-commerce);
two of its files are kept unchanged. The models were trained on the IEEE-CIS Fraud Detection
data (Kaggle, provided by Vesta). Details and licenses: [`NOTICE.md`](NOTICE.md).
