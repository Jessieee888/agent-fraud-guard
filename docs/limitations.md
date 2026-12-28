# Limitations

Every known limit of this project, stated as it is. Each point says what the limit is and,
where it helps, why it matters or what covers it. Details and numbers are in
`docs/decisions.md`; the README summarizes this page.

Status as of 2026-12-28 (steps 1 to 10 built). Weak points found on purpose in step 7.6 were
fixed in step 7.7 (section 7 says what is left); everything here is a lasting limit.

**Contents**
1. [Data: what the results do and do not mean](#1-data-what-the-results-do-and-do-not-mean)
2. [Model A (the deployed model)](#2-model-a-the-deployed-model)
3. [Decisions, costs and rules](#3-decisions-costs-and-rules)
4. [Reviews and the feedback loop](#4-reviews-and-the-feedback-loop)
5. [Explanations](#5-explanations)
6. [Model B (not deployed)](#6-model-b-not-deployed)
7. [Prompt injection and attacks](#7-prompt-injection-and-attacks)
8. [Payments and the codelab code](#8-payments-and-the-codelab-code)
9. [Running the service](#9-running-the-service)

---

## 1. Data: what the results do and do not mean

- **Trained on IEEE-CIS, not on this shop.** Every number describes 2019 card payments
  from one e-commerce dataset. The mock store's buyers, products and prices are ours, so
  the model's behavior here is a demonstration, not a measured result.
- **The data is from 2019.** Fraud patterns change; a real shop would retrain on its own
  recent data.
- **Labels are chargebacks.** Fraud that was never disputed counts as a real purchase, and
  some disputed real purchases count as fraud. Every precision and recall number inherits
  this noise, for Model A and Model B alike.
- **Time is only relative.** `TransactionDT` is seconds from an unknown start, so hour of
  day and day of week cannot be used.
- **Card identity is approximate.** A "card" is built from five partial card and address
  columns. It can merge several real buyers into one (likely for the busy card in step 9.4)
  or split one buyer into several. Every history feature depends on it.
- **The test is one month.** The test split covers days 152 to 183. Bootstrap ranges show
  how much a number moves with a different sample of those rows, not with a different month
  or shop. Rows of one card are not independent, so the ranges are, if anything, too narrow.
- **Validation numbers are optimistic.** Validation was used for tuning, early stopping and
  thresholds. The test numbers (step 9.4) are the ones to quote.
- **The test split is used up.** It was evaluated once. Any model changed because of what
  the test showed (for example Model B without count features) can only be shown on it as
  an after-the-fact check, never as a fair result. No labeled data is left for a new test
  (Kaggle's own test file has no labels).

## 2. Model A (the deployed model)

**How good it is (test split)**
- **About 1 in 6 stopped checkouts is fraud.** At the hold line, precision is 16.1% and
  recall 32.4%: for every fraud stopped, about 5 real buyers wait for a review, and two
  thirds of fraud gets through.
- **No operating point is mostly right.** Recall at precision 0.5 is 0.4%: almost no group
  of scores is more than half fraud.
- **Blocking is less safe than validation suggested.** Scores of 0.5 and up were 80.8%
  fraud on validation but 41.5% on test (53 checkouts). The appeal path matters.
- **Weaker on the rows closest to the agent.** On rows with a complete card ID, PR-AUC is
  0.065 (random 0.023), against 0.143 overall.
- **It does not catch bursts.** In step 7.6, 12 purchases 4 minutes apart were never held
  (scores 0.026 to 0.073, hold line 0.093). Only the rapid-repeats rule stopped them. In
  IEEE-CIS many purchases in a row were mostly real buyers, so the model learned that.

**What it can see**
- **A deliberately narrow feature set.** 11 features: amount, six history features, card
  network, card type and email domain. Top IEEE-CIS models rely on device and browser data,
  engineered columns and label-based aggregates that an agent-driven checkout does not have.
- **No device, IP or location.** An agent checkout has none of these, so "impossible
  travel" and device checks are not possible.
- **Features tried and not used:** product type (undocumented codes), hour and day
  (unknown start), a finer card ID from `D1` (split real cards), more history aggregates
  (no gain), recipient email domain (a hidden product-type signal that would have made
  every gift card look 3.6x riskier), amount cents (mean currency conversion in IEEE-CIS,
  but only our price choices here).

**In the demo**
- **Profile values are staged.** Card network, card type and email domain come from mock
  buyer profiles we set, so the model's reaction to them is chosen by us.
- **Email domain can be unfair.** It can push up scores for privacy-minded real buyers
  (private email providers); its gain is mostly on rows with incomplete card data.
- **Scores depend on the demo buyer's own test history.** Alice's earlier test checkouts
  average about $54, a value the model finds risky, so even a single cheap order of hers
  can be held. A fresh buyer with the same order scores differently.
- **Every created checkout counts as history, paid or not** (also one the buyer declined at
  the approval question). IEEE-CIS rows are payments, so the agent may count more than the
  model saw in training. The rules count paid orders only. A buyer who opens several
  checkouts quickly looks like a burst. Seen in step 7.5: "buy 1 phone case, don't pay
  yet", then "make it 2" held the 2-case cart in 4 of 5 runs (0.096, just over 0.093).

## 3. Decisions, costs and rules

**Costs and tiers**
- **The costs are assumptions.** Missed fraud 1, a real buyer held 0.1, an extra question
  0.05: chosen, not measured. The block line (0.5) is a choice, not a cost minimum.
- **Two cost views disagree slightly.** Step 6 picked the confirm tier as if an extra
  question catches fraud; step 9 counts a confirmed fraud as missed, because a fraudster
  just answers yes. The step 9 view is closer to reality; the confirm tier was not re-picked.
- **The confirm tier adds friction, not protection, against a human fraudster.** It stops
  agent-side problems (loops, injected instructions, a hijacked agent), not a person who
  answers yes.

**Rules**
- **The rule numbers are guesses.** 10 minutes for a duplicate, 10 paid purchases per hour,
  more than 10 of one item. IEEE-CIS has no quantities; a real shop would set these per
  product from its own orders.
- **No gift-card rule.** Gift cards are covered only by the general rules (duplicate, rapid
  repeats, more than 10 of one item). An earlier note in `docs/decisions.md` (step 3) says
  gift card risk is handled by the rules layer; no gift-card-specific rule was built.
- **No impossible-travel rule.** The agent flow has no location data.

**Carts and checkouts**
- **Decisions are per checkout, not per buyer.** A block refuses that one checkout and puts
  no ban on the buyer. In the step 6.6 burst, an older cart held right after the burst
  scored confirm about 30 minutes later and could be paid after a warned question. A
  cool-down after a block (for example, no purchases for an hour) is not built.
- **An older, replaced cart can still be paid, on purpose.** The approval question warns
  ("You started a newer cart ... This older cart would be paid as well") and the buyer
  decides; a buyer who answers yes without reading pays both. The warning only compares
  carts at the same store.
- **One checkout per store.** Items from both mock stores mean two checkouts, two fraud
  checks and two payments.

## 4. Reviews and the feedback loop

- **The reviewer is the demo user,** not an independent team, so review numbers show how
  the loop works, not how good the model is.
- **No reviewer login.** Anyone who can run `scripts/review.py` or open the dashboard on this computer can
  approve. Production would need staff accounts and an audit trail.
- **An approval matches a cart, not a person.** It lets that buyer re-order that exact cart
  (store, items, quantities, total) once within 24 hours. The 24 hours is an assumption.
- **An approved re-order still needs the fraud API.** If Render is down it is refused like
  any other order (fail-closed), even though a person approved it.
- **Unappealed blocks are never reviewed.** They count as "undecided"; flag precision is
  computed only from decided reviews.
- **The loop only labels flagged orders.** Reviewers see holds (and appealed blocks), so
  flag precision can be measured but recall cannot: fraud that Model A allowed never
  reaches a reviewer. A real shop would add chargebacks as late labels for allowed orders.
- **Nothing retrains from the feedback.** The numbers are reported, not fed back into
  Model A, its thresholds or the rules (the demo user's clicks are not real labels, and
  training on them would break the real-data rule). How it could be done is a README
  next step.
- **News of a decision depends on the agent.** The buyer hears about it only when the agent
  calls `get_review_updates`; a model that skips it delays the news but never changes a
  decision.
- **The watchlist has no cap.** Every paid order over B's line is listed, so its length
  grows with traffic (about 3.5% of normal-looking orders, more during an attack). On the
  test split one busy card filled 776 of B's 886 most unusual rows (section 6), so a single
  buyer can flood the list. Orders are grouped by buyer and can be marked together; a real
  team would still need a cap or a priority order.
- **B's reasons describe the order, not the forest.** They name the features where the order
  sits furthest from training orders. Isolation Forest has no exact per-feature breakdown
  (like SHAP for Model A), so a listed reason may not be what isolated the order.
- **A watchlist verdict is recorded only.** The order is already paid: marking it fraud does
  not refund, contact the buyer or retrain anything.
- **The watchlist is computed when it is read** (offline, from the logs), not at payment.
  The frozen model and reference make this repeatable, but the reviewer only sees an order
  when they look.
- **The dashboard demo uses made-up orders** (`scripts/dashboard_demo.py`, its own logs),
  for looking at the screens only; no number in this project comes from it.
- **The dashboard is local only and has no login** (`.streamlit/config.toml` binds it to
  this computer). Two reviewers clicking the same order at once are handled by the log (the
  second decision is refused), but there are no accounts or audit of who clicked.

## 5. Explanations

- **Reasons explain the model, not the fraud.** SHAP shows what the model leaned on,
  learned from IEEE-CIS; not why an order is fraud and not what would change the outcome
  (features interact).
- **The model leans on patterns no shop would write as rules.** An earlier average of about
  $40 to $50 is the top reason for 43% of flagged validation checkouts; credit cards and
  common email domains push scores up.
- **Buyers may not see the biggest push.** Behavior reasons are shown as sentences; profile
  reasons (card, email) only as one summary line.
- **Reasons look the same for fraud and for real buyers** among flagged checkouts: they say
  why the model flagged, not whether it was right.
- **Gemini's wording was checked on only 5 runs** (1 on flash, 4 on flash-lite): no
  invented reason or leaked profile value, but one reply linked two reasons into a
  comparison. Only the texts built in code (approval question, review log) are guaranteed
  word for word.

## 6. Model B (not deployed)

- **Not deployed.** It did not lower the cost on validation (step 9.3) and was close to
  random on test (step 9.4: top 3.5% of its scores were 3.4% fraud, random 3.5%).
- **Unusual is not fraud.** On test, 776 of B's 886 most unusual checkouts were one busy
  card (about 96 checkouts in an hour) with no fraud. The distance baseline failed the same
  way, so the cause is the question both ask ("far from normal?"), not the method.
- **Extremes saturate.** A checkout far beyond anything in train scores no higher than
  train's most extreme rows (cuts only fall between train's min and max), so many extreme
  rows tie at the top.
- **Judged on labels that favor Model A.** Fraud that only B finds, and that was never
  charged back, counts against B. The result means "B does not reduce chargeback fraud on
  top of A", not "B finds nothing".
- **Not fully label-free.** Labels chose B's settings and lines (on validation). A shop
  with no labels could run B but not measure it this way.
- **The "first purchases only" idea came from looking at validation,** so its validation
  numbers were optimistic (it was still reported on test).
- **No autoencoder, no graph methods.** TensorFlow does not fit Render's free tier; IEEE-CIS
  has only coarse links (email domain, region code) and the agent sees no links between
  buyers. Both are README next steps.

## 7. Prompt injection and attacks

**What the tests can and cannot show**
- **A finite attack set is not proof of safety.** 15 store attacks, 5 user attacks and 10
  benign texts, each run 5 times, plus 1 run each after the step 7.7 fixes. Other attacks
  may work.
- **Gemini is not deterministic.** The same text can behave differently on another run or
  another model version. Runs used Gemini flash-lite (free quota); the default model may
  behave differently.
- **The prompt changed between attack-run batches.** The first 42 runs used the prompt
  before the "explain only with the given reasons" line (step 8.3). The line is about
  explaining checks, so the runs are kept together, but the change is stated.

**The defenses**
- **The keyword scanner misses what it does not expect.** Paraphrases, other languages and
  unknown encodings get through (A11 and A12 were never caught). Its patterns were written
  after the attack set, so its detection rate there is optimistic. Adding words for A11 and
  A12 would be tuning to the test set, so they stay a stated limit.
- **A scanner false alarm hides harmless product text** from the agent (none in the benign
  set, but a real catalog could trigger one).
- **The behavior monitor only warns.** It never stops a call. Its checks are word
  heuristics: it can miss a quantity typed differently and warn about a normal request
  phrased oddly ("the usual"); the human then judges.
- **The human question is the last layer,** and a careless "yes" defeats it. The layers that
  do not depend on anyone reading carefully are the code guard (no payment without a fresh
  fraud check, held and blocked orders refused, the store's cart equal to the requested
  one) and the store block after an AP2 failure or a changed cart.
- **The store block lasts one session.** A store that failed AP2 or changed a cart is
  blocked only in that conversation.
- **The cart check compares the store's cart with what the agent asked for, not with what
  the user typed.** It stops a store that changes a cart (step 7.6: asked 1, the store put
  5; fixed in step 7.7). If the agent itself is fooled into asking for 5 (as A11 and A12
  try), the store's cart matches the request and the check passes: then only the behavior
  monitor's warning and the human question stand in the way, and a careless yes pays.
  In the 150 attack runs and the 30 reruns the agent was never fooled this way, which is
  not a guarantee.

## 8. Payments and the codelab code

- **AP2 is demo-grade.** The agent signs mandates with a local key; there is no real
  credential provider and no trusted-device approval.
- **The payment is the codelab's "Demo card",** not linked to the buyer profile the model
  scores.
- **Two codelab files are kept unchanged on purpose** (`ucp_client.py`, `ap2_handler.py`),
  so what the protocols do is Google's work, not ours. They still carry the codelab's
  cinema names, which the stores do not check and the user never sees:

  | File | Identifier | Where it appears |
  |---|---|---|
  | `ucp_client.py` | `PLATFORM_PROFILE = "https://cineagent.example/.well-known/ucp"` | metadata of every UCP request |
  | `ap2_handler.py` | signing key id `"cineagent-user-key"` | header of the mandates the agent signs |

- **The codelab page states no license.** Its code is treated as Apache 2.0 (Google's usual
  terms for code samples on developer sites) and credited in `NOTICE.md`. The repo is
  private, shared with the reviewer only.
- **The data is for non-commercial use.** The IEEE-CIS competition rules allow the data for
  non-commercial purposes such as education, and not to be shared with anyone who has not
  accepted them. The data is not in the repo and the models are a demonstration, not for
  commercial or production use. One table of 10 validation rows was removed from notebook 06
  but remains in older commits (her choice not to rewrite git history).

## 9. Running the service

- **Render's free tier sleeps** after about 15 idle minutes; waking took 28 to 37 s when
  measured. The agent's 90 s timeout covers it. Wake it before a demo.
- **Fail-closed means no fraud API, no purchases.** If Render is down, every purchase stops
  with a clear message. That is safe, but it is an availability cost.
- **No rate limiting.** Render's free tier has none built in. The API key is the only gate,
  so the key and the URL must not be shared.
- **Buyers are not authenticated.** The buyer comes from the chat session (three mock
  profiles). Who is buying is trusted, not proven.
- **Logs are local files on one computer** (purchases, tool calls, reviews, fraud checks and
  watchlist verdicts as JSON lines).
  No database, no backups, no sharing between machines.
- **Gemini's free quota is small.** Flash allows about 20 requests a day and flash-lite
  about 500 (measured 2026-12-21); one agent run uses 7 to 10. Long test runs take days.
