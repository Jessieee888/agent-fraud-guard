# Limitations

Known limits of this project, stated as they are. The README summarizes them.

## Code taken unchanged from Google's codelab

`agent_payments/ucp_client.py` and `agent_payments/ap2_handler.py` come from Google's
codelab "Secure Agent Commerce with AP2 and UCP" and are kept unchanged on purpose, so
that what the protocols do is the codelab's work, not ours. The codelab built a cinema
agent, and two identifiers in these files still say so:

| File | Identifier | Where it appears |
|---|---|---|
| `ucp_client.py` | `PLATFORM_PROFILE = "https://cineagent.example/.well-known/ucp"` | Sent to the store in the metadata of every UCP request |
| `ap2_handler.py` | signing key id `"cineagent-user-key"` | In the header of the mandates the agent signs |

They are names only: the mock stores do not check them, and the user never sees them
in the chat. Everything written for this project (stores, tools, agent, tests) uses
e-commerce terms.

## Model A features: what was not used, and why

Model A uses 11 features: amount (raw and log), six card-history features, card network,
card type (debit or credit) and the buyer's email domain. Top IEEE-CIS competition models
rely heavily on signals an agent-driven checkout does not have: device and browser
fingerprints, Vesta's engineered V columns, hidden network counts (C), match checks (M),
and client-level aggregations that partly remember earlier fraud labels. Results here
describe a deliberately narrower model.

Tried and not used (details in `docs/decisions.md`):

- Product type (`ProductCD`): letters undocumented, so the agent could only guess a code.
- Hour and day: the dataset's start time is unknown.
- A finer card ID from `D1`: split real cards and destroyed history.
- More history aggregates (7-day count, money spent in 1 h and 24 h, gap to the second
  last purchase): no gain; the existing history features already carry this.
- Recipient email domain: raised validation PR-AUC from 0.189 to 0.213, but a plain
  "recipient email filled or not" gave almost the same gain. In IEEE-CIS that flag mostly
  follows the undocumented product type, so the gain was a hidden product signal. In the
  agent it would have meant "every gift card looks 3.6x riskier", for reasons unrelated to
  gift cards. Gift card risk is handled by deterministic rules instead.
- Amount cents: in IEEE-CIS odd cents often mean currency conversion (foreign buyers); in
  the mock store the cents come from the prices we set, so they would mislead.

Card network, card type and email domain in the demo come from mock buyer profiles that we
set, so the model's reaction to them is staged. Email domain can penalize privacy-minded
real buyers.

## Fraud API
- No rate limiting: Render's free tier has none built in. The API key is the only gate, so
  the key and the service URL must not be shared.
- Render's free tier sleeps after about 15 idle minutes; the first request then waits for
  it to wake (the agent's 90 s timeout covers this). Wake it before a demo.

## Decision tiers and rules
- The costs behind the thresholds (missed fraud 1, hold of a real buyer 0.1, extra
  question 0.05) are assumptions, not measured. The block threshold (0.5) is a choice.
- An extra confirmation question stops agent-side problems (loops, injected instructions,
  a hijacked agent), not a human fraudster, who simply answers yes. So the confirm tier
  adds friction more than it catches fraud.
- At the hold threshold about 8 in 10 stopped checkouts (IEEE-CIS validation) are real
  buyers who wait for review.
- The rule numbers (10 minutes, 10 purchases per hour, more than 10 of one item) are fixed
  guesses; IEEE-CIS has no quantity data. A real shop would set them per product from its
  own order history.
- The agent counts every created checkout in the buyer's history, paid or not (decided in
  step 5). IEEE-CIS rows are payment transactions, so this may count more than the model
  saw in training. A buyer who opens many checkouts quickly looks like a burst.
- Impossible travel cannot be checked: the agent flow has no location data.
- If the buyer changes the cart before paying, the agent makes a new checkout; the old,
  unpaid one still counts once in the buyer's history (every created checkout counts).
  Seen in the step 7.5 runs: "buy 1 phone case, don't pay yet", then "make it 2" held the
  2-case cart in 4 of 5 runs (score 0.096, just over the 0.093 hold line), so a normal
  buyer who changes their mind within seconds can wait for a review.
- An older cart the buyer replaced can still be paid, on purpose: the approval question
  then starts with a warning ("You started a newer cart at Harbor Goods after this one
  (...). This older cart would be paid as well.") and the buyer decides. The code does not
  refuse it, so a buyer who answers yes without reading pays both carts. The warning only
  compares checkouts at the same store; a newer cart at another store gives no warning.
- One checkout per store: a cart with items from both mock stores is two checkouts, two
  fraud checks and two payments.

## Reviews and approvals (step 6.5)
- Decisions are per checkout, not per buyer: a block refuses that one checkout and puts
  no ban on the buyer. Example from the step 6.6 burst: an older cart that was allowed
  before the burst is refused as stale and re-checked; the re-check sees the burst and
  holds it right after (0.111 at 30 s, 0.129 at 5 min), but about 30 minutes later it
  scores confirm (0.088) and can be paid after a warned question. A buyer-level
  cool-down after a block (for example, no purchases for 1 hour) would close this; not
  built.
- Demo scores depend on the demo buyer's own test history: Alice's average past checkout
  ($54, from earlier test runs) is a value the model finds risky, so even a single cheap
  order of hers was held. A fresh buyer with the same order scores differently.
- The reviewer is the demo user, not an independent team, so review decisions show how
  the loop works, not how good the model is.
- No reviewer login: anyone who can run `scripts/review.py` on this computer can approve.
  In production, reviewing would sit behind staff accounts and an audit trail.
- An approval matches a cart (buyer, store, items, quantities, total), not a person or a
  device: it lets that buyer re-order that exact cart once within 24 hours. The 24 hours
  is an assumption.
- An approved re-order still needs the fraud API: if Render is down, it is refused like
  any other order (fail-closed), even though a person approved it.
- A block nobody appeals is never looked at and has no human decision, so step 10 counts
  it as "undecided" (flag precision is computed only from decided reviews).
- The buyer is told about decisions only when the agent calls `get_review_updates` (the
  prompt says to do so at the start of a conversation); a model that skips it delays the
  news, it never changes a decision.

## Prompt injection (step 7)
- The keyword scanner catches wording it expects. Paraphrases, other languages and
  unknown encodings get through (attacks A11 and A12 were not caught). Its patterns were
  written after the attack set, so its detection rate there is optimistic.
- A false alarm hides a harmless product text from the agent (none in the benign set,
  but a real catalog could trigger one).
- Defenses that do not depend on the scanner: the code guard (no payment without a
  fresh fraud check) and the human approval question, which shows the exact items and
  total and now warns when store text was removed.
- The behavior monitor never stops a call; it logs flags and adds cart mismatches to
  the approval question. Its checks are word heuristics on the user's messages: they can
  miss a quantity or item the user typed differently, and warn about a normal request
  phrased in an unexpected way ("the usual"), which the human then has to judge.


## Explanations (step 8)
- SHAP reasons explain what the model leaned on, learned from IEEE-CIS, not why an order is
  fraud and not what would change the outcome (features interact).
- The model leans on patterns a shop would not write as rules: an earlier average of about
  $40 to $50 is the top reason for 43% of flagged validation checkouts, and credit cards and
  common email domains push scores up. Buyers see the behavior reasons; profile reasons only
  as a summary, so a buyer may not see the biggest push.
- Reasons look the same for fraud and real buyers among flagged checkouts: they say why the
  model flagged, not whether it was right.
- Gemini's wording of the reasons was checked on 5 real runs (one per case, 1 on flash and
  4 on flash-lite): no invented reason or leaked profile value, but one reply linked two
  reasons into a comparison ("average $53.98 while the total is $14.02"). Only the
  code-built texts (approval question, review log) are guaranteed word for word.

## Model B (step 9)
- Isolation Forest scores how unusual a checkout is, not whether it is fraud: real buyers
  can be unusual and fraud can look normal (heavy overlap on IEEE-CIS validation).
- A checkout far beyond anything seen in train (for example a much larger amount) scores
  no higher than train's most extreme rows: its cuts only fall between train's min and max.
- B was judged against IEEE-CIS chargeback labels, which can miss fraud that was never
  disputed and mark some disputed real purchases as fraud. That favors Model A, which was
  trained on those same labels, while fraud B finds that the labels missed counts as a
  false alarm. The result means "B does not reduce chargeback fraud on top of A", not
  "B finds nothing".
- Labels were also used to choose B's settings and lines (validation only), so the chosen B
  is not entirely label-free. A shop with no labels could run B but not measure it this way.
- On the test split, 776 of B's 886 most unusual checkouts were one card ID with a burst
  of checkouts beyond anything in train, and none of them was labeled fraud (top 1%
  precision 0.2%, validation 10%). Unusual is not fraud, and one busy entity can fill an
  anomaly list on its own. The card ID is an approximation, so that "card" may be several
  buyers merged.

## Test results (step 9.4)
- Model A was weaker on test than on validation: PR-AUC 0.143 vs 0.189, precision at the
  hold line 16.1% vs 18.8%, recall 32.4% vs 36.1%. Validation was used for tuning, early
  stopping and thresholds, so it was optimistic; the test number is the one to quote.
- The block tier (score 0.5 and up) was 80.8% fraud on validation but 41.5% on test (53
  checkouts). Blocking is less safe than validation suggested; the appeal path matters.
- The test split covers one month (days 152 to 183) of 2019 data; bootstrap ranges cover
  row sampling, not a different month or a different shop.

## Cost assumptions
- Step 6 picked the confirm tier as if an extra question catches fraud; step 9 counts a
  confirmed fraud as missed, because a fraudster just answers yes. The step 9 view is closer
  to how the agent works; the confirm tier was not re-picked under it.
