# README draft notes (merged into the README in step 11)

Ready-to-paste sections, written as each step finishes. Numbers describe the IEEE-CIS
dataset, not the mock store. Sources: `tests/results/test_results.json`,
`notebooks/07_test_evaluation.ipynb`, `docs/decisions.md`.

## Results on the test split (step 9.4)

The test split (the last 15% of rows by time, 88,581 checkouts over about one month, 3.48%
fraud) was evaluated once, after every model, threshold and rule was frozen. Ranges in
brackets are 95% bootstrap ranges (1,000 row resamples). Rows of one card are not
independent, so the real uncertainty is somewhat larger.

**Model A (LightGBM) at its hold line, the number that matters for the agent:**

| | Test | Validation |
|---|---|---|
| Checkouts stopped (hold or block) | 7.0% | 6.6% |
| Precision: share of stopped checkouts that are fraud | **16.1%** [15.2-17.0%] | 18.8% |
| Recall: share of all fraud that is stopped | **32.4%** [30.8-34.0%] | 36.1% |

In plain numbers, on test: 1,000 frauds stopped, 2,083 missed, and 5,209 real buyers stopped
for review (about 5 real buyers per fraud caught). The block tier (score 0.5 and up) was 80.8%
fraud on validation but 41.5% on test (53 checkouts): blocking is less safe than validation
suggested, which is why a block comes with an appeal path.

**Comparing models (average precision, used to shortlist; random = the fraud rate):**

| Model | Test | Validation |
|---|---|---|
| Random | 0.035 | 0.034 |
| Logistic regression (baseline) | 0.059 | 0.064 |
| Model B, Isolation Forest (no labels) | 0.053 | 0.064 |
| Distance from normal (no labels, plain arithmetic) | 0.055 | 0.063 |
| **Model A, LightGBM** | **0.143** [0.132-0.154] | 0.189 |

Model A is weaker on test than on validation. Validation was used for tuning, early stopping
and choosing thresholds, so it was optimistic; the test numbers are the ones to quote. Model A
beats every other model by 0.07 to 0.10, and every bootstrap range of that difference is above
zero.

## Model B: an unsupervised model that was built, tested and not deployed (step 9)

**Why try it.** Model A learns fraud from chargeback labels, so it only knows patterns it has
seen. An anomaly model learns what normal checkouts look like and needs no labels, which
matters for a new shop with no chargeback history and for new fraud patterns.

**What it is.** An Isolation Forest on the same checkout features as Model A (in log form),
trained without labels. A simpler "distance from normal" score was built as its baseline.
Labels were used only to evaluate.

**The deploy rule, fixed before any result.** B could only make a decision stricter (allow or
confirm becomes hold, never a block) and was deployed only if that lowered the total cost
compared with Model A alone, on every one of three seeds, on validation data it was not tuned
on. Two versions were tested: B on every checkout, and B on first purchases only.

**Result: not deployed.**
- Validation: B was about 1.9 times random but much weaker than A. With the same number of
  extra flags beyond A's hold line, A's own next-highest scores caught more fraud than B at
  every budget. Combining them raised the cost in both versions, on every seed.
- Test: B was close to random (top 3.5% of its scores: 3.4% fraud, against 3.5% for random).
- Why it collapsed on test: 776 of B's 886 most unusual test checkouts came from one card ID
  with a burst of checkouts (about 96 in one hour), far beyond anything in the training data,
  and none of them was fraud. B was right that it was unusual and wrong that it was fraud. The
  distance baseline collapsed the same way, so the cause is the question both ask ("is this far
  from normal?"), not the method. The card ID is an approximation, so that card may be several
  buyers merged.

**Caveats.**
- The labels are chargebacks: fraud that was never disputed is labeled as real. That favors
  Model A, which was trained on those labels; fraud that only B finds counts against B. So the
  result means "B does not reduce chargeback fraud on top of A", not "B finds nothing".
- Labels were used to choose B's settings and lines (on validation), so the chosen B is not
  entirely label-free.
- The "first purchases only" version came from looking at validation results, so its
  validation numbers were optimistic. It was still reported on test.

**What B is used for instead: a reviewer watchlist (step 10).** B never stops a buyer. Paid
checkouts that A let through and B finds most unusual go on a short daily list (at most one
per card per day, skipping what the rules already hold), and a reviewer marks each one "looks
like fraud" or "looks fine". The share called fraud measures B over time, and the verdicts
become labels from a second source, independent of chargebacks. An unsupervised model still
needs feedback to know whether it works.

## Next steps (not built)

- Model B: drop the count features (leave velocity to Model A and the rules), refit regularly
  on recent data, and score "unusual for this card" (compared with the card's own past)
  instead of "unusual compared with everyone".
- An autoencoder as a second anomaly model. Not built: TensorFlow does not fit the free
  hosting tier, and it would most likely flag the same busy card, as both tested methods did.
- Graph methods: find fraud rings and split merged identities (like the busy card above)
  through shared accounts, addresses or devices. Not possible here: IEEE-CIS only has coarse
  links (email domain, region code), and the agent sees no links between buyers at checkout.
