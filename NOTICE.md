# Credits and licenses

## Google codelab: "Secure Agent Commerce with AP2 and UCP"

The shopping agent started from Google's codelab
<https://codelabs.developers.google.com/next26/adk-agent-commerce> (a movie-ticket agent,
"CineAgent"). The codelab page shows no license of its own. Google's developer sites
normally put page content under the Creative Commons Attribution 4.0 License and code
samples under the Apache License 2.0; this project treats the codelab code that way (copy
in [`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt)). The code is credited to Google.

| File | From the codelab |
|---|---|
| `agent_payments/ucp_client.py` | unchanged |
| `agent_payments/ap2_handler.py` | unchanged |
| `agent_payments/agent.py` | changed: e-commerce instead of cinema, fraud check before payment, safety rules, review tools |
| `agent_payments/tools.py` | changed: fraud check, code guard, cart and signature checks, scanner, reviews, logs |
| `agent_payments/merchants.py` | changed: e-commerce stores with variants and stock, test modes for bad stores and injected texts |

Every other file in this repository was written for this project. The changes are
described in `docs/decisions.md`.

## Libraries

- **AP2 SDK** (<https://github.com/google-agentic-commerce/AP2>): Apache License 2.0.
- **UCP Python SDK** (`ucp-sdk` 0.5.0, <https://github.com/Universal-Commerce-Protocol/python-sdk>):
  Apache License 2.0.
- All other dependencies and their versions are pinned in `uv.lock` and
  `fraud_api/requirements.txt`, each under its own license.

## Data: IEEE-CIS Fraud Detection (Kaggle)

The models were trained on `train_transaction.csv` from the Kaggle competition
"IEEE-CIS Fraud Detection" (<https://www.kaggle.com/competitions/ieee-fraud-detection>), data
provided by Vesta Corporation. **The data is not in this repository** and is not
redistributed: download it from Kaggle after accepting the competition rules. The
repository holds only what was learned from it: the trained models, thresholds, metrics
and summary percentiles (`fraud_api/artifacts/`), and notebook outputs (counts, rates and
model results, no rows).

The competition rules allow the data to be used "for non-commercial purposes only,
including ... for academic research and education" (section 7A), and do not allow it to be
made available to anyone who has not accepted them (7B). This project is an education and
portfolio project. **The models here are a demonstration, not for commercial or production
use.**
