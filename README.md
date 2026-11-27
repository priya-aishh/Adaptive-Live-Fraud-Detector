# FraudShield AI — Sparkov prototype

A synthetic-data, shadow-mode bank fraud detection prototype. It does not connect to payment rails or act on an authorization. The active training source is Sparkov; IBM CCF is not used. The live scenario generator is a separate demonstration source.

## Dashboard preview

The screenshots show a synthetic shadow-mode demonstration. Run metrics are illustrative; no bank payment decision is executed.

**Live command centre and transaction journey**

![FraudShield dashboard overview with live run metrics and the end-to-end transaction journey](docs/dashboard/01-overview.png)

**Risk signals, customer context and investigator queue**

![Fraud intelligence, personal customer baseline, investigation queue and run evaluation](docs/dashboard/02-investigation.png)

**Governed investigator memory**

![Investigator feedback memory and proposed offline improvement review](docs/dashboard/03-learning-memory.png)

See the [system design and bank pilot workflow](DESIGN.md) for the architecture, feature pipeline and protection boundaries.

## Workflow and model roles

```text
Sparkov training history → past-only per-card features → XGBoost + Isolation Forest
Simulator or Sparkov replay → same feature contract → versioned risk policy
→ saved shadow decision → live dashboard → Gemini investigator explanation
→ human outcome → governed memory proposal → offline model comparison and release review
```

| Component | Model or implementation | Authority |
|---|---|---|
| Fraud classifier | XGBoost depth 6, 300 rounds, `sparkov-temporal-v2` | Calibrated Sparkov proxy estimate from past-only card features. |
| Anomaly signal | Isolation Forest | Unusual-behaviour signal; not a fraud probability. |
| Decision policy | `shadow-policy-v5` | Combines model, anomaly, personal baseline, observed graph and rules. Index 80 starts challenge; 90 starts potential fraud. This index is not a probability. All actions remain shadow recommendations. |
| Synthetic-run policy | `shadow-policy-v5-synthetic-profile` | Requires corroboration for model-only alerts and challenges repeated low-value activity. This source-specific demonstration policy is not validated for bank use. |
| Investigator AI | Gemini Hydrogen (`gemini-4-hydrogen`) with Gemini 3.8 Flash fallback | Runs only when a challenge or potential-fraud case is opened and an investigator requests reasoning; writes a plain-language summary, counterevidence, uncertainty and next checks. Cannot change the decision. |
| Improvement memory AI | Gemini Hydrogen with Gemini 3.8 Flash fallback | Reads finalized false positives and missed fraud, drafts an offline test proposal with source feedback IDs. Cannot retrain, change policy or deploy. |

Sparkov's simulated card number is hashed before scoring; name, address, birth date and raw card number are excluded. Sparkov has no device ID or channel, so those are marked unavailable. Its naive timestamps are interpreted as UTC for this proxy run. The scoring service does not receive labels. Past-only customer features include personal amount and category baselines, hour familiarity, transaction velocity and location change. A new small shop or online merchant alone does not trigger a rule. Cross-card device clusters operate only when a device is observed. TreeSHAP values describe model behaviour, not causation.

The live monitor shows the tokenized card as a **customer proxy**, transaction category and amount, recent activity, the card's own prior category mean, the mean of earlier same-category transactions in the current run, sample counts, the leading model driver, risk index and shadow recommendation. The case drawer shows the full saved feature context and model contributions. Sparkov has no separate verified customer ID, so the demo does not claim that a card token identifies a person or links multiple cards to one customer. The run category mean is contextual display evidence, not a trained model input or a bank-wide sector benchmark; it is unavailable when there are no earlier matching events. Gemini receives these minimized aggregates for a flagged case only when an investigator explicitly requests reasoning.

Start the simulator or Sparkov replay without a Gemini key. ML scores every transaction. On the first requested case explanation or memory proposal, enter the Gemini key in the dashboard. The open page retains it in a JavaScript variable and sends it with each explicit AI request, so it can be reused for reasoning and memory proposals without repasting. Opening a case never invokes Gemini automatically. A browser refresh or navigation clears the key and leaves the input empty. Stop or a new run clears it too. The server never stores the key in a field or file, and the key is absent from SQLite, Markdown proposals, notebook cells, the bundle and browser storage. Avoid browser extensions or developer tools that capture network requests. Use the Colab HTTPS proxy when running there. The evidence packet contains a tokenized customer reference and behavioural aggregates, not raw PAN, account number, name, address or merchant free text. Gemini output remains a review aid and fails visibly if unavailable. Its real network path needs a user-provided key to be verified.

The code attempts `gemini-4-hydrogen` first and falls back to `gemini-3.8-flash` when the first model is unavailable, unsupported or rate limited. **Hydrogen is not listed in the public [Gemini Developer API model catalog](https://ai.google.dev/gemini-api/docs/models)** as of this revision, so a standard API key may use only the Flash fallback. The response records the model that actually answered. Access and quota must be checked with the user's own key. Free-tier content may be used to improve Google's products; use only synthetic or approved de-identified demonstration data here. A bank pilot with real customer information requires an approved enterprise agreement and data-handling review.

Gemini calls are paced at a default minimum spacing of 15 seconds in this single-process demo (`FRAUDSHIELD_GEMINI_INTERVAL_SEC`). A transient failure or unsupported Hydrogen model triggers one Flash attempt. If both fail, the case displays a clearly labelled rule-based evidence summary and allows retry; that summary is not AI reasoning. Rate limits cannot be bypassed by this fallback when the project quota is exhausted. Check the project's active limits in [Google AI Studio](https://aistudio.google.com/rate-limit). Key and model access are checked only when reasoning or a memory proposal is explicitly requested.

Finalized investigator corrections remain in the audit and feedback store. New AI proposals are saved in SQLite and local `data/reports/memory-proposal-<id>.md` review files; neither contains the API key. Historical Ollama proposals retain their original provider label as audit evidence. AI proposals do not modify the live engine. An offline candidate requires a later validation cohort, independent review and explicit promotion. The current offline sensitivity experiment is illustrative and cannot release a model.

## Sparkov evaluation

The original run used sorted Kaggle CSVs. Development data ended 31 March 2020; it retained all fraud and a deterministic 20% sample of nonfraud for 224,205 training rows. Natural-prevalence validation ran from 1 April to 21 June 2020 (198,982 rows). For v2, isotonic calibration used its first half, and the candidate and supervised threshold were selected on its later half. The later Sparkov test contains 555,719 rows from 21 June to 31 December 2020. That test period had already been examined during earlier project work, so v2 figures are exploratory temporal evidence rather than a fresh sealed test.

| Supervised XGBoost | Later validation half | Later Sparkov period, exploratory |
|---|---:|---:|
| PR-AUC | 0.90161 | 0.84755 |
| Precision | 53.12% | 37.46% |
| Recall | 93.97% | 91.56% |
| False positives | 481 | 3,279 |
| Missed fraud | 35 | 181 |

| Complete Sparkov shadow policy | Validation | Later Sparkov period, exploratory |
|---|---:|---:|
| Precision | 51.06% | 38.87% |
| Recall | 87.36% | 84.85% |
| False positives | 974 | 2,862 |
| Missed fraud | 147 | 325 |
| Alerts per 1,000 | 10.001 | 8.425 |

Against v1, later-period supervised PR-AUC rose from 0.82731 to 0.84755; full-policy precision rose from 37.27% to 38.87% and recall from 83.50% to 84.85%. Sparkov and the local simulator are synthetic. These results do not establish bank production performance, and the false-alert burden remains material.

For synthetic demonstrations, the source-specific policy scored 500-event seeds 42, 99 and 901 at 62.3–66.4% precision and 76.8–84.2% recall. This improves the screenshot's simulator experience but is a separate measurement from Sparkov. Early attack events can remain undetected before a behavioural sequence forms. The dashboard identifies the source and policy for each event.

## Run locally

Use Python 3.13 and the pinned packages in `requirements.txt`:

```bash
python3.13 -m pip install -r requirements.txt
python3.13 -m unittest discover -s tests -q
python3.13 scripts/demo.py
```

Open the local dashboard URL printed by the server and start a run without a key. Open a flagged case, enter a Gemini API key in its drawer, and request reasoning. Inspect transactions, record outcomes and draft a governed memory proposal after a finalized disagreement. The Sparkov replay button uses a deliberately selected 300-event later-period window for presentation; its metrics are not an unbiased full-period result. It requires the sorted CSVs in `data/processed`.

To reproduce the source processing and original training, download the Kaggle `fraudTrain.csv` and `fraudTest.csv` into `data/raw`, then run:

```bash
python3 scripts/prepare_sparkov.py
python3 scripts/train.py --dataset sparkov
python3 -m scripts.compare_models
python3 scripts/evaluate_policy.py
```

`compare_models` writes candidate artifacts and a comparison report under `data/`; it does not promote them. The checked-in v2 artifact, feature contract, calibration and file hashes are in `models/`. The v1 bundle is retained in `data/archived_sparkov_v1` locally.

## Google Colab

Open `FraudShield_Colab_Demo.ipynb` and upload `FraudShield_Colab_Bundle.zip`. The bundle includes code, dashboard and trained artifacts, but no source CSV or key. The notebook can optionally prepare Sparkov files and retrain. It launches the dashboard through Colab's port proxy; enter the Gemini key only when investigating a flagged case or requesting a memory proposal. Colab storage is temporary.

## Optional Kafka transport and bank pilot

The default Colab path streams in process. `compose.yaml` and `fraudshield/kafka_worker.py` demonstrate Kafka topics for transactions, labels and decisions. A bank pilot needs authenticated Kafka, schema registry, dead-letter and replay controls, transactional or idempotent publishing, online feature state and operational monitoring. Before real customer data: bank-approved tokenization and key management; case-level authorization; isolated AI with restricted egress; privacy assessment; prompt-injection and feedback-poisoning tests; online/offline feature parity; independent temporal and segment validation; capacity-calibrated thresholds; and a signed rollback plan. The prototype's SQLite store, localhost token and Colab hosting are demonstration controls only.
