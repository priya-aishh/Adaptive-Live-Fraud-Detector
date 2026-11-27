# FraudShield AI system design

Prototype architecture, investigator workflow and bank pilot path

FraudShield AI scores simulated or Sparkov replayed card transactions in shadow mode. It preserves the transaction, past-only features, model and rule signals, and a versioned recommendation for investigator review. It does not act on a bank payment. The pilot architecture below is proposed and requires bank validation and approval.

## Current prototype at a glance

| Component | Purpose and authority |
| --- | --- |
| Feature pipeline | Past-only card spending, velocity, category, time and location context. The displayed run category average is investigator context, not a model input. |
| Detection engine | Sparkov-trained XGBoost, Isolation Forest, observed device graph and rules produce a risk index. Below 80: approve; 80–89: challenge; 90+: potential fraud. All are shadow recommendations. |
| Live investigation | Dashboard shows tokenized card as a customer proxy, category and personal baselines, recent activity, model drivers and saved case evidence. |
| AI use one | On request, Gemini Hydrogen or the 3.8 Flash fallback explains a flagged case from minimized saved evidence. The model used is recorded. It cannot score or change a decision. |
| AI use two | On request, the same page-scoped Gemini key drafts a testable improvement proposal from finalized feedback. The proposal is saved as a key-free local Markdown review file. AI cannot retrain or release a model. |

## Feature engineering and model decision

The current prototype builds each feature from the same card’s transactions strictly earlier than the incoming event. It retains at most 30 earlier transactions for the personal baseline. The fixed 17-field contract is shared by Sparkov training, replay and live simulation; the current purchase cannot enter its own history.

| Feature family | Engineered inputs | Decision relevance |
| --- | --- | --- |
| Amount and time | Log of transaction amount; sine and cosine of hour. | Model inputs; time is cyclical so midnight is near late evening. |
| Recent activity | Earlier same-card counts in 10 minutes and 1 hour; earlier 24-hour spend; minutes since prior purchase. | Velocity uses event time and excludes the transaction being scored. |
| Personal spending | Amount divided by own prior mean, own prior 90th percentile and prior median in this merchant category. | Baselines use up to 30 earlier transactions on the same card; sparse history is explicit. |
| Familiarity | Seen merchant, seen category, familiar four-hour time block; prior history count. | A new merchant or small shop alone is not a fraud rule. |
| Location and device | Distance from last purchase; seen device; device-observed flag. | Missing device is marked unavailable; Sparkov does not supply device identifiers. |

The saved dashboard also shows the card’s earlier category mean and the mean of earlier transactions in that category within the current run, with observation counts. These are investigation context, not inputs to the trained model. Sparkov has no verified customer ID: the tokenized card is a customer proxy, and the current personal baseline is per card, not across all cards held by one person.

### Models and why they are used

| Component | Role and rationale |
| --- | --- |
| XGBoost, sparkov-temporal-v2 | Primary supervised classifier trained on labelled Sparkov transactions. Depth 6 and 300 boosting rounds capture nonlinear combinations of spending, velocity, time and familiarity. Its output is isotonic-calibrated using a separate earlier validation slice before policy use. |
| Isolation Forest | Secondary unusual-behaviour signal on the same feature snapshot. It can surface unfamiliar patterns but is not a fraud probability and does not decide alone. |
| Behaviour signal, device graph and rules | Deterministic policy evidence adds recent velocity, deviation from personal spending, travel, observed device sharing and defined attack patterns. Device graph evidence is absent when device data is unavailable. |

### Weighted policy and action selection

The implemented raw risk is:

min(1, 0.72 × calibrated XGBoost probability + 0.10 × normalized Isolation Forest signal + 0.08 × behavioural signal + 0.10 × observed device-sharing signal + 0.12 × min(number of triggered rules, 2))

The terms are policy weights, not a statistical ensemble probability; the rule bonus can contribute up to 0.24 before the result is capped at 1. Behaviour and graph signals are bounded from 0 to 1.

The versioned policy maps raw risk monotonically to a 0–100 action index. In this model bundle, raw anchors 0.22843 and 0.813 map to action indices 80 and 90. Below 80 means approve. 80 to below 90 means challenge; 90 or above means potential fraud/decline recommendation. The index is not a fraud probability and all prototype actions remain shadow recommendations.

Two explicit overrides apply. Rapid low-value attempts (R05, or R06 in synthetic runs) receive at least a challenge even when the weighted index is lower. In synthetic runs, a model-only alert with no corroborating rule is returned to approve because that source differs from Sparkov. Other rules include rapid activity, an amount high against both personal and category history, implausible travel, and a new observed device alongside activity. A shared device across earlier cards adds graph evidence only if a device identifier exists. These rules and weights require separate bank-data validation before pilot decisions could affect payments.

## Demonstration workflow

![Final demonstration workflow](assets/final_demonstration_workflow.png)

*Figure 1  The demonstration links detection, case review, feedback memory and an offline candidate result. The key is entered once in the active page and clears on refresh. No AI task runs until requested. Historical Ollama records retain their provenance.*

## Integrated system design

The numbered boxes show the proposed pilot path and its control boundaries. The running prototype uses an in-process stream and SQLite; Kafka, bank-managed feature state, isolated AI, release controls and enterprise case access are pilot targets.

![Final integrated system](assets/final_integrated_system.png)

*Figure 2  Only an independently approved, versioned model and feature bundle returns to live shadow scoring.*

## Pilot feature pipeline

The bank pilot joins authenticated transaction events with approved historical profiles. Each score uses information available before that transaction, then saves the exact feature snapshot for replay and investigation.

![Final pilot feature pipeline](assets/final_pilot_feature_pipeline.png)

*Figure 3  Live and historical features share one versioned contract; outcomes enter training only after review.*

## Data and identity boundary

Sparkov provides a card number but no separate verified customer ID. The prototype hashes the card number and labels it a customer proxy. A bank pilot needs an approved tokenized customer-to-card mapping before it can aggregate across a customer’s cards. Raw PAN, names and addresses must remain outside the LLM evidence packet.

## Pilot protection boundaries

![Final protection map](assets/final_protection_map.png)

*Figure 4  Proposed isolation and test coverage for each pilot component. These controls require bank implementation and independent verification.*

## Bank pilot workflow

- 1  Scope and approve.  Choose a payment channel, permitted data, retention, access roles, success measures and a sealed later-period validation cohort.

- 2  Connect in shadow mode.  Mirror tokenized events through bank-managed Kafka. Validate schema, event time and duplicates; preserve source and feature lineage.

- 3  Prove feature parity.  Reconstruct historical values using the same versioned definitions as online scoring. Check freshness, missingness and late-arrival behaviour.

- 4  Observe and investigate.  Measure precision, recall, false-alert workload, missed fraud, segment effects and latency. Authorized reviewers record outcomes and request case AI only when needed.

- 5  Evaluate improvement.  Use finalized disagreements to propose and test a challenger offline. Independent model-risk approval, signed release and rollback precede any wider pilot.

Pilot gate: remain in shadow mode until the bank confirms privacy, security, model-risk, operational and customer-impact requirements. The prototype’s local controls are demonstration controls, not evidence of production readiness.
