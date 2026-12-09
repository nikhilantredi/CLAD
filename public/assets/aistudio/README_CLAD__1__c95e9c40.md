# CLAD — Cross-Layer Anomaly Detection in Digital Payments

> **Project status:** Phase 1.5 / 5 — proposal and system design are complete; core transaction-layer work and the standalone APP module are implemented. Shared-data retraining, ATO and synthetic-identity module completion, end-to-end integration, UI, and final evaluation remain in progress.

CLAD is a cross-layer fraud-detection project for digital payments. It aims to identify three fraud patterns—**Authorized Push Payment (APP) scams, Account Takeover (ATO), and Synthetic Identity fraud**—before a payment is finalized. Instead of relying on one type of signal, CLAD combines transaction history, identity relationships, session behaviour, and consent-based communication signals in a unified decision pipeline.

---

## Contents

- [Problem statement](#problem-statement)
- [System overview](#system-overview)
- [Fraud types](#fraud-types)
- [Architecture and modules](#architecture-and-modules)
- [Technology stack](#technology-stack)
- [Dataset](#dataset)
- [Current implementation and results](#current-implementation-and-results)
- [Project checklist](#project-checklist)
- [How to run the current modules](#how-to-run-the-current-modules)
- [Shared module contract](#shared-module-contract)
- [Limitations and research integrity](#limitations-and-research-integrity)
- [Team and project information](#team-and-project-information)

---

## Problem statement

Digital-payment fraud is not a single behaviour:

- An APP scam victim may authenticate and authorize a payment themselves after being manipulated.
- An ATO attacker may access a genuine account and behave differently from its owner.
- A synthetic-identity fraud ring may build apparently credible accounts over time before coordinating a rapid cash-out.

A transaction-only detector can miss a socially engineered payment that looks normal. A session-only detector may miss long-term identity relationships. CLAD therefore proposes a **cross-layer pipeline** in which specialised modules contribute risk scores and explanations to one decision gate.

## System overview

The intended pipeline is:

1. **Collect permitted signals** from transaction history, account relationships, session activity, and communication metadata.
2. **Score the transaction in specialised modules** for APP, ATO, and Synthetic Identity risk.
3. **Fuse module outputs** in a Unified Decision Gate.
4. **Warn and explain** by presenting the main risk reasons to the user.
5. **Let the user decide** whether to continue or cancel the payment, while recording the decision for audit.

The privacy design uses communication metadata rather than message or call content. The chatbot is intended to engage only after the user opts in.

```text
Transaction history ──> Transaction layer ─────────┐
                                                   │
Session signals ──────> ATO / behavioural signals ─┤
                                                   ├─> Unified Decision Gate
Communication metadata -> Consent-based APP flow ──┤          │
                                                   │          v
Identity relationships -> Synthetic-ID graph ─────┘    Warn & Explain
                                                              │
                                                       User confirms /
                                                          cancels
                                                              │
                                                         Audit log
```

The diagram represents the **target architecture**. The complete end-to-end pipeline and user interface are not yet finished.

## Fraud types

| Fraud type | Core challenge | Signals CLAD intends to use |
|---|---|---|
| **APP scam** | The genuine user authorizes the payment, so the transaction can appear legitimate. | New or unusual payee and amount context, unknown-call/SMS metadata, screen-sharing indicators, and consent-based chatbot responses about urgency or coercion. |
| **ATO** | An attacker accesses a genuine account and may make a short burst of payments. | New device, location jump, login-to-transaction timing, failed logins, recent SIM change, typing/swap-pattern drift, and transaction velocity. |
| **Synthetic Identity** | Fabricated identities build transaction history before a coordinated bust-out. | Shared phone/address/device identifiers, identity-graph clusters, account consistency and builder-pattern signals, and payee relationships across accounts. |

## Architecture and modules

### Transaction layer — implemented

The transaction layer scores payments using:

- **History features:** transaction amount relative to the user's past activity, transaction timing, gaps, velocity, and payment type.
- **Identity graph:** a NetworkX bipartite graph connecting users to phone, address, and home-device identifiers. Connected components provide account-cluster features.
- **Payee graph:** time-aware features describing earlier senders to a payee and whether those senders belong to the same identity cluster.
- **Sequence model:** a 10-step payment history is processed by an LSTM. The model can also combine the sequence representation with static history and graph features.

Session and communication signals are intentionally excluded from this layer; they belong to the behavioural/APP side of the architecture.

Main implementation files:

| File | Purpose |
|---|---|
| `features.py` | History features, identity graph, time-aware payee graph, and sequence-window construction |
| `model.py` | PyTorch `SeqNet` LSTM model and training/prediction helpers |
| `run_transaction_layer.py` | Time-based split, model ablation, metrics, PR curves, feature importance, and score export |
| `results/` | Expected output directory for metrics, plots, exported scores, and model weights |

### Module 1 — APP scam detection — implemented as a standalone module

The APP module includes:

- APP model and prediction wrapper.
- SHAP-based reason generation.
- Qualitative risk bands (`low`, `medium`, `high`).
- Prediction audit logging.
- FastAPI endpoints: `POST /score` and `GET /health`.
- A simulated chatbot suspicion signal used in the current experiments.

The module has undergone a v1.1 cleanup: repository-relative paths, corrected API launch behaviour, pinned dependencies, consistent threshold documentation, and five smoke tests were added.

**Important:** the chatbot suspicion flag is still a simulated stand-in. The actual consent-based chatbot flow and its live output are not yet complete. Module 1 also still needs an adapter and retraining on the shared CLAD dataset before it is considered fully integrated.

### Module 2 — ATO detection — in progress

Planned work:

- Wrap the current transaction-sequence model in the shared module response format.
- Add session-level features such as device changes, location jumps, typing/swipe drift, and SIM changes.
- Generate short, human-readable reason strings.
- Evaluate ATO separately from legitimate transactions.

### Module 3 — Synthetic Identity detection — in progress

Planned work:

- Wrap the identity/payee graph model in the shared response format.
- Add reason strings based on graph evidence, such as multiple accounts sharing an identifier.
- Evaluate synthetic-identity detection separately, including builder-phase accounts and bust-out behaviour.

### Module 4 — Integration service — pending

Planned work:

- Build a `/score_all` endpoint to call the three specialised modules.
- Fuse their outputs with a logistic-regression stacker and compare it with simple decision rules.
- Return an `allow` or `warn` decision with the most relevant reasons.
- Ensure module scores are combined using validation data rather than simply averaging raw scores.

### Warn & Explain dashboard — pending

Planned work:

- User-facing warning screen with reasons and confirm/cancel actions.
- React dashboard showing module risk bands/scores.
- Audit-log view for predictions and user overrides.

---

## Technology stack

| Area | Tools |
|---|---|
| Data handling | Python, Pandas, NumPy |
| Machine learning | scikit-learn, XGBoost, PyTorch |
| Graph modelling | NetworkX |
| Explainability | SHAP |
| Imbalanced learning | imbalanced-learn |
| Backend/API | FastAPI, Pydantic |
| Database (planned) | PostgreSQL |
| Frontend/dashboard (planned) | React, Recharts |
| Evaluation/plots | scikit-learn metrics, Matplotlib |

The stack is proposed across the project; not every component has been integrated into one running application yet.

## Dataset

CLAD currently uses a **fully synthetic dataset**. It contains no real users, accounts, phone numbers, or identifiers.

The documented seed-42 dataset contains approximately:

- **65,300 transactions**
- **1,600 users**: 1,500 genuine users and 100 synthetic-identity accounts organised into 20 rings of five
- **90 days** of simulated activity, starting 1 June 2026
- **Approximately 2.5% fraud**, across APP, ATO, and Synthetic Identity

The dataset includes transaction fields, session/ATO signals, communication metadata, identity fields, and fraud labels. It also includes hard negatives such as travelling users, new phones, large legitimate purchases, and shared family devices/addresses.

### Dataset rules

- Use chronological/time-based train, validation, and test splits; do not randomly split transactions.
- Do not use `is_fraud`, `fraud_type`, or `is_synthetic_account` as model input features.
- Do not feed raw IDs or hashes directly to the model; use identifiers to construct graph features.
- Report PR-AUC, precision, recall, and F1. Do not lead with accuracy on this imbalanced dataset.

See `CLAD_dataset_README.md` for the detailed field descriptions and generation assumptions.

## Current implementation and results

### Transaction-layer ablation

The transaction-layer README reports mean test PR-AUC across three seeds, with a test fraud rate of 2.8%:

| Model | Overall | APP | ATO | Synthetic ID |
|---|---:|---:|---:|---:|
| A — XGBoost, history only | 0.887 | 0.630 | 0.859 | 0.881 |
| B — XGBoost + account scores | 0.891 | 0.619 | 0.864 | 0.943 |
| C — XGBoost + identity/payee graph | 0.896 | 0.624 | 0.866 | **0.990** |
| D — LSTM, sequence only | **0.904** | **0.641** | **0.896** | 0.946 |
| E — LSTM, sequence + all static features (FULL) | 0.900 | 0.620 | 0.879 | 0.989 |

**Interpretation:**

- The graph features provide the clearest gain for Synthetic Identity detection: PR-AUC rises from 0.881 to 0.990 across the reported ablation.
- The sequence-only LSTM performs best for ATO in this comparison, with a more modest improvement over the XGBoost baseline.
- The full LSTM is not the best overall model in this ablation; it performs strongly on Synthetic ID but is slightly behind the sequence-only LSTM overall.
- APP remains difficult for the transaction layer (around 0.62–0.64 PR-AUC), supporting the need for behavioural and communication signals.

The PR curves are available as `pr_curves.png` in the transaction-layer results output. The uploaded project materials also include a PR-curve image and a three-seed ablation summary.

### APP module findings

The standalone APP module README reports that adding the simulated behavioural/chatbot signal improves recall on its hard social-engineering cases compared with transaction-only features. It also documents a sensitivity sweep of the assumed chatbot catch rate.

These APP-module results come from that module's own experiments and should **not** be combined directly with the transaction-layer table above. The modules still need shared-data retraining and a consistent end-to-end evaluation.

### Preliminary integration check

The project notes report that mapping the shared CLAD data to Module 1's input features and retraining lifted APP PR-AUC from approximately 0.63 to 0.86. Treat this as a preliminary integration check, not the final fused-system result. The full integration ablation and validation protocol still need to be completed and documented.

---

## Project checklist

The checklist below reflects the project status recorded in the current project notes and uploaded implementation documents.

### Completed

- [x] Define the three fraud types: APP, ATO, and Synthetic Identity.
- [x] Complete the problem scope and gap analysis.
- [x] Review eight papers and document their research gaps.
- [x] Prepare the CLAD project presentation covering the problem, gap, architecture, and technology stack.
- [x] Prepare the IEEE-style research paper draft with figure/table placeholders.
- [x] Create the synthetic CLAD dataset, generator, and dataset README.
- [x] Implement transaction history features.
- [x] Implement the identity graph and time-aware payee graph.
- [x] Implement the LSTM sequence model and XGBoost baselines.
- [x] Run the five-model transaction-layer ablation across three seeds and generate PR-curve/score outputs.
- [x] Build the standalone APP module with model scoring, SHAP reasons, risk bands, audit logging, and a FastAPI stub.
- [x] Define the shared `CONTRACT.md` output shape.
- [x] Clean up Module 1 paths, dependency pins, API launch instructions, threshold documentation, and `is_odd_hour` definition.
- [x] Add five Module 1 smoke tests.
- [x] Perform the preliminary CLAD-to-APP feature mapping/retraining check.

### Remaining — recommended order

#### 1. Finish Module 1 shared-data readiness

- [ ] Run the Module 1 smoke tests in the shared development environment.
- [ ] Confirm the exact dependency environment used by the team.
- [ ] Build and verify the adapter from CLAD dataset columns to Module 1's eight required input features.
- [ ] Retrain Module 1 on the shared CLAD dataset.
- [ ] Replace the simulated chatbot suspicion flag once the real consent-based flow is ready.
- [ ] Re-run calibration, sensitivity, and evaluation after shared-data retraining.

#### 2. Finalise the shared data and feature contract

- [ ] Adopt one shared CLAD dataset/version for all modules.
- [ ] Extend `CONTRACT.md` with the required ATO and Synthetic-ID input fields.
- [ ] Agree on feature definitions and time windows across modules.
- [ ] Preserve the contract output shape: `module`, `score`, `flag`, and `reason`.
- [ ] Keep raw model scores internal unless calibrated; use qualitative risk bands for user-facing display.

#### 3. Complete Module 2 — ATO

- [ ] Wrap the LSTM/model in the shared contract.
- [ ] Add session features: device change, location jump, typing/swipe drift, failed logins, and SIM change.
- [ ] Add concise reason strings.
- [ ] Evaluate ATO against legitimate transactions using the agreed time-based split.

#### 4. Complete Module 3 — Synthetic Identity

- [ ] Wrap the graph model in the shared contract.
- [ ] Add graph-based reason strings.
- [ ] Evaluate builder-phase and bust-out behaviour separately.
- [ ] Check graph performance on unseen time periods and identity rings.

#### 5. Build the real consent-based chatbot

- [ ] Implement an explicit opt-in flow.
- [ ] Ask three to five short questions about the call, urgency, screen-sharing, and payee.
- [ ] Produce a suspicion flag/score from the user's responses.
- [ ] Simulate unknown-call and SMS trigger events for the prototype.
- [ ] Keep the flow metadata-focused and avoid collecting message/call content.

#### 6. Build Module 4 — integration service

- [ ] Implement `/score_all` to call APP, ATO, and Synthetic-ID modules.
- [ ] Add a logistic-regression stacker trained on validation outputs.
- [ ] Compare the stacker against simple rules.
- [ ] Return an `allow`/`warn` decision and top contributing reasons.
- [ ] Log the prediction and any user override.

#### 7. Build Warn & Explain UI and dashboard

- [ ] Create the user warning screen.
- [ ] Show concise, understandable reasons for the warning.
- [ ] Add confirm/cancel actions.
- [ ] Build the React dashboard with module outputs and risk bands.
- [ ] Add an audit-log view.

#### 8. Complete end-to-end evaluation

- [ ] Compare each module alone against the fused system.
- [ ] Report results separately for APP, ATO, and Synthetic ID.
- [ ] Measure fusion gain, especially on APP.
- [ ] Run ablations with and without graph, session, communication, and chatbot signals.
- [ ] Run sensitivity analysis for the chatbot assumptions.
- [ ] Report PR-AUC, precision, recall, F1, alert rate, and seed variability.
- [ ] Document the time split, thresholds, calibration, and any limitations.

#### 9. Finalise research paper and presentation

- [ ] Rename the paper's working title **TrustGuard** to **CLAD** throughout.
- [ ] Replace placeholders with the final architecture, methodology, figures, and measured results.
- [ ] Add complete references.
- [ ] Write the abstract after the results and conclusions are stable.
- [ ] Update the presentation with final results and an end-to-end demo.
- [ ] Clearly disclose all synthetic-data and simulated-chatbot assumptions.

---

## How to run the current modules

### Transaction layer

From the transaction-layer project directory, install the documented dependencies:

```bash
pip install pandas numpy scikit-learn networkx xgboost torch matplotlib
```

Run the experiment:

```bash
python run_transaction_layer.py \
  --data clad_synthetic_transactions.csv \
  --out results \
  --seed 0
```

The script uses a chronological split:

- Train: day < 58
- Validation: days 58–69
- Test: day >= 70

It writes ablation metrics, PR curves, feature importance, transaction-layer scores, and model weights to the output directory.

### APP module

Use Python 3.12 and the exact versions in that module's `requirements.txt`:

```bash
pip install -r requirements.txt
python src/simulate.py
python src/export_model.py
python src/predict.py
```

Start the API from the module repository root:

```bash
uvicorn src.api:app --reload --port 8001
```

The API exposes:

- `GET /health`
- `POST /score`

Run the included smoke tests:

```bash
pytest tests/test_smoke.py -v
```

The APP module README also documents additional analysis scripts and a broader test suite. The project notes indicate that some of those test files were not included in the supplied cleanup bundle, so do not assume the full documented test suite has been run.

---

## Shared module contract

Each fraud module is expected to return a common structure:

```json
{
  "module": "APP",
  "score": 0.93,
  "flag": true,
  "reason": "new payee + unusual hour + amount far above account's normal pattern"
}
```

| Field | Meaning |
|---|---|
| `module` | `APP`, `ATO`, or `SYNTHETIC_ID` |
| `score` | Raw module score between 0 and 1 |
| `flag` | Whether the module's own threshold was crossed |
| `reason` | Short human-readable explanation |

Module 1 also returns `risk_band` and `prediction_id`.

**Score handling:** Module 1's raw score is not a calibrated probability because fraud examples were up-weighted during training. The contract therefore advises against showing raw scores as exact fraud percentages. The integration layer should learn how to combine module outputs using validation data, rather than averaging or taking the maximum of raw scores.

See `CONTRACT.md` for the authoritative input/output definitions and feature notes.

## Limitations and research integrity

- The dataset is synthetic. The reported metrics demonstrate the behaviour of the prototype on simulated data; they do not establish real-world UPI fraud performance.
- Identity builder and consistency scores are pre-engineered from assumed distributions rather than learned entirely from raw onboarding history.
- The chatbot signal is simulated in current APP experiments; it must be replaced with measured outputs from the consent-based flow.
- The transaction-layer payee graph has no prior-sender signal for a ring's first payment to a fresh mule payee.
- The transaction-layer experiments cover one 90-day simulated window and do not yet establish repeated-cycle or concept-drift performance.
- The APP module's precision/recall trade-off and calibration limitations must be considered when selecting warning thresholds.
- A warn decision is intended to prompt user review, not to be treated as proof that a transaction is fraudulent.

All paper and presentation claims should distinguish completed implementation, preliminary integration checks, simulated assumptions, and final measured end-to-end results.

## Team and project information

- **Project:** Cross-Layer Anomaly Detection in Digital Payments (CLAD)
- **Course/project:** Semester 3 Engineering Design Project, SY-B10
- **Guide:** Prof. Punam Sawale
- **Team:** Yashraj, Sujal, Anurag, and Nikhil
- **Current phase:** Phase 1.5 of 5 — proposal/design completed; module development and integration underway

---

*Keep this README updated as modules are merged, experiments are rerun, and the project status changes. The individual module READMEs and `CONTRACT.md` remain the detailed references for their respective implementations.*
