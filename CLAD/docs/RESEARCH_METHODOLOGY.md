# CLAD Research Methodology, Model Justification, & Limitations

## 1. Model Selection Justification

| Module | Selected Architecture | Justification |
|---|---|---|
| **APP Scam** | XGBoost + Platt Calibration + Consent Chatbot | APP fraud involves sharp non-linear interactions between amount spikes, new payees, communication metadata, and opt-in user responses. Gradient-boosted trees excel on tabular interactions and yield exact TreeSHAP attributions. |
| **ATO** | PyTorch `SeqNet` LSTM + Static Session Head | Account takeover manifests as a temporal shift in a user's sequence of payments (sudden velocity burst, gap compression) paired with session anomalies (device change, location jump, typing drift, SIM swap). |
| **Synthetic ID** | NetworkX Bipartite & Payee Graphs + Random Forest | Synthetic rings share infrastructure (`phone_hash`, `address_hash`, `home_device_hash`) and route bust-out funds to shared mule payees. Graph component and time-aware cluster-concentration features expose coordinated rings. |
| **Decision Gate** | Validation-Trained Logistic Regression Stacker | Uncalibrated module probabilities are not directly comparable. Fitting a logistic meta-learner on held-out chronological validation predictions learns calibrated fusion weights without leaking test data. |

## 2. Historical Findings vs Rebuilt Pipeline

- **Historical README Baseline Findings** (preserved from prior Phase 1.5 notes):
  - Transaction-layer 3-seed ablation (2.8% test fraud): Sequence-only LSTM achieved `0.904` overall PR-AUC (`0.896` ATO); adding identity/payee graph features lifted Synthetic ID PR-AUC from `0.881` to `0.990`; APP remained `0.620–0.641` without behavioral/chatbot features.
  - Preliminary standalone APP mapping check reported lifting APP PR-AUC from `~0.63` to `~0.86` when mapping CLAD columns to APP features.
- **Newly Rebuilt CLAD Pipeline**:
  - Replaces simulated single-flag stand-ins with a structured 5-question opt-in chatbot and full end-to-end chronological evaluation (`evaluation/evaluate.py`).
  - Newly generated evaluation metrics are recorded separately in `evaluation/results/evaluation_report.json` once executed in a Python ML environment.

## 3. Dataset Assumptions & Limitations

1. **Synthetic Data Only**: All 65,300 transactions (1,500 genuine users, 20 rings of 5 synthetic accounts over 90 days) are synthetically generated with fixed seeds (`42`, `43`, `44`). Metrics do not claim real-world banking/UPI performance.
2. **Cold-Start Mule Payees**: Time-aware payee graph features have `0` prior senders on the very first payment from a synthetic ring to a brand-new mule payee; identity bipartite cluster features bridge this gap.
3. **Pre-Engineered Onboarding Scores**: `identity_consistency_score` and `identity_builder_score` represent upstream KYC signals rather than raw document verification logs.
4. **Chatbot Reliance on Honest Opt-In**: Coerced victims who decline the opt-in check or deny pressure during active social engineering remain harder to intercept via communication signals alone.
