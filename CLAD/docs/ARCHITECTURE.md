# CLAD Architecture & Design Documentation

## 1. End-to-End Pipeline

CLAD separates fraud detection into three autonomous, domain-specific layers before fusing their calibrated outputs in a Unified Decision Gate:

```text
Transaction + Causal History ──> [ Module 1: APP Scam (XGBoost + Opt-In Chatbot + SHAP) ] ──┐
                                                                                           │
Session + 10-Step Sequence   ──> [ Module 2: ATO (PyTorch SeqNet LSTM + Session Signals) ] ├──> [ Unified Decision Gate ] ──> ALLOW / WARN
                                                                                           │       (LR Stacker / Fallback)         │
Identity + Payee Graphs      ──> [ Module 3: Synthetic ID (NetworkX Graphs + RF + SHAP)  ] ┘                                       v
                                                                                                                          User Confirm / Cancel
                                                                                                                                   │
                                                                                                                                   v
                                                                                                                              Audit Log
```

## 2. Fault Isolation & Explicit Failure Handling

- Every module catches internal exceptions or missing artifacts and returns `status: "error"` with `score: null`, `calibrated_probability: null`, and `risk_band: "unknown"`.
- The Unified Decision Gate never treats a failed module as `0.0`.
- When all 3 modules return `"ok"` and the validation-trained Logistic Regression stacker is present, the gate uses the stacker.
- When any module fails or is simulated offline, the gate switches to `gate_mode: "rule_fallback"`, renormalizes weights strictly across healthy modules, adds a conservative safety margin, and explicitly lists `failed_modules` in the response.

## 3. Non-Blocking Human-in-the-Loop Policy

Digital payment fraud interventions carry false-positive friction risks. CLAD strictly enforces:
- **ALLOW**: No coercive, takeover, or synthetic-ring signals crossed warning thresholds.
- **WARN**: High-confidence or elevated risk detected. Presents human-readable reasons and lets the user **Confirm** or **Cancel**. All user overrides are recorded in the audit log.
