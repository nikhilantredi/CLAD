# CLAD Shared Data & Module API Contract (`CONTRACT.md`)

## 1. Purpose

This document defines the authoritative input features, module output structure, score semantics, and Unified Decision Gate contract shared across all CLAD fraud detection modules (**APP**, **ATO**, **SYNTHETIC_ID**) and the integration API.

---

## 2. Core Principles

1. **Independence & Modularity:** Each detection module (`APP`, `ATO`, `SYNTHETIC_ID`) must run independently and expose a uniform prediction contract.
2. **Never Auto-Block:** The Unified Decision Gate produces only two outcomes: `ALLOW` or `WARN`. Final transaction confirmation or cancellation always remains with the user.
3. **Zero Raw-Score Misrepresentation:** Uncalibrated raw classifier outputs (e.g., from class-weighted or oversampled training) must never be displayed as fraud probabilities. User-facing outputs use qualitative risk bands (`low`, `medium`, `high`) or validation-calibrated probabilities (`calibrated_probability`).
4. **Explicit Failure Handling:** A failed or unavailable module must return `status: "error"` (never a silent `0.0` normal score). The Decision Gate explicitly tracks `failed_modules` and adapts without fabricating safety.
5. **Privacy-By-Design:** APP communication checks rely strictly on opt-in metadata (e.g., unknown call/SMS flags, screen-share flag) and explicit consent-based chatbot answers. Never collect, monitor, or persist private call audio, SMS message text, or personal conversations.
6. **Leakage Prevention:** Never pass `is_fraud`, `fraud_type`, `is_synthetic_account`, or future transaction aggregates as model features. Raw identifiers (`user_id`, `phone_hash`, `address_hash`, `device_hash`, `payee_id`) must never be fed directly as numeric model features; use them strictly to construct causal history and graph topology features.

---

## 3. Shared Module Output Schema

Every module returns the following JSON structure (preserving the core `module`, `score`, `flag`, `reason` fields from CLAD Phase 1 while extending with explicit status, calibrated probability, risk band, and contributing features):

```json
{
  "module": "APP",
  "status": "ok",
  "score": 0.874,
  "calibrated_probability": 0.812,
  "risk_band": "high",
  "flag": true,
  "reason": "new payee + unusual hour + consent chatbot reported urgency and screen-sharing request",
  "contributing_features": [
    {"feature": "chatbot_suspicion_score", "value": 0.90, "impact": 0.42, "direction": "risk_increasing"},
    {"feature": "is_new_payee", "value": 1.0, "impact": 0.21, "direction": "risk_increasing"},
    {"feature": "amount_to_user_median", "value": 6.4, "impact": 0.18, "direction": "risk_increasing"}
  ],
  "latency_ms": 4.2,
  "model_version": "app-xgb-cal-v2.0"
}
```

### Field Definitions

| Field | Type | Description |
|---|---|---|
| `module` | `"APP" \| "ATO" \| "SYNTHETIC_ID"` | Module identifier |
| `status` | `"ok" \| "error" \| "unavailable"` | Execution status; failed modules never emit `"ok"` with score `0.0` |
| `score` | `float \| null` | Module score in `[0.0, 1.0]`, or `null` when `status != "ok"` |
| `calibrated_probability` | `float \| null` | Validation-calibrated probability (Platt/isotonic), `null` if uncalibrated or failed |
| `risk_band` | `"low" \| "medium" \| "high" \| "unknown"` | Qualitative band for user-facing display (`low < 0.30`, `0.30 <= medium < 0.65`, `high >= 0.65`) |
| `flag` | `bool` | Whether the module's validation-tuned alert threshold was crossed |
| `reason` | `string` | Concise human-readable explanation |
| `contributing_features` | `list[FeatureContribution]` | Top feature attributions (SHAP or graph/sequence attributions) |
| `latency_ms` | `float` | Module scoring latency in milliseconds |
| `model_version` | `string` | Trained artifact version identifier |

---

## 4. Unified Decision Gate Output Schema (`/score_all`)

```json
{
  "prediction_id": "pred_9b82f1a0",
  "transaction_id": "tx_10492",
  "decision": "WARN",
  "gate_mode": "logistic_stacker",
  "unified_risk_score": 0.84,
  "risk_band": "high",
  "reasons": [
    "[APP] New payee + unexpected call metadata + consent chatbot flagged remote screen-sharing request",
    "[ATO] Session shows slight velocity elevation"
  ],
  "modules": {
    "APP": { "...": "..." },
    "ATO": { "...": "..." },
    "SYNTHETIC_ID": { "...": "..." }
  },
  "failed_modules": [],
  "user_action_required": true,
  "timestamp_utc": "2026-08-14T18:22:05Z"
}
```

- `decision` is strictly `"ALLOW"` or `"WARN"`.
- `gate_mode` is `"logistic_stacker"` (trained on leakage-free validation split) or `"rule_fallback"` (when stacker artifact is unavailable or a module failed).

---

## 5. Module Input Contracts

### 5.1 Transaction & History Features (Shared)
- `transaction_id`, `user_id`, `payee_id`, `amount`, `timestamp_utc`, `day_index` (0–89), `payment_type` (`P2P`, `MERCHANT`, `BILL_PAY`, `BANK_TRANSFER`)
- Causal historical aggregates (computed strictly prior to `timestamp_utc`):
  - `user_tx_count_past`, `user_mean_amount_past`, `user_std_amount_past`, `user_median_amount_past`
  - `amount_to_user_median`, `amount_zscore`
  - `time_since_last_tx_sec`, `tx_count_1h`, `tx_count_24h`
  - `is_new_payee`, `is_odd_hour` (local hour in `[0, 1, 2, 3, 4, 5, 23]`)

### 5.2 APP Module Features (8 Core Inputs + Opt-In Chatbot)
1. `amount_to_user_median`
2. `is_new_payee`
3. `is_odd_hour`
4. `tx_count_24h`
5. `unknown_call_active_or_recent` (boolean metadata flag, no audio/content)
6. `unknown_sms_trigger` (boolean metadata flag, no message text)
7. `screen_share_active` (OS accessibility/cast indicator metadata)
8. `chatbot_suspicion_score` (`0.0–1.0` computed from explicit opt-in user responses; `0.0` when not invoked)

### 5.3 ATO Module Features (10-Step Sequence + Session Signals)
- 10-step causal transaction sequence (`[amount_norm, log_gap_sec, is_new_payee, is_odd_hour, tx_count_1h]`)
- Session signals: `is_new_device`, `location_jump_km`, `login_to_tx_sec`, `failed_logins_24h`, `recent_sim_change`, `typing_drift_score`, `tx_velocity_1h`

### 5.4 Synthetic Identity Module Features (Identity & Payee Graphs)
- Identity bipartite graph features (User ↔ `{phone_hash, address_hash, home_device_hash}`):
  - `id_cluster_size`, `shared_phone_accounts`, `shared_address_accounts`, `shared_device_accounts`
  - `account_age_days`, `identity_consistency_score`, `identity_builder_score`
- Time-aware payee graph features (strictly past senders):
  - `payee_prior_senders_count`, `payee_same_cluster_senders_count`, `payee_cluster_concentration`, `is_bustout_velocity`
