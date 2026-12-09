"""Explainability helpers using SHAP (when available) with deterministic attribution fallback."""

from __future__ import annotations

from typing import Any, List, Sequence

import numpy as np

from src.contracts import FeatureContribution


HUMAN_FEATURE_LABELS = {
    "amount_to_user_median": "amount far above user's normal median",
    "amount_zscore": "unusual transaction amount spike",
    "is_new_payee": "first-time / unverified payee",
    "is_odd_hour": "unusual late-night transaction hour",
    "tx_count_1h": "high 1-hour transaction velocity",
    "tx_count_24h": "elevated 24-hour transaction count",
    "unknown_call_active_or_recent": "recent unknown call metadata",
    "unknown_sms_trigger": "suspicious unknown SMS trigger",
    "screen_share_active": "active screen-sharing indicator",
    "chatbot_suspicion_score": "consent chatbot reported social-engineering signals",
    "is_new_device": "unrecognized login device",
    "location_jump_log": "abrupt geographic location jump",
    "login_to_tx_log": "abnormally fast login-to-payment timing",
    "failed_logins_24h": "repeated recent failed logins",
    "recent_sim_change": "recent SIM / carrier swap indicator",
    "typing_drift_score": "behavioural typing/swipe drift",
    "id_cluster_size": "multi-account shared identity cluster",
    "shared_phone_accounts": "multiple accounts sharing phone identifier",
    "shared_address_accounts": "multiple accounts sharing address identifier",
    "shared_device_accounts": "multiple accounts sharing home device",
    "identity_consistency_score": "low identity attribute consistency",
    "identity_builder_score": "elevated synthetic builder pattern score",
    "payee_prior_senders_count": "concentrated inbound payee activity",
    "payee_same_cluster_senders_count": "payee receiving funds from same identity cluster",
    "payee_cluster_concentration": "high same-cluster concentration on payee",
}


def format_contributions(
    feature_names: Sequence[str],
    feature_values: Sequence[float],
    shap_values: Sequence[float],
    top_k: int = 4,
) -> List[FeatureContribution]:
    pairs = []
    for name, val, imp in zip(feature_names, feature_values, shap_values):
        pairs.append(
            FeatureContribution(
                feature=str(name),
                value=round(float(val), 4),
                impact=round(float(imp), 4),
                direction="risk_increasing" if float(imp) >= 0 else "risk_reducing",
            )
        )
    pairs.sort(key=lambda c: abs(c.impact), reverse=True)
    return pairs[:top_k]


def build_reason_string(
    contributions: Sequence[FeatureContribution],
    default_msg: str,
    positive_only: bool = True,
) -> str:
    chosen = [
        HUMAN_FEATURE_LABELS.get(c.feature, c.feature.replace("_", " "))
        for c in contributions
        if (not positive_only or c.impact > 0.02)
    ]
    if not chosen:
        return default_msg
    return " + ".join(chosen[:3])


def compute_tree_shap_values(model: Any, x_row: np.ndarray) -> np.ndarray:
    """Compute SHAP values using shap.TreeExplainer when available, else weighted perturbation."""
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(x_row)
        if isinstance(vals, list):
            arr = np.asarray(vals[-1])[0]
        else:
            arr = np.asarray(vals)[0]
        if arr.ndim > 1:
            arr = arr[:, -1]
        return arr.astype(np.float64)
    except Exception:
        # Deterministic finite-difference attribution against zero/baseline
        base = np.zeros_like(x_row)
        p_full = float(model.predict_proba(x_row)[0, 1])
        impacts = np.zeros(x_row.shape[1], dtype=np.float64)
        for j in range(x_row.shape[1]):
            masked = x_row.copy()
            masked[0, j] = base[0, j]
            p_masked = float(model.predict_proba(masked)[0, 1])
            impacts[j] = p_full - p_masked
        return impacts
