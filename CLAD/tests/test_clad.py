"""Comprehensive pytest suite for CLAD."""

from __future__ import annotations

import pandas as pd
import pytest

from src.app_detection.chatbot import evaluate_chatbot_responses
from src.contracts import (
    ChatbotAnswers,
    FinalDecision,
    ModuleName,
    ModuleOutput,
    ModuleStatus,
    RiskBand,
    TransactionContext,
    UserOverrideAction,
)
from src.data.generator import generate_synthetic_records
from src.decision_gate.gate import UnifiedDecisionGate
from src.features.engineering import engineer_features_dataframe


def test_dataset_generation_reproducible_and_no_leakage_splits():
    r1 = generate_synthetic_records(seed=42, n_genuine_users=120, n_rings=4, ring_size=5, n_days=90)
    r2 = generate_synthetic_records(seed=42, n_genuine_users=120, n_rings=4, ring_size=5, n_days=90)
    assert len(r1) == len(r2)
    assert r1[0] == r2[0]
    splits = {r["split"] for r in r1}
    assert splits == {"train", "val", "test"}
    for r in r1:
        if r["day_index"] < 58:
            assert r["split"] == "train"
        elif r["day_index"] <= 69:
            assert r["split"] == "val"
        else:
            assert r["split"] == "test"


def test_feature_engineering_causal_and_graph_features():
    recs = generate_synthetic_records(seed=42, n_genuine_users=80, n_rings=3, ring_size=5, n_days=90)
    df = pd.DataFrame(recs)
    feat_df, seq = engineer_features_dataframe(df)
    assert seq.shape == (len(df), 10, 5)
    assert "id_cluster_size" in feat_df.columns
    assert "payee_prior_senders_count" in feat_df.columns
    synth_rows = feat_df[feat_df["is_synthetic_account"] == 1]
    assert (synth_rows["id_cluster_size"] >= 5).all()


def test_consent_chatbot_privacy_and_scoring():
    declined = evaluate_chatbot_responses(
        ChatbotAnswers(consented=False, urgency_or_secrecy_pressure=True)
    )
    assert declined["suspicion_score"] == 0.0
    assert declined["consented"] is False

    flagged = evaluate_chatbot_responses(
        ChatbotAnswers(
            consented=True,
            unexpected_call_or_message=True,
            urgency_or_secrecy_pressure=True,
            asked_for_screen_share_or_otp=True,
        )
    )
    assert flagged["suspicion_score"] >= 0.70
    assert len(flagged["flagged_signals"]) == 3


def test_decision_gate_never_auto_blocks_and_handles_failed_modules():
    gate = UnifiedDecisionGate(warn_threshold=0.45)
    outputs = {
        "APP": ModuleOutput(
            module=ModuleName.APP,
            status=ModuleStatus.OK,
            score=0.12,
            calibrated_probability=0.12,
            risk_band=RiskBand.LOW,
            flag=False,
            reason="Normal APP profile",
        ),
        "ATO": ModuleOutput(
            module=ModuleName.ATO,
            status=ModuleStatus.ERROR,
            score=None,
            calibrated_probability=None,
            risk_band=RiskBand.UNKNOWN,
            flag=False,
            reason="ATO service timeout",
        ),
        "SYNTHETIC_ID": ModuleOutput(
            module=ModuleName.SYNTHETIC_ID,
            status=ModuleStatus.OK,
            score=0.10,
            calibrated_probability=0.10,
            risk_band=RiskBand.LOW,
            flag=False,
            reason="Normal identity cluster",
        ),
    }
    res = gate.decide("tx_test_01", outputs)
    assert res.decision in (FinalDecision.ALLOW, FinalDecision.WARN)
    assert "ATO" in res.failed_modules
    assert res.gate_mode == "rule_fallback"

    # If all modules fail, gate must explicitly WARN rather than silently ALLOW
    all_failed = {
        k: ModuleOutput(
            module=ModuleName(k),
            status=ModuleStatus.ERROR,
            score=None,
            calibrated_probability=None,
            risk_band=RiskBand.UNKNOWN,
            flag=False,
            reason=f"{k} failed",
        )
        for k in ("APP", "ATO", "SYNTHETIC_ID")
    }
    res_fail = gate.decide("tx_test_02", all_failed)
    assert res_fail.decision == FinalDecision.WARN
    assert len(res_fail.failed_modules) == 3


def test_invalid_transaction_input_validation():
    with pytest.raises(Exception):
        TransactionContext(
            transaction_id="tx_bad",
            user_id="usr_1",
            payee_id="pay_1",
            amount=-100.0,
        )


def test_audit_logger_roundtrip(tmp_path):
    from src.audit.logger import AuditLogger

    logger = AuditLogger(
        db_path=tmp_path / "audit.db",
        jsonl_path=tmp_path / "audit.jsonl",
    )
    gate = UnifiedDecisionGate()
    res = gate.decide(
        "tx_99",
        {
            "APP": ModuleOutput(
                module=ModuleName.APP,
                status=ModuleStatus.OK,
                score=0.85,
                calibrated_probability=0.82,
                risk_band=RiskBand.HIGH,
                flag=True,
                reason="Unexpected call + screen share",
            ),
            "ATO": ModuleOutput(
                module=ModuleName.ATO,
                status=ModuleStatus.OK,
                score=0.08,
                calibrated_probability=0.08,
                risk_band=RiskBand.LOW,
                flag=False,
                reason="Normal session",
            ),
            "SYNTHETIC_ID": ModuleOutput(
                module=ModuleName.SYNTHETIC_ID,
                status=ModuleStatus.OK,
                score=0.05,
                calibrated_probability=0.05,
                risk_band=RiskBand.LOW,
                flag=False,
                reason="Isolated account",
            ),
        },
    )
    assert res.decision == FinalDecision.WARN
    logger.log_prediction(res, user_id="usr_1", payee_id="pay_9", amount=15000.0)
    assert logger.record_user_decision(res.prediction_id, UserOverrideAction.CANCELLED, "User aborted")
    events = logger.list_events()
    assert len(events) == 1
    assert events[0]["user_override"] == "CANCELLED"
