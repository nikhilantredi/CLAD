"""Shared Pydantic/dataclass contracts for CLAD detection modules and Decision Gate."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ModuleName(str, Enum):
    APP = "APP"
    ATO = "ATO"
    SYNTHETIC_ID = "SYNTHETIC_ID"


class ModuleStatus(str, Enum):
    OK = "ok"
    ERROR = "error"
    UNAVAILABLE = "unavailable"


class RiskBand(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class FinalDecision(str, Enum):
    ALLOW = "ALLOW"
    WARN = "WARN"


class UserOverrideAction(str, Enum):
    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    CANCELLED = "CANCELLED"


class FeatureContribution(BaseModel):
    feature: str
    value: float
    impact: float
    direction: str = Field(description="'risk_increasing' or 'risk_reducing'")


class ModuleOutput(BaseModel):
    module: ModuleName
    status: ModuleStatus = ModuleStatus.OK
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    calibrated_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    risk_band: RiskBand = RiskBand.UNKNOWN
    flag: bool = False
    reason: str
    contributing_features: List[FeatureContribution] = Field(default_factory=list)
    latency_ms: float = 0.0
    model_version: str = "uninitialized"
    error_detail: Optional[str] = None


class ChatbotAnswers(BaseModel):
    """Explicit consent-based APP chatbot responses (privacy-preserving; no call/SMS content)."""
    consented: bool = False
    unexpected_call_or_message: bool = False
    urgency_or_secrecy_pressure: bool = False
    asked_for_screen_share_or_otp: bool = False
    authority_or_support_impersonation: bool = False
    unverified_payee_purpose: bool = False


class TransactionContext(BaseModel):
    transaction_id: str = Field(..., min_length=1)
    user_id: str = Field(..., min_length=1)
    payee_id: str = Field(..., min_length=1)
    amount: float = Field(..., gt=0.0)
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    day_index: int = Field(default=75, ge=0)
    hour_of_day: int = Field(default=14, ge=0, le=23)
    payment_type: str = Field(default="P2P")

    # Causal history features (must reflect strictly past activity)
    user_tx_count_past: int = Field(default=12, ge=0)
    user_median_amount_past: float = Field(default=1200.0, gt=0.0)
    user_mean_amount_past: float = Field(default=1400.0, gt=0.0)
    user_std_amount_past: float = Field(default=600.0, ge=0.0)
    time_since_last_tx_sec: float = Field(default=86400.0, ge=0.0)
    tx_count_1h: int = Field(default=0, ge=0)
    tx_count_24h: int = Field(default=1, ge=0)
    is_new_payee: int = Field(default=0, ge=0, le=1)

    # APP communication metadata (no content stored)
    unknown_call_active_or_recent: int = Field(default=0, ge=0, le=1)
    unknown_sms_trigger: int = Field(default=0, ge=0, le=1)
    screen_share_active: int = Field(default=0, ge=0, le=1)
    chatbot_suspicion_score: float = Field(default=0.0, ge=0.0, le=1.0)
    chatbot_answers: Optional[ChatbotAnswers] = None

    # ATO session signals
    is_new_device: int = Field(default=0, ge=0, le=1)
    location_jump_km: float = Field(default=0.0, ge=0.0)
    login_to_tx_sec: float = Field(default=120.0, ge=0.0)
    failed_logins_24h: int = Field(default=0, ge=0)
    recent_sim_change: int = Field(default=0, ge=0, le=1)
    typing_drift_score: float = Field(default=0.05, ge=0.0, le=1.0)
    tx_velocity_1h: int = Field(default=0, ge=0)
    # Optional 10-step history for LSTM: each step has 5 normalized scalars
    sequence_history: Optional[List[List[float]]] = None

    # Synthetic identity & graph signals
    account_age_days: float = Field(default=180.0, ge=0.0)
    id_cluster_size: int = Field(default=1, ge=1)
    shared_phone_accounts: int = Field(default=1, ge=1)
    shared_address_accounts: int = Field(default=1, ge=1)
    shared_device_accounts: int = Field(default=1, ge=1)
    identity_consistency_score: float = Field(default=0.92, ge=0.0, le=1.0)
    identity_builder_score: float = Field(default=0.10, ge=0.0, le=1.0)
    payee_prior_senders_count: int = Field(default=2, ge=0)
    payee_same_cluster_senders_count: int = Field(default=0, ge=0)


class SingleScoreRequest(BaseModel):
    module: ModuleName
    transaction: TransactionContext


class ScoreAllRequest(BaseModel):
    transaction: TransactionContext
    simulate_failed_modules: List[ModuleName] = Field(default_factory=list)


class DecisionGateOutput(BaseModel):
    prediction_id: str
    transaction_id: str
    decision: FinalDecision
    gate_mode: str
    unified_risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_band: RiskBand
    reasons: List[str]
    modules: Dict[str, ModuleOutput]
    failed_modules: List[str] = Field(default_factory=list)
    user_action_required: bool = True
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class UserDecisionRequest(BaseModel):
    action: UserOverrideAction
    notes: Optional[str] = None


def score_to_risk_band(score: Optional[float]) -> RiskBand:
    if score is None:
        return RiskBand.UNKNOWN
    if score >= 0.65:
        return RiskBand.HIGH
    if score >= 0.30:
        return RiskBand.MEDIUM
    return RiskBand.LOW
