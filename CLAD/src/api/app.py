"""FastAPI service exposing CLAD detection modules, Unified Decision Gate, chatbot, and audit endpoints."""

from __future__ import annotations

import os
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.app_detection.chatbot import CHATBOT_QUESTIONS, evaluate_chatbot_responses
from src.app_detection.detector import APPDetector
from src.ato_detection.detector import ATODetector
from src.audit.logger import AuditLogger
from src.contracts import (
    ChatbotAnswers,
    DecisionGateOutput,
    ModuleName,
    ModuleOutput,
    ModuleStatus,
    ScoreAllRequest,
    SingleScoreRequest,
    UserDecisionRequest,
    score_to_risk_band,
)
from src.decision_gate.gate import UnifiedDecisionGate
from src.synthetic_identity.detector import SyntheticIdentityDetector


MODELS_DIR = os.environ.get("CLAD_MODELS_DIR", "models")

app = FastAPI(
    title="CLAD — Cross-Layer Anomaly Detection API",
    version="2.0.0",
    description="Modular digital payment fraud detection API for APP, ATO, and Synthetic Identity.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app_detector = APPDetector(model_dir=f"{MODELS_DIR}/app")
ato_detector = ATODetector(model_dir=f"{MODELS_DIR}/ato")
synth_detector = SyntheticIdentityDetector(model_dir=f"{MODELS_DIR}/synthetic_identity")
decision_gate = UnifiedDecisionGate(model_dir=f"{MODELS_DIR}/unified")
audit_logger = AuditLogger(
    db_path=os.environ.get("CLAD_AUDIT_DB_PATH", "data/processed/clad_audit.db"),
    jsonl_path=os.environ.get("CLAD_AUDIT_LOG_PATH", "data/processed/clad_audit.jsonl"),
)


@app.on_event("startup")
def _load_artifacts() -> None:
    app_detector.load()
    ato_detector.load()
    synth_detector.load()
    decision_gate.load()


def _score_single_module(module: ModuleName, request: SingleScoreRequest | ScoreAllRequest) -> ModuleOutput:
    tx = request.transaction
    if module == ModuleName.APP:
        return app_detector.score_transaction(tx)
    if module == ModuleName.ATO:
        return ato_detector.score_transaction(tx)
    if module == ModuleName.SYNTHETIC_ID:
        return synth_detector.score_transaction(tx)
    raise HTTPException(status_code=400, detail=f"Unsupported module: {module}")


@app.get("/health")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "service": "clad-api",
        "modules": {
            "APP": app_detector.calibrator is not None or app_detector.load(),
            "ATO": ato_detector.seq_model is not None or ato_detector.load(),
            "SYNTHETIC_ID": synth_detector.calibrator is not None or synth_detector.load(),
            "UNIFIED_STACKER": decision_gate.stacker is not None or decision_gate.load(),
        },
    }


@app.post("/score", response_model=ModuleOutput)
def score_individual_module(req: SingleScoreRequest) -> ModuleOutput:
    return _score_single_module(req.module, req)


@app.post("/score_all", response_model=DecisionGateOutput)
def score_all_modules(req: ScoreAllRequest) -> DecisionGateOutput:
    failed_sim = set(req.simulate_failed_modules)
    outputs: Dict[str, ModuleOutput] = {}

    for mod in (ModuleName.APP, ModuleName.ATO, ModuleName.SYNTHETIC_ID):
        if mod in failed_sim:
            outputs[mod.value] = ModuleOutput(
                module=mod,
                status=ModuleStatus.UNAVAILABLE,
                score=None,
                calibrated_probability=None,
                risk_band=score_to_risk_band(None),
                flag=False,
                reason=f"{mod.value} module simulated offline for resilience testing",
                contributing_features=[],
                latency_ms=0.0,
                model_version="unavailable",
                error_detail="Simulated module failure",
            )
        else:
            outputs[mod.value] = _score_single_module(mod, req)

    gate_result = decision_gate.decide(
        transaction_id=req.transaction.transaction_id,
        module_outputs=outputs,
    )
    audit_logger.log_prediction(
        gate_output=gate_result,
        user_id=req.transaction.user_id,
        payee_id=req.transaction.payee_id,
        amount=req.transaction.amount,
    )
    return gate_result


@app.get("/chatbot/questions")
def get_chatbot_questions() -> Dict[str, object]:
    return {
        "privacy_notice": "Consent required. Responses compute a session suspicion score without storing call audio or SMS content.",
        "questions": [
            {"id": q.id, "prompt": q.prompt, "weight": q.weight}
            for q in CHATBOT_QUESTIONS
        ],
    }


@app.post("/chatbot/evaluate")
def evaluate_chatbot(answers: ChatbotAnswers) -> Dict[str, object]:
    return evaluate_chatbot_responses(answers)


@app.post("/audit/{prediction_id}/decision")
def record_user_decision(prediction_id: str, body: UserDecisionRequest) -> Dict[str, object]:
    ok = audit_logger.record_user_decision(prediction_id, body.action, body.notes)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Prediction ID '{prediction_id}' not found")
    return {"status": "recorded", "prediction_id": prediction_id, "action": body.action.value}


@app.get("/audit")
def list_audit_events(limit: int = 100) -> Dict[str, object]:
    events = audit_logger.list_events(limit=min(max(limit, 1), 500))
    return {"count": len(events), "events": events}
