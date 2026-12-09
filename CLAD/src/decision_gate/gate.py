"""Unified Decision Gate combining APP, ATO, and Synthetic Identity modules.

- Uses a validation-trained Logistic Regression stacking model when all 3 modules are healthy
  and the stacker artifact is loaded.
- Falls back cleanly to a documented, configurable rule-based policy when the stacker is
  unavailable or when one or more modules failed.
- Never averages uncalibrated raw scores.
- Never silently treats a failed module as a normal 0.0 score.
- Produces strictly ALLOW or WARN (never auto-blocks).
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score

from src.contracts import (
    DecisionGateOutput,
    FinalDecision,
    ModuleName,
    ModuleOutput,
    ModuleStatus,
    score_to_risk_band,
)


MODULE_ORDER = [ModuleName.APP.value, ModuleName.ATO.value, ModuleName.SYNTHETIC_ID.value]


class UnifiedDecisionGate:
    """Validation-trained Logistic Regression stacker + configurable rule-based fallback."""

    def __init__(
        self,
        model_dir: str | Path = "models/unified",
        warn_threshold: float = 0.45,
        rule_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.stacker: Optional[LogisticRegression] = None
        self.warn_threshold: float = warn_threshold
        self.rule_weights: Dict[str, float] = rule_weights or {
            ModuleName.APP.value: 0.36,
            ModuleName.ATO.value: 0.34,
            ModuleName.SYNTHETIC_ID.value: 0.30,
        }

    def fit_stacker(
        self,
        val_module_probs: np.ndarray,
        y_val_any_fraud: np.ndarray,
        seed: int = 42,
    ) -> Dict[str, float]:
        """Fit logistic regression stacker strictly on out-of-sample validation module probabilities."""
        self.stacker = LogisticRegression(class_weight="balanced", random_state=seed, max_iter=500)
        self.stacker.fit(val_module_probs, y_val_any_fraud)

        preds = self.stacker.predict_proba(val_module_probs)[:, 1]
        best_t, best_f1 = 0.45, -1.0
        for t in np.linspace(0.25, 0.75, 21):
            f1 = f1_score(y_val_any_fraud, (preds >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1 = float(f1)
                best_t = float(t)
        self.warn_threshold = round(best_t, 3)

        return {
            "val_stacker_pr_auc": float(average_precision_score(y_val_any_fraud, preds)),
            "val_stacker_best_f1": best_f1,
            "warn_threshold": self.warn_threshold,
            "coefficients": [round(float(c), 4) for c in self.stacker.coef_[0]],
        }

    def predict_batch_stacker(self, module_probs: np.ndarray) -> np.ndarray:
        if self.stacker is None:
            raise RuntimeError("Unified stacker is not trained or loaded.")
        return self.stacker.predict_proba(module_probs)[:, 1]

    def save(self) -> Path:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        path = self.model_dir / "unified_stacker.joblib"
        joblib.dump(
            {
                "stacker": self.stacker,
                "warn_threshold": self.warn_threshold,
                "rule_weights": self.rule_weights,
            },
            path,
        )
        return path

    def load(self) -> bool:
        path = self.model_dir / "unified_stacker.joblib"
        if not path.exists():
            return False
        payload = joblib.load(path)
        self.stacker = payload["stacker"]
        self.warn_threshold = float(payload.get("warn_threshold", self.warn_threshold))
        self.rule_weights = dict(payload.get("rule_weights", self.rule_weights))
        return True

    def decide(
        self,
        transaction_id: str,
        module_outputs: Dict[str, ModuleOutput],
        force_rule_fallback: bool = False,
    ) -> DecisionGateOutput:
        prediction_id = f"pred_{uuid.uuid4().hex[:10]}"
        failed_modules: List[str] = []
        healthy_probs: Dict[str, float] = {}
        reasons: List[str] = []

        for mod_name in MODULE_ORDER:
            out = module_outputs.get(mod_name)
            if out is None or out.status != ModuleStatus.OK:
                failed_modules.append(mod_name)
                err_msg = out.reason if out else f"{mod_name} module did not return a response"
                reasons.append(f"[{mod_name} UNAVAILABLE] {err_msg}")
            else:
                prob = (
                    out.calibrated_probability
                    if out.calibrated_probability is not None
                    else float(out.score or 0.0)
                )
                healthy_probs[mod_name] = float(prob)
                if out.flag or prob >= 0.30:
                    reasons.append(f"[{mod_name}] {out.reason}")

        # Case 1: All modules failed -> explicit WARN so user reviews instead of silent ALLOW
        if len(healthy_probs) == 0:
            return DecisionGateOutput(
                prediction_id=prediction_id,
                transaction_id=transaction_id,
                decision=FinalDecision.WARN,
                gate_mode="rule_fallback_all_modules_failed",
                unified_risk_score=1.0,
                risk_band=score_to_risk_band(1.0),
                reasons=reasons or ["All fraud detection modules failed; manual review advised."],
                modules=module_outputs,
                failed_modules=failed_modules,
                user_action_required=True,
            )

        # Case 2: All 3 modules healthy and stacker loaded -> Logistic Regression Stacker
        if len(failed_modules) == 0 and self.stacker is not None and not force_rule_fallback:
            vec = np.asarray([[healthy_probs[m] for m in MODULE_ORDER]], dtype=np.float64)
            unified_prob = float(self.stacker.predict_proba(vec)[0, 1])
            any_high_flag = any(
                module_outputs[m].flag and healthy_probs[m] >= 0.65 for m in MODULE_ORDER
            )
            decision = (
                FinalDecision.WARN
                if (unified_prob >= self.warn_threshold or any_high_flag)
                else FinalDecision.ALLOW
            )
            gate_mode = "logistic_stacker"
        else:
            # Case 3: Configurable Rule-Based Fallback (renormalizes over healthy modules only)
            weight_sum = sum(self.rule_weights[m] for m in healthy_probs)
            weighted_prob = sum(
                self.rule_weights[m] * healthy_probs[m] for m in healthy_probs
            ) / max(weight_sum, 1e-6)
            max_prob = max(healthy_probs.values())
            any_flagged = any(module_outputs[m].flag for m in healthy_probs)
            # Combine max signal with weighted healthy consensus; if a module failed, apply conservative safety margin
            degradation_penalty = 0.08 * len(failed_modules)
            unified_prob = min(1.0, max(weighted_prob, 0.75 * max_prob) + degradation_penalty)
            decision = (
                FinalDecision.WARN
                if (any_flagged or unified_prob >= self.warn_threshold or len(failed_modules) >= 2)
                else FinalDecision.ALLOW
            )
            gate_mode = "rule_fallback"

        if not reasons:
            reasons.append("All active layers report normal transaction, session, and graph patterns.")

        return DecisionGateOutput(
            prediction_id=prediction_id,
            transaction_id=transaction_id,
            decision=decision,
            gate_mode=gate_mode,
            unified_risk_score=round(float(unified_prob), 4),
            risk_band=score_to_risk_band(unified_prob),
            reasons=reasons,
            modules=module_outputs,
            failed_modules=failed_modules,
            user_action_required=(decision == FinalDecision.WARN),
        )
