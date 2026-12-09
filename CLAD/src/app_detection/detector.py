"""Module 1: APP (Authorised Push Payment) Scam Detection."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, f1_score

from src.contracts import (
    ModuleName,
    ModuleOutput,
    ModuleStatus,
    TransactionContext,
    score_to_risk_band,
)
from src.explainability.shap_explainer import (
    build_reason_string,
    compute_tree_shap_values,
    format_contributions,
)
from src.features.engineering import APP_FEATURE_NAMES, context_to_feature_dict


class APPDetector:
    """XGBoost + validation-calibrated Platt scaler for APP social-engineering detection."""

    def __init__(self, model_dir: str | Path = "models/app") -> None:
        self.model_dir = Path(model_dir)
        self.base_model = None
        self.calibrator = None
        self.threshold: float = 0.42
        self.model_version: str = "app-xgb-cal-v2.0"

    def _extract_matrix(self, df: pd.DataFrame) -> np.ndarray:
        return df[APP_FEATURE_NAMES].to_numpy(dtype=np.float32)

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame, seed: int = 42) -> Dict[str, float]:
        from xgboost import XGBClassifier

        x_train = self._extract_matrix(train_df)
        y_train = (train_df["fraud_type"] == "APP").astype(int).to_numpy()
        x_val = self._extract_matrix(val_df)
        y_val = (val_df["fraud_type"] == "APP").astype(int).to_numpy()

        pos = max(1, int(y_train.sum()))
        neg = max(1, int((1 - y_train).sum()))
        scale_pos = min(20.0, neg / pos)

        self.base_model = XGBClassifier(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=2,
        )
        self.base_model.fit(x_train, y_train)

        # Calibrate on held-out chronological validation split using sigmoid (Platt) scaling
        self.calibrator = CalibratedClassifierCV(self.base_model, method="sigmoid", cv="prefit")
        self.calibrator.fit(x_val, y_val)

        val_probs = self.calibrator.predict_proba(x_val)[:, 1]
        best_t, best_f1 = 0.42, -1.0
        for t in np.linspace(0.20, 0.75, 23):
            f1 = f1_score(y_val, (val_probs >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1 = float(f1)
                best_t = float(t)
        self.threshold = round(best_t, 3)

        return {
            "val_pr_auc": float(average_precision_score(y_val, val_probs)),
            "val_best_f1": best_f1,
            "threshold": self.threshold,
        }

    def save(self) -> Path:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        path = self.model_dir / "app_model.joblib"
        joblib.dump(
            {
                "base_model": self.base_model,
                "calibrator": self.calibrator,
                "threshold": self.threshold,
                "model_version": self.model_version,
            },
            path,
        )
        return path

    def load(self) -> bool:
        path = self.model_dir / "app_model.joblib"
        if not path.exists():
            return False
        payload = joblib.load(path)
        self.base_model = payload["base_model"]
        self.calibrator = payload["calibrator"]
        self.threshold = float(payload.get("threshold", 0.42))
        self.model_version = str(payload.get("model_version", self.model_version))
        return True

    def predict_batch_scores(self, df: pd.DataFrame) -> np.ndarray:
        if self.calibrator is None:
            raise RuntimeError("APP model is not loaded or trained.")
        return self.calibrator.predict_proba(self._extract_matrix(df))[:, 1]

    def score_transaction(self, tx: TransactionContext) -> ModuleOutput:
        t0 = time.perf_counter()
        try:
            if self.calibrator is None or self.base_model is None:
                if not self.load():
                    raise RuntimeError("APP model artifact not found at models/app/app_model.joblib")

            fdict = context_to_feature_dict(tx)
            row = np.asarray([[fdict[name] for name in APP_FEATURE_NAMES]], dtype=np.float32)
            raw_score = float(self.base_model.predict_proba(row)[0, 1])
            cal_prob = float(self.calibrator.predict_proba(row)[0, 1])

            shap_vals = compute_tree_shap_values(self.base_model, row)
            contributions = format_contributions(APP_FEATURE_NAMES, row[0], shap_vals, top_k=4)
            flag = cal_prob >= self.threshold
            default_reason = (
                "No unusual APP scam or communication coercion signals detected"
                if not flag
                else "Elevated APP social-engineering risk"
            )
            reason = build_reason_string(contributions, default_reason, positive_only=flag)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            return ModuleOutput(
                module=ModuleName.APP,
                status=ModuleStatus.OK,
                score=round(raw_score, 4),
                calibrated_probability=round(cal_prob, 4),
                risk_band=score_to_risk_band(cal_prob),
                flag=bool(flag),
                reason=reason,
                contributing_features=contributions,
                latency_ms=latency_ms,
                model_version=self.model_version,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ModuleOutput(
                module=ModuleName.APP,
                status=ModuleStatus.ERROR,
                score=None,
                calibrated_probability=None,
                risk_band=score_to_risk_band(None),
                flag=False,
                reason="APP module unavailable; cannot verify social-engineering signals",
                contributing_features=[],
                latency_ms=latency_ms,
                model_version=self.model_version,
                error_detail=str(exc),
            )
