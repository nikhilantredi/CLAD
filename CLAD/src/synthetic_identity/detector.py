"""Module 3: Synthetic Identity & Coordinated Ring Detection via NetworkX Graph Features."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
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
from src.features.engineering import SYNTHETIC_FEATURE_NAMES, context_to_feature_dict


class SyntheticIdentityDetector:
    """Random Forest + NetworkX identity/payee graph detector with validation calibration."""

    def __init__(self, model_dir: str | Path = "models/synthetic_identity") -> None:
        self.model_dir = Path(model_dir)
        self.base_model: Optional[RandomForestClassifier] = None
        self.calibrator: Optional[CalibratedClassifierCV] = None
        self.threshold: float = 0.40
        self.model_version: str = "synth-rf-graph-v2.0"

    def _extract_matrix(self, df: pd.DataFrame) -> np.ndarray:
        return df[SYNTHETIC_FEATURE_NAMES].to_numpy(dtype=np.float32)

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame, seed: int = 42) -> Dict[str, float]:
        x_tr = self._extract_matrix(train_df)
        y_tr = (train_df["fraud_type"] == "SYNTHETIC_ID").astype(int).to_numpy()
        x_va = self._extract_matrix(val_df)
        y_va = (val_df["fraud_type"] == "SYNTHETIC_ID").astype(int).to_numpy()

        self.base_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=2,
        )
        self.base_model.fit(x_tr, y_tr)

        self.calibrator = CalibratedClassifierCV(self.base_model, method="sigmoid", cv="prefit")
        self.calibrator.fit(x_va, y_va)

        val_probs = self.calibrator.predict_proba(x_va)[:, 1]
        best_t, best_f1 = 0.40, -1.0
        for t in np.linspace(0.20, 0.75, 23):
            f1 = f1_score(y_va, (val_probs >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1 = float(f1)
                best_t = float(t)
        self.threshold = round(best_t, 3)

        return {
            "val_pr_auc": float(average_precision_score(y_va, val_probs)),
            "val_best_f1": best_f1,
            "threshold": self.threshold,
        }

    def save(self) -> Path:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        path = self.model_dir / "synthetic_id_model.joblib"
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
        path = self.model_dir / "synthetic_id_model.joblib"
        if not path.exists():
            return False
        payload = joblib.load(path)
        self.base_model = payload["base_model"]
        self.calibrator = payload["calibrator"]
        self.threshold = float(payload.get("threshold", 0.40))
        self.model_version = str(payload.get("model_version", self.model_version))
        return True

    def predict_batch_scores(self, df: pd.DataFrame) -> np.ndarray:
        if self.calibrator is None:
            raise RuntimeError("Synthetic Identity model is not loaded or trained.")
        return self.calibrator.predict_proba(self._extract_matrix(df))[:, 1]

    def score_transaction(self, tx: TransactionContext) -> ModuleOutput:
        t0 = time.perf_counter()
        try:
            if self.calibrator is None or self.base_model is None:
                if not self.load():
                    raise RuntimeError(
                        "Synthetic Identity model artifact not found at models/synthetic_identity/synthetic_id_model.joblib"
                    )

            fdict = context_to_feature_dict(tx)
            row = np.asarray([[fdict[name] for name in SYNTHETIC_FEATURE_NAMES]], dtype=np.float32)
            raw_score = float(self.base_model.predict_proba(row)[0, 1])
            cal_prob = float(self.calibrator.predict_proba(row)[0, 1])

            shap_vals = compute_tree_shap_values(self.base_model, row)
            contributions = format_contributions(SYNTHETIC_FEATURE_NAMES, row[0], shap_vals, top_k=4)
            flag = cal_prob >= self.threshold

            graph_notes = []
            if tx.id_cluster_size >= 3:
                graph_notes.append(f"{tx.id_cluster_size}-account shared identity cluster")
            if tx.payee_same_cluster_senders_count >= 1:
                graph_notes.append(
                    f"payee received funds from {tx.payee_same_cluster_senders_count} same-cluster accounts"
                )
            default_reason = (
                "Identity graph shows isolated, consistent account profile"
                if not flag
                else "Coordinated synthetic identity cluster and mule-payee pattern"
            )
            reason = (
                " + ".join(graph_notes)
                if (flag and graph_notes)
                else build_reason_string(contributions, default_reason, positive_only=flag)
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            return ModuleOutput(
                module=ModuleName.SYNTHETIC_ID,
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
                module=ModuleName.SYNTHETIC_ID,
                status=ModuleStatus.ERROR,
                score=None,
                calibrated_probability=None,
                risk_band=score_to_risk_band(None),
                flag=False,
                reason="Synthetic Identity module unavailable; graph cluster check failed",
                contributing_features=[],
                latency_ms=latency_ms,
                model_version=self.model_version,
                error_detail=str(exc),
            )
