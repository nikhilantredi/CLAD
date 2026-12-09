"""Module 2: Account Takeover (ATO) Detection combining LSTM sequence patterns + session signals."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler

from src.contracts import (
    ModuleName,
    ModuleOutput,
    ModuleStatus,
    TransactionContext,
    score_to_risk_band,
)
from src.explainability.shap_explainer import build_reason_string, format_contributions
from src.features.engineering import (
    ATO_SESSION_FEATURE_NAMES,
    SEQUENCE_STEP_DIM,
    context_to_feature_dict,
    context_to_sequence,
)


class ATODetector:
    """PyTorch SeqNet LSTM + session signal model with validation Platt calibration."""

    def __init__(self, model_dir: str | Path = "models/ato") -> None:
        self.model_dir = Path(model_dir)
        self.scaler = StandardScaler()
        self.seq_model = None
        self.platt_calibrator: Optional[LogisticRegression] = None
        self.threshold: float = 0.45
        self.model_version: str = "ato-seqnet-lstm-v2.0"

    def _extract_static(self, df: pd.DataFrame) -> np.ndarray:
        return df[ATO_SESSION_FEATURE_NAMES].to_numpy(dtype=np.float32)

    def fit(
        self,
        train_df: pd.DataFrame,
        train_seq: np.ndarray,
        val_df: pd.DataFrame,
        val_seq: np.ndarray,
        seed: int = 42,
        epochs: int = 8,
    ) -> Dict[str, float]:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        from src.ato_detection.model import SeqNet

        torch.manual_seed(seed)
        np.random.seed(seed)

        x_tr_static = self.scaler.fit_transform(self._extract_static(train_df)).astype(np.float32)
        x_va_static = self.scaler.transform(self._extract_static(val_df)).astype(np.float32)

        y_tr = (train_df["fraud_type"] == "ATO").astype(np.float32).to_numpy()
        y_va = (val_df["fraud_type"] == "ATO").astype(int).to_numpy()

        pos = max(1.0, float(y_tr.sum()))
        neg = max(1.0, float(len(y_tr) - pos))
        pos_weight = torch.tensor([min(25.0, neg / pos)], dtype=torch.float32)

        model = SeqNet(seq_dim=SEQUENCE_STEP_DIM, static_dim=len(ATO_SESSION_FEATURE_NAMES))
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

        ds = TensorDataset(
            torch.from_numpy(train_seq.astype(np.float32)),
            torch.from_numpy(x_tr_static),
            torch.from_numpy(y_tr),
        )
        loader = DataLoader(ds, batch_size=256, shuffle=True)

        model.train()
        for _ in range(epochs):
            for b_seq, b_stat, b_y in loader:
                optimizer.zero_grad()
                logits = model(b_seq, b_stat)
                loss = criterion(logits, b_y)
                loss.backward()
                optimizer.step()

        model.eval()
        self.seq_model = model

        val_raw = self._predict_raw_logits_and_probs(val_seq, x_va_static)
        # Fit validation Platt calibrator on logit(raw_prob)
        eps = 1e-6
        clipped = np.clip(val_raw, eps, 1.0 - eps)
        val_logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        self.platt_calibrator = LogisticRegression(random_state=seed)
        self.platt_calibrator.fit(val_logits, y_va)

        val_cal = self.platt_calibrator.predict_proba(val_logits)[:, 1]
        best_t, best_f1 = 0.45, -1.0
        for t in np.linspace(0.20, 0.75, 23):
            f1 = f1_score(y_va, (val_cal >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1 = float(f1)
                best_t = float(t)
        self.threshold = round(best_t, 3)

        return {
            "val_pr_auc": float(average_precision_score(y_va, val_cal)),
            "val_best_f1": best_f1,
            "threshold": self.threshold,
        }

    def _predict_raw_logits_and_probs(self, seq: np.ndarray, static_scaled: np.ndarray) -> np.ndarray:
        import torch

        assert self.seq_model is not None
        self.seq_model.eval()
        with torch.no_grad():
            t_seq = torch.from_numpy(seq.astype(np.float32))
            t_stat = torch.from_numpy(static_scaled.astype(np.float32))
            probs = torch.sigmoid(self.seq_model(t_seq, t_stat)).cpu().numpy()
        return probs

    def save(self) -> Path:
        import torch

        self.model_dir.mkdir(parents=True, exist_ok=True)
        weights_path = self.model_dir / "seqnet_weights.pt"
        meta_path = self.model_dir / "ato_meta.joblib"
        torch.save(self.seq_model.state_dict(), weights_path)
        joblib.dump(
            {
                "scaler": self.scaler,
                "platt_calibrator": self.platt_calibrator,
                "threshold": self.threshold,
                "model_version": self.model_version,
            },
            meta_path,
        )
        return meta_path

    def load(self) -> bool:
        import torch
        from src.ato_detection.model import SeqNet

        weights_path = self.model_dir / "seqnet_weights.pt"
        meta_path = self.model_dir / "ato_meta.joblib"
        if not weights_path.exists() or not meta_path.exists():
            return False

        meta = joblib.load(meta_path)
        self.scaler = meta["scaler"]
        self.platt_calibrator = meta["platt_calibrator"]
        self.threshold = float(meta.get("threshold", 0.45))
        self.model_version = str(meta.get("model_version", self.model_version))

        model = SeqNet(seq_dim=SEQUENCE_STEP_DIM, static_dim=len(ATO_SESSION_FEATURE_NAMES))
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        model.eval()
        self.seq_model = model
        return True

    def predict_batch_scores(self, df: pd.DataFrame, seq: np.ndarray) -> np.ndarray:
        if self.seq_model is None or self.platt_calibrator is None:
            raise RuntimeError("ATO model is not loaded or trained.")
        static_scaled = self.scaler.transform(self._extract_static(df)).astype(np.float32)
        raw = self._predict_raw_logits_and_probs(seq, static_scaled)
        eps = 1e-6
        clipped = np.clip(raw, eps, 1.0 - eps)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        return self.platt_calibrator.predict_proba(logits)[:, 1]

    def score_transaction(self, tx: TransactionContext) -> ModuleOutput:
        t0 = time.perf_counter()
        try:
            if self.seq_model is None or self.platt_calibrator is None:
                if not self.load():
                    raise RuntimeError("ATO model artifact not found at models/ato/ato_meta.joblib")

            fdict = context_to_feature_dict(tx)
            raw_vec = np.asarray([[fdict[name] for name in ATO_SESSION_FEATURE_NAMES]], dtype=np.float32)
            scaled_vec = self.scaler.transform(raw_vec).astype(np.float32)
            seq_tensor = context_to_sequence(tx)

            raw_score = float(self._predict_raw_logits_and_probs(seq_tensor, scaled_vec)[0])
            eps = 1e-6
            clipped = min(max(raw_score, eps), 1.0 - eps)
            logit = np.asarray([[np.log(clipped / (1.0 - clipped))]])
            cal_prob = float(self.platt_calibrator.predict_proba(logit)[0, 1])

            # Gradient/occlusion sensitivity over session & static features for explanation
            impacts = np.zeros(len(ATO_SESSION_FEATURE_NAMES), dtype=np.float64)
            for j in range(len(ATO_SESSION_FEATURE_NAMES)):
                masked = scaled_vec.copy()
                masked[0, j] = 0.0
                p_masked = float(self._predict_raw_logits_and_probs(seq_tensor, masked)[0])
                impacts[j] = raw_score - p_masked

            contributions = format_contributions(ATO_SESSION_FEATURE_NAMES, raw_vec[0], impacts, top_k=4)
            flag = cal_prob >= self.threshold
            default_reason = (
                "Session device, location, and velocity match established account behaviour"
                if not flag
                else "Anomalous session takeover behaviour and velocity pattern"
            )
            reason = build_reason_string(contributions, default_reason, positive_only=flag)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            return ModuleOutput(
                module=ModuleName.ATO,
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
                module=ModuleName.ATO,
                status=ModuleStatus.ERROR,
                score=None,
                calibrated_probability=None,
                risk_band=score_to_risk_band(None),
                flag=False,
                reason="ATO module unavailable; session anomaly check failed",
                contributing_features=[],
                latency_ms=latency_ms,
                model_version=self.model_version,
                error_detail=str(exc),
            )
