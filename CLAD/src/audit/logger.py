"""SQLite + JSONL Audit Logger for CLAD predictions and user confirm/cancel overrides."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.contracts import DecisionGateOutput, UserOverrideAction


class AuditLogger:
    def __init__(
        self,
        db_path: str | Path = "data/processed/clad_audit.db",
        jsonl_path: str | Path = "data/processed/clad_audit.jsonl",
    ) -> None:
        self.db_path = Path(db_path)
        self.jsonl_path = Path(jsonl_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    prediction_id TEXT PRIMARY KEY,
                    transaction_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    payee_id TEXT NOT NULL,
                    amount REAL NOT NULL,
                    decision TEXT NOT NULL,
                    gate_mode TEXT NOT NULL,
                    unified_risk_score REAL NOT NULL,
                    risk_band TEXT NOT NULL,
                    failed_modules TEXT NOT NULL,
                    reasons TEXT NOT NULL,
                    modules_json TEXT NOT NULL,
                    user_override TEXT NOT NULL DEFAULT 'PENDING',
                    override_notes TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_prediction(
        self,
        gate_output: DecisionGateOutput,
        user_id: str,
        payee_id: str,
        amount: float,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        modules_serialized = {
            k: v.model_dump() for k, v in gate_output.modules.items()
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO audit_events (
                    prediction_id, transaction_id, user_id, payee_id, amount,
                    decision, gate_mode, unified_risk_score, risk_band,
                    failed_modules, reasons, modules_json, user_override,
                    override_notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    gate_output.prediction_id,
                    gate_output.transaction_id,
                    user_id,
                    payee_id,
                    float(amount),
                    gate_output.decision.value,
                    gate_output.gate_mode,
                    float(gate_output.unified_risk_score),
                    gate_output.risk_band.value,
                    json.dumps(gate_output.failed_modules),
                    json.dumps(gate_output.reasons),
                    json.dumps(modules_serialized),
                    UserOverrideAction.PENDING.value,
                    None,
                    now,
                    now,
                ),
            )
            conn.commit()

        event_row = {
            "event": "prediction_scored",
            "prediction_id": gate_output.prediction_id,
            "transaction_id": gate_output.transaction_id,
            "user_id": user_id,
            "payee_id": payee_id,
            "amount": float(amount),
            "decision": gate_output.decision.value,
            "gate_mode": gate_output.gate_mode,
            "unified_risk_score": float(gate_output.unified_risk_score),
            "failed_modules": gate_output.failed_modules,
            "reasons": gate_output.reasons,
            "timestamp_utc": now,
        }
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event_row) + "\n")

    def record_user_decision(
        self,
        prediction_id: str,
        action: UserOverrideAction,
        notes: Optional[str] = None,
    ) -> bool:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE audit_events
                SET user_override = ?, override_notes = ?, updated_at = ?
                WHERE prediction_id = ?
                """,
                (action.value, notes, now, prediction_id),
            )
            conn.commit()
            updated = cur.rowcount > 0

        if updated:
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "event": "user_override",
                            "prediction_id": prediction_id,
                            "action": action.value,
                            "notes": notes,
                            "timestamp_utc": now,
                        }
                    )
                    + "\n"
                )
        return updated

    def list_events(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_events ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["failed_modules"] = json.loads(item["failed_modules"])
            item["reasons"] = json.loads(item["reasons"])
            item["modules"] = json.loads(item.pop("modules_json"))
            out.append(item)
        return out
