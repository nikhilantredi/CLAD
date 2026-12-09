"""FastAPI endpoint and end-to-end scoring tests for CLAD."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.app import app


def test_health_and_score_all_with_simulated_failure():
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert set(body["modules"].keys()) == {"APP", "ATO", "SYNTHETIC_ID", "UNIFIED_STACKER"}

    payload = {
        "transaction": {
            "transaction_id": "tx_api_001",
            "user_id": "usr_0010",
            "payee_id": "pay_scam_0042",
            "amount": 18500.0,
            "hour_of_day": 2,
            "user_median_amount_past": 1500.0,
            "is_new_payee": 1,
            "unknown_call_active_or_recent": 1,
            "screen_share_active": 1,
            "chatbot_answers": {
                "consented": True,
                "unexpected_call_or_message": True,
                "urgency_or_secrecy_pressure": True,
                "asked_for_screen_share_or_otp": True,
                "authority_or_support_impersonation": False,
                "unverified_payee_purpose": True,
            },
        },
        "simulate_failed_modules": ["ATO"],
    }
    score_res = client.post("/score_all", json=payload)
    assert score_res.status_code == 200
    data = score_res.json()
    assert data["decision"] in ("ALLOW", "WARN")
    assert "ATO" in data["failed_modules"]
    assert data["modules"]["ATO"]["status"] == "unavailable"
    assert data["modules"]["ATO"]["score"] is None
