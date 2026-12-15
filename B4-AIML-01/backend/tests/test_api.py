"""Integration tests for FastAPI endpoints."""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.database import engine, Base, SessionLocal
from app.services.sample_data import seed_database


@pytest.fixture(scope="session", autouse=True)
def setup_test_database():
    """Ensure tables are created and seeded for the test session."""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    seed_database(db, force=True)
    db.close()
    yield


client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "models" in data


def test_get_claims_list():
    response = client.get("/api/claims")
    assert response.status_code == 200
    claims = response.json()
    assert isinstance(claims, list)
    assert len(claims) > 0
    assert "claim_number" in claims[0]


def test_get_claim_detail():
    # Fetch first claim from list
    claims = client.get("/api/claims").json()
    claim_id = claims[0]["id"]
    
    response = client.get(f"/api/claims/{claim_id}")
    assert response.status_code == 200
    detail = response.json()
    assert detail["id"] == claim_id
    assert "shap_explanation" in detail
    assert "detections" in detail
    assert "original_image" in detail
    assert "boxed_overlay_image" in detail
    assert "gradcam_overlay_image" in detail


def test_adjuster_decision_workflow():
    claims = client.get("/api/claims").json()
    claim_id = claims[0]["id"]
    
    decision_payload = {
        "action": "APPROVE",
        "adjuster_notes": "All damages verified against police report and shop photos. Approved.",
        "actor_id": "ADJ-TEST",
        "actor_name": "Test Adjuster",
        "adjusted_cost": 2100.0
    }
    response = client.post(f"/api/claims/{claim_id}/decision", json=decision_payload)
    assert response.status_code == 200
    updated = response.json()
    assert updated["status"] == "APPROVED"
    assert updated["adjusted_repair_cost"] == 2100.0


def test_analytics_dashboard():
    response = client.get("/api/analytics/dashboard")
    assert response.status_code == 200
    data = response.json()
    assert "summary" in data
    assert "financials" in data
    assert data["summary"]["total_claims"] > 0


def test_audit_logs():
    response = client.get("/api/audit")
    assert response.status_code == 200
    logs = response.json()
    assert isinstance(logs, list)
    assert len(logs) > 0
