"""Unit tests for XGBoost Fraud Screening and SHAP Explainability."""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from app.services.fraud_screener import fraud_service


def test_fraud_screening_honest_claim():
    honest_features = {
        "policy_age_days": 450,
        "incident_hour": 14,
        "location_discrepancy_miles": 4.5,
        "shop_distance_miles": 3.0,
        "prior_claims_count_3yr": 0,
        "vehicle_age_years": 3,
        "repair_cost_ratio": 0.12,
        "police_report_filed": 1,
        "witness_present": 1,
        "single_vehicle_accident": 0,
        "delay_in_reporting_days": 1,
        "driver_age": 42,
        "injury_claimed": 0
    }
    result = fraud_service.screen_claim(honest_features)
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["risk_tier"] in ["LOW", "MEDIUM", "HIGH"]
    assert len(result["shap_explanation"]["top_factors"]) > 0


def test_fraud_screening_suspicious_claim():
    suspicious_features = {
        "policy_age_days": 5,        # Brand new policy
        "incident_hour": 2,          # 2 AM
        "location_discrepancy_miles": 85.0,
        "shop_distance_miles": 60.0,
        "prior_claims_count_3yr": 3, # Chronic claimant
        "vehicle_age_years": 8,
        "repair_cost_ratio": 0.85,   # Highly inflated repair
        "police_report_filed": 0,    # No police report
        "witness_present": 0,        # No witness
        "single_vehicle_accident": 1,
        "delay_in_reporting_days": 12,
        "driver_age": 29,
        "injury_claimed": 1
    }
    result = fraud_service.screen_claim(suspicious_features)
    assert len(result["red_flags"]) >= 2
    assert result["siu_referral_suggested"] is True
