"""Unit tests for Repair Cost Estimator."""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from app.services.cost_estimator import cost_estimator_service


def test_cost_calculation_sedan():
    detections = [
        {"part": "Front Bumper", "damage_type": "Dent", "severity": "moderate"},
        {"part": "Headlight (Left)", "damage_type": "Crack", "severity": "moderate"}
    ]
    res = cost_estimator_service.estimate_repair_cost(detections, vehicle_type="Sedan", vehicle_market_value=25000.0)
    
    assert res["vehicle_type"] == "Sedan"
    assert len(res["line_items"]) == 2
    assert res["cost_summary"]["grand_total"] > 500.0
    assert res["loss_assessment"]["is_total_loss"] is False


def test_total_loss_threshold():
    # Severe damages with multiple replacements exceeding vehicle value
    detections = [
        {"part": "Driver Front Door", "damage_type": "Intrusion", "severity": "severe"},
        {"part": "B-Pillar Assembly", "damage_type": "Structural Buckle", "severity": "severe"},
        {"part": "Front Bumper", "damage_type": "Crush", "severity": "severe"}
    ]
    res = cost_estimator_service.estimate_repair_cost(detections, vehicle_type="Sedan", vehicle_market_value=3000.0)
    
    # Cost should exceed 75% of a $3,000 car
    assert res["loss_assessment"]["is_total_loss"] is True
    assert res["loss_assessment"]["loss_ratio"] > 0.75
