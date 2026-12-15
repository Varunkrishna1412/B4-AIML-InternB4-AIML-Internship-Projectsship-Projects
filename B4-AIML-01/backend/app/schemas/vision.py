"""Pydantic Schemas for Computer Vision, Cost, Fraud, and Audit APIs."""
from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field
import datetime


class VisionAssessRequest(BaseModel):
    image_base64: str
    scenario_hint: Optional[str] = None


class VisionAssessResponse(BaseModel):
    overall_severity: str
    severity_confidence: float
    severity_breakdown: Dict[str, float]
    primary_damaged_part: str
    primary_damage_type: str
    detections: List[Dict[str, Any]]
    visualizations: Dict[str, str]
    heatmap_grid: List[List[float]]
    resolution: Dict[str, int]


class CostEstimateRequest(BaseModel):
    detections: List[Dict[str, Any]]
    vehicle_type: str = "Sedan"
    vehicle_market_value: float = 24000.0
    use_oem_parts: bool = True
    apply_adas_calibration: bool = True
    labor_rates: Optional[Dict[str, float]] = None


class CostEstimateResponse(BaseModel):
    vehicle_type: str
    vehicle_market_value: float
    line_items: List[Dict[str, Any]]
    cost_summary: Dict[str, Any]
    loss_assessment: Dict[str, Any]
    rates_applied: Dict[str, float]


class FraudScreenRequest(BaseModel):
    policy_age_days: float = 180.0
    incident_hour: float = 14.0
    location_discrepancy_miles: float = 6.2
    shop_distance_miles: float = 4.5
    prior_claims_count_3yr: float = 0.0
    vehicle_age_years: float = 3.0
    repair_cost_ratio: float = 0.08
    police_report_filed: float = 1.0
    witness_present: float = 1.0
    single_vehicle_accident: float = 0.0
    delay_in_reporting_days: float = 1.0
    driver_age: float = 42.0
    injury_claimed: float = 0.0


class FraudScreenResponse(BaseModel):
    fraud_probability: float
    fraud_score_percent: float
    risk_tier: str
    recommended_action: str
    siu_referral_suggested: bool
    red_flags: List[str]
    shap_explanation: Dict[str, Any]
    model_metadata: Dict[str, Any]


class AuditLogResponse(BaseModel):
    id: int
    claim_id: str
    claim_number: str
    actor_id: str
    actor_name: str
    actor_role: str
    action: str
    previous_value: Dict[str, Any]
    new_value: Dict[str, Any]
    rationale: str
    timestamp: datetime.datetime

    class Config:
        from_attributes = True
