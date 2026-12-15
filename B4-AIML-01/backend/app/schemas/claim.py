"""Pydantic schemas for Claims and Adjuster Workflows."""
from __future__ import annotations

import datetime
from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field


class DetectionBox(BaseModel):
    part: str
    damage_type: str
    severity: str
    confidence: float
    box: List[float]  # [ymin, xmin, ymax, xmax]
    panel_code: Optional[str] = None


class ClaimBase(BaseModel):
    policy_number: str = "POL-2026-90412"
    policyholder_name: str = "Jordan Miller"
    policy_age_days: int = 180
    
    vehicle_vin: str = "4T1B11HK5JU129841"
    vehicle_year: int = 2022
    vehicle_make: str = "Toyota"
    vehicle_model: str = "Camry"
    vehicle_type: str = "Sedan"
    vehicle_market_value: float = 24000.0
    
    incident_date: Optional[datetime.datetime] = None
    incident_hour: int = 14
    incident_location: str = "Austin, TX"
    location_discrepancy_miles: float = 6.2
    shop_distance_miles: float = 4.5
    incident_description: str = "Vehicle sustained impact to front bumper while navigating intersection."
    police_report_filed: bool = True
    witness_present: bool = True
    single_vehicle_accident: bool = False
    injury_claimed: bool = False
    prior_claims_count_3yr: int = 0
    delay_in_reporting_days: int = 1
    driver_age: int = 42


class ClaimCreate(ClaimBase):
    scenario_hint: Optional[str] = None
    image_base64: Optional[str] = None


class AdjusterDecisionRequest(BaseModel):
    action: str  # "APPROVE", "REJECT", "FLAG_SIU", "REQUEST_INFO", "OVERRIDE"
    adjuster_notes: str = Field(..., min_length=3, description="Mandatory decision reason")
    actor_id: str = "ADJ-4091"
    actor_name: str = "Alex Rivera (Senior Adjuster)"
    adjusted_cost: Optional[float] = None
    adjusted_severity: Optional[str] = None
    line_item_overrides: Optional[List[Dict[str, Any]]] = None


class ClaimSummaryResponse(BaseModel):
    id: str
    claim_number: str
    policyholder_name: str
    vehicle_make: str
    vehicle_model: str
    vehicle_year: int
    vehicle_type: str
    status: str
    overall_severity: str
    fraud_score_percent: float
    risk_tier: str
    estimated_repair_cost: float
    adjusted_repair_cost: Optional[float]
    is_total_loss: bool
    incident_date: Optional[datetime.datetime]
    created_at: Optional[datetime.datetime]

    class Config:
        from_attributes = True


class ClaimDetailResponse(ClaimSummaryResponse):
    policy_number: str
    policy_age_days: int
    vehicle_vin: str
    vehicle_market_value: float
    incident_hour: int
    incident_location: str
    location_discrepancy_miles: float
    shop_distance_miles: float
    incident_description: str
    police_report_filed: bool
    witness_present: bool
    single_vehicle_accident: bool
    injury_claimed: bool
    prior_claims_count_3yr: int
    delay_in_reporting_days: int
    driver_age: int
    
    severity_confidence: float
    primary_damaged_part: str
    primary_damage_type: str
    
    fraud_probability: float
    siu_flagged: bool = Field(default=False, alias="siU_flagged")
    red_flags: List[str]
    shap_explanation: Dict[str, Any]
    
    loss_ratio: float
    cost_breakdown: Dict[str, Any]
    detections: List[Dict[str, Any]]
    
    original_image: Optional[str]
    boxed_overlay_image: Optional[str]
    gradcam_overlay_image: Optional[str]
    combined_overlay_image: Optional[str]
    heatmap_grid: Optional[List[List[float]]]
    
    adjuster_notes: Optional[str]
    adjuster_decision_date: Optional[datetime.datetime]
    decision_reason: Optional[str]
    assigned_adjuster: Optional[str]

    class Config:
        from_attributes = True
        populate_by_name = True
