"""Claims API Router: CRUD, workflow transitions, and adjuster decision overrides."""
from __future__ import annotations

import datetime
import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
from sqlalchemy import desc

from app.database import get_db
from app.models.claim import Claim
from app.models.audit import AuditLog
from app.schemas.claim import (
    ClaimCreate,
    ClaimSummaryResponse,
    ClaimDetailResponse,
    AdjusterDecisionRequest
)
from app.services.vision_pipeline import vision_service
from app.services.cost_estimator import cost_estimator_service
from app.services.fraud_screener import fraud_service
from app.services.sample_data import seed_database
from app.utils.image_processing import generate_synthetic_car_image, get_real_car_image, pil_to_base64

router = APIRouter(prefix="/claims", tags=["Claims"])


@router.get("", response_model=List[ClaimSummaryResponse])
def get_claims(
    status_filter: Optional[str] = Query(None, alias="status"),
    risk_tier: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    db: Session = Depends(get_db)
):
    """Retrieve claims with optional filtering by status, risk tier, or search text."""
    query = db.query(Claim)
    
    if status_filter and status_filter.upper() != "ALL":
        query = query.filter(Claim.status == status_filter.upper())
        
    if risk_tier and risk_tier.upper() != "ALL":
        query = query.filter(Claim.risk_tier == risk_tier.upper())
        
    if search:
        search_pattern = f"%{search}%"
        query = query.filter(
            (Claim.claim_number.ilike(search_pattern)) |
            (Claim.policyholder_name.ilike(search_pattern)) |
            (Claim.vehicle_model.ilike(search_pattern)) |
            (Claim.vehicle_vin.ilike(search_pattern))
        )
        
    claims = query.order_by(desc(Claim.created_at)).all()
    return claims


@router.post("", response_model=ClaimDetailResponse, status_code=status.HTTP_201_CREATED)
def create_claim(payload: ClaimCreate, db: Session = Depends(get_db)):
    """
    Ingest a new claim with motor photos and metadata:
    - Runs Computer Vision detection and Grad-CAM explainability
    - Computes itemized repair cost estimate
    - Screens for fraud with XGBoost + SHAP feature attributions
    - Stores claim and writes initial audit log
    """
    claim_id = str(uuid.uuid4())
    current_year = datetime.datetime.utcnow().year
    random_suffix = str(uuid.uuid4())[:4].upper()
    claim_number = f"CLM-{current_year}-{random_suffix}"

    # 1. Image preparation & Vision Assessment
    scenario_hint = payload.scenario_hint or "fender_bender"
    if payload.image_base64:
        image_input = payload.image_base64
        real_photo_base64 = payload.image_base64
    else:
        real_img = get_real_car_image(scenario_hint)
        real_photo_base64 = pil_to_base64(real_img)
        image_input = generate_synthetic_car_image(scenario_hint)

    assessment = vision_service.assess_damage(image_input, scenario_hint=scenario_hint)

    # 2. Repair Cost Estimation
    cost = cost_estimator_service.estimate_repair_cost(
        detections=assessment["detections"],
        vehicle_type=payload.vehicle_type,
        vehicle_market_value=payload.vehicle_market_value
    )
    grand_total = cost["cost_summary"]["grand_total"]
    cost_ratio = grand_total / max(1.0, payload.vehicle_market_value)

    # 3. Fraud Screening
    fraud_features = {
        "policy_age_days": payload.policy_age_days,
        "incident_hour": payload.incident_hour,
        "location_discrepancy_miles": payload.location_discrepancy_miles,
        "shop_distance_miles": payload.shop_distance_miles,
        "prior_claims_count_3yr": payload.prior_claims_count_3yr,
        "vehicle_age_years": max(0, current_year - payload.vehicle_year),
        "repair_cost_ratio": cost_ratio,
        "police_report_filed": 1.0 if payload.police_report_filed else 0.0,
        "witness_present": 1.0 if payload.witness_present else 0.0,
        "single_vehicle_accident": 1.0 if payload.single_vehicle_accident else 0.0,
        "delay_in_reporting_days": payload.delay_in_reporting_days,
        "driver_age": payload.driver_age,
        "injury_claimed": 1.0 if payload.injury_claimed else 0.0,
    }
    fraud_res = fraud_service.screen_claim(fraud_features)

    initial_status = "SIU_FLAGGED" if fraud_res["siu_referral_suggested"] else "PENDING_REVIEW"

    claim = Claim(
        id=claim_id,
        claim_number=claim_number,
        policy_number=payload.policy_number,
        policyholder_name=payload.policyholder_name,
        policy_inception_date=datetime.datetime.utcnow() - datetime.timedelta(days=payload.policy_age_days),
        policy_age_days=payload.policy_age_days,
        vehicle_vin=payload.vehicle_vin,
        vehicle_year=payload.vehicle_year,
        vehicle_make=payload.vehicle_make,
        vehicle_model=payload.vehicle_model,
        vehicle_type=payload.vehicle_type,
        vehicle_market_value=payload.vehicle_market_value,
        incident_date=payload.incident_date or datetime.datetime.utcnow(),
        incident_hour=payload.incident_hour,
        incident_location=payload.incident_location,
        location_discrepancy_miles=payload.location_discrepancy_miles,
        shop_distance_miles=payload.shop_distance_miles,
        incident_description=payload.incident_description,
        police_report_filed=payload.police_report_filed,
        witness_present=payload.witness_present,
        single_vehicle_accident=payload.single_vehicle_accident,
        injury_claimed=payload.injury_claimed,
        prior_claims_count_3yr=payload.prior_claims_count_3yr,
        delay_in_reporting_days=payload.delay_in_reporting_days,
        driver_age=payload.driver_age,
        status=initial_status,
        overall_severity=assessment["overall_severity"],
        severity_confidence=assessment["severity_confidence"],
        primary_damaged_part=assessment["primary_damaged_part"],
        primary_damage_type=assessment["primary_damage_type"],
        fraud_probability=fraud_res["fraud_probability"],
        fraud_score_percent=fraud_res["fraud_score_percent"],
        risk_tier=fraud_res["risk_tier"],
        siU_flagged=fraud_res["siu_referral_suggested"],
        red_flags=fraud_res["red_flags"],
        shap_explanation=fraud_res["shap_explanation"],
        estimated_repair_cost=grand_total,
        adjusted_repair_cost=None,
        is_total_loss=cost["loss_assessment"]["is_total_loss"],
        loss_ratio=cost["loss_assessment"]["loss_ratio"],
        cost_breakdown=cost,
        original_image=real_photo_base64,
        boxed_overlay_image=assessment["visualizations"]["boxed_overlay_base64"],
        gradcam_overlay_image=assessment["visualizations"]["gradcam_overlay_base64"],
        combined_overlay_image=assessment["visualizations"]["combined_overlay_base64"],
        heatmap_grid=assessment["heatmap_grid"],
        detections=assessment["detections"]
    )

    db.add(claim)
    db.flush()

    # Audit log entry
    audit = AuditLog(
        claim_id=claim.id,
        claim_number=claim.claim_number,
        actor_id="SYS-AI-AUTO",
        actor_name="InsureClaim AI Vision Engine",
        actor_role="Automated Intake Pipeline",
        action="INGEST_AND_SCORE",
        previous_value={},
        new_value={
            "status": claim.status,
            "severity": claim.overall_severity,
            "estimated_cost": claim.estimated_repair_cost,
            "fraud_score": claim.fraud_score_percent,
            "risk_tier": claim.risk_tier
        },
        rationale="Initial AI computer-vision damage assessment and XGBoost/SHAP fraud screening."
    )
    db.add(audit)
    db.commit()
    db.refresh(claim)
    return claim


@router.get("/{claim_id}", response_model=ClaimDetailResponse)
def get_claim_detail(claim_id: str, db: Session = Depends(get_db)):
    """Retrieve full detail for a single claim."""
    claim = db.query(Claim).filter((Claim.id == claim_id) | (Claim.claim_number == claim_id)).first()
    if not claim:
        raise HTTPException(status_code=404, detail="Claim not found")
    return claim


@router.post("/{claim_id}/decision", response_model=ClaimDetailResponse)
def process_adjuster_decision(
    claim_id: str,
    payload: AdjusterDecisionRequest,
    db: Session = Depends(get_db)
):
    """
    Human-in-the-loop Adjuster decision & override workflow:
    - Approve claim
    - Reject claim
    - Escalate / Flag for SIU Investigation
    - Request Additional Photos / Documentation
    - Override Repair Cost or Severity
    Records full auditable log.
    """
    claim = db.query(Claim).filter((Claim.id == claim_id) | (Claim.claim_number == claim_id)).first()
    if not claim:
        raise HTTPException(status_code=404, detail="Claim not found")

    prev_state = {
        "status": claim.status,
        "estimated_repair_cost": claim.estimated_repair_cost,
        "adjusted_repair_cost": claim.adjusted_repair_cost,
        "overall_severity": claim.overall_severity,
        "adjuster_notes": claim.adjuster_notes
    }

    action_clean = payload.action.upper()
    status_map = {
        "APPROVE": "APPROVED",
        "REJECT": "REJECTED",
        "FLAG_SIU": "SIU_FLAGGED",
        "REQUEST_INFO": "INFO_REQUESTED",
        "OVERRIDE": "UNDER_REVIEW",
    }

    new_status = status_map.get(action_clean, claim.status)
    claim.status = new_status
    claim.adjuster_notes = payload.adjuster_notes
    claim.adjuster_decision_date = datetime.datetime.utcnow()
    claim.decision_reason = payload.adjuster_notes
    claim.assigned_adjuster = payload.actor_name

    if payload.adjusted_cost is not None:
        claim.adjusted_repair_cost = round(payload.adjusted_cost, 2)
        
    if payload.adjusted_severity is not None:
        claim.overall_severity = payload.adjusted_severity.lower()

    if action_clean == "FLAG_SIU":
        claim.siU_flagged = True

    new_state = {
        "status": claim.status,
        "estimated_repair_cost": claim.estimated_repair_cost,
        "adjusted_repair_cost": claim.adjusted_repair_cost,
        "overall_severity": claim.overall_severity,
        "adjuster_notes": claim.adjuster_notes
    }

    # Record Audit Log
    audit = AuditLog(
        claim_id=claim.id,
        claim_number=claim.claim_number,
        actor_id=payload.actor_id,
        actor_name=payload.actor_name,
        actor_role="Claims Adjuster",
        action=action_clean,
        previous_value=prev_state,
        new_value=new_state,
        rationale=payload.adjuster_notes
    )
    db.add(audit)
    db.commit()
    db.refresh(claim)
    return claim


@router.post("/seed", status_code=status.HTTP_200_OK)
def reset_seed_data(force: bool = True, db: Session = Depends(get_db)):
    """Reset and re-seed sample demo claims."""
    seed_database(db, force=force)
    return {"message": "Sample claims seeded successfully", "count": db.query(Claim).count()}
