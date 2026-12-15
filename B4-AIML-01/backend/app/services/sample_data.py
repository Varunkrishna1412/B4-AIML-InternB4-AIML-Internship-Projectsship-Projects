"""
Seed Service: Creates comprehensive demo claims across diverse vehicle types,
damage patterns, and fraud risk categories.
"""
from __future__ import annotations

import datetime
import uuid
from typing import List

from sqlalchemy.orm import Session
from app.models.claim import Claim
from app.models.audit import AuditLog
from app.services.vision_pipeline import vision_service
from app.services.cost_estimator import cost_estimator_service
from app.services.fraud_screener import fraud_service
from app.utils.image_processing import generate_synthetic_car_image, get_real_car_image, pil_to_base64


SEED_SCENARIOS = [
    {
        "claim_number": "CLM-2026-0814",
        "policy_number": "POL-TX-88204",
        "policyholder_name": "Sarah Jenkins",
        "policy_age_days": 420,
        "vehicle_vin": "4T1B11HK5JU129841",
        "vehicle_year": 2022,
        "vehicle_make": "Toyota",
        "vehicle_model": "Camry LE",
        "vehicle_type": "Sedan",
        "vehicle_market_value": 24500.0,
        "incident_date": datetime.datetime.utcnow() - datetime.timedelta(days=3),
        "incident_hour": 14,
        "incident_location": "Austin, TX - Congress Ave & 6th St",
        "location_discrepancy_miles": 5.4,
        "shop_distance_miles": 3.8,
        "incident_description": "Low-speed collision during heavy downtown traffic. Leading vehicle braked abruptly, resulting in bumper crease and cracked left headlight lens.",
        "police_report_filed": True,
        "witness_present": True,
        "single_vehicle_accident": False,
        "injury_claimed": False,
        "prior_claims_count_3yr": 0,
        "delay_in_reporting_days": 1,
        "driver_age": 36,
        "status": "APPROVED",
        "scenario_hint": "fender_bender",
        "assigned_adjuster": "Alex Rivera (Senior Adjuster)",
        "adjuster_notes": "All damages correspond to low-speed frontal contact. Photos match police report. Standard labor and OEM parts approved.",
        "decision_reason": "Low fraud risk; claim fully substantiated by official report.",
    },
    {
        "claim_number": "CLM-2026-0921",
        "policy_number": "POL-FL-99312",
        "policyholder_name": "Derrick Vance",
        "policy_age_days": 7,  # Red flag: Brand new policy
        "vehicle_vin": "WBA33AY08MFL44019",
        "vehicle_year": 2021,
        "vehicle_make": "BMW",
        "vehicle_model": "330i xDrive",
        "vehicle_type": "Luxury",
        "vehicle_market_value": 32000.0,
        "incident_date": datetime.datetime.utcnow() - datetime.timedelta(days=12),
        "incident_hour": 2,  # 2:00 AM nocturnal
        "incident_location": "Ocala, FL - County Road 314",
        "location_discrepancy_miles": 68.0,
        "shop_distance_miles": 54.0,
        "incident_description": "Claimant states vehicle swerved to avoid an alleged animal at 2:00 AM on rural unlit highway, contacting roadside guardrail.",
        "police_report_filed": False,
        "witness_present": False,
        "single_vehicle_accident": True,
        "injury_claimed": False,
        "prior_claims_count_3yr": 2,
        "delay_in_reporting_days": 9,
        "driver_age": 28,
        "status": "SIU_FLAGGED",
        "scenario_hint": "rear_collision",
        "assigned_adjuster": "Marcus Sterling (SIU Lead)",
        "adjuster_notes": "Severe red flags detected: Policy was bound 7 days prior to accident. Single vehicle unwitnessed crash at 2 AM with 9-day reporting delay and no police response.",
        "decision_reason": "Escalated to Special Investigation Unit for staged accident probe.",
    },
    {
        "claim_number": "CLM-2026-1045",
        "policy_number": "POL-CA-33019",
        "policyholder_name": "Elena Rostova",
        "policy_age_days": 650,
        "vehicle_vin": "19XFC2F59NE002931",
        "vehicle_year": 2023,
        "vehicle_make": "Honda",
        "vehicle_model": "Civic Touring",
        "vehicle_type": "Sedan",
        "vehicle_market_value": 26000.0,
        "incident_date": datetime.datetime.utcnow() - datetime.timedelta(days=2),
        "incident_hour": 17,
        "incident_location": "San Jose, CA - Stevens Creek Blvd",
        "location_discrepancy_miles": 8.0,
        "shop_distance_miles": 6.2,
        "incident_description": "Third-party vehicle ran a red light at an intersection, striking driver-side door and B-pillar at approximately 35 mph. Side curtain airbags deployed.",
        "police_report_filed": True,
        "witness_present": True,
        "single_vehicle_accident": False,
        "injury_claimed": True,
        "prior_claims_count_3yr": 0,
        "delay_in_reporting_days": 1,
        "driver_age": 41,
        "status": "UNDER_REVIEW",
        "scenario_hint": "t_bone_severe",
        "assigned_adjuster": "Alex Rivera (Senior Adjuster)",
        "adjuster_notes": "Structural pillar deformation confirmed. Repair cost exceeds 75% threshold, evaluating for constructive total loss salvage.",
        "decision_reason": "Constructive total loss calculation pending salvage value review.",
    },
    {
        "claim_number": "CLM-2026-1102",
        "policy_number": "POL-WA-11884",
        "policyholder_name": "Michael Chang",
        "policy_age_days": 210,
        "vehicle_vin": "5YJ3E1EB8NF188294",
        "vehicle_year": 2024,
        "vehicle_make": "Tesla",
        "vehicle_model": "Model 3 Long Range",
        "vehicle_type": "EV",
        "vehicle_market_value": 41000.0,
        "incident_date": datetime.datetime.utcnow() - datetime.timedelta(days=1),
        "incident_hour": 11,
        "incident_location": "Bellevue, WA - Commercial Parking Garage",
        "location_discrepancy_miles": 4.1,
        "shop_distance_miles": 3.0,
        "incident_description": "Low speed scrape against concrete pillar while reversing in underground parking garage. Paint loss along passenger front door.",
        "police_report_filed": False,
        "witness_present": False,
        "single_vehicle_accident": True,
        "injury_claimed": False,
        "prior_claims_count_3yr": 0,
        "delay_in_reporting_days": 0,
        "driver_age": 34,
        "status": "PENDING_REVIEW",
        "scenario_hint": "minor_scrape",
        "assigned_adjuster": "Alex Rivera (Senior Adjuster)",
        "adjuster_notes": "",
        "decision_reason": "",
    },
    {
        "claim_number": "CLM-2026-1218",
        "policy_number": "POL-CO-55214",
        "policyholder_name": "David Martinez",
        "policy_age_days": 890,
        "vehicle_vin": "1FTFW1E84MKD49021",
        "vehicle_year": 2020,
        "vehicle_make": "Ford",
        "vehicle_model": "F-150 SuperCrew",
        "vehicle_type": "Truck",
        "vehicle_market_value": 34000.0,
        "incident_date": datetime.datetime.utcnow() - datetime.timedelta(days=4),
        "incident_hour": 16,
        "incident_location": "Denver, CO - I-25 Northbound",
        "location_discrepancy_miles": 12.0,
        "shop_distance_miles": 7.5,
        "incident_description": "Rear-ended in highway stop-and-go congestion. Rear bumper cover shattered, right tail light assembly fractured.",
        "police_report_filed": True,
        "witness_present": True,
        "single_vehicle_accident": False,
        "injury_claimed": False,
        "prior_claims_count_3yr": 1,
        "delay_in_reporting_days": 1,
        "driver_age": 49,
        "status": "APPROVED",
        "scenario_hint": "rear_collision",
        "assigned_adjuster": "Alex Rivera (Senior Adjuster)",
        "adjuster_notes": "Standard rear impact. 3rd party carrier accepted 100% liability. Replacement parts ordered.",
        "decision_reason": "Clear liability and authentic damage.",
    },
    {
        "claim_number": "CLM-2026-1304",
        "policy_number": "POL-NY-77401",
        "policyholder_name": "Arthur Pendelton",
        "policy_age_days": 85,
        "vehicle_vin": "WAUZZZF27KN044810",
        "vehicle_year": 2019,
        "vehicle_make": "Audi",
        "vehicle_model": "A4 Quattro",
        "vehicle_type": "Luxury",
        "vehicle_market_value": 21000.0,
        "incident_date": datetime.datetime.utcnow() - datetime.timedelta(days=15),
        "incident_hour": 23,
        "incident_location": "Queens, NY - Industrial Park",
        "location_discrepancy_miles": 42.0,
        "shop_distance_miles": 38.0,
        "incident_description": "Driver claims parked vehicle was struck overnight by unknown hit-and-run driver. Significant body scratch and glass crack claimed.",
        "police_report_filed": False,
        "witness_present": False,
        "single_vehicle_accident": True,
        "injury_claimed": True,
        "prior_claims_count_3yr": 4,  # High prior claims
        "delay_in_reporting_days": 14, # 14 days delay
        "driver_age": 52,
        "status": "SIU_FLAGGED",
        "scenario_hint": "windshield_crack",
        "assigned_adjuster": "Marcus Sterling (SIU Lead)",
        "adjuster_notes": "Multiple flags: 4 claims in last 3 years, 14-day delay in first notice of loss, bodily injury claimed on parked hit-and-run with no police report.",
        "decision_reason": "High-risk fraud score with multiple hard flags. Sent to SIU for forensic examination.",
    }
]


def seed_database(db: Session, force: bool = False):
    """Populate database with sample claims and AI pipeline results."""
    existing_count = db.query(Claim).count()
    if existing_count > 0 and not force:
        return

    if force:
        db.query(AuditLog).delete()
        db.query(Claim).delete()
        db.commit()

    for item in SEED_SCENARIOS:
        scenario = item.get("scenario_hint", "fender_bender")
        
        # 1. Obtain real car photograph for the Original Photo tab
        real_scenario = "truck_collision" if item.get("vehicle_type") == "Truck" else scenario
        real_img = get_real_car_image(real_scenario)
        real_photo_base64 = pil_to_base64(real_img)

        # 2. Generate damage visual & HUD overlays for damage analysis
        img = generate_synthetic_car_image(scenario)
        assessment = vision_service.assess_damage(img, scenario_hint=scenario)
        
        # 2. Estimate Repair Cost
        cost = cost_estimator_service.estimate_repair_cost(
            detections=assessment["detections"],
            vehicle_type=item["vehicle_type"],
            vehicle_market_value=item["vehicle_market_value"]
        )
        grand_total = cost["cost_summary"]["grand_total"]
        cost_ratio = grand_total / item["vehicle_market_value"]

        # 3. Screen for Fraud with XGBoost & SHAP
        fraud_features = {
            "policy_age_days": item["policy_age_days"],
            "incident_hour": item["incident_hour"],
            "location_discrepancy_miles": item["location_discrepancy_miles"],
            "shop_distance_miles": item["shop_distance_miles"],
            "prior_claims_count_3yr": item["prior_claims_count_3yr"],
            "vehicle_age_years": 2026 - item["vehicle_year"],
            "repair_cost_ratio": cost_ratio,
            "police_report_filed": 1.0 if item["police_report_filed"] else 0.0,
            "witness_present": 1.0 if item["witness_present"] else 0.0,
            "single_vehicle_accident": 1.0 if item["single_vehicle_accident"] else 0.0,
            "delay_in_reporting_days": item["delay_in_reporting_days"],
            "driver_age": item["driver_age"],
            "injury_claimed": 1.0 if item["injury_claimed"] else 0.0,
        }
        fraud_res = fraud_service.screen_claim(fraud_features)

        claim_id = str(uuid.uuid4())
        claim = Claim(
            id=claim_id,
            claim_number=item["claim_number"],
            policy_number=item["policy_number"],
            policyholder_name=item["policyholder_name"],
            policy_inception_date=datetime.datetime.utcnow() - datetime.timedelta(days=item["policy_age_days"]),
            policy_age_days=item["policy_age_days"],
            vehicle_vin=item["vehicle_vin"],
            vehicle_year=item["vehicle_year"],
            vehicle_make=item["vehicle_make"],
            vehicle_model=item["vehicle_model"],
            vehicle_type=item["vehicle_type"],
            vehicle_market_value=item["vehicle_market_value"],
            incident_date=item["incident_date"],
            incident_hour=item["incident_hour"],
            incident_location=item["incident_location"],
            location_discrepancy_miles=item["location_discrepancy_miles"],
            shop_distance_miles=item["shop_distance_miles"],
            incident_description=item["incident_description"],
            police_report_filed=item["police_report_filed"],
            witness_present=item["witness_present"],
            single_vehicle_accident=item["single_vehicle_accident"],
            injury_claimed=item["injury_claimed"],
            prior_claims_count_3yr=item["prior_claims_count_3yr"],
            delay_in_reporting_days=item["delay_in_reporting_days"],
            driver_age=item["driver_age"],
            status=item["status"],
            assigned_adjuster=item["assigned_adjuster"],
            overall_severity=assessment["overall_severity"],
            severity_confidence=assessment["severity_confidence"],
            primary_damaged_part=assessment["primary_damaged_part"],
            primary_damage_type=assessment["primary_damage_type"],
            fraud_probability=fraud_res["fraud_probability"],
            fraud_score_percent=fraud_res["fraud_score_percent"],
            risk_tier=fraud_res["risk_tier"],
            siU_flagged=fraud_res["siu_referral_suggested"] or item["status"] == "SIU_FLAGGED",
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
            detections=assessment["detections"],
            adjuster_notes=item["adjuster_notes"],
            adjuster_decision_date=datetime.datetime.utcnow() if item["status"] in ["APPROVED", "REJECTED", "SIU_FLAGGED"] else None,
            decision_reason=item["decision_reason"]
        )

        db.add(claim)
        db.flush()

        # Seed initial audit log entry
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
            rationale="Initial AI computer-vision and fraud triage completed upon claim photo upload."
        )
        db.add(audit)

        # If claim is already approved/flagged, add adjuster audit log
        if item["status"] != "PENDING_REVIEW":
            adj_audit = AuditLog(
                claim_id=claim.id,
                claim_number=claim.claim_number,
                actor_id="ADJ-4091",
                actor_name=item["assigned_adjuster"],
                actor_role="Claims Adjuster",
                action=item["status"],
                previous_value={"status": "PENDING_REVIEW"},
                new_value={"status": item["status"], "notes": item["adjuster_notes"]},
                rationale=item["decision_reason"]
            )
            db.add(adj_audit)

    db.commit()
