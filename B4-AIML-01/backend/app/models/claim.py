"""SQLAlchemy Models for Claims, Damage Detections, and Cost Breakdown."""
from __future__ import annotations

import datetime
from sqlalchemy import (
    Column, String, Integer, Float, Boolean, DateTime, Text, JSON, ForeignKey
)
from sqlalchemy.orm import relationship
from app.database import Base


class Claim(Base):
    __tablename__ = "claims"

    id = Column(String(36), primary_key=True, index=True)
    claim_number = Column(String(32), unique=True, index=True)
    
    # Claimant & Policy Info
    policy_number = Column(String(32), index=True)
    policyholder_name = Column(String(128))
    policy_inception_date = Column(DateTime)
    policy_age_days = Column(Integer, default=180)
    
    # Vehicle Info
    vehicle_vin = Column(String(32))
    vehicle_year = Column(Integer, default=2022)
    vehicle_make = Column(String(64), default="Toyota")
    vehicle_model = Column(String(64), default="Camry")
    vehicle_type = Column(String(32), default="Sedan")  # Sedan, SUV, Truck, Luxury, EV
    vehicle_market_value = Column(Float, default=24000.0)
    
    # Incident Details
    incident_date = Column(DateTime, default=datetime.datetime.utcnow)
    incident_hour = Column(Integer, default=14)
    incident_location = Column(String(256), default="Austin, TX")
    location_discrepancy_miles = Column(Float, default=8.5)
    shop_distance_miles = Column(Float, default=5.2)
    incident_description = Column(Text, default="")
    police_report_filed = Column(Boolean, default=True)
    witness_present = Column(Boolean, default=False)
    single_vehicle_accident = Column(Boolean, default=False)
    injury_claimed = Column(Boolean, default=False)
    prior_claims_count_3yr = Column(Integer, default=0)
    delay_in_reporting_days = Column(Integer, default=1)
    driver_age = Column(Integer, default=42)

    # Workflow Status
    # PENDING_REVIEW, UNDER_REVIEW, APPROVED, REJECTED, SIU_FLAGGED, INFO_REQUESTED
    status = Column(String(32), default="PENDING_REVIEW", index=True)
    assigned_adjuster = Column(String(128), default="Alex Rivera (Senior Adjuster)")
    
    # AI Assessment Outputs
    overall_severity = Column(String(32), default="moderate")  # minor, moderate, severe
    severity_confidence = Column(Float, default=0.92)
    primary_damaged_part = Column(String(64), default="Front Bumper")
    primary_damage_type = Column(String(64), default="Impact Dent & Scrapes")
    
    # Fraud Assessment
    fraud_probability = Column(Float, default=0.15)
    fraud_score_percent = Column(Float, default=15.0)
    risk_tier = Column(String(16), default="LOW")  # LOW, MEDIUM, HIGH
    siU_flagged = Column(Boolean, default=False)
    red_flags = Column(JSON, default=list)
    shap_explanation = Column(JSON, default=dict)
    
    # Cost & Estimates
    estimated_repair_cost = Column(Float, default=1850.0)
    adjusted_repair_cost = Column(Float, nullable=True)
    is_total_loss = Column(Boolean, default=False)
    loss_ratio = Column(Float, default=0.08)
    cost_breakdown = Column(JSON, default=dict)
    
    # Images & Visualizations (Stored as base64 or paths)
    original_image = Column(Text, nullable=True)
    boxed_overlay_image = Column(Text, nullable=True)
    gradcam_overlay_image = Column(Text, nullable=True)
    combined_overlay_image = Column(Text, nullable=True)
    heatmap_grid = Column(JSON, default=list)
    detections = Column(JSON, default=list)
    
    # Human-in-the-loop Adjuster Notes & Override Rationale
    adjuster_notes = Column(Text, default="")
    adjuster_decision_date = Column(DateTime, nullable=True)
    decision_reason = Column(String(256), default="")
    
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)

    # Audit Trail Relationship
    audit_logs = relationship("AuditLog", back_populates="claim", cascade="all, delete-orphan")
