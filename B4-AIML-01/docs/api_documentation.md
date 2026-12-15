# InsureClaim Vision — API Specification & Integration Guide

The InsureClaim Vision backend provides RESTful APIs for computer vision damage detection, repair cost calculations, fraud scoring, and human adjuster decision workflows.

- **Base URL**: `http://localhost:8000/api`
- **Interactive Swagger Docs**: `http://localhost:8000/docs`
- **OpenAPI Schema**: `http://localhost:8000/openapi.json`

---

## 1. Claims Management

### `GET /api/claims`
List all ingested motor claims with optional filters.

**Query Parameters:**
- `status` (string, optional): Filter by claim status (`ALL`, `PENDING_REVIEW`, `UNDER_REVIEW`, `APPROVED`, `REJECTED`, `SIU_FLAGGED`, `INFO_REQUESTED`).
- `risk_tier` (string, optional): Filter by fraud risk (`ALL`, `LOW`, `MEDIUM`, `HIGH`).
- `search` (string, optional): Case-insensitive search on claim number, claimant, or vehicle model.

**Example Response:**
```json
[
  {
    "id": "b8a91924-f7e9-4e7a-9092-23cbb140b001",
    "claim_number": "CLM-2026-0814",
    "policyholder_name": "Sarah Jenkins",
    "vehicle_make": "Toyota",
    "vehicle_model": "Camry LE",
    "vehicle_year": 2022,
    "vehicle_type": "Sedan",
    "status": "APPROVED",
    "overall_severity": "moderate",
    "fraud_score_percent": 14.2,
    "risk_tier": "LOW",
    "estimated_repair_cost": 1970.26,
    "adjusted_repair_cost": null,
    "is_total_loss": false,
    "incident_date": "2026-11-19T10:15:00",
    "created_at": "2026-11-22T05:00:00"
  }
]
```

---

### `POST /api/claims`
Ingest a new claim with metadata and photo for automated assessment.

**Request Body (`application/json`):**
```json
{
  "policy_number": "POL-TX-90412",
  "policyholder_name": "Jordan Miller",
  "policy_age_days": 180,
  "vehicle_vin": "4T1B11HK5JU129841",
  "vehicle_year": 2022,
  "vehicle_make": "Toyota",
  "vehicle_model": "Camry",
  "vehicle_type": "Sedan",
  "vehicle_market_value": 24000.0,
  "incident_hour": 14,
  "incident_location": "Austin, TX",
  "location_discrepancy_miles": 6.2,
  "shop_distance_miles": 4.5,
  "incident_description": "Frontal impact at signal intersection.",
  "police_report_filed": true,
  "witness_present": true,
  "single_vehicle_accident": false,
  "injury_claimed": false,
  "prior_claims_count_3yr": 0,
  "delay_in_reporting_days": 1,
  "driver_age": 42,
  "scenario_hint": "fender_bender"
}
```

---

### `POST /api/claims/{claim_id}/decision`
Submit a human adjuster decision, cost override, or SIU referral.

**Request Body (`application/json`):**
```json
{
  "action": "APPROVE",
  "adjuster_notes": "Damage verified against collision report. OEM bumper replacement authorized.",
  "actor_id": "ADJ-4091",
  "actor_name": "Alex Rivera (Senior Adjuster)",
  "adjusted_cost": 1850.0
}
```

---

## 2. Computer Vision Assessment

### `POST /api/vision/assess`
Run standalone damage localization, severity classification, and Grad-CAM generation.

**Request Body (`application/json`):**
```json
{
  "image_base64": "data:image/jpeg;base64,...",
  "scenario_hint": "t_bone_severe"
}
```

**Response (`application/json`):**
```json
{
  "overall_severity": "severe",
  "severity_confidence": 0.98,
  "severity_breakdown": {
    "minor": 0.01,
    "moderate": 0.01,
    "severe": 0.98
  },
  "primary_damaged_part": "Driver Front Door",
  "primary_damage_type": "Severe Intrusion & Frame Deformation",
  "detections": [
    {
      "part": "Driver Front Door",
      "damage_type": "Severe Intrusion & Frame Deformation",
      "severity": "severe",
      "confidence": 0.98,
      "box": [0.48, 0.42, 0.78, 0.62],
      "panel_code": "DR-FL"
    }
  ],
  "visualizations": {
    "original_base64": "data:image/jpeg;base64,...",
    "boxed_overlay_base64": "data:image/jpeg;base64,...",
    "gradcam_overlay_base64": "data:image/jpeg;base64,...",
    "combined_overlay_base64": "data:image/jpeg;base64,..."
  },
  "heatmap_grid": [[0.1, 0.2, ...], ...]
}
```

---

## 3. Fraud Screening & SHAP Attribution

### `POST /api/fraud/screen`
Evaluate motor claim metadata with XGBoost and compute feature contributions.

**Request Body (`application/json`):**
```json
{
  "policy_age_days": 8,
  "incident_hour": 2,
  "location_discrepancy_miles": 65.0,
  "shop_distance_miles": 45.0,
  "prior_claims_count_3yr": 2,
  "vehicle_age_years": 4,
  "repair_cost_ratio": 0.74,
  "police_report_filed": 0,
  "witness_present": 0,
  "single_vehicle_accident": 1,
  "delay_in_reporting_days": 10,
  "driver_age": 31,
  "injury_claimed": 0
}
```

**Response (`application/json`):**
```json
{
  "fraud_probability": 0.884,
  "fraud_score_percent": 88.4,
  "risk_tier": "HIGH",
  "recommended_action": "Flag for Special Investigation Unit (SIU) In-Depth Audit",
  "siu_referral_suggested": true,
  "red_flags": [
    "Inception Anomaly: Claim occurred within 14 days of policy purchase.",
    "Cost Disproportion: Estimated repairs exceed 70% of current vehicle market value.",
    "Unverified Incident: Single vehicle collision with zero police documentation.",
    "Delayed Notice: First notice of loss filed > 10 days after alleged accident date."
  ],
  "shap_explanation": {
    "base_value": 0.28,
    "top_factors": [
      {
        "feature": "repair_cost_ratio",
        "feature_name": "Repair Cost / Vehicle Value Ratio",
        "feature_value": 0.74,
        "shap_value": 0.312,
        "impact": "increase_risk",
        "reason": "Repair estimate is 74% of total vehicle value (inflated cost)"
      },
      {
        "feature": "policy_age_days",
        "feature_name": "Policy Age (Days before crash)",
        "feature_value": 8.0,
        "shap_value": 0.245,
        "impact": "increase_risk",
        "reason": "Policy incepted only 8 days before incident (rapid staged claim pattern)"
      }
    ]
  }
}
```

---

## 4. Operational Analytics & Audit Trail

### `GET /api/analytics/dashboard`
Returns live KPIs, claim volumes, loss mitigations, and STP percentages.

### `GET /api/audit`
Returns chronologically ordered compliance audit trail entries with actor names, timestamps, and previous vs. modified states.
