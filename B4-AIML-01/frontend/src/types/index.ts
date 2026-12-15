export interface Detection {
  part: string;
  damage_type: string;
  severity: 'minor' | 'moderate' | 'severe';
  confidence: number;
  box: [number, number, number, number]; // [ymin, xmin, ymax, xmax]
  panel_code?: string;
}

export interface LineItem {
  item_id: string;
  part_name: string;
  damage_type: string;
  severity: string;
  action: string;
  part_cost: number;
  body_labor_hours: number;
  paint_labor_hours: number;
  body_labor_cost: number;
  paint_labor_cost: number;
  paint_materials_cost: number;
  line_total: number;
}

export interface CostSummary {
  parts_total: number;
  body_labor_hours: number;
  body_labor_cost: number;
  paint_labor_hours: number;
  paint_labor_cost: number;
  total_labor_cost: number;
  paint_materials: number;
  adas_calibration_fee: number;
  subtotal: number;
  tax_amount: number;
  grand_total: number;
}

export interface LossAssessment {
  loss_ratio: number;
  is_total_loss: boolean;
  salvage_threshold_percent: number;
  recommendation: string;
}

export interface CostBreakdown {
  vehicle_type: string;
  vehicle_market_value: number;
  line_items: LineItem[];
  cost_summary: CostSummary;
  loss_assessment: LossAssessment;
  rates_applied: Record<string, number>;
}

export interface SHAPFactor {
  feature: string;
  feature_name: string;
  feature_value: number;
  shap_value: number;
  impact: 'increase_risk' | 'decrease_risk';
  reason: string;
}

export interface SHAPExplanation {
  base_value: number;
  top_factors: SHAPFactor[];
  all_factors: SHAPFactor[];
}

export interface ClaimSummary {
  id: string;
  claim_number: string;
  policyholder_name: string;
  vehicle_make: string;
  vehicle_model: string;
  vehicle_year: number;
  vehicle_type: string;
  status: 'PENDING_REVIEW' | 'UNDER_REVIEW' | 'APPROVED' | 'REJECTED' | 'SIU_FLAGGED' | 'INFO_REQUESTED';
  overall_severity: 'minor' | 'moderate' | 'severe';
  fraud_score_percent: number;
  risk_tier: 'LOW' | 'MEDIUM' | 'HIGH';
  estimated_repair_cost: number;
  adjusted_repair_cost: number | null;
  is_total_loss: boolean;
  incident_date: string;
  created_at: string;
}

export interface ClaimDetail extends ClaimSummary {
  policy_number: string;
  policy_age_days: number;
  vehicle_vin: string;
  vehicle_market_value: number;
  incident_hour: number;
  incident_location: string;
  location_discrepancy_miles: number;
  shop_distance_miles: number;
  incident_description: string;
  police_report_filed: boolean;
  witness_present: boolean;
  single_vehicle_accident: boolean;
  injury_claimed: boolean;
  prior_claims_count_3yr: number;
  delay_in_reporting_days: number;
  driver_age: number;
  severity_confidence: number;
  primary_damaged_part: string;
  primary_damage_type: string;
  fraud_probability: number;
  siu_flagged: boolean;
  red_flags: string[];
  shap_explanation: SHAPExplanation;
  loss_ratio: number;
  cost_breakdown: CostBreakdown;
  detections: Detection[];
  original_image: string | null;
  boxed_overlay_image: string | null;
  gradcam_overlay_image: string | null;
  combined_overlay_image: string | null;
  heatmap_grid: number[][] | null;
  adjuster_notes: string;
  adjuster_decision_date: string | null;
  decision_reason: string;
  assigned_adjuster: string;
}

export interface AuditLogItem {
  id: number;
  claim_id: string;
  claim_number: string;
  actor_id: string;
  actor_name: string;
  actor_role: string;
  action: string;
  previous_value: Record<string, any>;
  new_value: Record<string, any>;
  rationale: string;
  timestamp: string;
}

export interface AnalyticsDashboard {
  summary: {
    total_claims: number;
    pending_review: number;
    under_review: number;
    approved: number;
    rejected: number;
    siu_flagged: number;
    info_requested: number;
  };
  risk_breakdown: {
    low: number;
    medium: number;
    high: number;
  };
  severity_distribution: {
    minor: number;
    moderate: number;
    severe: number;
  };
  financials: {
    total_estimated_payout: number;
    avg_claim_cost: number;
    fraud_losses_mitigated: number;
  };
  operational_efficiency: {
    human_override_rate_percent: number;
    straight_through_processing_rate: number;
    total_audited_actions: number;
    avg_processing_turnaround_hours: number;
  };
}
