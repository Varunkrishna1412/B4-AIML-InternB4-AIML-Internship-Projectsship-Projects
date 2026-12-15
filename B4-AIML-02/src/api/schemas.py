"""Pydantic v2 request and response schemas for ChurnShield API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class CustomerScoreRequest(BaseModel):
    customerID: str = Field(default="CUST-NEW-001")
    gender: str = Field(default="Female")
    SeniorCitizen: int = Field(default=0, ge=0, le=1)
    Partner: str = Field(default="No")
    Dependents: str = Field(default="No")
    tenure: int = Field(default=6, ge=0, le=120)
    PhoneService: str = Field(default="Yes")
    MultipleLines: str = Field(default="No")
    InternetService: str = Field(default="Fiber optic")
    OnlineSecurity: str = Field(default="No")
    OnlineBackup: str = Field(default="No")
    DeviceProtection: str = Field(default="No")
    TechSupport: str = Field(default="No")
    StreamingTV: str = Field(default="Yes")
    StreamingMovies: str = Field(default="Yes")
    Contract: str = Field(default="Month-to-month")
    PaperlessBilling: str = Field(default="Yes")
    PaymentMethod: str = Field(default="Electronic check")
    MonthlyCharges: float = Field(default=89.5, gt=0)
    TotalCharges: Optional[float] = Field(default=None, ge=0)
    avg_monthly_gb: float = Field(default=185.0, ge=0)
    usage_trend_3m_pct: float = Field(default=-12.0, ge=-100, le=200)
    avg_call_minutes: int = Field(default=320, ge=0)
    dropped_call_rate: float = Field(default=0.028, ge=0, le=1)
    data_overage_count_6m: int = Field(default=2, ge=0)
    late_payments_6m: int = Field(default=1, ge=0)
    support_tickets_90d: int = Field(default=1, ge=0)
    unresolved_tickets: int = Field(default=0, ge=0)
    nps_score: float = Field(default=6.0, ge=0, le=10)
    days_since_last_contact: int = Field(default=18, ge=0)
    billing_dispute_flag: int = Field(default=0, ge=0, le=1)


class OfferEvaluation(BaseModel):
    offer_id: str
    offer_name: str
    predicted_uplift: float
    expected_cost: float
    expected_incremental_revenue: float
    expected_net_profit: float
    roi_pct: float


class CustomerScoreResponse(BaseModel):
    customer_id: str
    estimated_ltv_12m: float
    churn_probability: float
    uplift_two_model: float
    uplift_x_learner: float
    pred_max_uplift: float
    uplift_segment: str
    recommended_offer: str
    recommended_offer_name: str
    expected_net_profit: float
    offer_evaluations: List[OfferEvaluation]


class OptimizeRequest(BaseModel):
    budget: float = Field(default=25000.0, gt=0, le=500000)
    min_uplift: float = Field(default=0.02, ge=-0.1, le=0.5)
    max_offer_share: Optional[float] = Field(default=None, gt=0, lt=1.0)
    include_frontier: bool = Field(default=True)


class ABSimulateRequest(BaseModel):
    experiment_name: str = Field(default="Custom Uplift Retention Test")
    strategy: str = Field(
        default="uplift_optimized",
        pattern="^(uplift_optimized|naive_churn|random_discount)$",
    )
    budget: float = Field(default=12500.0, gt=0, le=500000)
    treatment_fraction: float = Field(default=0.50, gt=0.1, lt=0.9)
    sample_size: Optional[int] = Field(default=None, ge=200, le=7043)
    mde: float = Field(default=0.025, gt=0.005, le=0.25)
    seed: int = Field(default=42)


class HealthResponse(BaseModel):
    status: str
    database_connected: bool
    models_loaded: bool
    customer_count: int


class PaginatedCustomersResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: List[Dict[str, Any]]
