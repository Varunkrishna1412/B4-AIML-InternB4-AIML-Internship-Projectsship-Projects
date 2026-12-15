"""ORM models for scored telecom customers, offer runs, and A/B experiments."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.db.database import Base


class CustomerDecisionRecord(Base):
    """Persisted customer profile, churn/uplift scores, and optimal offer."""

    __tablename__ = "customer_decisions"

    customer_id: Mapped[str] = mapped_column(String(32), primary_key=True, index=True)
    gender: Mapped[str] = mapped_column(String(16))
    senior_citizen: Mapped[int] = mapped_column(Integer)
    tenure: Mapped[int] = mapped_column(Integer)
    contract: Mapped[str] = mapped_column(String(32), index=True)
    internet_service: Mapped[str] = mapped_column(String(32))
    payment_method: Mapped[str] = mapped_column(String(64))
    monthly_charges: Mapped[float] = mapped_column(Float)
    total_charges: Mapped[float] = mapped_column(Float)
    avg_monthly_gb: Mapped[float] = mapped_column(Float)
    support_tickets_90d: Mapped[int] = mapped_column(Integer)
    unresolved_tickets: Mapped[int] = mapped_column(Integer)
    nps_score: Mapped[float] = mapped_column(Float)
    estimated_ltv_12m: Mapped[float] = mapped_column(Float)

    churn_prob: Mapped[float] = mapped_column(Float, index=True)
    uplift_two_model: Mapped[float] = mapped_column(Float)
    uplift_x_learner: Mapped[float] = mapped_column(Float, index=True)
    pred_uplift_discount_15: Mapped[float] = mapped_column(Float)
    pred_uplift_discount_25: Mapped[float] = mapped_column(Float)
    pred_uplift_speed_upgrade: Mapped[float] = mapped_column(Float)
    pred_uplift_loyalty_bundle: Mapped[float] = mapped_column(Float)
    pred_max_uplift: Mapped[float] = mapped_column(Float)
    uplift_segment: Mapped[str] = mapped_column(String(32), index=True)

    recommended_offer: Mapped[str] = mapped_column(String(32), index=True)
    recommended_offer_name: Mapped[str] = mapped_column(String(64))
    offer_cost: Mapped[float] = mapped_column(Float)
    expected_net_profit: Mapped[float] = mapped_column(Float)


class ABExperimentRecord(Base):
    """Persisted A/B campaign simulation results."""

    __tablename__ = "ab_experiments"

    experiment_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    experiment_name: Mapped[str] = mapped_column(String(128))
    strategy: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[str] = mapped_column(
        String(64), default=lambda: datetime.now(timezone.utc).isoformat()
    )
    budget_limit: Mapped[float] = mapped_column(Float)
    campaign_cost: Mapped[float] = mapped_column(Float)
    incremental_retention_lift: Mapped[float] = mapped_column(Float)
    p_value_retention: Mapped[float] = mapped_column(Float)
    is_significant: Mapped[bool] = mapped_column(Boolean)
    incremental_revenue: Mapped[float] = mapped_column(Float)
    net_incremental_profit: Mapped[float] = mapped_column(Float)
    roi_pct: Mapped[float] = mapped_column(Float)
    payload_json: Mapped[str] = mapped_column(Text)


class OptimizationRunRecord(Base):
    """Persisted PuLP optimization run history."""

    __tablename__ = "optimization_runs"

    run_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: Mapped[str] = mapped_column(
        String(64), default=lambda: datetime.now(timezone.utc).isoformat()
    )
    budget_limit: Mapped[float] = mapped_column(Float)
    budget_used: Mapped[float] = mapped_column(Float)
    customers_targeted: Mapped[int] = mapped_column(Integer)
    expected_net_profit: Mapped[float] = mapped_column(Float)
    roi_pct: Mapped[float] = mapped_column(Float)
    payload_json: Mapped[str] = mapped_column(Text)
