"""FastAPI deployment of the ChurnShield retention decisioning engine."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import desc, func, text
from sqlalchemy.orm import Session

from src.api.schemas import (
    ABSimulateRequest,
    CustomerScoreRequest,
    CustomerScoreResponse,
    HealthResponse,
    OfferEvaluation,
    OptimizeRequest,
    PaginatedCustomersResponse,
)
from src.config import (
    ACTIVE_OFFER_IDS,
    LTV_HORIZON_MONTHS,
    OFFER_CATALOG,
    SCORED_CUSTOMERS_PATH,
)
from src.data.prepare_dataset import ALL_MODEL_FEATURES
from src.db.database import get_db, init_db
from src.db.models import (
    ABExperimentRecord,
    CustomerDecisionRecord,
    OptimizationRunRecord,
)
from src.experimentation.ab_testing import ab_result_to_dict, simulate_ab_experiment
from src.models.churn_model import CHURN_METRICS_PATH, load_churn_model
from src.models.uplift_model import (
    UPLIFT_METRICS_PATH,
    assign_uplift_segment,
    load_uplift_suite,
)
from src.optimization.offer_optimizer import (
    optimization_result_to_dict,
    optimize_offers,
)
from src.pipeline import DEFAULT_OPT_PATH

@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="ChurnShield Retention Decisioning API",
    description=(
        "Telecom Churn Prediction (GBDT), Uplift Modeling (Two-Model & X-Learner), "
        "PuLP MILP Offer Optimization, and A/B Campaign Experimentation Engine."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_churn_model():
    return load_churn_model()


@lru_cache(maxsize=1)
def get_uplift_suite():
    return load_uplift_suite()


@lru_cache(maxsize=1)
def get_scored_dataframe() -> pd.DataFrame:
    return pd.read_csv(SCORED_CUSTOMERS_PATH)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Verify API, database connectivity, and loaded ML artifacts."""
    db_ok = True
    count = 0
    try:
        db.execute(text("SELECT 1"))
        count = int(db.query(func.count(CustomerDecisionRecord.customer_id)).scalar() or 0)
    except Exception:
        db_ok = False

    models_ok = True
    try:
        get_churn_model()
        get_uplift_suite()
    except Exception:
        models_ok = False

    return HealthResponse(
        status="ok" if (db_ok and models_ok) else "degraded",
        database_connected=db_ok,
        models_loaded=models_ok,
        customer_count=count,
    )


@app.get("/api/v1/overview", tags=["Analytics"])
def get_overview(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Return high-level platform KPIs, model benchmarks, and latest optimization."""
    total_customers = int(
        db.query(func.count(CustomerDecisionRecord.customer_id)).scalar() or 0
    )
    avg_churn = float(
        db.query(func.avg(CustomerDecisionRecord.churn_prob)).scalar() or 0.0
    )
    total_ltv = float(
        db.query(func.sum(CustomerDecisionRecord.estimated_ltv_12m)).scalar() or 0.0
    )

    seg_rows = (
        db.query(
            CustomerDecisionRecord.uplift_segment,
            func.count(CustomerDecisionRecord.customer_id),
            func.avg(CustomerDecisionRecord.churn_prob),
            func.avg(CustomerDecisionRecord.pred_max_uplift),
            func.sum(CustomerDecisionRecord.expected_net_profit),
        )
        .group_by(CustomerDecisionRecord.uplift_segment)
        .all()
    )
    segments = [
        {
            "segment": r[0],
            "count": int(r[1]),
            "avg_churn_prob": round(float(r[2] or 0.0), 4),
            "avg_max_uplift": round(float(r[3] or 0.0), 4),
            "total_expected_profit": round(float(r[4] or 0.0), 2),
        }
        for r in seg_rows
    ]

    churn_metrics = (
        json.loads(CHURN_METRICS_PATH.read_text(encoding="utf-8"))
        if CHURN_METRICS_PATH.exists()
        else {}
    )
    uplift_metrics = (
        json.loads(UPLIFT_METRICS_PATH.read_text(encoding="utf-8"))
        if UPLIFT_METRICS_PATH.exists()
        else {}
    )
    latest_opt_row = (
        db.query(OptimizationRunRecord)
        .order_by(desc(OptimizationRunRecord.created_at))
        .first()
    )
    latest_opt = (
        json.loads(latest_opt_row.payload_json)
        if latest_opt_row
        else (
            json.loads(DEFAULT_OPT_PATH.read_text(encoding="utf-8"))
            if DEFAULT_OPT_PATH.exists()
            else {}
        )
    )

    return {
        "total_customers": total_customers,
        "avg_churn_probability": round(avg_churn, 4),
        "total_12m_ltv_at_stake": round(total_ltv, 2),
        "segments": segments,
        "churn_metrics": churn_metrics,
        "uplift_metrics": uplift_metrics,
        "latest_optimization": latest_opt,
    }


@app.get("/api/v1/models/metrics", tags=["Models"])
def get_model_metrics() -> Dict[str, Any]:
    """Return detailed evaluation metrics and curves for churn and uplift models."""
    if not CHURN_METRICS_PATH.exists() or not UPLIFT_METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Model metrics not found. Run pipeline first.")
    return {
        "churn": json.loads(CHURN_METRICS_PATH.read_text(encoding="utf-8")),
        "uplift": json.loads(UPLIFT_METRICS_PATH.read_text(encoding="utf-8")),
    }


@app.get("/api/v1/customers", response_model=PaginatedCustomersResponse, tags=["Customers"])
def list_customers(
    segment: Optional[str] = Query(default=None),
    contract: Optional[str] = Query(default=None),
    recommended_offer: Optional[str] = Query(default=None),
    min_churn: float = Query(default=0.0, ge=0.0, le=1.0),
    search: Optional[str] = Query(default=None),
    sort_by: str = Query(default="expected_net_profit"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PaginatedCustomersResponse:
    """Query scored customers with segment, offer, and risk filters."""
    q = db.query(CustomerDecisionRecord).filter(
        CustomerDecisionRecord.churn_prob >= min_churn
    )
    if segment:
        q = q.filter(CustomerDecisionRecord.uplift_segment == segment)
    if contract:
        q = q.filter(CustomerDecisionRecord.contract == contract)
    if recommended_offer:
        q = q.filter(CustomerDecisionRecord.recommended_offer == recommended_offer)
    if search:
        q = q.filter(CustomerDecisionRecord.customer_id.ilike(f"%{search}%"))

    total = int(q.count())
    sort_col = getattr(
        CustomerDecisionRecord,
        sort_by if hasattr(CustomerDecisionRecord, sort_by) else "expected_net_profit",
    )
    rows = q.order_by(desc(sort_col)).offset(offset).limit(limit).all()

    items = [
        {
            "customer_id": r.customer_id,
            "contract": r.contract,
            "internet_service": r.internet_service,
            "tenure": r.tenure,
            "monthly_charges": r.monthly_charges,
            "avg_monthly_gb": r.avg_monthly_gb,
            "support_tickets_90d": r.support_tickets_90d,
            "nps_score": r.nps_score,
            "estimated_ltv_12m": r.estimated_ltv_12m,
            "churn_prob": r.churn_prob,
            "uplift_two_model": r.uplift_two_model,
            "uplift_x_learner": r.uplift_x_learner,
            "pred_max_uplift": r.pred_max_uplift,
            "uplift_segment": r.uplift_segment,
            "recommended_offer": r.recommended_offer,
            "recommended_offer_name": r.recommended_offer_name,
            "offer_cost": r.offer_cost,
            "expected_net_profit": r.expected_net_profit,
        }
        for r in rows
    ]
    return PaginatedCustomersResponse(total=total, limit=limit, offset=offset, items=items)


@app.get("/api/v1/customers/{customer_id}", tags=["Customers"])
def get_customer_detail(
    customer_id: str, db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Retrieve complete scoring and offer evaluations for a single customer."""
    r = (
        db.query(CustomerDecisionRecord)
        .filter(CustomerDecisionRecord.customer_id == customer_id)
        .first()
    )
    if not r:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found.")
    return {
        "customer_id": r.customer_id,
        "gender": r.gender,
        "senior_citizen": r.senior_citizen,
        "tenure": r.tenure,
        "contract": r.contract,
        "internet_service": r.internet_service,
        "payment_method": r.payment_method,
        "monthly_charges": r.monthly_charges,
        "total_charges": r.total_charges,
        "avg_monthly_gb": r.avg_monthly_gb,
        "support_tickets_90d": r.support_tickets_90d,
        "unresolved_tickets": r.unresolved_tickets,
        "nps_score": r.nps_score,
        "estimated_ltv_12m": r.estimated_ltv_12m,
        "churn_prob": r.churn_prob,
        "uplift_two_model": r.uplift_two_model,
        "uplift_x_learner": r.uplift_x_learner,
        "pred_uplift_discount_15": r.pred_uplift_discount_15,
        "pred_uplift_discount_25": r.pred_uplift_discount_25,
        "pred_uplift_speed_upgrade": r.pred_uplift_speed_upgrade,
        "pred_uplift_loyalty_bundle": r.pred_uplift_loyalty_bundle,
        "pred_max_uplift": r.pred_max_uplift,
        "uplift_segment": r.uplift_segment,
        "recommended_offer": r.recommended_offer,
        "recommended_offer_name": r.recommended_offer_name,
        "offer_cost": r.offer_cost,
        "expected_net_profit": r.expected_net_profit,
    }


@app.post("/api/v1/predict/score", response_model=CustomerScoreResponse, tags=["Decisioning"])
def score_customer(req: CustomerScoreRequest) -> CustomerScoreResponse:
    """Real-time single-customer scoring for churn risk, uplift, quadrant, and best ROI offer."""
    data = req.model_dump()
    if data["TotalCharges"] is None:
        data["TotalCharges"] = round(data["MonthlyCharges"] * max(data["tenure"], 1), 2)

    # Derive composite service features matching training schema
    service_cols = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    service_count = sum(1 for c in service_cols if data[c] == "Yes") + (
        1 if data["InternetService"] != "No" else 0
    )
    data["service_count"] = max(service_count, 1)
    data["charge_per_service"] = round(data["MonthlyCharges"] / data["service_count"], 2)
    is_mtm = 1.0 if data["Contract"] == "Month-to-month" else 0.0
    is_echeck = 1.0 if data["PaymentMethod"] == "Electronic check" else 0.0
    data["price_sensitivity_score"] = round(
        float(
            np.clip(
                0.35 * (data["MonthlyCharges"] / 120.0)
                + 0.22 * is_mtm
                + 0.18 * (data["data_overage_count_6m"] / 4.0)
                + 0.12 * is_echeck
                - 0.15 * min(data["tenure"] / 60.0, 1.0),
                0.02,
                0.99,
            )
        ),
        3,
    )
    ltv = round(data["MonthlyCharges"] * LTV_HORIZON_MONTHS * 0.72, 2)
    data["estimated_ltv_12m"] = ltv

    row_df = pd.DataFrame([{k: data[k] for k in ALL_MODEL_FEATURES}])

    churn_model = get_churn_model()
    uplift_suite = get_uplift_suite()

    churn_prob = round(float(churn_model.predict_proba(row_df)[:, 1][0]), 4)
    uplifts = uplift_suite.predict_offer_uplifts(row_df).iloc[0]

    xl_up = float(uplifts["uplift_x_learner"])
    max_up = float(uplifts["pred_max_uplift"])
    segment = str(
        assign_uplift_segment(np.array([churn_prob]), np.array([xl_up]))[0]
    )

    offer_evals: List[OfferEvaluation] = []
    best_oid = "no_offer"
    best_profit = 0.0

    for oid in ACTIVE_OFFER_IDS:
        spec = OFFER_CATALOG[oid]
        up_val = float(uplifts[f"pred_uplift_{oid}"])
        cost = spec.expected_cost(data["MonthlyCharges"])
        inc_rev = round(up_val * ltv, 2)
        net_prof = round(inc_rev - cost, 2)
        roi = round((net_prof / cost * 100.0) if cost > 0 else 0.0, 2)
        offer_evals.append(
            OfferEvaluation(
                offer_id=oid,
                offer_name=spec.name,
                predicted_uplift=round(up_val, 4),
                expected_cost=cost,
                expected_incremental_revenue=inc_rev,
                expected_net_profit=net_prof,
                roi_pct=roi,
            )
        )
        if up_val >= 0.02 and net_prof > best_profit:
            best_profit = net_prof
            best_oid = oid

    return CustomerScoreResponse(
        customer_id=req.customerID,
        estimated_ltv_12m=ltv,
        churn_probability=churn_prob,
        uplift_two_model=round(float(uplifts["uplift_two_model"]), 4),
        uplift_x_learner=round(float(uplifts["uplift_x_learner"]), 4),
        pred_max_uplift=round(max_up, 4),
        uplift_segment=segment,
        recommended_offer=best_oid,
        recommended_offer_name=OFFER_CATALOG[best_oid].name,
        expected_net_profit=round(best_profit, 2),
        offer_evaluations=offer_evals,
    )


@app.post("/api/v1/optimize", tags=["Optimization"])
def run_optimization(
    req: OptimizeRequest, db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Run live PuLP MILP offer assignment optimization under budget constraints."""
    df = get_scored_dataframe()
    _, result = optimize_offers(
        df,
        budget=req.budget,
        min_uplift=req.min_uplift,
        max_offer_share=req.max_offer_share,
        include_frontier=req.include_frontier,
    )
    payload = optimization_result_to_dict(result)

    db.add(
        OptimizationRunRecord(
            run_id=f"opt_{uuid.uuid4().hex[:10]}",
            budget_limit=float(payload["budget_limit"]),
            budget_used=float(payload["budget_used"]),
            customers_targeted=int(payload["customers_targeted"]),
            expected_net_profit=float(payload["expected_net_profit"]),
            roi_pct=float(payload["roi_pct"]),
            payload_json=json.dumps(payload),
        )
    )
    db.commit()
    return payload


@app.get("/api/v1/experiments", tags=["Experimentation"])
def list_experiments(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    """List persisted A/B campaign simulation experiments."""
    rows = (
        db.query(ABExperimentRecord)
        .order_by(desc(ABExperimentRecord.created_at))
        .limit(30)
        .all()
    )
    return [json.loads(r.payload_json) for r in rows]


@app.post("/api/v1/experiments/simulate", tags=["Experimentation"])
def run_ab_simulation(
    req: ABSimulateRequest, db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Simulate a new randomized A/B retention campaign and persist results."""
    df = get_scored_dataframe()
    res = simulate_ab_experiment(
        df,
        experiment_name=req.experiment_name,
        strategy=req.strategy,
        budget=req.budget,
        treatment_fraction=req.treatment_fraction,
        sample_size=req.sample_size,
        mde=req.mde,
        seed=req.seed,
    )
    payload = ab_result_to_dict(res)
    db.add(
        ABExperimentRecord(
            experiment_id=payload["experiment_id"],
            experiment_name=payload["experiment_name"],
            strategy=payload["strategy"],
            created_at=payload["created_at"],
            budget_limit=float(payload["budget_limit"]),
            campaign_cost=float(payload["campaign_cost"]),
            incremental_retention_lift=float(payload["incremental_retention_lift"]),
            p_value_retention=float(payload["p_value_retention"]),
            is_significant=bool(payload["is_significant"]),
            incremental_revenue=float(payload["incremental_revenue"]),
            net_incremental_profit=float(payload["net_incremental_profit"]),
            roi_pct=float(payload["roi_pct"]),
            payload_json=json.dumps(payload),
        )
    )
    db.commit()
    return payload
