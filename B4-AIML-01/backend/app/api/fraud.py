"""Fraud Screening & Explainability API Router."""
from fastapi import APIRouter
from app.schemas.vision import FraudScreenRequest, FraudScreenResponse
from app.services.fraud_screener import fraud_service

router = APIRouter(prefix="/fraud", tags=["Fraud Screening"])


@router.post("/screen", response_model=FraudScreenResponse)
def screen_claim_for_fraud(payload: FraudScreenRequest):
    """
    Run XGBoost motor claims fraud classifier and return:
    - Fraud probability & risk tier
    - SHAP local feature impact waterfall attributions
    - Actionable heuristic red flags
    - SIU referral recommendation
    """
    features = payload.model_dump()
    result = fraud_service.screen_claim(features)
    return result


@router.get("/metrics")
def get_model_metrics():
    """Retrieve validation ROC-AUC, Precision, Recall, and F1 of the fraud screening engine."""
    return {
        "metrics": fraud_service.metrics,
        "feature_importance": [
            {"feature": f["feature"], "name": f["feature_name"]}
            for f in fraud_service.screen_claim({
                "policy_age_days": 10,
                "repair_cost_ratio": 0.8
            })["shap_explanation"]["all_factors"]
        ]
    }
