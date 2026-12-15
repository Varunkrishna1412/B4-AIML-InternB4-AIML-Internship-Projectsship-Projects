"""Cost Estimation API Router."""
from fastapi import APIRouter
from app.schemas.vision import CostEstimateRequest, CostEstimateResponse
from app.services.cost_estimator import cost_estimator_service, PARTS_CATALOG, VEHICLE_CLASS_MULTIPLIERS

router = APIRouter(prefix="/cost", tags=["Cost Estimation"])


@router.post("/estimate", response_model=CostEstimateResponse)
def calculate_repair_cost(payload: CostEstimateRequest):
    """
    Calculate dynamic line-item repair costs based on detected damages,
    vehicle market value, vehicle category, and labor rates.
    """
    result = cost_estimator_service.estimate_repair_cost(
        detections=payload.detections,
        vehicle_type=payload.vehicle_type,
        vehicle_market_value=payload.vehicle_market_value,
        use_oem_parts=payload.use_oem_parts,
        apply_adas_calibration=payload.apply_adas_calibration
    )
    return result


@router.get("/catalog")
def get_parts_catalog():
    """Retrieve standard parts catalog with OEM/aftermarket baselines and labor hours."""
    return {
        "catalog": PARTS_CATALOG,
        "multipliers": VEHICLE_CLASS_MULTIPLIERS
    }
