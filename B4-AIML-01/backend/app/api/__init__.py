"""API Routers export."""
from fastapi import APIRouter
from app.api.claims import router as claims_router
from app.api.vision import router as vision_router
from app.api.cost import router as cost_router
from app.api.fraud import router as fraud_router
from app.api.audit import router as audit_router
from app.api.analytics import router as analytics_router

api_router = APIRouter()
api_router.include_router(claims_router)
api_router.include_router(vision_router)
api_router.include_router(cost_router)
api_router.include_router(fraud_router)
api_router.include_router(audit_router)
api_router.include_router(analytics_router)
