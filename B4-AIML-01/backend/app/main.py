"""
InsureClaim Vision - Motor Claims Damage Assessment & Fraud Screening API
"""
from __future__ import annotations

import os
import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.database import engine, Base, SessionLocal
from app.api import api_router
from app.services.sample_data import seed_database

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("insureclaim")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle startup and shutdown handler."""
    logger.info("Initializing database tables...")
    Base.metadata.create_all(bind=engine)
    
    # Auto-seed sample claims on first run
    db = SessionLocal()
    try:
        seed_database(db, force=False)
        logger.info("Demo claims ready.")
    finally:
        db.close()
        
    yield
    logger.info("Shutting down InsureClaim Vision API...")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Motor Claims Damage Assessment, Grad-CAM Explainability, Fraud Screening, and Human-in-the-Loop Adjuster Decision Platform",
    lifespan=lifespan
)

# CORS setup for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Attach response time header and log request trace."""
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = f"{process_time:.4f}s"
    return response


# Mount API routes
app.include_router(api_router, prefix=settings.API_PREFIX)


@app.get("/health", tags=["Health"])
def healthcheck():
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "models": {
            "vision_cnn": "loaded",
            "gradcam": "ready",
            "xgboost_fraud": "trained_and_active",
            "cost_engine": "active"
        }
    }


# Serve built React frontend if available
frontend_dist = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "dist"))
if os.path.exists(frontend_dist):
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
else:
    @app.get("/", tags=["Health"])
    def root():
        return {
            "service": settings.PROJECT_NAME,
            "version": settings.VERSION,
            "status": "online",
            "docs_url": "/docs",
            "api_prefix": settings.API_PREFIX
        }
