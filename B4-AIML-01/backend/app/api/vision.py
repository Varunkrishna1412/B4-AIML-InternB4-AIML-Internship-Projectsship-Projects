"""Computer Vision API Router: Standalone damage assessment & Grad-CAM inspection."""
from __future__ import annotations

import io
from typing import Optional
from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from PIL import Image

from app.schemas.vision import VisionAssessRequest, VisionAssessResponse
from app.services.vision_pipeline import vision_service
from app.utils.image_processing import generate_synthetic_car_image, base64_to_pil

router = APIRouter(prefix="/vision", tags=["Computer Vision"])


@router.post("/assess", response_model=VisionAssessResponse)
def assess_claim_image(payload: VisionAssessRequest):
    """
    Assess motor damage from base64 image:
    - Detect vehicle parts & damage types
    - Classify severity (minor, moderate, severe)
    - Compute Grad-CAM attention heatmap
    - Returns base64 overlays (bounding boxes, Grad-CAM, combined)
    """
    try:
        if payload.image_base64:
            img_pil = base64_to_pil(payload.image_base64)
        else:
            img_pil = generate_synthetic_car_image(payload.scenario_hint or "fender_bender")

        result = vision_service.assess_damage(img_pil, scenario_hint=payload.scenario_hint)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to assess image: {str(e)}")


@router.post("/assess-file", response_model=VisionAssessResponse)
async def assess_claim_file(
    file: UploadFile = File(...),
    scenario_hint: Optional[str] = Form(None)
):
    """Assess motor damage from uploaded image file (JPEG, PNG, WEBP)."""
    try:
        contents = await file.read()
        img_pil = Image.open(io.BytesIO(contents)).convert("RGB")
        result = vision_service.assess_damage(img_pil, scenario_hint=scenario_hint)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")


@router.get("/sample-scenarios")
def get_sample_scenarios():
    """List available pre-generated test vehicle scenarios."""
    return [
        {
            "id": "fender_bender",
            "name": "Front Fender Bender",
            "description": "Front bumper deformation and left headlight polycarbonate crack",
            "default_severity": "moderate"
        },
        {
            "id": "t_bone_severe",
            "name": "T-Bone Heavy Impact",
            "description": "Deep driver front door intrusion and B-pillar structural deformation",
            "default_severity": "severe"
        },
        {
            "id": "rear_collision",
            "name": "Rear-End Impact",
            "description": "Rear bumper cover crush and right tail light housing break",
            "default_severity": "severe"
        },
        {
            "id": "windshield_crack",
            "name": "Windshield Bullseye Crack",
            "description": "Spider web stone impact crack on laminated safety glass",
            "default_severity": "minor"
        },
        {
            "id": "minor_scrape",
            "name": "Passenger Door Scrape",
            "description": "Parking lot pillar abrasion with paint transfer along door skin",
            "default_severity": "minor"
        }
    ]
