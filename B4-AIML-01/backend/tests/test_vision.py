"""Unit tests for Computer Vision damage assessment & Grad-CAM pipeline."""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
import numpy as np
from app.services.vision_pipeline import vision_service, SEVERITY_CLASSES
from app.utils.image_processing import generate_synthetic_car_image


def test_synthetic_image_generation():
    img = generate_synthetic_car_image("fender_bender")
    assert img.size == (800, 500)
    assert img.mode == "RGB"


def test_vision_pipeline_assessment():
    img = generate_synthetic_car_image("t_bone_severe")
    result = vision_service.assess_damage(img, scenario_hint="t_bone_severe")
    
    assert result["overall_severity"] in SEVERITY_CLASSES
    assert 0.0 <= result["severity_confidence"] <= 1.0
    assert len(result["detections"]) > 0
    assert "visualizations" in result
    assert "boxed_overlay_base64" in result["visualizations"]
    assert "gradcam_overlay_base64" in result["visualizations"]
    assert len(result["heatmap_grid"]) == 32
    assert len(result["heatmap_grid"][0]) == 32


def test_bounding_box_coordinates():
    img = generate_synthetic_car_image("fender_bender")
    result = vision_service.assess_damage(img, scenario_hint="fender_bender")
    for det in result["detections"]:
        box = det["box"]
        assert len(box) == 4
        ymin, xmin, ymax, xmax = box
        assert 0.0 <= ymin < ymax <= 1.0
        assert 0.0 <= xmin < xmax <= 1.0
        assert det["severity"] in SEVERITY_CLASSES
