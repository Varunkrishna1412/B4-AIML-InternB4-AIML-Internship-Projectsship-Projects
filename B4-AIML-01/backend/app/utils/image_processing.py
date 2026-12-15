"""Image processing utilities: base64 conversion, bounding box rendering, Grad-CAM overlays, and sample car photo synthesis."""
from __future__ import annotations

import base64
import io
import os
import math
from typing import List, Tuple, Dict, Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def pil_to_base64(image: Image.Image, format: str = "JPEG", quality: int = 88) -> str:
    """Convert PIL Image to a base64 string."""
    buffer = io.BytesIO()
    if format.upper() == "JPEG" and image.mode in ("RGBA", "P"):
        image = image.convert("RGB")
    image.save(buffer, format=format, quality=quality)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    mime = "image/jpeg" if format.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{encoded}"


def base64_to_pil(base64_str: str) -> Image.Image:
    """Convert base64 string (with or without data URI header) to PIL Image."""
    if "," in base64_str:
        base64_str = base64_str.split(",", 1)[1]
    image_bytes = base64.b64decode(base64_str)
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def cv2_to_base64(cv_img: np.ndarray, format: str = ".jpg", quality: int = 88) -> str:
    """Convert OpenCV BGR image to base64."""
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if format == ".jpg" else []
    success, buffer = cv2.imencode(format, cv_img, encode_param)
    if not success:
        raise ValueError("Failed to encode cv2 image")
    encoded = base64.b64encode(buffer).decode("utf-8")
    mime = "image/jpeg" if format == ".jpg" else "image/png"
    return f"data:{mime};base64,{encoded}"


def apply_gradcam_overlay(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET
) -> Image.Image:
    """Blend a 2D float heatmap [0.0 - 1.0] onto a PIL image with alpha transparency."""
    img_cv = np.array(image.convert("RGB"))
    h, w = img_cv.shape[:2]

    # Resize heatmap to match original image dimensions
    resized_hm = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    resized_hm = np.clip(resized_hm, 0.0, 1.0)
    heatmap_uint8 = np.uint8(255 * resized_hm)

    # Apply colormap (BGR output from OpenCV)
    heatmap_colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored_rgb = cv2.cvtColor(heatmap_colored_bgr, cv2.COLOR_BGR2RGB)

    # Blend
    blended = cv2.addWeighted(img_cv, 1.0 - alpha, heatmap_colored_rgb, alpha, 0)
    return Image.fromarray(blended)


def draw_bounding_boxes(
    image: Image.Image,
    detections: List[Dict[str, Any]],
    thickness: int = 3
) -> Image.Image:
    """
    Draw sleek bounding boxes, part badges, and severity indicators onto image.
    detection dict expected: {
        'part': str,
        'damage_type': str,
        'severity': 'minor' | 'moderate' | 'severe',
        'confidence': float,
        'box': [ymin, xmin, ymax, xmax]  # normalized [0, 1]
    }
    """
    img_copy = image.copy().convert("RGB")
    draw = ImageDraw.Draw(img_copy)
    w, h = img_copy.size

    color_map = {
        "minor": (46, 204, 113),       # Emerald Green
        "moderate": (243, 156, 18),    # Amber Orange
        "severe": (231, 76, 60),       # Crimson Red
    }

    try:
        font = ImageFont.truetype("arial.ttf", 15)
        small_font = ImageFont.truetype("arial.ttf", 12)
    except IOError:
        font = ImageFont.load_default()
        small_font = font

    for det in detections:
        sev = det.get("severity", "moderate").lower()
        color = color_map.get(sev, (52, 152, 219))
        box = det.get("box", [0, 0, 1, 1])
        ymin, xmin, ymax, xmax = box

        x1, y1 = int(xmin * w), int(ymin * h)
        x2, y2 = int(xmax * w), int(ymax * h)

        # Draw main outline rectangle
        for i in range(thickness):
            draw.rectangle([x1 - i, y1 - i, x2 + i, y2 + i], outline=color)

        # Draw corner accents for high-tech HUD aesthetic
        corner_len = min(20, (x2 - x1) // 4, (y2 - y1) // 4)
        c_thick = thickness + 2
        # Top-left
        draw.line([(x1, y1), (x1 + corner_len, y1)], fill=(255, 255, 255), width=c_thick)
        draw.line([(x1, y1), (x1, y1 + corner_len)], fill=(255, 255, 255), width=c_thick)
        # Top-right
        draw.line([(x2, y1), (x2 - corner_len, y1)], fill=(255, 255, 255), width=c_thick)
        draw.line([(x2, y1), (x2, y1 + corner_len)], fill=(255, 255, 255), width=c_thick)
        # Bottom-left
        draw.line([(x1, y2), (x1 + corner_len, y2)], fill=(255, 255, 255), width=c_thick)
        draw.line([(x1, y2), (x1, y2 - corner_len)], fill=(255, 255, 255), width=c_thick)
        # Bottom-right
        draw.line([(x2, y2), (x2 - corner_len, y2)], fill=(255, 255, 255), width=c_thick)
        draw.line([(x2, y2), (x2, y2 - corner_len)], fill=(255, 255, 255), width=c_thick)

        # Badge labels
        part = det.get("part", "Vehicle Part")
        damage = det.get("damage_type", "Damage")
        conf = det.get("confidence", 0.95)
        text_top = f"{part} • {sev.upper()}"
        text_bottom = f"{damage} ({int(conf * 100)}%)"

        # Badge box coordinates
        badge_h = 36
        badge_w = max(180, (x2 - x1))
        badge_y1 = max(0, y1 - badge_h)
        badge_y2 = badge_y1 + badge_h
        badge_x2 = min(w, x1 + badge_w)

        # Draw background banner
        draw.rectangle([x1, badge_y1, badge_x2, badge_y2], fill=(20, 24, 33))
        draw.rectangle([x1, badge_y1, x1 + 4, badge_y2], fill=color)  # colored left bar

        # Draw text
        draw.text((x1 + 8, badge_y1 + 3), text_top, fill=(255, 255, 255), font=font)
        draw.text((x1 + 8, badge_y1 + 19), text_bottom, fill=color, font=small_font)

    return img_copy


def generate_synthetic_car_image(scenario: str = "fender_bender") -> Image.Image:
    """
    Generate clean, realistic car silhouette and damage visual for demonstration/testing.
    Scenarios:
    - 'fender_bender': Front bumper + headlight dent & scratches
    - 't_bone_severe': Deep side door deformation & pillar damage
    - 'rear_collision': Rear bumper buckle & broken tail light
    - 'windshield_crack': Front glass bullseye spider crack
    - 'minor_scrape': Driver side mirror & door paint scrape
    """
    width, height = 800, 500
    img = Image.new("RGB", (width, height), (35, 42, 54))
    draw = ImageDraw.Draw(img)

    # Draw asphalt ground with horizon
    draw.rectangle([0, 360, width, height], fill=(25, 28, 36))
    for i in range(0, width, 60):
        draw.line([(i, 450), (i + 30, 450)], fill=(70, 75, 88), width=3)

    car_body_color = (68, 108, 179)  # Slate metallic blue
    glass_color = (130, 165, 195)
    wheel_color = (20, 20, 20)
    rim_color = (180, 180, 190)

    # Car body contour (Sedan silhouette)
    body_poly = [
        (120, 370),  # front bottom
        (110, 340),  # front bumper
        (130, 310),  # front headlight level
        (220, 270),  # hood up
        (310, 200),  # windshield base to roof
        (540, 200),  # roof
        (640, 260),  # rear window slope
        (710, 280),  # trunk lid
        (720, 330),  # rear bumper
        (700, 370),  # rear bottom
        (610, 370),  # rear wheel right
        (570, 330),  # rear wheel arch top
        (530, 370),  # rear wheel left
        (290, 370),  # front wheel right
        (250, 330),  # front wheel arch top
        (210, 370),  # front wheel left
    ]
    draw.polygon(body_poly, fill=car_body_color, outline=(40, 70, 120))

    # Windows
    win_front = [(325, 210), (420, 210), (420, 265), (250, 265)]
    win_rear = [(435, 210), (530, 210), (625, 265), (435, 265)]
    draw.polygon(win_front, fill=glass_color, outline=(45, 55, 72))
    draw.polygon(win_rear, fill=glass_color, outline=(45, 55, 72))

    # Wheels
    draw.ellipse([215, 335, 285, 405], fill=wheel_color, outline=(50, 50, 50), width=4)
    draw.ellipse([235, 355, 265, 385], fill=rim_color)
    draw.ellipse([535, 335, 605, 405], fill=wheel_color, outline=(50, 50, 50), width=4)
    draw.ellipse([555, 355, 585, 385], fill=rim_color)

    # Headlight & Taillight
    draw.polygon([(115, 315), (135, 310), (135, 330), (112, 325)], fill=(245, 245, 220))  # Headlight
    draw.polygon([(705, 310), (718, 310), (715, 330), (700, 325)], fill=(220, 30, 30))   # Taillight

    # Door outline
    draw.line([(425, 210), (425, 368)], fill=(35, 55, 95), width=2)
    draw.line([(280, 270), (280, 368)], fill=(35, 55, 95), width=2)
    draw.rectangle([385, 275, 410, 280], fill=(30, 30, 30))  # Door handle
    draw.rectangle([505, 275, 530, 280], fill=(30, 30, 30))

    # Draw specific damage overlay according to scenario
    if scenario == "fender_bender":
        # Front bumper dent and scratches
        dent_poly = [(110, 330), (125, 325), (135, 345), (120, 360), (105, 345)]
        draw.polygon(dent_poly, fill=(35, 40, 50), outline=(20, 20, 20))
        # Deep scratches
        for dy in range(5):
            draw.line([(108 + dy * 3, 320 + dy * 4), (145 + dy * 2, 355 + dy * 2)], fill=(220, 220, 230), width=2)
            draw.line([(115 + dy * 4, 335 + dy * 2), (150 + dy * 2, 350 + dy * 4)], fill=(40, 40, 40), width=1)

    elif scenario == "t_bone_severe":
        # Heavy door crumple
        crumple = [(360, 265), (460, 270), (450, 350), (350, 345)]
        draw.polygon(crumple, fill=(25, 30, 40), outline=(15, 20, 25))
        # Metal tearing lines
        for ox in range(0, 90, 15):
            draw.line([(365 + ox, 270), (355 + ox + 10, 345)], fill=(180, 180, 195), width=3)
            draw.line([(370 + ox, 290), (360 + ox + 15, 330)], fill=(20, 20, 20), width=2)

    elif scenario == "rear_collision":
        # Rear bumper smash
        rear_smash = [(695, 310), (722, 312), (715, 365), (680, 360)]
        draw.polygon(rear_smash, fill=(30, 35, 42), outline=(15, 15, 20))
        # Cracks in taillight
        draw.line([(705, 315), (718, 325)], fill=(255, 255, 255), width=2)
        draw.line([(710, 310), (712, 330)], fill=(255, 255, 255), width=2)

    elif scenario == "windshield_crack":
        # Spider web crack on windshield
        cx, cy = 350, 240
        draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=(240, 245, 255), outline=(180, 190, 210))
        for angle in range(0, 360, 30):
            rad = math.radians(angle)
            r = 35 + (angle % 20)
            ex = int(cx + r * math.cos(rad))
            ey = int(cy + r * math.sin(rad))
            draw.line([(cx, cy), (ex, ey)], fill=(255, 255, 255), width=2)

    elif scenario == "minor_scrape":
        # Scrape along passenger door
        for sy in range(0, 25, 5):
            draw.line([(320, 300 + sy), (410, 305 + sy)], fill=(225, 225, 235), width=2)
            draw.line([(330, 302 + sy), (405, 307 + sy)], fill=(50, 50, 60), width=1)

    return img


def get_real_car_image(scenario: str = "fender_bender") -> Image.Image:
    """
    Retrieve authentic real-world photograph of the vehicle for the 'Original Photo' tab.
    Falls back gracefully to synthetic silhouette if file is missing.
    """
    alias_map = {
        "fender_bender": "fender_bender.jpg",
        "rear_collision": "rear_collision.jpg",
        "t_bone_severe": "t_bone_severe.jpg",
        "minor_scrape": "minor_scrape.jpg",
        "windshield_crack": "windshield_crack.jpg",
        "truck_collision": "truck_collision.jpg",
    }
    
    filename = alias_map.get(scenario, f"{scenario}.jpg")
    possible_paths = [
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "real_cars", filename)),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "real_cars", filename)),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "data", "real_cars", filename)),
    ]
    
    for p in possible_paths:
        if os.path.exists(p):
            try:
                return Image.open(p).convert("RGB")
            except Exception:
                pass

    # Check Kaggle whole cars if available
    kaggle_whole_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "kaggle_car_damage", "training", "01-whole"))
    if os.path.exists(kaggle_whole_dir):
        files = [f for f in os.listdir(kaggle_whole_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if files:
            try:
                return Image.open(os.path.join(kaggle_whole_dir, files[0])).convert("RGB")
            except Exception:
                pass

    # Fallback to car generator
    return generate_synthetic_car_image(scenario)

