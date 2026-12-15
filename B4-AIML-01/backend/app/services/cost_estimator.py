"""
Automotive Repair Cost Estimation Engine:
- Maps detected damages and parts to industry standard Mitchell / Audatex / CCC ONE style operations.
- Calculates Part Replacements, Body Labor, Paint Labor, Materials, and ADAS Recalibrations.
- Applies vehicle class multipliers (Economy, Sedan, SUV, Luxury, Electric Vehicle).
- Computes Total Loss / Constructive Salvage threshold warnings.
"""
from __future__ import annotations

from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field


# Standard parts database with baseline OEM costs and standard repair/replace labor hours
PARTS_CATALOG = {
    "Front Bumper": {
        "part_code": "FB-01",
        "oem_price": 620.0,
        "aftermarket_price": 310.0,
        "replace_labor_hours": 2.6,
        "paint_hours": 3.4,
        "repairable": True,
        "repair_labor_minor": 1.8,
        "repair_labor_moderate": 3.5,
    },
    "Rear Bumper": {
        "part_code": "RB-01",
        "oem_price": 580.0,
        "aftermarket_price": 290.0,
        "replace_labor_hours": 2.4,
        "paint_hours": 3.2,
        "repairable": True,
        "repair_labor_minor": 1.5,
        "repair_labor_moderate": 3.2,
    },
    "Rear Bumper Cover": {
        "part_code": "RB-01",
        "oem_price": 580.0,
        "aftermarket_price": 290.0,
        "replace_labor_hours": 2.4,
        "paint_hours": 3.2,
        "repairable": True,
        "repair_labor_minor": 1.5,
        "repair_labor_moderate": 3.2,
    },
    "Headlight (Left)": {
        "part_code": "HL-01",
        "oem_price": 950.0,
        "aftermarket_price": 480.0,
        "replace_labor_hours": 1.2,
        "paint_hours": 0.0,
        "repairable": False,
    },
    "Tail Light (Right)": {
        "part_code": "TL-02",
        "oem_price": 420.0,
        "aftermarket_price": 210.0,
        "replace_labor_hours": 0.8,
        "paint_hours": 0.0,
        "repairable": False,
    },
    "Hood": {
        "part_code": "HD-01",
        "oem_price": 780.0,
        "aftermarket_price": 410.0,
        "replace_labor_hours": 3.2,
        "paint_hours": 3.8,
        "repairable": True,
        "repair_labor_minor": 2.0,
        "repair_labor_moderate": 4.2,
    },
    "Driver Front Door": {
        "part_code": "DR-FL",
        "oem_price": 1150.0,
        "aftermarket_price": 680.0,
        "replace_labor_hours": 4.8,
        "paint_hours": 4.2,
        "repairable": True,
        "repair_labor_minor": 2.2,
        "repair_labor_moderate": 5.0,
    },
    "Passenger Door": {
        "part_code": "DR-FR",
        "oem_price": 1100.0,
        "aftermarket_price": 650.0,
        "replace_labor_hours": 4.5,
        "paint_hours": 4.0,
        "repairable": True,
        "repair_labor_minor": 2.0,
        "repair_labor_moderate": 4.5,
    },
    "B-Pillar Assembly": {
        "part_code": "PL-01",
        "oem_price": 1450.0,
        "aftermarket_price": 950.0,
        "replace_labor_hours": 8.5,
        "paint_hours": 3.5,
        "repairable": False,
    },
    "Windshield Glass": {
        "part_code": "WS-01",
        "oem_price": 650.0,
        "aftermarket_price": 380.0,
        "replace_labor_hours": 2.0,
        "paint_hours": 0.0,
        "repairable": False,
    },
    "Fender (Left)": {
        "part_code": "FD-01",
        "oem_price": 440.0,
        "aftermarket_price": 230.0,
        "replace_labor_hours": 2.5,
        "paint_hours": 2.8,
        "repairable": True,
        "repair_labor_minor": 1.5,
        "repair_labor_moderate": 3.0,
    }
}


VEHICLE_CLASS_MULTIPLIERS = {
    "Sedan": {"parts": 1.0, "labor": 1.0, "adas_fee": 150.0},
    "Hatchback": {"parts": 0.95, "labor": 1.0, "adas_fee": 120.0},
    "SUV": {"parts": 1.20, "labor": 1.12, "adas_fee": 220.0},
    "Truck": {"parts": 1.25, "labor": 1.15, "adas_fee": 250.0},
    "Luxury": {"parts": 1.85, "labor": 1.45, "adas_fee": 450.0},
    "EV": {"parts": 2.10, "labor": 1.50, "adas_fee": 550.0},
}


DEFAULT_LABOR_RATES = {
    "body_rate_hourly": 72.0,       # $/hr
    "paint_rate_hourly": 72.0,      # $/hr
    "paint_materials_hourly": 44.0, # $/hr paint labor
    "mechanical_rate_hourly": 130.0,# $/hr
    "tax_rate": 0.075               # 7.5% state/local tax
}


class RepairCostEstimator:
    """Calculates granular repair line items based on damage detections and vehicle specifications."""

    def __init__(self, labor_rates: Optional[Dict[str, float]] = None):
        self.rates = {**DEFAULT_LABOR_RATES, **(labor_rates or {})}

    def estimate_repair_cost(
        self,
        detections: List[Dict[str, Any]],
        vehicle_type: str = "Sedan",
        vehicle_market_value: float = 24000.0,
        use_oem_parts: bool = True,
        apply_adas_calibration: bool = True
    ) -> Dict[str, Any]:
        """
        Generate fully itemized repair estimate sheet.
        """
        multiplier = VEHICLE_CLASS_MULTIPLIERS.get(vehicle_type, VEHICLE_CLASS_MULTIPLIERS["Sedan"])
        
        line_items = []
        total_parts_cost = 0.0
        total_body_labor_hours = 0.0
        total_paint_labor_hours = 0.0
        
        for idx, det in enumerate(detections):
            part_name = det.get("part", "Front Bumper")
            severity = det.get("severity", "moderate").lower()
            
            # Match catalog entry or default
            catalog_info = PARTS_CATALOG.get(part_name)
            if not catalog_info:
                # Fallback to closest match
                for key in PARTS_CATALOG:
                    if key.lower() in part_name.lower() or part_name.lower() in key.lower():
                        catalog_info = PARTS_CATALOG[key]
                        break
            if not catalog_info:
                catalog_info = PARTS_CATALOG["Front Bumper"]

            # Decide operation: Repair vs Replace
            is_repairable = catalog_info.get("repairable", False)
            if severity == "minor" and is_repairable:
                action = "Repair / Blend"
                part_cost = 0.0  # Metal work, no replacement shell needed
                body_hrs = catalog_info.get("repair_labor_minor", 1.5) * multiplier["labor"]
                paint_hrs = (catalog_info.get("paint_hours", 2.5) * 0.7) * multiplier["labor"]
            elif severity == "moderate" and is_repairable:
                action = "Repair & Refinish"
                part_cost = 0.0
                body_hrs = catalog_info.get("repair_labor_moderate", 3.0) * multiplier["labor"]
                paint_hrs = catalog_info.get("paint_hours", 3.0) * multiplier["labor"]
            else:
                # Severe or non-repairable -> Replace part
                action = "Replace Part"
                base_part_cost = (
                    catalog_info["oem_price"] if use_oem_parts else catalog_info["aftermarket_price"]
                )
                part_cost = base_part_cost * multiplier["parts"]
                body_hrs = catalog_info["replace_labor_hours"] * multiplier["labor"]
                paint_hrs = catalog_info.get("paint_hours", 0.0) * multiplier["labor"]

            body_labor_cost = body_hrs * self.rates["body_rate_hourly"]
            paint_labor_cost = paint_hrs * self.rates["paint_rate_hourly"]
            paint_mat_cost = paint_hrs * self.rates["paint_materials_hourly"]
            
            line_subtotal = part_cost + body_labor_cost + paint_labor_cost + paint_mat_cost
            
            total_parts_cost += part_cost
            total_body_labor_hours += body_hrs
            total_paint_labor_hours += paint_hrs

            line_items.append({
                "item_id": f"LI-{idx + 1:03d}",
                "part_name": part_name,
                "damage_type": det.get("damage_type", "Damage"),
                "severity": severity,
                "action": action,
                "part_cost": round(part_cost, 2),
                "body_labor_hours": round(body_hrs, 1),
                "paint_labor_hours": round(paint_hrs, 1),
                "body_labor_cost": round(body_labor_cost, 2),
                "paint_labor_cost": round(paint_labor_cost, 2),
                "paint_materials_cost": round(paint_mat_cost, 2),
                "line_total": round(line_subtotal, 2)
            })

        # Calculate totals
        total_body_labor_cost = total_body_labor_hours * self.rates["body_rate_hourly"]
        total_paint_labor_cost = total_paint_labor_hours * self.rates["paint_rate_hourly"]
        total_labor_cost = total_body_labor_cost + total_paint_labor_cost
        total_paint_materials = total_paint_labor_hours * self.rates["paint_materials_hourly"]

        # ADAS radar/camera recalibration fee if frontal or structural parts affected
        has_frontal = any(
            "bumper" in item["part_name"].lower() or
            "windshield" in item["part_name"].lower() or
            "pillar" in item["part_name"].lower()
            for item in line_items
        )
        adas_fee = multiplier["adas_fee"] if (apply_adas_calibration and has_frontal) else 0.0

        subtotal = total_parts_cost + total_labor_cost + total_paint_materials + adas_fee
        taxes = subtotal * self.rates["tax_rate"]
        grand_total = subtotal + taxes

        # Total loss calculation (75% industry threshold standard)
        loss_ratio = grand_total / max(1.0, vehicle_market_value)
        is_total_loss = loss_ratio >= 0.75

        return {
            "vehicle_type": vehicle_type,
            "vehicle_market_value": round(vehicle_market_value, 2),
            "line_items": line_items,
            "cost_summary": {
                "parts_total": round(total_parts_cost, 2),
                "body_labor_hours": round(total_body_labor_hours, 1),
                "body_labor_cost": round(total_body_labor_cost, 2),
                "paint_labor_hours": round(total_paint_labor_hours, 1),
                "paint_labor_cost": round(total_paint_labor_cost, 2),
                "total_labor_cost": round(total_labor_cost, 2),
                "paint_materials": round(total_paint_materials, 2),
                "adas_calibration_fee": round(adas_fee, 2),
                "subtotal": round(subtotal, 2),
                "tax_amount": round(taxes, 2),
                "grand_total": round(grand_total, 2),
            },
            "loss_assessment": {
                "loss_ratio": round(loss_ratio, 4),
                "is_total_loss": is_total_loss,
                "salvage_threshold_percent": 75.0,
                "recommendation": "Constructive Total Loss" if is_total_loss else "Approved for Repair",
            },
            "rates_applied": self.rates
        }


# Singleton instance
cost_estimator_service = RepairCostEstimator()
