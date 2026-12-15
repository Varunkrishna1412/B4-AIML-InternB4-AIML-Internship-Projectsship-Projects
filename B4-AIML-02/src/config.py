"""Central configuration for ChurnShield platform."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data_raw"
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

RAW_DATASET_PATH = DATA_RAW_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ENRICHED_DATASET_PATH = DATA_DIR / "telco_enriched.csv"
SCORED_CUSTOMERS_PATH = DATA_DIR / "scored_customers.csv"

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{(DATA_DIR / 'churnshield.db').as_posix()}",
)

RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
LTV_HORIZON_MONTHS = int(os.getenv("LTV_HORIZON_MONTHS", "12"))
DEFAULT_CAMPAIGN_BUDGET = float(os.getenv("DEFAULT_CAMPAIGN_BUDGET", "25000.0"))


@dataclass(frozen=True)
class OfferSpec:
    """Retention offer definition with cost & behavioral parameters."""

    offer_id: str
    name: str
    discount_pct: float
    fixed_cost: float
    duration_months: int
    description: str

    def expected_cost(self, monthly_charges: float) -> float:
        """Compute expected campaign cost for a customer over the offer window."""
        discount_cost = monthly_charges * self.discount_pct * self.duration_months
        return round(float(discount_cost + self.fixed_cost), 2)


OFFER_CATALOG: Dict[str, OfferSpec] = {
    "no_offer": OfferSpec(
        offer_id="no_offer",
        name="No Offer (Control)",
        discount_pct=0.0,
        fixed_cost=0.0,
        duration_months=0,
        description="Do not send a promotional retention incentive.",
    ),
    "discount_15": OfferSpec(
        offer_id="discount_15",
        name="15% Bill Discount (3 mo)",
        discount_pct=0.15,
        fixed_cost=1.5,
        duration_months=3,
        description="15% monthly bill credit for 3 months plus SMS outreach.",
    ),
    "discount_25": OfferSpec(
        offer_id="discount_25",
        name="25% Bill Discount (6 mo)",
        discount_pct=0.25,
        fixed_cost=3.5,
        duration_months=6,
        description="25% monthly bill credit for 6 months for high-value at-risk accounts.",
    ),
    "speed_upgrade": OfferSpec(
        offer_id="speed_upgrade",
        name="Free Speed & Data Upgrade",
        discount_pct=0.0,
        fixed_cost=42.0,
        duration_months=6,
        description="Complimentary bandwidth boost & 50GB data pack for 6 months.",
    ),
    "loyalty_bundle": OfferSpec(
        offer_id="loyalty_bundle",
        name="VIP Care + OTT Bundle",
        discount_pct=0.05,
        fixed_cost=24.0,
        duration_months=6,
        description="Priority tech support routing, 5% discount, and streaming add-on.",
    ),
}

ACTIVE_OFFER_IDS: List[str] = [k for k in OFFER_CATALOG if k != "no_offer"]


def ensure_directories() -> None:
    """Create data and artifact directories if missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
