"""Tests for telecom dataset cleaning, enrichment, and causal campaign simulation."""

from src.config import RAW_DATASET_PATH
from src.data.prepare_dataset import (
    ALL_MODEL_FEATURES,
    clean_raw_telco,
    enrich_telco_features,
    simulate_historical_campaign,
)


def test_clean_and_enrich_telco_dataset():
    cleaned = clean_raw_telco(RAW_DATASET_PATH)
    assert len(cleaned) == 7043
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert set(cleaned["churn"].unique()) == {0, 1}

    enriched = enrich_telco_features(cleaned.head(400), seed=42)
    for col in ALL_MODEL_FEATURES:
        assert col in enriched.columns
        assert enriched[col].isna().sum() == 0

    assert (enriched["estimated_ltv_12m"] > 0).all()
    assert (enriched["nps_score"].between(0.0, 10.0)).all()


def test_causal_campaign_simulation_has_four_segments():
    cleaned = clean_raw_telco(RAW_DATASET_PATH)
    enriched = enrich_telco_features(cleaned.head(1500), seed=42)
    camp = simulate_historical_campaign(enriched, seed=42)

    assert set(camp["treatment"].unique()) == {0, 1}
    assert set(camp["retained"].unique()) == {0, 1}
    segments = set(camp["true_segment"].unique())
    assert {"Persuadables", "Sure Things", "Lost Causes"}.issubset(segments)
