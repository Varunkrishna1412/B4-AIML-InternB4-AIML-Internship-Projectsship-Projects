"""Tests for GBDT churn model and Two-Model / X-Learner uplift suite."""

import numpy as np

from src.config import RAW_DATASET_PATH
from src.data.prepare_dataset import (
    ALL_MODEL_FEATURES,
    clean_raw_telco,
    enrich_telco_features,
    simulate_historical_campaign,
)
from src.models.churn_model import train_and_evaluate_churn_model
from src.models.uplift_model import (
    assign_uplift_segment,
    train_and_evaluate_uplift_models,
)


def test_churn_and_uplift_models_train_and_predict():
    cleaned = clean_raw_telco(RAW_DATASET_PATH).head(1200)
    enriched = enrich_telco_features(cleaned, seed=42)
    df = simulate_historical_campaign(enriched, seed=42)

    churn_model, churn_metrics = train_and_evaluate_churn_model(
        df, seed=42, save_artifacts=False
    )
    assert churn_metrics.pr_auc > churn_metrics.baseline_churn_rate
    assert 0.5 < churn_metrics.roc_auc <= 1.0

    probs = churn_model.predict_proba(df[ALL_MODEL_FEATURES])[:, 1]
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    suite, report = train_and_evaluate_uplift_models(
        df, churn_probs=probs, seed=42, save_artifacts=False
    )
    preds = suite.predict_offer_uplifts(df.head(50))
    assert "uplift_two_model" in preds.columns
    assert "uplift_x_learner" in preds.columns
    assert "pred_max_uplift" in preds.columns
    assert len(report["x_learner"]["decile_table"]) == 10

    segs = assign_uplift_segment(probs[:50], preds["pred_max_uplift"].to_numpy())
    assert len(segs) == 50
