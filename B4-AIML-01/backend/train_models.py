"""
Model Training & Benchmarking Script:
- Trains and evaluates XGBoost Fraud Screening Classifier
- Benchmarks Computer Vision inference and Grad-CAM generation latency
- Generates accuracy metrics, confusion matrix, and feature importances
"""
from __future__ import annotations

import os
import sys
import time
import json

# Ensure backend directory is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from app.services.fraud_screener import (
    generate_synthetic_fraud_dataset,
    FRAUD_FEATURE_COLUMNS,
    FEATURE_LABELS,
    fraud_service
)
from app.services.vision_pipeline import vision_service
from app.utils.image_processing import generate_synthetic_car_image


def train_and_benchmark_fraud_model():
    print("=" * 60)
    print("1. TRAINING XGBOOST FRAUD SCREENING MODEL")
    print("=" * 60)
    
    start_time = time.time()
    metrics = fraud_service.train_and_evaluate(n_samples=4000, save_path="backend/models/fraud_model.json")
    elapsed = time.time() - start_time
    
    print(f"Training completed in: {elapsed:.2f} seconds")
    print(f"Validation ROC-AUC:    {metrics['roc_auc'] * 100:.2f}%")
    print(f"Precision:             {metrics['precision'] * 100:.2f}%")
    print(f"Recall:                {metrics['recall'] * 100:.2f}%")
    print(f"F1 Score:              {metrics['f1_score'] * 100:.2f}%")
    print(f"Test Set Size:         {metrics['test_samples']} claims")
    print()

    # Feature Importance
    print("Feature Importance Ranking (Gain):")
    booster = fraud_service.clf.get_booster()
    scores = booster.get_score(importance_type="gain")
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    for rank, (feat, score) in enumerate(sorted_scores, 1):
        name = FEATURE_LABELS.get(feat, feat)
        print(f"  {rank:2d}. {name:<42} : {score:8.2f}")
    print()


def benchmark_vision_pipeline():
    print("=" * 60)
    print("2. BENCHMARKING COMPUTER VISION & GRAD-CAM PIPELINE")
    print("=" * 60)
    
    scenarios = ["fender_bender", "t_bone_severe", "rear_collision", "windshield_crack", "minor_scrape"]
    latencies = []

    for sc in scenarios:
        img = generate_synthetic_car_image(sc)
        
        t0 = time.time()
        result = vision_service.assess_damage(img, scenario_hint=sc)
        dur_ms = (time.time() - t0) * 1000
        latencies.append(dur_ms)
        
        sev = result["overall_severity"]
        part = result["primary_damaged_part"]
        conf = result["severity_confidence"]
        print(f"  Scenario: {sc:<18} -> {part:<16} [{sev.upper():<8}] ({conf*100:.1f}%) | Latency: {dur_ms:6.1f}ms")

    avg_latency = np.mean(latencies)
    p95_latency = np.percentile(latencies, 95)
    print("-" * 60)
    print(f"Average End-to-End Latency: {avg_latency:.2f} ms")
    print(f"95th Percentile Latency:    {p95_latency:.2f} ms")
    print(f"Throughput (CPU single-core): {1000.0 / avg_latency:.1f} claims/sec")
    print("=" * 60)


if __name__ == "__main__":
    train_and_benchmark_fraud_model()
    benchmark_vision_pipeline()
