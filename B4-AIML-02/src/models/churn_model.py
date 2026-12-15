"""Gradient Boosted Trees churn prediction model evaluated with Precision-Recall AUC."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import ARTIFACTS_DIR, RANDOM_SEED
from src.data.prepare_dataset import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
)

CHURN_MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
CHURN_METRICS_PATH = ARTIFACTS_DIR / "churn_metrics.json"


@dataclass
class ChurnModelMetrics:
    model_name: str
    pr_auc: float
    cv_pr_auc: float
    roc_auc: float
    brier_score: float
    f1_at_optimal_threshold: float
    optimal_threshold: float
    precision_at_top_20pct: float
    recall_at_top_20pct: float
    baseline_churn_rate: float
    test_size: int
    pr_curve: Dict[str, List[float]]
    feature_importance: List[Dict[str, Any]]


def build_preprocessor() -> ColumnTransformer:
    """Create feature preprocessing ColumnTransformer for tabular telecom data."""
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def _precision_recall_at_k(
    y_true: np.ndarray, y_prob: np.ndarray, k_frac: float = 0.20
) -> Tuple[float, float]:
    n_top = max(1, int(len(y_true) * k_frac))
    top_idx = np.argsort(y_prob)[::-1][:n_top]
    hits = float(y_true[top_idx].sum())
    precision_k = hits / n_top
    recall_k = hits / max(float(y_true.sum()), 1.0)
    return round(precision_k, 4), round(recall_k, 4)


def _downsample_curve(
    precision: np.ndarray, recall: np.ndarray, thresholds: np.ndarray, max_points: int = 80
) -> Dict[str, List[float]]:
    if len(precision) <= max_points:
        idx = np.arange(len(precision))
    else:
        idx = np.linspace(0, len(precision) - 1, max_points, dtype=int)
    thresh_padded = np.append(thresholds, 1.0)
    return {
        "precision": [round(float(x), 4) for x in precision[idx]],
        "recall": [round(float(x), 4) for x in recall[idx]],
        "thresholds": [round(float(x), 4) for x in thresh_padded[idx]],
    }


def train_and_evaluate_churn_model(
    df: pd.DataFrame,
    target_col: str = "churn",
    seed: int = RANDOM_SEED,
    save_artifacts: bool = True,
) -> Tuple[Pipeline, ChurnModelMetrics]:
    """Train LightGBM & HistGBM churn models, select best by PR-AUC, and persist."""
    X = df[ALL_MODEL_FEATURES].copy()
    y = df[target_col].to_numpy().astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )

    candidates = {
        "LightGBM_GBDT": LGBMClassifier(
            n_estimators=260,
            learning_rate=0.045,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            verbose=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=240,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=25,
            random_state=seed,
        ),
    }

    best_name = ""
    best_pipeline: Pipeline | None = None
    best_pr_auc = -1.0
    best_cv_pr_auc = 0.0
    best_probs: np.ndarray | None = None

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        cv_probs = cross_val_predict(
            pipe, X_train, y_train, cv=skf, method="predict_proba"
        )[:, 1]
        cv_pr = float(average_precision_score(y_train, cv_probs))

        pipe.fit(X_train, y_train)
        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_pr = float(average_precision_score(y_test, test_probs))

        if test_pr > best_pr_auc:
            best_name = name
            best_pipeline = pipe
            best_pr_auc = test_pr
            best_cv_pr_auc = cv_pr
            best_probs = test_probs

    assert best_pipeline is not None and best_probs is not None

    precision, recall, thresholds = precision_recall_curve(y_test, best_probs)
    f1_scores = (2 * precision[:-1] * recall[:-1]) / np.maximum(
        precision[:-1] + recall[:-1], 1e-9
    )
    opt_idx = int(np.argmax(f1_scores)) if len(f1_scores) > 0 else 0
    opt_thresh = float(thresholds[opt_idx]) if len(thresholds) > 0 else 0.5
    opt_f1 = float(f1_scores[opt_idx]) if len(f1_scores) > 0 else 0.0

    p_at_20, r_at_20 = _precision_recall_at_k(y_test, best_probs, k_frac=0.20)

    # Extract feature importances
    pre = best_pipeline.named_steps["preprocessor"]
    clf = best_pipeline.named_steps["classifier"]
    feature_names = list(pre.get_feature_names_out())
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_.astype(float)
        importances = importances / np.maximum(importances.sum(), 1e-9)
    else:
        importances = np.zeros(len(feature_names))

    top_idx = np.argsort(importances)[::-1][:15]
    feat_imp = [
        {
            "feature": feature_names[i].replace("cat__", "").replace("num__", ""),
            "importance": round(float(importances[i]), 4),
        }
        for i in top_idx
    ]

    metrics = ChurnModelMetrics(
        model_name=best_name,
        pr_auc=round(best_pr_auc, 4),
        cv_pr_auc=round(best_cv_pr_auc, 4),
        roc_auc=round(float(roc_auc_score(y_test, best_probs)), 4),
        brier_score=round(float(brier_score_loss(y_test, best_probs)), 4),
        f1_at_optimal_threshold=round(opt_f1, 4),
        optimal_threshold=round(opt_thresh, 4),
        precision_at_top_20pct=p_at_20,
        recall_at_top_20pct=r_at_20,
        baseline_churn_rate=round(float(y_test.mean()), 4),
        test_size=int(len(y_test)),
        pr_curve=_downsample_curve(precision, recall, thresholds),
        feature_importance=feat_imp,
    )

    # Refit winning pipeline on full data for production scoring
    prod_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", candidates[best_name]),
        ]
    )
    prod_pipeline.fit(X, y)

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(prod_pipeline, CHURN_MODEL_PATH)
        CHURN_METRICS_PATH.write_text(json.dumps(asdict(metrics), indent=2), encoding="utf-8")

    return prod_pipeline, metrics


def load_churn_model(path: Path = CHURN_MODEL_PATH) -> Pipeline:
    """Load persisted churn prediction pipeline."""
    return joblib.load(path)
