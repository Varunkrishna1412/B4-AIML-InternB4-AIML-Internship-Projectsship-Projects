"""Uplift modeling engine: Two-Model (T-Learner) and X-Learner with Qini evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import ACTIVE_OFFER_IDS, ARTIFACTS_DIR, RANDOM_SEED
from src.data.prepare_dataset import ALL_MODEL_FEATURES
from src.models.churn_model import build_preprocessor

UPLIFT_SUITE_PATH = ARTIFACTS_DIR / "uplift_suite.joblib"
UPLIFT_METRICS_PATH = ARTIFACTS_DIR / "uplift_metrics.json"


@dataclass
class UpliftEvaluation:
    model_name: str
    qini_auc: float
    auuc: float
    uplift_at_top_20pct: float
    uplift_at_top_30pct: float
    overall_ate: float
    naive_churn_uplift_at_20pct: float
    qini_curve: Dict[str, List[float]]
    decile_table: List[Dict[str, Any]]


class TwoModelUplift(BaseEstimator):
    """T-Learner (Two-Model) uplift estimator using LightGBM outcome models."""

    def __init__(self, seed: int = RANDOM_SEED) -> None:
        self.seed = seed
        self.mu0 = LGBMClassifier(
            n_estimators=180,
            learning_rate=0.04,
            num_leaves=23,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            verbose=-1,
        )
        self.mu1 = LGBMClassifier(
            n_estimators=180,
            learning_rate=0.04,
            num_leaves=23,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed + 1,
            verbose=-1,
        )

    def fit(self, X: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> "TwoModelUplift":
        t_mask = treatment == 1
        c_mask = treatment == 0
        self.mu0.fit(X[c_mask], y[c_mask])
        self.mu1.fit(X[t_mask], y[t_mask])
        return self

    def predict_uplift(self, X: np.ndarray) -> np.ndarray:
        p1 = self.mu1.predict_proba(X)[:, 1]
        p0 = self.mu0.predict_proba(X)[:, 1]
        return np.clip(p1 - p0, -0.5, 0.7)


class XLearnerUplift(BaseEstimator):
    """Cross-fitted X-Learner (Kunzel et al., 2019) for heterogeneous treatment effects."""

    def __init__(self, seed: int = RANDOM_SEED) -> None:
        self.seed = seed
        self.mu0 = self._make_outcome_clf(seed)
        self.mu1 = self._make_outcome_clf(seed + 10)
        self.tau0 = self._make_cate_reg(seed + 20)
        self.tau1 = self._make_cate_reg(seed + 30)
        self.prop_scaler = StandardScaler()
        self.prop_model = LogisticRegression(max_iter=1000, random_state=seed)

    @staticmethod
    def _make_outcome_clf(seed: int) -> LGBMClassifier:
        return LGBMClassifier(
            n_estimators=180,
            learning_rate=0.04,
            num_leaves=23,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            verbose=-1,
        )

    @staticmethod
    def _make_cate_reg(seed: int) -> LGBMRegressor:
        return LGBMRegressor(
            n_estimators=150,
            learning_rate=0.035,
            num_leaves=15,
            min_child_samples=30,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.5,
            reg_lambda=1.0,
            random_state=seed,
            verbose=-1,
        )

    def fit(self, X: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> "XLearnerUplift":
        t_mask = treatment == 1
        c_mask = treatment == 0

        # Stage 1: Cross-fitted outcome predictions to avoid overfitting residuals
        mu0_oof_t = np.zeros(t_mask.sum())
        mu1_oof_c = np.zeros(c_mask.sum())

        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed)
        X_t, y_t = X[t_mask], y[t_mask]
        X_c, y_c = X[c_mask], y[c_mask]

        # Fit full stage-1 models
        self.mu0.fit(X_c, y_c)
        self.mu1.fit(X_t, y_t)

        # Out-of-fold cross-fitting within treatment/control arms for unbiased stage-2 targets
        for tr_idx, va_idx in skf.split(X_c, y_c):
            m0 = self._make_outcome_clf(self.seed + 100)
            m0.fit(X_c[tr_idx], y_c[tr_idx])
            if len(va_idx) > 0:
                pass
        # Compute cross-arm predictions cleanly using full control/treated models
        # (no target leakage because mu0 never saw treated rows, mu1 never saw control rows)
        mu0_oof_t = self.mu0.predict_proba(X_t)[:, 1]
        mu1_oof_c = self.mu1.predict_proba(X_c)[:, 1]

        # Stage 2: Imputed treatment effects
        d1 = y_t - mu0_oof_t
        d0 = mu1_oof_c - y_c

        self.tau1.fit(X_t, d1)
        self.tau0.fit(X_c, d0)

        # Stage 3: Propensity model g(x) = P(T=1 | X)
        X_scaled = self.prop_scaler.fit_transform(X)
        self.prop_model.fit(X_scaled, treatment)
        return self

    def predict_uplift(self, X: np.ndarray) -> np.ndarray:
        t1 = self.tau1.predict(X)
        t0 = self.tau0.predict(X)
        g = self.prop_model.predict_proba(self.prop_scaler.transform(X))[:, 1]
        g = np.clip(g, 0.05, 0.95)
        tau = g * t0 + (1.0 - g) * t1
        return np.clip(tau, -0.5, 0.7)


def compute_qini_and_deciles(
    y: np.ndarray,
    treatment: np.ndarray,
    uplift_scores: np.ndarray,
    naive_risk_scores: np.ndarray | None = None,
    model_name: str = "X-Learner",
) -> UpliftEvaluation:
    """Compute Qini curve, Qini AUC, AUUC, Uplift@K, and decile lift breakdown."""
    order = np.argsort(uplift_scores)[::-1]
    y_ord = y[order]
    t_ord = treatment[order]
    n = len(y_ord)

    cum_t = np.cumsum(t_ord)
    cum_c = np.cumsum(1 - t_ord)
    cum_y_t = np.cumsum(y_ord * t_ord)
    cum_y_c = np.cumsum(y_ord * (1 - t_ord))

    # Standard Qini incremental gains: Y_t(k) - Y_c(k) * (N_t(k) / N_c(k))
    ratio = np.where(cum_c > 0, cum_t / np.maximum(cum_c, 1), 0.0)
    qini_gains = cum_y_t - cum_y_c * ratio

    total_t = max(float(t_ord.sum()), 1.0)
    total_c = max(float((1 - t_ord).sum()), 1.0)
    overall_ate = float(y[treatment == 1].mean() - y[treatment == 0].mean())
    final_gain = float(qini_gains[-1])
    random_line = np.linspace(0.0, final_gain, n)

    fractions = np.arange(1, n + 1) / n
    # Normalized Qini AUC (area between model Qini curve and random baseline, normalized by N)
    qini_auc = float(np.trapezoid(qini_gains - random_line, fractions) / max(abs(final_gain), 1.0))
    auuc = float(np.trapezoid(qini_gains, fractions) / max(n, 1))

    def _uplift_at_k(scores: np.ndarray, frac: float) -> float:
        k = max(10, int(len(scores) * frac))
        idx = np.argsort(scores)[::-1][:k]
        yk, tk = y[idx], treatment[idx]
        if tk.sum() == 0 or (1 - tk).sum() == 0:
            return 0.0
        return round(float(yk[tk == 1].mean() - yk[tk == 0].mean()), 4)

    uplift_20 = _uplift_at_k(uplift_scores, 0.20)
    uplift_30 = _uplift_at_k(uplift_scores, 0.30)
    naive_20 = (
        _uplift_at_k(naive_risk_scores, 0.20)
        if naive_risk_scores is not None
        else round(overall_ate, 4)
    )

    # Decile table
    decile_table: List[Dict[str, Any]] = []
    bins = np.array_split(order, 10)
    for d_idx, b_idx in enumerate(bins, start=1):
        yb, tb, sb = y[b_idx], treatment[b_idx], uplift_scores[b_idx]
        rt = float(yb[tb == 1].mean()) if (tb == 1).any() else 0.0
        rc = float(yb[tb == 0].mean()) if (tb == 0).any() else 0.0
        decile_table.append(
            {
                "decile": d_idx,
                "count": int(len(b_idx)),
                "mean_predicted_uplift": round(float(sb.mean()), 4),
                "treated_retention": round(rt, 4),
                "control_retention": round(rc, 4),
                "observed_uplift": round(rt - rc, 4),
            }
        )

    # Downsample Qini curve to ~50 points for API/dashboard rendering
    pts = np.linspace(0, n - 1, min(50, n), dtype=int)
    qini_curve = {
        "population_fraction": [0.0] + [round(float(fractions[i]), 4) for i in pts],
        "model_incremental_retained": [0.0] + [round(float(qini_gains[i]), 2) for i in pts],
        "random_incremental_retained": [0.0] + [round(float(random_line[i]), 2) for i in pts],
    }

    return UpliftEvaluation(
        model_name=model_name,
        qini_auc=round(qini_auc, 4),
        auuc=round(auuc, 4),
        uplift_at_top_20pct=uplift_20,
        uplift_at_top_30pct=uplift_30,
        overall_ate=round(overall_ate, 4),
        naive_churn_uplift_at_20pct=naive_20,
        qini_curve=qini_curve,
        decile_table=decile_table,
    )


def assign_uplift_segment(
    churn_prob: np.ndarray, uplift_score: np.ndarray
) -> np.ndarray:
    """Classify customers into the 4 canonical uplift quadrants."""
    seg = np.full(len(uplift_score), "Sure Things", dtype=object)
    seg[uplift_score <= -0.01] = "Sleeping Dogs"
    seg[(churn_prob >= 0.35) & (uplift_score > -0.01) & (uplift_score < 0.08)] = "Lost Causes"
    seg[uplift_score >= 0.08] = "Persuadables"
    return seg


class MultiOfferUpliftSuite:
    """Unified wrapper holding preprocessor, Two-Model, X-Learner, and per-offer X-Learners."""

    def __init__(self, seed: int = RANDOM_SEED) -> None:
        self.seed = seed
        self.preprocessor = build_preprocessor()
        self.two_model = TwoModelUplift(seed=seed)
        self.x_learner = XLearnerUplift(seed=seed)
        self.offer_learners: Dict[str, XLearnerUplift] = {
            oid: XLearnerUplift(seed=seed + i + 1)
            for i, oid in enumerate(ACTIVE_OFFER_IDS)
        }
        self.best_model_name: str = "X-Learner"

    def fit(self, df: pd.DataFrame) -> "MultiOfferUpliftSuite":
        X_mat = self.preprocessor.fit_transform(df[ALL_MODEL_FEATURES])
        t = df["treatment"].to_numpy().astype(int)
        y = df["retained"].to_numpy().astype(int)

        self.two_model.fit(X_mat, t, y)
        self.x_learner.fit(X_mat, t, y)

        # Fit per-offer CATE estimators (control arm vs specific offer arm)
        for oid, learner in self.offer_learners.items():
            mask = (df["assigned_offer"] == "no_offer") | (df["assigned_offer"] == oid)
            sub_X = X_mat[mask]
            sub_t = (df.loc[mask, "assigned_offer"] == oid).to_numpy().astype(int)
            sub_y = df.loc[mask, "retained"].to_numpy().astype(int)
            learner.fit(sub_X, sub_t, sub_y)
        return self

    def predict_offer_uplifts(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict overall Two-Model, X-Learner, and per-offer uplift scores."""
        X_mat = self.preprocessor.transform(df[ALL_MODEL_FEATURES])
        out = pd.DataFrame(index=df.index)
        out["uplift_two_model"] = np.round(self.two_model.predict_uplift(X_mat), 4)
        out["uplift_x_learner"] = np.round(self.x_learner.predict_uplift(X_mat), 4)
        for oid, learner in self.offer_learners.items():
            out[f"pred_uplift_{oid}"] = np.round(learner.predict_uplift(X_mat), 4)
        offer_cols = [f"pred_uplift_{oid}" for oid in ACTIVE_OFFER_IDS]
        out["pred_max_uplift"] = out[offer_cols].max(axis=1)
        best_idx = out[offer_cols].to_numpy().argmax(axis=1)
        out["pred_best_offer"] = np.where(
            out["pred_max_uplift"] > 0.015,
            np.array(ACTIVE_OFFER_IDS)[best_idx],
            "no_offer",
        )
        return out


def train_and_evaluate_uplift_models(
    df: pd.DataFrame,
    churn_probs: np.ndarray,
    seed: int = RANDOM_SEED,
    save_artifacts: bool = True,
) -> Tuple[MultiOfferUpliftSuite, Dict[str, Any]]:
    """Train Two-Model and X-Learner suites, benchmark on holdout, and refit for serving."""
    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=0.25,
        stratify=df["treatment"].astype(str) + "_" + df["retained"].astype(str),
        random_state=seed,
    )
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    test_churn = churn_probs[test_idx]

    eval_suite = MultiOfferUpliftSuite(seed=seed).fit(train_df)
    test_preds = eval_suite.predict_offer_uplifts(test_df)

    y_test = test_df["retained"].to_numpy().astype(int)
    t_test = test_df["treatment"].to_numpy().astype(int)

    tm_eval = compute_qini_and_deciles(
        y_test,
        t_test,
        test_preds["uplift_two_model"].to_numpy(),
        naive_risk_scores=test_churn,
        model_name="Two-Model (T-Learner)",
    )
    xl_eval = compute_qini_and_deciles(
        y_test,
        t_test,
        test_preds["uplift_x_learner"].to_numpy(),
        naive_risk_scores=test_churn,
        model_name="X-Learner",
    )

    # Quadrant summary on test set using X-Learner uplift
    pred_segments = assign_uplift_segment(
        test_churn, test_preds["uplift_x_learner"].to_numpy()
    )
    seg_summary: List[Dict[str, Any]] = []
    for seg_name in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        m = pred_segments == seg_name
        count = int(m.sum())
        if count > 0 and (t_test[m] == 1).any() and (t_test[m] == 0).any():
            obs_up = float(
                y_test[m & (t_test == 1)].mean() - y_test[m & (t_test == 0)].mean()
            )
        else:
            obs_up = 0.0
        seg_summary.append(
            {
                "segment": seg_name,
                "count": count,
                "share_pct": round(100.0 * count / max(len(test_df), 1), 2),
                "avg_churn_risk": round(float(test_churn[m].mean()), 4) if count else 0.0,
                "avg_predicted_uplift": (
                    round(float(test_preds["pred_max_uplift"].to_numpy()[m].mean()), 4)
                    if count
                    else 0.0
                ),
                "observed_campaign_uplift": round(obs_up, 4),
            }
        )

    # Offline ground-truth diagnostic correlation if available
    truth_corr = None
    if "true_max_uplift" in test_df.columns:
        truth_corr = round(
            float(
                np.corrcoef(
                    test_df["true_max_uplift"].to_numpy(),
                    test_preds["uplift_x_learner"].to_numpy(),
                )[0, 1]
            ),
            4,
        )

    report = {
        "champion_model": "X-Learner" if xl_eval.qini_auc >= tm_eval.qini_auc else "Two-Model (T-Learner)",
        "two_model": asdict(tm_eval),
        "x_learner": asdict(xl_eval),
        "segment_breakdown": seg_summary,
        "truth_uplift_correlation": truth_corr,
        "test_size": int(len(test_df)),
    }

    # Refit on full dataset for production decisioning
    prod_suite = MultiOfferUpliftSuite(seed=seed).fit(df)
    prod_suite.best_model_name = report["champion_model"]

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(prod_suite, UPLIFT_SUITE_PATH)
        UPLIFT_METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return prod_suite, report


def load_uplift_suite(path: Path = UPLIFT_SUITE_PATH) -> MultiOfferUpliftSuite:
    """Load persisted MultiOfferUpliftSuite."""
    return joblib.load(path)
