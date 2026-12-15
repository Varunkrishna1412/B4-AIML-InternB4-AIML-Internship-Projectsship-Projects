"""End-to-end ChurnShield pipeline: data prep, churn & uplift training, optimization, and DB seeding."""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_CAMPAIGN_BUDGET,
    RANDOM_SEED,
    SCORED_CUSTOMERS_PATH,
    ensure_directories,
)
from src.data.prepare_dataset import ALL_MODEL_FEATURES, prepare_and_save_dataset
from src.db.database import SessionLocal, init_db
from src.db.models import (
    ABExperimentRecord,
    CustomerDecisionRecord,
    OptimizationRunRecord,
)
from src.experimentation.ab_testing import ab_result_to_dict, simulate_ab_experiment
from src.models.churn_model import train_and_evaluate_churn_model
from src.models.uplift_model import (
    assign_uplift_segment,
    train_and_evaluate_uplift_models,
)
from src.optimization.offer_optimizer import (
    optimization_result_to_dict,
    optimize_offers,
)

DEFAULT_OPT_PATH = ARTIFACTS_DIR / "default_optimization.json"


def _seed_database(
    alloc_df: pd.DataFrame,
    opt_dict: Dict[str, Any],
    ab_experiments: list[Dict[str, Any]],
) -> None:
    """Persist scored customer decisions, initial optimization, and A/B experiments."""
    init_db()
    with SessionLocal() as db:
        db.query(CustomerDecisionRecord).delete()
        db.query(OptimizationRunRecord).delete()
        db.query(ABExperimentRecord).delete()

        records = [
            CustomerDecisionRecord(
                customer_id=str(row["customerID"]),
                gender=str(row["gender"]),
                senior_citizen=int(row["SeniorCitizen"]),
                tenure=int(row["tenure"]),
                contract=str(row["Contract"]),
                internet_service=str(row["InternetService"]),
                payment_method=str(row["PaymentMethod"]),
                monthly_charges=float(row["MonthlyCharges"]),
                total_charges=float(row["TotalCharges"]),
                avg_monthly_gb=float(row["avg_monthly_gb"]),
                support_tickets_90d=int(row["support_tickets_90d"]),
                unresolved_tickets=int(row["unresolved_tickets"]),
                nps_score=float(row["nps_score"]),
                estimated_ltv_12m=float(row["estimated_ltv_12m"]),
                churn_prob=float(row["churn_prob"]),
                uplift_two_model=float(row["uplift_two_model"]),
                uplift_x_learner=float(row["uplift_x_learner"]),
                pred_uplift_discount_15=float(row["pred_uplift_discount_15"]),
                pred_uplift_discount_25=float(row["pred_uplift_discount_25"]),
                pred_uplift_speed_upgrade=float(row["pred_uplift_speed_upgrade"]),
                pred_uplift_loyalty_bundle=float(row["pred_uplift_loyalty_bundle"]),
                pred_max_uplift=float(row["pred_max_uplift"]),
                uplift_segment=str(row["uplift_segment"]),
                recommended_offer=str(row["recommended_offer"]),
                recommended_offer_name=str(row["recommended_offer_name"]),
                offer_cost=float(row["offer_cost"]),
                expected_net_profit=float(row["expected_net_profit"]),
            )
            for _, row in alloc_df.iterrows()
        ]
        db.bulk_save_objects(records)

        db.add(
            OptimizationRunRecord(
                run_id=f"opt_{uuid.uuid4().hex[:10]}",
                budget_limit=float(opt_dict["budget_limit"]),
                budget_used=float(opt_dict["budget_used"]),
                customers_targeted=int(opt_dict["customers_targeted"]),
                expected_net_profit=float(opt_dict["expected_net_profit"]),
                roi_pct=float(opt_dict["roi_pct"]),
                payload_json=json.dumps(opt_dict),
            )
        )

        for exp in ab_experiments:
            db.add(
                ABExperimentRecord(
                    experiment_id=exp["experiment_id"],
                    experiment_name=exp["experiment_name"],
                    strategy=exp["strategy"],
                    created_at=exp["created_at"],
                    budget_limit=float(exp["budget_limit"]),
                    campaign_cost=float(exp["campaign_cost"]),
                    incremental_retention_lift=float(exp["incremental_retention_lift"]),
                    p_value_retention=float(exp["p_value_retention"]),
                    is_significant=bool(exp["is_significant"]),
                    incremental_revenue=float(exp["incremental_revenue"]),
                    net_incremental_profit=float(exp["net_incremental_profit"]),
                    roi_pct=float(exp["roi_pct"]),
                    payload_json=json.dumps(exp),
                )
            )
        db.commit()


def run_full_pipeline(
    budget: float = DEFAULT_CAMPAIGN_BUDGET, seed: int = RANDOM_SEED
) -> Dict[str, Any]:
    """Execute the complete ChurnShield training, optimization, and seeding pipeline."""
    ensure_directories()

    # 1. Data preparation & enrichment
    df = prepare_and_save_dataset(seed=seed)

    # 2. Churn prediction model (GBDT evaluated with PR-AUC)
    churn_model, churn_metrics = train_and_evaluate_churn_model(df, seed=seed)
    churn_probs = np.round(churn_model.predict_proba(df[ALL_MODEL_FEATURES])[:, 1], 4)
    df["churn_prob"] = churn_probs

    # 3. Uplift modeling (Two-Model & X-Learner)
    uplift_suite, uplift_report = train_and_evaluate_uplift_models(
        df, churn_probs=churn_probs, seed=seed
    )
    uplift_preds = uplift_suite.predict_offer_uplifts(df)
    for col in uplift_preds.columns:
        df[col] = uplift_preds[col]
    df["uplift_segment"] = assign_uplift_segment(
        df["churn_prob"].to_numpy(), df["uplift_x_learner"].to_numpy()
    )

    # 4. PuLP Offer Optimization
    alloc_df, opt_summary = optimize_offers(df, budget=budget, include_frontier=True)
    opt_dict = optimization_result_to_dict(opt_summary)
    DEFAULT_OPT_PATH.write_text(json.dumps(opt_dict, indent=2), encoding="utf-8")
    alloc_df.to_csv(SCORED_CUSTOMERS_PATH, index=False)

    # 5. Seed initial benchmark A/B experiments (Uplift+PuLP vs Naive Churn)
    exp_opt = ab_result_to_dict(
        simulate_ab_experiment(
            alloc_df,
            experiment_name="Baseline Benchmark: Uplift + PuLP MILP",
            strategy="uplift_optimized",
            budget=budget * 0.5,  # 50% treatment arm budget
            seed=seed,
        )
    )
    exp_naive = ab_result_to_dict(
        simulate_ab_experiment(
            alloc_df,
            experiment_name="Control Benchmark: Naive Top Churn-Risk",
            strategy="naive_churn",
            budget=budget * 0.5,
            seed=seed + 1,
        )
    )

    # 6. Persist to Database
    _seed_database(alloc_df, opt_dict, [exp_opt, exp_naive])

    return {
        "rows": int(len(alloc_df)),
        "churn_model": churn_metrics.model_name,
        "churn_pr_auc": churn_metrics.pr_auc,
        "churn_roc_auc": churn_metrics.roc_auc,
        "uplift_champion": uplift_report["champion_model"],
        "x_learner_qini_auc": uplift_report["x_learner"]["qini_auc"],
        "two_model_qini_auc": uplift_report["two_model"]["qini_auc"],
        "opt_targeted": opt_dict["customers_targeted"],
        "opt_net_profit": opt_dict["expected_net_profit"],
        "opt_roi_pct": opt_dict["roi_pct"],
        "ab_uplift_net_profit": exp_opt["net_incremental_profit"],
        "ab_naive_net_profit": exp_naive["net_incremental_profit"],
    }


if __name__ == "__main__":
    summary = run_full_pipeline()
    print("=== ChurnShield Pipeline Completed ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
