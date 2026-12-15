"""A/B testing framework to simulate retention campaigns and measure incremental revenue."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from src.config import DEFAULT_CAMPAIGN_BUDGET, OFFER_CATALOG, RANDOM_SEED
from src.optimization.offer_optimizer import optimize_offers


@dataclass
class PowerAnalysisResult:
    baseline_retention_rate: float
    mde_percentage_points: float
    alpha: float
    power: float
    required_sample_per_arm: int
    total_required_sample: int
    available_sample_per_arm: int
    is_adequately_powered: bool


@dataclass
class ABExperimentResult:
    experiment_id: str
    experiment_name: str
    strategy: str
    created_at: str
    sample_size_total: int
    treatment_size: int
    control_size: int
    budget_limit: float
    campaign_cost: float
    treatment_retention_rate: float
    control_retention_rate: float
    incremental_retention_lift: float
    retention_lift_ci_low: float
    retention_lift_ci_high: float
    p_value_retention: float
    is_significant: bool
    incremental_customers_saved: float
    treatment_gross_revenue: float
    control_gross_revenue: float
    incremental_revenue: float
    net_incremental_profit: float
    roi_pct: float
    p_value_net_revenue: float
    power_analysis: PowerAnalysisResult
    balance_checks: List[Dict[str, Any]]
    segment_results: List[Dict[str, Any]]


def compute_sample_size_power(
    baseline_rate: float,
    mde: float = 0.025,
    alpha: float = 0.05,
    power: float = 0.80,
    available_per_arm: int = 1000,
) -> PowerAnalysisResult:
    """Compute two-arm sample size per arm for detecting MDE in retention rate."""
    p1 = float(np.clip(baseline_rate, 0.05, 0.95))
    p2 = float(np.clip(p1 + mde, 0.05, 0.99))
    p_bar = 0.5 * (p1 + p2)

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))

    num = (
        z_alpha * np.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * np.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    n_per_arm = int(np.ceil(num / max((p2 - p1) ** 2, 1e-8)))

    return PowerAnalysisResult(
        baseline_retention_rate=round(p1, 4),
        mde_percentage_points=round(mde * 100.0, 2),
        alpha=alpha,
        power=power,
        required_sample_per_arm=n_per_arm,
        total_required_sample=2 * n_per_arm,
        available_sample_per_arm=int(available_per_arm),
        is_adequately_powered=bool(available_per_arm >= n_per_arm),
    )


def _stratified_split(
    df: pd.DataFrame, treatment_fraction: float, seed: int
) -> np.ndarray:
    """Assign treatment=1 / control=0 stratified by uplift segment."""
    rng = np.random.default_rng(seed)
    strata = (
        df["uplift_segment"]
        if "uplift_segment" in df.columns
        else df["Contract"]
    )
    is_treat = np.zeros(len(df), dtype=int)
    for _, idx in df.groupby(strata).groups.items():
        idx_arr = np.array(list(idx))
        rng.shuffle(idx_arr)
        k = int(round(len(idx_arr) * treatment_fraction))
        is_treat[idx_arr[:k]] = 1
    return is_treat


def _compute_balance_checks(
    df: pd.DataFrame, is_treat: np.ndarray
) -> List[Dict[str, Any]]:
    """Evaluate covariate Standardized Mean Differences (SMD) between arms."""
    covariates = ["tenure", "MonthlyCharges", "churn_prob", "nps_score", "estimated_ltv_12m"]
    checks: List[Dict[str, Any]] = []
    t_mask = is_treat == 1
    c_mask = is_treat == 0

    for col in covariates:
        if col not in df.columns:
            continue
        vt = df.loc[t_mask, col].to_numpy(dtype=float)
        vc = df.loc[c_mask, col].to_numpy(dtype=float)
        pooled_sd = np.sqrt(0.5 * (np.var(vt, ddof=1) + np.var(vc, ddof=1)))
        smd = float((vt.mean() - vc.mean()) / max(pooled_sd, 1e-8))
        checks.append(
            {
                "covariate": col,
                "treatment_mean": round(float(vt.mean()), 3),
                "control_mean": round(float(vc.mean()), 3),
                "smd": round(smd, 4),
                "balanced": bool(abs(smd) < 0.10),
            }
        )
    return checks


def _assign_treatment_offers(
    treat_df: pd.DataFrame,
    strategy: str,
    budget: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select offers for the Treatment arm under the requested decisioning strategy."""
    n = len(treat_df)
    offers = np.full(n, "no_offer", dtype=object)
    costs = np.zeros(n, dtype=float)

    if strategy == "uplift_optimized":
        alloc_df, _ = optimize_offers(
            treat_df.reset_index(drop=True),
            budget=budget,
            min_uplift=0.02,
            include_frontier=False,
        )
        offers = alloc_df["recommended_offer"].to_numpy()
        costs = alloc_df["offer_cost"].to_numpy(dtype=float)
    elif strategy == "naive_churn":
        spec = OFFER_CATALOG["discount_25"]
        order = np.argsort(treat_df["churn_prob"].to_numpy())[::-1]
        spent = 0.0
        for pos in order:
            c = spec.expected_cost(float(treat_df.iloc[pos]["MonthlyCharges"]))
            if spent + c <= budget:
                offers[pos] = "discount_25"
                costs[pos] = c
                spent += c
    elif strategy == "random_discount":
        rng = np.random.default_rng(seed + 7)
        spec = OFFER_CATALOG["discount_15"]
        order = np.arange(n)
        rng.shuffle(order)
        spent = 0.0
        for pos in order:
            c = spec.expected_cost(float(treat_df.iloc[pos]["MonthlyCharges"]))
            if spent + c <= budget:
                offers[pos] = "discount_15"
                costs[pos] = c
                spent += c
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return offers, costs


def simulate_ab_experiment(
    df: pd.DataFrame,
    experiment_name: str = "Q4 Retention Uplift Campaign",
    strategy: str = "uplift_optimized",
    budget: float = DEFAULT_CAMPAIGN_BUDGET,
    treatment_fraction: float = 0.50,
    sample_size: int | None = None,
    mde: float = 0.025,
    seed: int = RANDOM_SEED,
) -> ABExperimentResult:
    """Simulate a randomized A/B campaign and compute incremental revenue & ROI."""
    rng = np.random.default_rng(seed)

    work_df = df.copy()
    if sample_size is not None and 200 <= sample_size < len(work_df):
        work_df = work_df.sample(n=sample_size, random_state=seed).reset_index(drop=True)
    else:
        work_df = work_df.reset_index(drop=True)

    is_treat = _stratified_split(work_df, treatment_fraction=treatment_fraction, seed=seed)
    t_mask = is_treat == 1
    c_mask = is_treat == 0

    # Treatment arm budget applies to treatment population
    treat_sub = work_df.loc[t_mask].reset_index(drop=True)
    treat_offers, treat_costs = _assign_treatment_offers(
        treat_sub, strategy=strategy, budget=budget, seed=seed
    )

    assigned_offer = np.full(len(work_df), "no_offer", dtype=object)
    offer_cost = np.zeros(len(work_df), dtype=float)
    assigned_offer[t_mask] = treat_offers
    offer_cost[t_mask] = treat_costs

    # Counterfactual outcome simulation grounded in customer behavioral model
    if "true_p_retain_control" in work_df.columns:
        p_retain_0 = work_df["true_p_retain_control"].to_numpy(dtype=float)
    else:
        p_retain_0 = 1.0 - work_df["churn_prob"].to_numpy(dtype=float)

    realized_tau = np.zeros(len(work_df), dtype=float)
    for oid in set(assigned_offer):
        if oid == "no_offer":
            continue
        m = assigned_offer == oid
        tau_col = f"tau_{oid}" if f"tau_{oid}" in work_df.columns else f"pred_uplift_{oid}"
        realized_tau[m] = work_df.loc[m, tau_col].to_numpy(dtype=float)

    p_retain = np.clip(p_retain_0 + realized_tau, 0.01, 0.99)
    retained = rng.binomial(1, p_retain)

    ltv = work_df["estimated_ltv_12m"].to_numpy(dtype=float)
    gross_rev = retained * ltv
    net_rev = gross_rev - offer_cost

    # Arm summaries
    n_t = int(t_mask.sum())
    n_c = int(c_mask.sum())
    r_t = float(retained[t_mask].mean())
    r_c = float(retained[c_mask].mean())
    lift = r_t - r_c

    # Two-proportion z-test & 95% Wald CI
    se_diff = float(np.sqrt(r_t * (1.0 - r_t) / max(n_t, 1) + r_c * (1.0 - r_c) / max(n_c, 1)))
    ci_low = lift - 1.96 * se_diff
    ci_high = lift + 1.96 * se_diff

    p_pooled = float(retained.mean())
    se_pooled = float(np.sqrt(p_pooled * (1.0 - p_pooled) * (1.0 / max(n_t, 1) + 1.0 / max(n_c, 1))))
    z_stat = lift / max(se_pooled, 1e-8)
    p_val_ret = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    # Scale control gross revenue to treatment arm size for apples-to-apples incremental revenue
    scale_factor = n_t / max(n_c, 1)
    t_gross_rev = float(gross_rev[t_mask].sum())
    c_gross_rev_scaled = float(gross_rev[c_mask].sum()) * scale_factor
    inc_revenue = t_gross_rev - c_gross_rev_scaled
    campaign_cost = float(offer_cost[t_mask].sum())
    net_profit = inc_revenue - campaign_cost
    roi_pct = (net_profit / campaign_cost * 100.0) if campaign_cost > 0 else 0.0

    # Welch's t-test on per-customer net revenue
    _, p_val_rev = stats.ttest_ind(
        net_rev[t_mask], net_rev[c_mask], equal_var=False
    )

    power_res = compute_sample_size_power(
        baseline_rate=r_c,
        mde=mde,
        available_per_arm=min(n_t, n_c),
    )
    balance = _compute_balance_checks(work_df, is_treat)

    # Segment-level breakdown
    seg_col = (
        work_df["uplift_segment"].to_numpy()
        if "uplift_segment" in work_df.columns
        else np.full(len(work_df), "All")
    )
    segment_results: List[Dict[str, Any]] = []
    for seg_name in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        sm = seg_col == seg_name
        if not sm.any():
            continue
        sm_t = sm & t_mask
        sm_c = sm & c_mask
        nt_s = int(sm_t.sum())
        nc_s = int(sm_c.sum())
        rt_s = float(retained[sm_t].mean()) if nt_s else 0.0
        rc_s = float(retained[sm_c].mean()) if nc_s else 0.0
        cost_s = float(offer_cost[sm_t].sum())
        rev_s = float(gross_rev[sm_t].sum()) - float(gross_rev[sm_c].sum()) * (nt_s / max(nc_s, 1))
        targeted_s = int((assigned_offer[sm_t] != "no_offer").sum())
        segment_results.append(
            {
                "segment": seg_name,
                "treatment_count": nt_s,
                "control_count": nc_s,
                "targeted_in_treatment": targeted_s,
                "treatment_retention": round(rt_s, 4),
                "control_retention": round(rc_s, 4),
                "observed_lift": round(rt_s - rc_s, 4),
                "campaign_cost": round(cost_s, 2),
                "incremental_revenue": round(rev_s, 2),
                "net_profit": round(rev_s - cost_s, 2),
            }
        )

    return ABExperimentResult(
        experiment_id=f"exp_{uuid.uuid4().hex[:10]}",
        experiment_name=experiment_name,
        strategy=strategy,
        created_at=datetime.now(timezone.utc).isoformat(),
        sample_size_total=int(len(work_df)),
        treatment_size=n_t,
        control_size=n_c,
        budget_limit=round(float(budget), 2),
        campaign_cost=round(campaign_cost, 2),
        treatment_retention_rate=round(r_t, 4),
        control_retention_rate=round(r_c, 4),
        incremental_retention_lift=round(lift, 4),
        retention_lift_ci_low=round(ci_low, 4),
        retention_lift_ci_high=round(ci_high, 4),
        p_value_retention=round(p_val_ret, 6),
        is_significant=bool(p_val_ret < 0.05),
        incremental_customers_saved=round(lift * n_t, 2),
        treatment_gross_revenue=round(t_gross_rev, 2),
        control_gross_revenue=round(c_gross_rev_scaled, 2),
        incremental_revenue=round(inc_revenue, 2),
        net_incremental_profit=round(net_profit, 2),
        roi_pct=round(roi_pct, 2),
        p_value_net_revenue=round(float(p_val_rev), 6),
        power_analysis=power_res,
        balance_checks=balance,
        segment_results=segment_results,
    )


def ab_result_to_dict(res: ABExperimentResult) -> Dict[str, Any]:
    """Serialize ABExperimentResult to dictionary."""
    return asdict(res)
