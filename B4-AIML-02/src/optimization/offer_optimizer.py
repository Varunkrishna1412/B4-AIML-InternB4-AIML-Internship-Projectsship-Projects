"""PuLP MILP optimization engine for budget-constrained retention offer assignment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pulp

from src.config import ACTIVE_OFFER_IDS, DEFAULT_CAMPAIGN_BUDGET, OFFER_CATALOG


@dataclass
class OfferAllocationSummary:
    offer_id: str
    offer_name: str
    customers_assigned: int
    total_cost: float
    expected_incremental_saves: float
    expected_incremental_revenue: float
    expected_net_profit: float
    roi_pct: float


@dataclass
class OptimizationResult:
    status: str
    budget_limit: float
    budget_used: float
    budget_utilization_pct: float
    customers_targeted: int
    total_customers: int
    expected_incremental_saves: float
    expected_incremental_revenue: float
    expected_net_profit: float
    roi_pct: float
    naive_baseline: Dict[str, Any]
    uplift_vs_naive_profit_gain: float
    offer_breakdown: List[OfferAllocationSummary]
    budget_frontier: List[Dict[str, Any]]


def _build_candidate_matrix(
    df: pd.DataFrame,
    min_uplift: float = 0.02,
    min_net_profit: float = 0.0,
) -> pd.DataFrame:
    """Create candidate (customer, offer) pairs with positive uplift and net profit."""
    rows = []
    cust_ids = df["customerID"].to_numpy()
    monthly = df["MonthlyCharges"].to_numpy()
    ltv = df["estimated_ltv_12m"].to_numpy()

    for oid in ACTIVE_OFFER_IDS:
        spec = OFFER_CATALOG[oid]
        uplift = df[f"pred_uplift_{oid}"].to_numpy()
        cost = np.round(monthly * spec.discount_pct * spec.duration_months + spec.fixed_cost, 2)
        inc_rev = np.round(uplift * ltv, 2)
        net_profit = np.round(inc_rev - cost, 2)

        mask = (uplift >= min_uplift) & (net_profit > min_net_profit)
        if not mask.any():
            continue
        idx = np.where(mask)[0]
        rows.append(
            pd.DataFrame(
                {
                    "row_idx": idx,
                    "customerID": cust_ids[idx],
                    "offer_id": oid,
                    "uplift": uplift[idx],
                    "cost": cost[idx],
                    "inc_rev": inc_rev[idx],
                    "net_profit": net_profit[idx],
                }
            )
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "row_idx",
                "customerID",
                "offer_id",
                "uplift",
                "cost",
                "inc_rev",
                "net_profit",
            ]
        )
    return pd.concat(rows, ignore_index=True)


def evaluate_naive_churn_baseline(
    df: pd.DataFrame,
    budget: float,
    default_offer_id: str = "discount_25",
) -> Dict[str, Any]:
    """Simulate traditional churn-score-only targeting under the same budget limit."""
    spec = OFFER_CATALOG[default_offer_id]
    ordered = df.sort_values("churn_prob", ascending=False).copy()

    # Use true_max_uplift if present for realistic outcome evaluation, else pred uplift
    uplift_col = (
        f"tau_{default_offer_id}"
        if f"tau_{default_offer_id}" in ordered.columns
        else f"pred_uplift_{default_offer_id}"
    )

    spent = 0.0
    targeted = 0
    inc_saves = 0.0
    inc_rev = 0.0

    for _, row in ordered.iterrows():
        c = spec.expected_cost(float(row["MonthlyCharges"]))
        if spent + c > budget:
            continue
        spent += c
        targeted += 1
        tau = float(row[uplift_col])
        inc_saves += tau
        inc_rev += tau * float(row["estimated_ltv_12m"])

    net_profit = inc_rev - spent
    roi_pct = (net_profit / spent * 100.0) if spent > 0 else 0.0
    return {
        "strategy": f"Naive Top Churn-Risk ({spec.name})",
        "customers_targeted": int(targeted),
        "budget_used": round(spent, 2),
        "expected_incremental_saves": round(inc_saves, 2),
        "expected_incremental_revenue": round(inc_rev, 2),
        "expected_net_profit": round(net_profit, 2),
        "roi_pct": round(roi_pct, 2),
    }


def optimize_offers(
    df: pd.DataFrame,
    budget: float = DEFAULT_CAMPAIGN_BUDGET,
    min_uplift: float = 0.02,
    max_offer_share: Optional[float] = None,
    include_frontier: bool = True,
) -> Tuple[pd.DataFrame, OptimizationResult]:
    """Solve MILP with PuLP to assign retention offers maximizing expected net profit."""
    candidates = _build_candidate_matrix(df, min_uplift=min_uplift, min_net_profit=0.0)

    assigned_offer = np.full(len(df), "no_offer", dtype=object)
    assigned_cost = np.zeros(len(df), dtype=float)
    assigned_uplift = np.zeros(len(df), dtype=float)
    assigned_inc_rev = np.zeros(len(df), dtype=float)
    assigned_profit = np.zeros(len(df), dtype=float)

    status_str = "Optimal"
    if len(candidates) > 0 and budget > 0:
        prob = pulp.LpProblem("ChurnShield_Offer_Optimization", pulp.LpMaximize)

        var_keys = list(range(len(candidates)))
        x = pulp.LpVariable.dicts("assign", var_keys, cat=pulp.LpBinary)

        net_profits = candidates["net_profit"].to_numpy()
        costs = candidates["cost"].to_numpy()

        # Objective: Maximize total net incremental profit (ROI maximization)
        prob += pulp.lpSum(float(net_profits[i]) * x[i] for i in var_keys)

        # Budget constraint
        prob += pulp.lpSum(float(costs[i]) * x[i] for i in var_keys) <= float(budget)

        # At most one offer per customer
        for _, grp in candidates.groupby("row_idx").groups.items():
            if len(grp) > 1:
                prob += pulp.lpSum(x[int(idx)] for idx in grp) <= 1

        # Optional operational cap per offer type
        if max_offer_share is not None and 0 < max_offer_share < 1.0:
            cap = max(1, int(len(df) * max_offer_share))
            for oid, grp in candidates.groupby("offer_id").groups.items():
                prob += pulp.lpSum(x[int(idx)] for idx in grp) <= cap

        solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=6, gapRel=0.005)
        prob.solve(solver)
        status_str = pulp.LpStatus.get(prob.status, "Unknown")

        for i in var_keys:
            val = pulp.value(x[i])
            if val is not None and val > 0.5:
                r_idx = int(candidates.at[i, "row_idx"])
                assigned_offer[r_idx] = candidates.at[i, "offer_id"]
                assigned_cost[r_idx] = float(candidates.at[i, "cost"])
                assigned_uplift[r_idx] = float(candidates.at[i, "uplift"])
                assigned_inc_rev[r_idx] = float(candidates.at[i, "inc_rev"])
                assigned_profit[r_idx] = float(candidates.at[i, "net_profit"])

    alloc_df = df.copy()
    alloc_df["recommended_offer"] = assigned_offer
    alloc_df["recommended_offer_name"] = [
        OFFER_CATALOG[o].name for o in assigned_offer
    ]
    alloc_df["offer_cost"] = np.round(assigned_cost, 2)
    alloc_df["expected_uplift"] = np.round(assigned_uplift, 4)
    alloc_df["expected_incremental_revenue"] = np.round(assigned_inc_rev, 2)
    alloc_df["expected_net_profit"] = np.round(assigned_profit, 2)

    targeted_mask = assigned_offer != "no_offer"
    budget_used = float(assigned_cost.sum())
    total_saves = float(assigned_uplift.sum())
    total_rev = float(assigned_inc_rev.sum())
    total_profit = float(assigned_profit.sum())
    roi_pct = (total_profit / budget_used * 100.0) if budget_used > 0 else 0.0

    breakdown: List[OfferAllocationSummary] = []
    for oid in ACTIVE_OFFER_IDS:
        m = assigned_offer == oid
        cnt = int(m.sum())
        c_sum = float(assigned_cost[m].sum())
        s_sum = float(assigned_uplift[m].sum())
        r_sum = float(assigned_inc_rev[m].sum())
        p_sum = float(assigned_profit[m].sum())
        breakdown.append(
            OfferAllocationSummary(
                offer_id=oid,
                offer_name=OFFER_CATALOG[oid].name,
                customers_assigned=cnt,
                total_cost=round(c_sum, 2),
                expected_incremental_saves=round(s_sum, 2),
                expected_incremental_revenue=round(r_sum, 2),
                expected_net_profit=round(p_sum, 2),
                roi_pct=round((p_sum / c_sum * 100.0) if c_sum > 0 else 0.0, 2),
            )
        )

    naive = evaluate_naive_churn_baseline(df, budget=budget)

    frontier: List[Dict[str, Any]] = []
    if include_frontier and budget > 0:
        for mult in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]:
            b_tier = round(budget * mult, 2)
            _, res_tier = optimize_offers(
                df,
                budget=b_tier,
                min_uplift=min_uplift,
                max_offer_share=max_offer_share,
                include_frontier=False,
            )
            frontier.append(
                {
                    "budget": b_tier,
                    "optimal_net_profit": res_tier.expected_net_profit,
                    "optimal_roi_pct": res_tier.roi_pct,
                    "optimal_targeted": res_tier.customers_targeted,
                    "naive_net_profit": res_tier.naive_baseline["expected_net_profit"],
                    "naive_roi_pct": res_tier.naive_baseline["roi_pct"],
                }
            )

    summary = OptimizationResult(
        status=status_str,
        budget_limit=round(float(budget), 2),
        budget_used=round(budget_used, 2),
        budget_utilization_pct=round(
            (budget_used / budget * 100.0) if budget > 0 else 0.0, 2
        ),
        customers_targeted=int(targeted_mask.sum()),
        total_customers=int(len(df)),
        expected_incremental_saves=round(total_saves, 2),
        expected_incremental_revenue=round(total_rev, 2),
        expected_net_profit=round(total_profit, 2),
        roi_pct=round(roi_pct, 2),
        naive_baseline=naive,
        uplift_vs_naive_profit_gain=round(
            total_profit - naive["expected_net_profit"], 2
        ),
        offer_breakdown=breakdown,
        budget_frontier=frontier,
    )
    return alloc_df, summary


def optimization_result_to_dict(res: OptimizationResult) -> Dict[str, Any]:
    """Serialize OptimizationResult dataclass cleanly to dictionary."""
    d = asdict(res)
    return d
