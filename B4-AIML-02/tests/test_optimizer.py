"""Tests for PuLP MILP retention offer optimization engine."""

import numpy as np
import pandas as pd

from src.optimization.offer_optimizer import optimize_offers


def test_pulp_optimizer_respects_budget_and_beats_or_matches_naive():
    n = 200
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "customerID": [f"C-{i:04d}" for i in range(n)],
            "MonthlyCharges": rng.uniform(30, 110, size=n),
            "estimated_ltv_12m": rng.uniform(250, 950, size=n),
            "churn_prob": rng.uniform(0.05, 0.85, size=n),
            "pred_uplift_discount_15": rng.uniform(-0.02, 0.25, size=n),
            "pred_uplift_discount_25": rng.uniform(-0.02, 0.30, size=n),
            "pred_uplift_speed_upgrade": rng.uniform(-0.02, 0.22, size=n),
            "pred_uplift_loyalty_bundle": rng.uniform(-0.02, 0.24, size=n),
        }
    )

    budget = 1800.0
    alloc_df, res = optimize_offers(df, budget=budget, min_uplift=0.02, include_frontier=True)

    assert res.status == "Optimal"
    assert res.budget_used <= budget + 1e-6
    assert res.customers_targeted > 0
    assert res.expected_net_profit >= res.naive_baseline["expected_net_profit"]
    assert (alloc_df.loc[alloc_df["recommended_offer"] != "no_offer", "expected_net_profit"] > 0).all()
    assert len(res.budget_frontier) == 6
