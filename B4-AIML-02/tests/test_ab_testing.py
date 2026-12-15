"""Tests for A/B campaign experimentation and statistical inference."""

import numpy as np
import pandas as pd

from src.experimentation.ab_testing import (
    compute_sample_size_power,
    simulate_ab_experiment,
)


def test_power_analysis_and_ab_simulation():
    pa = compute_sample_size_power(baseline_rate=0.73, mde=0.03, available_per_arm=2500)
    assert pa.required_sample_per_arm > 500
    assert pa.total_required_sample == 2 * pa.required_sample_per_arm

    n = 800
    rng = np.random.default_rng(11)
    df = pd.DataFrame(
        {
            "customerID": [f"AB-{i:04d}" for i in range(n)],
            "Contract": rng.choice(["Month-to-month", "One year", "Two year"], size=n),
            "tenure": rng.integers(1, 70, size=n),
            "MonthlyCharges": rng.uniform(35, 110, size=n),
            "nps_score": rng.uniform(2, 9.5, size=n),
            "estimated_ltv_12m": rng.uniform(300, 950, size=n),
            "churn_prob": rng.uniform(0.10, 0.80, size=n),
            "uplift_segment": rng.choice(
                ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"],
                size=n,
                p=[0.35, 0.45, 0.12, 0.08],
            ),
            "true_p_retain_control": rng.uniform(0.45, 0.90, size=n),
            "pred_uplift_discount_15": rng.uniform(0.0, 0.25, size=n),
            "pred_uplift_discount_25": rng.uniform(0.0, 0.30, size=n),
            "pred_uplift_speed_upgrade": rng.uniform(0.0, 0.22, size=n),
            "pred_uplift_loyalty_bundle": rng.uniform(0.0, 0.20, size=n),
            "tau_discount_15": rng.uniform(0.0, 0.25, size=n),
            "tau_discount_25": rng.uniform(0.0, 0.30, size=n),
            "tau_speed_upgrade": rng.uniform(0.0, 0.22, size=n),
            "tau_loyalty_bundle": rng.uniform(0.0, 0.20, size=n),
        }
    )

    res = simulate_ab_experiment(
        df,
        experiment_name="Unit Test Campaign",
        strategy="uplift_optimized",
        budget=4000.0,
        seed=42,
    )
    assert res.sample_size_total == n
    assert res.campaign_cost <= 4000.0 + 1e-6
    assert 0.0 <= res.p_value_retention <= 1.0
    assert all(b["balanced"] for b in res.balance_checks)
