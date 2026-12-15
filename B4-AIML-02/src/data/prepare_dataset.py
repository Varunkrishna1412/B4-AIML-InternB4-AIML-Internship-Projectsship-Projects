"""Prepare, clean, and enrich the IBM Telco Customer Churn dataset.

Adds realistic telecom usage history, billing behavior, customer support
interactions, and a causal historical retention campaign dataset with
heterogeneous treatment effects (Persuadables, Sure Things, Lost Causes,
Sleeping Dogs) for uplift modeling and A/B simulation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import (
    ACTIVE_OFFER_IDS,
    ENRICHED_DATASET_PATH,
    LTV_HORIZON_MONTHS,
    OFFER_CATALOG,
    RAW_DATASET_PATH,
    RANDOM_SEED,
    ensure_directories,
)

# Observable feature columns safe to feed into ML models (no leakage / no ground-truth tau)
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_monthly_gb",
    "usage_trend_3m_pct",
    "avg_call_minutes",
    "dropped_call_rate",
    "data_overage_count_6m",
    "late_payments_6m",
    "support_tickets_90d",
    "unresolved_tickets",
    "nps_score",
    "days_since_last_contact",
    "billing_dispute_flag",
    "service_count",
    "charge_per_service",
    "price_sensitivity_score",
    "estimated_ltv_12m",
]

ALL_MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def clean_raw_telco(raw_path: Path = RAW_DATASET_PATH) -> pd.DataFrame:
    """Load and clean the raw IBM Telco Customer Churn CSV."""
    df = pd.read_csv(raw_path)
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip().replace("", np.nan),
        errors="coerce",
    )
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df["tenure"] = df["tenure"].astype(int)
    df["MonthlyCharges"] = df["MonthlyCharges"].astype(float)
    df["churn"] = (df["Churn"].str.strip() == "Yes").astype(int)
    return df


def enrich_telco_features(df: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Enrich cleaned telco records with usage, billing, and support interactions."""
    rng = np.random.default_rng(seed)
    n = len(df)
    out = df.copy()

    has_fiber = (out["InternetService"] == "Fiber optic").to_numpy()
    has_dsl = (out["InternetService"] == "DSL").to_numpy()
    has_internet = has_fiber | has_dsl
    has_streaming = (
        (out["StreamingTV"] == "Yes") | (out["StreamingMovies"] == "Yes")
    ).to_numpy()
    has_phone = (out["PhoneService"] == "Yes").to_numpy()
    has_multiline = (out["MultipleLines"] == "Yes").to_numpy()
    no_tech_support = (out["TechSupport"] == "No").to_numpy()
    is_mtm = (out["Contract"] == "Month-to-month").to_numpy()
    is_echeck = (out["PaymentMethod"] == "Electronic check").to_numpy()
    churn = out["churn"].to_numpy()
    tenure = out["tenure"].to_numpy()
    monthly = out["MonthlyCharges"].to_numpy()

    # 1. Usage History (realistic noisy correlation with plan, tenure, and churn propensity)
    base_gb = np.where(has_fiber, 145.0, np.where(has_dsl, 55.0, 0.0))
    base_gb += np.where(has_streaming, 65.0, 0.0)
    gb_noise = rng.normal(0.0, 38.0, size=n)
    avg_monthly_gb = np.where(
        has_internet,
        np.clip(base_gb + gb_noise - 6.0 * churn, 5.0, 520.0),
        0.0,
    )
    out["avg_monthly_gb"] = np.round(avg_monthly_gb, 1)

    usage_trend = rng.normal(1.5, 16.0, size=n) - 6.5 * churn + 0.05 * np.minimum(tenure, 48)
    out["usage_trend_3m_pct"] = np.round(np.clip(usage_trend, -65.0, 60.0), 1)

    call_base = np.where(has_phone, np.where(has_multiline, 620.0, 340.0), 0.0)
    avg_call_minutes = np.where(
        has_phone,
        np.clip(call_base + rng.normal(0.0, 125.0, size=n), 30.0, 1400.0),
        0.0,
    )
    out["avg_call_minutes"] = np.round(avg_call_minutes, 0).astype(int)

    dropped_rate = np.clip(
        0.009 + 0.010 * has_fiber + 0.006 * churn + rng.exponential(0.010, size=n),
        0.001,
        0.095,
    )
    out["dropped_call_rate"] = np.round(dropped_rate, 4)

    overage_lam = np.where(has_internet, 0.45 + 0.65 * is_mtm + 0.35 * churn, 0.05)
    out["data_overage_count_6m"] = np.clip(rng.poisson(overage_lam), 0, 6)

    # 2. Billing & Value
    late_lam = 0.25 + 0.55 * is_echeck + 0.45 * is_mtm + 0.30 * churn
    out["late_payments_6m"] = np.clip(rng.poisson(late_lam), 0, 6)

    service_cols = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    service_count = (out[service_cols] == "Yes").sum(axis=1) + (
        out["InternetService"] != "No"
    ).astype(int)
    out["service_count"] = service_count.astype(int)
    out["charge_per_service"] = np.round(monthly / np.maximum(service_count, 1), 2)

    price_sens_raw = (
        0.35 * (monthly / 120.0)
        + 0.22 * is_mtm
        + 0.18 * (out["data_overage_count_6m"].to_numpy() / 4.0)
        + 0.12 * is_echeck
        - 0.15 * np.minimum(tenure / 60.0, 1.0)
        + rng.normal(0.0, 0.10, size=n)
    )
    out["price_sensitivity_score"] = np.round(np.clip(price_sens_raw, 0.02, 0.99), 3)

    # Estimated 12-month gross margin LTV (~72% telecom service margin)
    out["estimated_ltv_12m"] = np.round(monthly * LTV_HORIZON_MONTHS * 0.72, 2)

    # 3. Customer Support & Interactions
    ticket_lam = 0.65 + 0.65 * has_fiber + 0.45 * no_tech_support + 0.55 * churn
    support_tickets = np.clip(rng.poisson(ticket_lam), 0, 12)
    out["support_tickets_90d"] = support_tickets

    unresolved_prob = np.clip(0.14 + 0.12 * churn + 0.08 * no_tech_support, 0.05, 0.55)
    out["unresolved_tickets"] = rng.binomial(support_tickets, unresolved_prob)

    nps_raw = (
        7.5
        - 1.1 * churn
        - 0.35 * support_tickets
        - 0.85 * out["unresolved_tickets"].to_numpy()
        + 0.02 * np.minimum(tenure, 60)
        + rng.normal(0.0, 1.6, size=n)
    )
    out["nps_score"] = np.round(np.clip(nps_raw, 0.0, 10.0), 1)

    days_contact = np.where(
        support_tickets > 0,
        rng.integers(1, 55, size=n),
        rng.integers(25, 180, size=n),
    )
    out["days_since_last_contact"] = days_contact

    dispute_prob = np.clip(
        0.05 + 0.10 * (out["data_overage_count_6m"].to_numpy() > 0) + 0.07 * churn,
        0.02,
        0.50,
    )
    out["billing_dispute_flag"] = rng.binomial(1, dispute_prob)

    return out


def compute_true_offer_effects(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """Compute realistic heterogeneous offer uplift and behavioral segment labels."""
    is_mtm = (df["Contract"] == "Month-to-month").to_numpy().astype(float)
    is_two_yr = (df["Contract"] == "Two year").to_numpy().astype(float)
    is_one_yr = (df["Contract"] == "One year").to_numpy().astype(float)
    has_fiber = (df["InternetService"] == "Fiber optic").to_numpy().astype(float)
    has_streaming = (
        (df["StreamingTV"] == "Yes") | (df["StreamingMovies"] == "Yes")
    ).to_numpy().astype(float)
    no_tech = (df["TechSupport"] == "No").to_numpy().astype(float)

    tenure = df["tenure"].to_numpy()
    monthly = df["MonthlyCharges"].to_numpy()
    price_sens = df["price_sensitivity_score"].to_numpy()
    overage = df["data_overage_count_6m"].to_numpy()
    unresolved = df["unresolved_tickets"].to_numpy()
    nps = df["nps_score"].to_numpy()
    dropped = df["dropped_call_rate"].to_numpy()
    usage_trend = df["usage_trend_3m_pct"].to_numpy()
    gb = df["avg_monthly_gb"].to_numpy()
    churn = df["churn"].to_numpy()

    # Baseline retention probability P(Y(0)=1 | X)
    # Anchored in historical churn pattern + continuous risk features
    risk_logit = (
        -1.35
        + 1.35 * is_mtm
        - 0.65 * is_one_yr
        - 1.35 * is_two_yr
        - 0.032 * tenure
        + 0.015 * (monthly - 60.0)
        + 0.42 * unresolved
        - 0.24 * (nps - 6.5)
        + 0.28 * (overage > 0)
        + 0.75 * (churn - 0.265)
    )
    p_churn_control = _sigmoid(risk_logit)
    p_retain_control = 1.0 - p_churn_control

    # Segment drivers
    lost_cause_score = (unresolved >= 2).astype(float) * 0.6 + (nps <= 3.2).astype(float) * 0.5
    sure_thing_score = (p_churn_control < 0.14).astype(float)
    sleeping_dog_score = (
        (tenure >= 20)
        & (is_mtm == 0)
        & (df["support_tickets_90d"].to_numpy() == 0)
        & (price_sens < 0.42)
        & (monthly < 55.0)
    ).astype(float)

    # Offer-specific CATE (uplift in retention probability)
    # 1. discount_15: strong for price-sensitive & billing-shock customers
    tau_d15 = (
        0.04
        + 0.22 * price_sens * is_mtm
        + 0.08 * (overage >= 1)
        - 0.09 * sure_thing_score
        - 0.16 * lost_cause_score
        - 0.12 * sleeping_dog_score
    )
    # 2. discount_25: stronger lift for high-charge month-to-month at-risk customers
    tau_d25 = (
        0.06
        + 0.26 * price_sens * is_mtm
        + 0.09 * (monthly > 75.0) * is_mtm
        + 0.06 * (usage_trend < -5.0)
        - 0.11 * sure_thing_score
        - 0.19 * lost_cause_score
        - 0.14 * sleeping_dog_score
    )
    # 3. speed_upgrade: strong for heavy Fiber/streaming users & network drop friction
    tau_spd = (
        0.02
        + 0.18 * has_fiber * (gb > 120.0)
        + 0.11 * has_streaming * is_mtm
        + 0.09 * (dropped > 0.025)
        - 0.07 * sure_thing_score
        - 0.14 * lost_cause_score
        - 0.09 * sleeping_dog_score
    )
    # 4. loyalty_bundle: strong for multi-service / no tech support / moderate support friction
    tau_loy = (
        0.03
        + 0.16 * no_tech * is_mtm
        + 0.11 * (df["service_count"].to_numpy() >= 4) * is_mtm
        + 0.08 * (df["support_tickets_90d"].to_numpy() == 1)
        - 0.08 * sure_thing_score
        - 0.15 * lost_cause_score
        - 0.10 * sleeping_dog_score
    )

    tau_df = pd.DataFrame(
        {
            "tau_discount_15": np.round(np.clip(tau_d15, -0.10, 0.42), 4),
            "tau_discount_25": np.round(np.clip(tau_d25, -0.12, 0.48), 4),
            "tau_speed_upgrade": np.round(np.clip(tau_spd, -0.09, 0.40), 4),
            "tau_loyalty_bundle": np.round(np.clip(tau_loy, -0.10, 0.42), 4),
        },
        index=df.index,
    )

    # Cap treated retention probability <= 0.985 so uplift is feasible
    for col in tau_df.columns:
        max_feasible = np.maximum(0.985 - p_retain_control, 0.0)
        tau_df[col] = np.minimum(tau_df[col].to_numpy(), max_feasible)
        # Keep sleeping dogs genuinely slightly negative when applicable
        tau_df.loc[sleeping_dog_score > 0.5, col] = -0.045

    best_tau = tau_df.max(axis=1).to_numpy()
    best_offer_idx = tau_df.to_numpy().argmax(axis=1)
    true_best_offer = np.where(
        best_tau > 0.03,
        np.array(ACTIVE_OFFER_IDS)[best_offer_idx],
        "no_offer",
    )

    # Canonical 4 uplift quadrants
    segment = np.full(len(df), "Sure Things", dtype=object)
    segment[best_tau <= -0.015] = "Sleeping Dogs"
    segment[(p_churn_control >= 0.42) & (best_tau < 0.07) & (best_tau > -0.015)] = "Lost Causes"
    segment[best_tau >= 0.09] = "Persuadables"

    tau_df["true_p_churn_control"] = np.round(p_churn_control, 4)
    tau_df["true_p_retain_control"] = np.round(p_retain_control, 4)
    tau_df["true_max_uplift"] = np.round(best_tau, 4)
    tau_df["true_best_offer"] = true_best_offer
    tau_df["true_segment"] = segment

    return tau_df, p_retain_control


def simulate_historical_campaign(
    df: pd.DataFrame, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Attach historical treatment assignment and realized retention outcomes."""
    rng = np.random.default_rng(seed + 101)
    tau_df, p_retain_control = compute_true_offer_effects(df)
    out = pd.concat([df, tau_df], axis=1)

    # Realistic observational campaign propensity (slight targeting bias so X-Learner helps)
    propensity_logit = (
        0.0
        + 0.45 * (out["Contract"] == "Month-to-month").to_numpy()
        + 0.25 * (out["price_sensitivity_score"].to_numpy() - 0.5)
        - 0.008 * out["tenure"].to_numpy()
    )
    propensity = np.clip(_sigmoid(propensity_logit), 0.30, 0.72)
    treatment = rng.binomial(1, propensity)
    out["treatment"] = treatment
    out["true_propensity"] = np.round(propensity, 4)

    # When treated, randomly sample one of the 4 active offers (multi-arm pilot)
    sampled_offers = rng.choice(ACTIVE_OFFER_IDS, size=len(out))
    assigned_offer = np.where(treatment == 1, sampled_offers, "no_offer")
    out["assigned_offer"] = assigned_offer

    # Realized uplift for the assigned offer
    realized_tau = np.zeros(len(out))
    for offer_id in ACTIVE_OFFER_IDS:
        mask = assigned_offer == offer_id
        realized_tau[mask] = out.loc[mask, f"tau_{offer_id}"].to_numpy()

    p_retain_obs = np.clip(p_retain_control + realized_tau, 0.01, 0.99)
    out["retained"] = rng.binomial(1, p_retain_obs)
    out["churn_post_campaign"] = 1 - out["retained"]

    # Historical campaign cost
    out["historical_offer_cost"] = [
        OFFER_CATALOG[oid].expected_cost(mc)
        for oid, mc in zip(assigned_offer, out["MonthlyCharges"])
    ]
    return out


def prepare_and_save_dataset(
    raw_path: Path = RAW_DATASET_PATH,
    output_path: Path = ENRICHED_DATASET_PATH,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Run full data cleaning, enrichment, and causal campaign generation."""
    ensure_directories()
    cleaned = clean_raw_telco(raw_path)
    enriched = enrich_telco_features(cleaned, seed=seed)
    campaign_df = simulate_historical_campaign(enriched, seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    campaign_df.to_csv(output_path, index=False)
    return campaign_df


if __name__ == "__main__":
    result = prepare_and_save_dataset()
    print(f"Prepared enriched dataset: {result.shape[0]} rows, {result.shape[1]} columns")
    print("Segment distribution:")
    print(result["true_segment"].value_counts(normalize=True).round(3))
    print(f"Baseline churn rate: {result['churn'].mean():.3f}")
    print(f"Treatment share: {result['treatment'].mean():.3f}")
    print(f"Retained (Control): {result.loc[result['treatment']==0, 'retained'].mean():.3f}")
    print(f"Retained (Treated): {result.loc[result['treatment']==1, 'retained'].mean():.3f}")
