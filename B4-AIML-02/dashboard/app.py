"""ChurnShield Interactive Campaign Management Dashboard (Streamlit + Plotly)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

import httpx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import ACTIVE_OFFER_IDS, LTV_HORIZON_MONTHS, OFFER_CATALOG, SCORED_CUSTOMERS_PATH
from src.data.prepare_dataset import ALL_MODEL_FEATURES
from src.experimentation.ab_testing import ab_result_to_dict, simulate_ab_experiment
from src.models.churn_model import CHURN_METRICS_PATH, load_churn_model
from src.models.uplift_model import (
    UPLIFT_METRICS_PATH,
    assign_uplift_segment,
    load_uplift_suite,
)
from src.optimization.offer_optimizer import (
    optimization_result_to_dict,
    optimize_offers,
)
from src.pipeline import DEFAULT_OPT_PATH, run_full_pipeline

API_BASE_URL = os.getenv("CHURNSHIELD_API_URL", "http://127.0.0.1:8000")

SEGMENT_COLORS = {
    "Persuadables": "#10B981",
    "Sure Things": "#3B82F6",
    "Lost Causes": "#EF4444",
    "Sleeping Dogs": "#F59E0B",
}

st.set_page_config(
    page_title="ChurnShield | Telecom Retention Decisioning",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _api_available() -> bool:
    try:
        r = httpx.get(f"{API_BASE_URL}/health", timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


@st.cache_data(ttl=120)
def load_local_assets():
    if not SCORED_CUSTOMERS_PATH.exists():
        run_full_pipeline()
    df = pd.read_csv(SCORED_CUSTOMERS_PATH)
    churn_m = json.loads(CHURN_METRICS_PATH.read_text(encoding="utf-8"))
    uplift_m = json.loads(UPLIFT_METRICS_PATH.read_text(encoding="utf-8"))
    opt_m = json.loads(DEFAULT_OPT_PATH.read_text(encoding="utf-8"))
    return df, churn_m, uplift_m, opt_m


def main() -> None:
    df, churn_metrics, uplift_metrics, default_opt = load_local_assets()
    api_live = _api_available()

    if "opt_result" not in st.session_state:
        st.session_state["opt_result"] = default_opt
    if "ab_history" not in st.session_state:
        if api_live:
            try:
                st.session_state["ab_history"] = httpx.get(
                    f"{API_BASE_URL}/api/v1/experiments", timeout=3.0
                ).json()
            except Exception:
                st.session_state["ab_history"] = []
        else:
            st.session_state["ab_history"] = [
                ab_result_to_dict(
                    simulate_ab_experiment(
                        df,
                        experiment_name="Baseline: Uplift + PuLP MILP",
                        strategy="uplift_optimized",
                        budget=12500.0,
                        seed=42,
                    )
                ),
                ab_result_to_dict(
                    simulate_ab_experiment(
                        df,
                        experiment_name="Control: Naive Top Churn-Risk",
                        strategy="naive_churn",
                        budget=12500.0,
                        seed=43,
                    )
                ),
            ]

    with st.sidebar:
        st.title("🛡️ ChurnShield")
        st.caption("Telecom Retention Decisioning Platform")
        st.markdown("---")
        page = st.radio(
            "Navigation",
            [
                "Executive Overview",
                "Churn & Uplift Models",
                "Offer Optimization (PuLP)",
                "A/B Experimentation Lab",
                "Customer Explorer & Scorer",
            ],
        )
        st.markdown("---")
        st.markdown(
            f"**Engine Mode:** {'🟢 FastAPI Live (`' + API_BASE_URL + '`)' if api_live else '🔵 Direct Local Engine'}"
        )
        st.markdown(f"**Scored Customers:** `{len(df):,}`")
        st.markdown(f"**Churn PR-AUC:** `{churn_metrics.get('pr_auc', 0):.4f}`")
        xl_qini = uplift_metrics.get("x_learner", {}).get("qini_auc", 0)
        st.markdown(f"**X-Learner Qini AUC:** `{xl_qini:.4f}`")

    if page == "Executive Overview":
        render_overview(df, churn_metrics, uplift_metrics, st.session_state["opt_result"])
    elif page == "Churn & Uplift Models":
        render_models(churn_metrics, uplift_metrics)
    elif page == "Offer Optimization (PuLP)":
        render_optimizer(df, api_live)
    elif page == "A/B Experimentation Lab":
        render_ab_lab(df, api_live)
    else:
        render_customer_explorer(df, api_live)


def render_overview(
    df: pd.DataFrame,
    churn_metrics: Dict[str, Any],
    uplift_metrics: Dict[str, Any],
    opt_res: Dict[str, Any],
) -> None:
    st.header("Executive Retention Decisioning Overview")
    st.caption(
        "Targeting persuadable telecom subscribers instead of wasting discounts on Sure Things and Lost Causes."
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Customers Scored", f"{len(df):,}", f"Churn Rate {df['churn'].mean()*100:.1f}%")
    c2.metric("Churn PR-AUC", f"{churn_metrics['pr_auc']:.4f}", f"ROC-AUC {churn_metrics['roc_auc']:.4f}")
    c3.metric(
        "X-Learner Qini AUC",
        f"{uplift_metrics['x_learner']['qini_auc']:.4f}",
        f"Uplift@20% {uplift_metrics['x_learner']['uplift_at_top_20pct']*100:.1f} pp",
    )
    c4.metric(
        "Optimal Net Profit",
        f"${opt_res['expected_net_profit']:,.0f}",
        f"+${opt_res['uplift_vs_naive_profit_gain']:,.0f} vs Naive",
    )
    c5.metric(
        "Campaign ROI",
        f"{opt_res['roi_pct']:.1f}%",
        f"{opt_res['customers_targeted']:,} offers assigned",
    )

    col_left, col_right = st.columns([1.45, 1.0])
    with col_left:
        st.subheader("Uplift Quadrants: Churn Risk vs. Best Offer Uplift")
        sample_df = df.sample(min(1800, len(df)), random_state=42)
        fig = px.scatter(
            sample_df,
            x="churn_prob",
            y="uplift_x_learner",
            color="uplift_segment",
            color_discrete_map=SEGMENT_COLORS,
            hover_data={
                "customerID": True,
                "Contract": True,
                "MonthlyCharges": ":.2f",
                "recommended_offer_name": True,
                "churn_prob": ":.3f",
                "uplift_x_learner": ":.3f",
            },
            labels={
                "churn_prob": "Predicted Churn Probability (GBDT)",
                "uplift_x_learner": "Predicted Retention Uplift (X-Learner)",
                "uplift_segment": "Segment",
            },
            opacity=0.72,
        )
        fig.add_hline(y=0.08, line_dash="dash", line_color="#10B981", annotation_text="Persuadable Threshold")
        fig.add_hline(y=-0.01, line_dash="dot", line_color="#F59E0B", annotation_text="Sleeping Dog Threshold")
        fig.add_vline(x=0.35, line_dash="dash", line_color="#64748B", annotation_text="High Churn Risk")
        fig.update_layout(height=440, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Customer Segment Breakdown")
        seg_df = (
            df.groupby("uplift_segment", as_index=False)
            .agg(
                Customers=("customerID", "count"),
                Avg_Churn_Prob=("churn_prob", "mean"),
                Avg_Max_Uplift=("pred_max_uplift", "mean"),
                Targeted=("recommended_offer", lambda s: int((s != "no_offer").sum())),
                Expected_Profit=("expected_net_profit", "sum"),
            )
            .sort_values("Avg_Max_Uplift", ascending=False)
        )
        fig_bar = px.bar(
            seg_df,
            x="uplift_segment",
            y="Customers",
            color="uplift_segment",
            color_discrete_map=SEGMENT_COLORS,
            text="Customers",
        )
        fig_bar.update_layout(height=250, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_bar, use_container_width=True)
        st.dataframe(
            seg_df.style.format(
                {
                    "Avg_Churn_Prob": "{:.1%}",
                    "Avg_Max_Uplift": "{:+.2%}",
                    "Expected_Profit": "${:,.0f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


def render_models(churn_metrics: Dict[str, Any], uplift_metrics: Dict[str, Any]) -> None:
    st.header("Churn Prediction & Uplift Model Benchmarks")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Champion Churn Model", churn_metrics["model_name"])
    m2.metric("Test PR-AUC", f"{churn_metrics['pr_auc']:.4f}", f"CV PR-AUC {churn_metrics['cv_pr_auc']:.4f}")
    m3.metric(
        "X-Learner Uplift@20%",
        f"{uplift_metrics['x_learner']['uplift_at_top_20pct']*100:.2f} pp",
        f"vs Naive {uplift_metrics['x_learner']['naive_churn_uplift_at_20pct']*100:.2f} pp",
    )
    m4.metric(
        "Two-Model Qini AUC",
        f"{uplift_metrics['two_model']['qini_auc']:.4f}",
        f"X-Learner {uplift_metrics['x_learner']['qini_auc']:.4f}",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Precision-Recall Curve (Churn GBDT)")
        pr = churn_metrics["pr_curve"]
        fig_pr = go.Figure()
        fig_pr.add_trace(
            go.Scatter(
                x=pr["recall"],
                y=pr["precision"],
                mode="lines",
                name=f"GBDT (PR-AUC={churn_metrics['pr_auc']:.4f})",
                line=dict(color="#3B82F6", width=3),
            )
        )
        fig_pr.add_hline(
            y=churn_metrics["baseline_churn_rate"],
            line_dash="dash",
            line_color="#94A3B8",
            annotation_text=f"Baseline Churn ({churn_metrics['baseline_churn_rate']:.1%})",
        )
        fig_pr.update_layout(
            xaxis_title="Recall",
            yaxis_title="Precision",
            height=380,
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    with col2:
        st.subheader("Qini Curve: X-Learner vs. Two-Model")
        xl_q = uplift_metrics["x_learner"]["qini_curve"]
        tm_q = uplift_metrics["two_model"]["qini_curve"]
        fig_q = go.Figure()
        fig_q.add_trace(
            go.Scatter(
                x=xl_q["population_fraction"],
                y=xl_q["model_incremental_retained"],
                mode="lines",
                name=f"X-Learner (Qini={uplift_metrics['x_learner']['qini_auc']:.4f})",
                line=dict(color="#10B981", width=3),
            )
        )
        fig_q.add_trace(
            go.Scatter(
                x=tm_q["population_fraction"],
                y=tm_q["model_incremental_retained"],
                mode="lines",
                name=f"Two-Model (Qini={uplift_metrics['two_model']['qini_auc']:.4f})",
                line=dict(color="#6366F1", width=2.5),
            )
        )
        fig_q.add_trace(
            go.Scatter(
                x=xl_q["population_fraction"],
                y=xl_q["random_incremental_retained"],
                mode="lines",
                name="Random Targeting",
                line=dict(color="#94A3B8", dash="dash"),
            )
        )
        fig_q.update_layout(
            xaxis_title="Population Targeted Fraction",
            yaxis_title="Cumulative Incremental Customers Retained",
            height=380,
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_q, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("X-Learner Observed Uplift by Predicted Decile")
        dec_df = pd.DataFrame(uplift_metrics["x_learner"]["decile_table"])
        fig_dec = px.bar(
            dec_df,
            x="decile",
            y="observed_uplift",
            color="observed_uplift",
            color_continuous_scale=["#EF4444", "#F59E0B", "#10B981"],
            labels={"decile": "Predicted Uplift Decile (1 = Highest)", "observed_uplift": "Observed Uplift"},
        )
        fig_dec.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_dec, use_container_width=True)

    with col4:
        st.subheader("Top Churn Model Feature Importances")
        fi_df = pd.DataFrame(churn_metrics["feature_importance"]).sort_values("importance", ascending=True)
        fig_fi = px.bar(
            fi_df,
            x="importance",
            y="feature",
            orientation="h",
            color_discrete_sequence=["#3B82F6"],
        )
        fig_fi.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_fi, use_container_width=True)


def render_optimizer(df: pd.DataFrame, api_live: bool) -> None:
    st.header("PuLP MILP Offer Optimization Studio")
    st.caption(
        "Maximize expected net incremental retention profit subject to campaign budget & offer constraints."
    )

    with st.form("opt_form"):
        c1, c2, c3, c4 = st.columns(4)
        budget = c1.number_input("Campaign Budget ($)", min_value=1000.0, max_value=200000.0, value=25000.0, step=2500.0)
        min_uplift = c2.slider("Min Uplift Threshold", min_value=0.0, max_value=0.15, value=0.02, step=0.005)
        use_cap = c3.checkbox("Cap Max Offer Share", value=False)
        cap_val = c4.slider("Max Share per Offer", min_value=0.10, max_value=0.80, value=0.40, step=0.05)
        submitted = st.form_submit_button("Run PuLP Optimization", type="primary")

    if submitted:
        max_share = float(cap_val) if use_cap else None
        if api_live:
            resp = httpx.post(
                f"{API_BASE_URL}/api/v1/optimize",
                json={
                    "budget": budget,
                    "min_uplift": min_uplift,
                    "max_offer_share": max_share,
                    "include_frontier": True,
                },
                timeout=30.0,
            )
            st.session_state["opt_result"] = resp.json()
        else:
            _, res = optimize_offers(df, budget=budget, min_uplift=min_uplift, max_offer_share=max_share)
            st.session_state["opt_result"] = optimization_result_to_dict(res)

    res = st.session_state["opt_result"]
    naive = res["naive_baseline"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Budget Used", f"${res['budget_used']:,.0f}", f"{res['budget_utilization_pct']:.1f}% of ${res['budget_limit']:,.0f}")
    k2.metric("Expected Customers Saved", f"{res['expected_incremental_saves']:.1f}", f"vs Naive {naive['expected_incremental_saves']:.1f}")
    k3.metric("Optimal Net Profit", f"${res['expected_net_profit']:,.0f}", f"+${res['uplift_vs_naive_profit_gain']:,.0f} vs Naive")
    k4.metric("Optimal ROI", f"{res['roi_pct']:.1f}%", f"Naive ROI {naive['roi_pct']:.1f}%")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Optimal Offer Mix & ROI")
        brk = pd.DataFrame(res["offer_breakdown"])
        fig_mix = px.bar(
            brk,
            x="offer_name",
            y=["total_cost", "expected_net_profit"],
            barmode="group",
            labels={"value": "USD ($)", "offer_name": "Retention Offer"},
        )
        fig_mix.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_mix, use_container_width=True)
        st.dataframe(
            brk[
                [
                    "offer_name",
                    "customers_assigned",
                    "total_cost",
                    "expected_incremental_saves",
                    "expected_net_profit",
                    "roi_pct",
                ]
            ].style.format(
                {
                    "total_cost": "${:,.0f}",
                    "expected_incremental_saves": "{:.1f}",
                    "expected_net_profit": "${:,.0f}",
                    "roi_pct": "{:.1f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with col_b:
        st.subheader("Budget Efficient Frontier: PuLP Optimal vs. Naive Churn")
        front = pd.DataFrame(res.get("budget_frontier", []))
        if not front.empty:
            fig_f = go.Figure()
            fig_f.add_trace(
                go.Scatter(
                    x=front["budget"],
                    y=front["optimal_net_profit"],
                    mode="lines+markers",
                    name="Uplift + PuLP MILP",
                    line=dict(color="#10B981", width=3),
                )
            )
            fig_f.add_trace(
                go.Scatter(
                    x=front["budget"],
                    y=front["naive_net_profit"],
                    mode="lines+markers",
                    name="Naive Top Churn-Risk",
                    line=dict(color="#EF4444", width=2.5, dash="dash"),
                )
            )
            fig_f.update_layout(
                xaxis_title="Campaign Budget ($)",
                yaxis_title="Expected Net Incremental Profit ($)",
                height=360,
                margin=dict(l=10, r=10, t=20, b=10),
            )
            st.plotly_chart(fig_f, use_container_width=True)


def render_ab_lab(df: pd.DataFrame, api_live: bool) -> None:
    st.header("A/B Campaign Experimentation & Incremental Revenue Lab")
    st.caption(
        "Simulate stratified randomized retention campaigns with power analysis, covariate balance checks, and statistical significance testing."
    )

    with st.form("ab_form"):
        c1, c2, c3, c4 = st.columns(4)
        exp_name = c1.text_input("Experiment Name", value="Spring Fiber Retention Test")
        strategy = c2.selectbox(
            "Targeting Strategy",
            ["uplift_optimized", "naive_churn", "random_discount"],
        )
        budget = c3.number_input("Treatment Arm Budget ($)", min_value=1000.0, max_value=150000.0, value=12500.0, step=1500.0)
        seed = c4.number_input("Random Seed", min_value=1, max_value=9999, value=101, step=1)
        run_ab = st.form_submit_button("Simulate A/B Campaign", type="primary")

    if run_ab:
        if api_live:
            resp = httpx.post(
                f"{API_BASE_URL}/api/v1/experiments/simulate",
                json={
                    "experiment_name": exp_name,
                    "strategy": strategy,
                    "budget": budget,
                    "seed": int(seed),
                },
                timeout=30.0,
            )
            new_exp = resp.json()
        else:
            new_exp = ab_result_to_dict(
                simulate_ab_experiment(
                    df,
                    experiment_name=exp_name,
                    strategy=strategy,
                    budget=budget,
                    seed=int(seed),
                )
            )
        st.session_state["ab_history"].insert(0, new_exp)

    history = st.session_state["ab_history"]
    if not history:
        st.info("Run an A/B simulation above to inspect results.")
        return

    latest = history[0]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Incremental Retention Lift",
        f"{latest['incremental_retention_lift']*100:+.2f} pp",
        f"p = {latest['p_value_retention']:.4f} ({'Significant' if latest['is_significant'] else 'Not Sig.'})",
    )
    k2.metric("Incremental Revenue", f"${latest['incremental_revenue']:,.0f}")
    k3.metric("Campaign Cost", f"${latest['campaign_cost']:,.0f}")
    k4.metric("Net Incremental Profit", f"${latest['net_incremental_profit']:,.0f}")
    k5.metric("Experiment ROI", f"{latest['roi_pct']:.1f}%")

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Segment-Level Incremental Net Profit")
        seg_res = pd.DataFrame(latest["segment_results"])
        if not seg_res.empty:
            fig_s = px.bar(
                seg_res,
                x="segment",
                y="net_profit",
                color="segment",
                color_discrete_map=SEGMENT_COLORS,
                text_auto=".0f",
            )
            fig_s.update_layout(height=340, showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_s, use_container_width=True)

    with c_right:
        st.subheader("Randomization Balance & Power Diagnostics")
        pa = latest["power_analysis"]
        st.info(
            f"**Power Check:** Required `{pa['required_sample_per_arm']:,}`/arm for {pa['mde_percentage_points']} pp MDE "
            f"(80% power, alpha=0.05) vs Available `{pa['available_sample_per_arm']:,}`/arm -> "
            f"{'✅ Adequately Powered' if pa['is_adequately_powered'] else '⚠️ Underpowered'}"
        )
        st.dataframe(pd.DataFrame(latest["balance_checks"]), use_container_width=True, hide_index=True)

    st.subheader("Experiment Comparison Log")
    hist_df = pd.DataFrame(
        [
            {
                "Experiment": h["experiment_name"],
                "Strategy": h["strategy"],
                "Cost ($)": h["campaign_cost"],
                "Retention Lift (pp)": round(h["incremental_retention_lift"] * 100, 2),
                "p-value": h["p_value_retention"],
                "Incremental Rev ($)": h["incremental_revenue"],
                "Net Profit ($)": h["net_incremental_profit"],
                "ROI (%)": h["roi_pct"],
            }
            for h in history
        ]
    )
    st.dataframe(hist_df, use_container_width=True, hide_index=True)


def render_customer_explorer(df: pd.DataFrame, api_live: bool) -> None:
    st.header("Customer Decision Explorer & Real-Time Scorer")

    tab_explore, tab_score = st.tabs(["Scored Customer Portfolio", "Real-Time What-If Scorer"])

    with tab_explore:
        f1, f2, f3, f4 = st.columns(4)
        seg_filter = f1.selectbox("Uplift Segment", ["All", "Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"])
        offer_filter = f2.selectbox("Recommended Offer", ["All", "no_offer"] + ACTIVE_OFFER_IDS)
        min_churn = f3.slider("Min Churn Probability", 0.0, 0.9, 0.0, 0.05)
        search_id = f4.text_input("Search Customer ID")

        view = df.copy()
        if seg_filter != "All":
            view = view[view["uplift_segment"] == seg_filter]
        if offer_filter != "All":
            view = view[view["recommended_offer"] == offer_filter]
        view = view[view["churn_prob"] >= min_churn]
        if search_id:
            view = view[view["customerID"].str.contains(search_id, case=False, na=False)]

        cols = [
            "customerID",
            "Contract",
            "InternetService",
            "tenure",
            "MonthlyCharges",
            "nps_score",
            "support_tickets_90d",
            "churn_prob",
            "pred_max_uplift",
            "uplift_segment",
            "recommended_offer_name",
            "offer_cost",
            "expected_net_profit",
        ]
        st.caption(f"Showing {min(len(view), 250)} of {len(view):,} matching customers")
        st.dataframe(
            view.sort_values("expected_net_profit", ascending=False)[cols].head(250),
            use_container_width=True,
            hide_index=True,
        )

    with tab_score:
        with st.form("live_scorer"):
            c1, c2, c3, c4 = st.columns(4)
            tenure = c1.slider("Tenure (months)", 0, 72, 6)
            contract = c2.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            internet = c3.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            monthly = c4.number_input("Monthly Charges ($)", 18.0, 150.0, 89.5)

            c5, c6, c7, c8 = st.columns(4)
            payment = c5.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            tech_sup = c6.selectbox("Tech Support", ["No", "Yes"])
            tickets = c7.slider("Support Tickets (90d)", 0, 10, 1)
            unresolved = c8.slider("Unresolved Tickets", 0, 5, 0)

            c9, c10, c11, c12 = st.columns(4)
            nps = c9.slider("NPS Score (0-10)", 0.0, 10.0, 5.5, 0.5)
            overages = c10.slider("Data Overages (6m)", 0, 6, 2)
            gb = c11.number_input("Avg Monthly GB", 0.0, 500.0, 195.0)
            streaming = c12.selectbox("Streaming TV & Movies", ["Yes", "No"])

            score_btn = st.form_submit_button("Score Customer Decision", type="primary")

        if score_btn:
            payload = {
                "customerID": "WHAT-IF-001",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": tenure,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": internet,
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": tech_sup,
                "StreamingTV": streaming,
                "StreamingMovies": streaming,
                "Contract": contract,
                "PaperlessBilling": "Yes",
                "PaymentMethod": payment,
                "MonthlyCharges": monthly,
                "avg_monthly_gb": gb,
                "usage_trend_3m_pct": -10.0,
                "avg_call_minutes": 340,
                "dropped_call_rate": 0.025,
                "data_overage_count_6m": overages,
                "late_payments_6m": 1,
                "support_tickets_90d": tickets,
                "unresolved_tickets": min(unresolved, tickets),
                "nps_score": nps,
                "days_since_last_contact": 14,
                "billing_dispute_flag": 1 if overages > 0 else 0,
            }
            if api_live:
                result = httpx.post(
                    f"{API_BASE_URL}/api/v1/predict/score", json=payload, timeout=10.0
                ).json()
            else:
                result = _score_locally(payload)

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Churn Probability", f"{result['churn_probability']*100:.1f}%")
            r2.metric("X-Learner Max Uplift", f"{result['pred_max_uplift']*100:+.2f} pp")
            r3.metric("Uplift Segment", result["uplift_segment"])
            r4.metric(
                "Recommended Offer",
                result["recommended_offer_name"],
                f"Expected Net Profit ${result['expected_net_profit']:.2f}",
            )
            st.dataframe(pd.DataFrame(result["offer_evaluations"]), use_container_width=True, hide_index=True)


def _score_locally(data: Dict[str, Any]) -> Dict[str, Any]:
    data = dict(data)
    data["TotalCharges"] = round(data["MonthlyCharges"] * max(data["tenure"], 1), 2)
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
    sc = sum(1 for c in service_cols if data[c] == "Yes") + (1 if data["InternetService"] != "No" else 0)
    data["service_count"] = max(sc, 1)
    data["charge_per_service"] = round(data["MonthlyCharges"] / data["service_count"], 2)
    is_mtm = 1.0 if data["Contract"] == "Month-to-month" else 0.0
    is_ec = 1.0 if data["PaymentMethod"] == "Electronic check" else 0.0
    data["price_sensitivity_score"] = round(
        float(
            np.clip(
                0.35 * (data["MonthlyCharges"] / 120.0)
                + 0.22 * is_mtm
                + 0.18 * (data["data_overage_count_6m"] / 4.0)
                + 0.12 * is_ec
                - 0.15 * min(data["tenure"] / 60.0, 1.0),
                0.02,
                0.99,
            )
        ),
        3,
    )
    ltv = round(data["MonthlyCharges"] * LTV_HORIZON_MONTHS * 0.72, 2)
    data["estimated_ltv_12m"] = ltv
    row_df = pd.DataFrame([{k: data[k] for k in ALL_MODEL_FEATURES}])

    churn_prob = round(float(load_churn_model().predict_proba(row_df)[:, 1][0]), 4)
    uplifts = load_uplift_suite().predict_offer_uplifts(row_df).iloc[0]
    xl_up = float(uplifts["uplift_x_learner"])
    max_up = float(uplifts["pred_max_uplift"])
    seg = str(assign_uplift_segment(np.array([churn_prob]), np.array([xl_up]))[0])

    evals = []
    best_oid, best_profit = "no_offer", 0.0
    for oid in ACTIVE_OFFER_IDS:
        spec = OFFER_CATALOG[oid]
        up = float(uplifts[f"pred_uplift_{oid}"])
        cost = spec.expected_cost(data["MonthlyCharges"])
        rev = round(up * ltv, 2)
        prof = round(rev - cost, 2)
        evals.append(
            {
                "offer_id": oid,
                "offer_name": spec.name,
                "predicted_uplift": round(up, 4),
                "expected_cost": cost,
                "expected_incremental_revenue": rev,
                "expected_net_profit": prof,
                "roi_pct": round((prof / cost * 100.0) if cost > 0 else 0.0, 2),
            }
        )
        if up >= 0.02 and prof > best_profit:
            best_profit = prof
            best_oid = oid
    return {
        "churn_probability": churn_prob,
        "pred_max_uplift": round(max_up, 4),
        "uplift_segment": seg,
        "recommended_offer": best_oid,
        "recommended_offer_name": OFFER_CATALOG[best_oid].name,
        "expected_net_profit": round(best_profit, 2),
        "offer_evaluations": evals,
    }


if __name__ == "__main__":
    main()
