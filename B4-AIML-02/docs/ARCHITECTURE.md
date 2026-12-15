# ChurnShield Architecture & Technical Design

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    RAW["IBM Telco Dataset<br/>(7,043 subscribers)"] --> PREP["Data Enrichment &<br/>Causal Simulator<br/>(src/data/prepare_dataset.py)"]
    PREP --> CHURN["Churn GBDT Model<br/>LightGBM / HistGBM<br/>(PR-AUC Evaluated)"]
    PREP --> UPLIFT["Uplift Modeling Suite<br/>Two-Model & X-Learner<br/>(Qini AUC Evaluated)"]
    CHURN --> SEG["4-Quadrant Segmentation<br/>Persuadables / Sure Things /<br/>Lost Causes / Sleeping Dogs"]
    UPLIFT --> SEG
    SEG --> OPT["PuLP MILP Offer Optimizer<br/>Max Net Profit s.t. Budget"]
    OPT --> AB["A/B Experimentation Lab<br/>Power, Balance, Revenue & ROI"]
    OPT --> DB[("PostgreSQL / SQLite<br/>SQLAlchemy ORM")]
    AB --> DB
    DB --> API["FastAPI Decisioning Engine<br/>(src/api/main.py)"]
    API --> UI["Streamlit Campaign Dashboard<br/>(dashboard/app.py)"]
```

## 2. Data Model & Enrichment

The base IBM Telco dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) is cleaned (`TotalCharges` coerced for `tenure=0`) and enriched into 34 model features across four domains:

- **Customer & Plan Profile**: demographics, tenure, `Contract`, `InternetService`, security/backup/tech support add-ons, streaming flags.
- **Usage History**: `avg_monthly_gb`, `usage_trend_3m_pct`, `avg_call_minutes`, `dropped_call_rate`, `data_overage_count_6m`.
- **Billing & Value**: `MonthlyCharges`, `TotalCharges`, `late_payments_6m`, `billing_dispute_flag`, `price_sensitivity_score`, `estimated_ltv_12m` (12-month gross margin LTV at 72% telecom margin).
- **Support Interactions**: `support_tickets_90d`, `unresolved_tickets`, `nps_score`, `days_since_last_contact`.
- **Historical Retention Pilot**: observational treatment indicator $T \in \{0, 1\}$, propensity score $e(x)$, assigned retention offer $k$, and post-campaign retention outcome $Y \in \{0, 1\}$.

## 3. Machine Learning & Causal Uplift Pipeline

### 3.1 Churn Prediction (`src/models/churn_model.py`)
- Compares **LightGBM** and **HistGradientBoosting** pipelines with 5-fold stratified cross-validation.
- Selects the champion model by **Precision-Recall AUC (PR-AUC)**, alongside ROC-AUC, Brier Score, F1 at optimal threshold, Precision@20%, and Recall@20%.

### 3.2 Uplift Modeling (`src/models/uplift_model.py`)
1. **Two-Model (T-Learner)**:
   $$\hat{\tau}_{\text{T}}(x) = \hat{\mu}_1(x) - \hat{\mu}_0(x)$$
2. **X-Learner (Künzel et al., 2019)**:
   - Stage 1: Fit outcome models $\hat{\mu}_0(x)$ (control) and $\hat{\mu}_1(x)$ (treated).
   - Stage 2: Impute individual treatment effects $\tilde{D}_i^1 = Y_i^1 - \hat{\mu}_0(X_i^1)$ and $\tilde{D}_i^0 = \hat{\mu}_1(X_i^0) - Y_i^0$; fit CATE regressors $\hat{\tau}_1(x), \hat{\tau}_0(x)$.
   - Stage 3: Combine via propensity model $\hat{e}(x) = P(T=1 \mid X=x)$:
     $$\hat{\tau}_{\text{X}}(x) = \hat{e}(x)\hat{\tau}_0(x) + (1 - \hat{e}(x))\hat{\tau}_1(x)$$
3. **Multi-Offer CATE Matrix**: Separate per-offer X-Learners estimate $\hat{\tau}_{i,k}$ for `discount_15`, `discount_25`, `speed_upgrade`, and `loyalty_bundle`.

## 4. PuLP MILP Offer Optimization (`src/optimization/offer_optimizer.py`)

For customer $i \in \{1,\dots,N\}$ and retention offer $k \in \mathcal{K}$, binary decision variable $x_{i,k} \in \{0, 1\}$:

$$\max_{x} \sum_{i=1}^{N} \sum_{k \in \mathcal{K}} \left( \hat{\tau}_{i,k} \cdot \text{LTV}_i - c_{i,k} \right) x_{i,k}$$

Subject to:
- **Budget limit**: $\sum_{i,k} c_{i,k} x_{i,k} \le B$
- **Single offer per customer**: $\sum_{k} x_{i,k} \le 1 \quad \forall i$
- **Minimum uplift guard**: $x_{i,k} = 0$ whenever $\hat{\tau}_{i,k} < \tau_{\min}$ or net profit $\le 0$ (automatically excludes Sure Things, Lost Causes, and Sleeping Dogs).
- **Optional offer capacity cap**: $\sum_i x_{i,k} \le \alpha_{\max} N$.

## 5. Database Schema (`src/db/models.py`)

- `customer_decisions`: Customer attributes, churn probability, Two-Model & X-Learner uplift scores, per-offer uplift estimates, uplift quadrant segment, and latest recommended offer.
- `optimization_runs`: Persisted MILP run parameters, budget utilization, expected incremental revenue, and ROI JSON payloads.
- `ab_experiments`: Persisted randomized A/B campaign simulations with power checks, SMD balance checks, statistical significance, and segment-level incremental profit.
