# ChurnShield: Telecom Retention Decisioning Platform

**ChurnShield** is an end-to-end AI/ML retention decisioning system for telecom operators. Instead of blindly offering retention discounts to high-churn-risk subscribers—many of whom would stay anyway (**Sure Things**) or leave regardless (**Lost Causes**)—ChurnShield predicts **individualized causal uplift** across multiple retention offers, solves a **budget-constrained Mixed-Integer Linear Program (PuLP)** to maximize net ROI, validates impact through a **stratified A/B experimentation engine**, and serves real-time decisions through **FastAPI** and an interactive **Streamlit** campaign management dashboard backed by **PostgreSQL / SQLAlchemy**.

---

## Key Capabilities & Milestones

1. **Telecom Data Enrichment & Causal Simulation** (`src/data/prepare_dataset.py`)
   - Cleans the IBM Telco Customer Churn dataset (`data_raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, 7,043 subscribers).
   - Enriches records with telecom **usage history** (`avg_monthly_gb`, `usage_trend_3m_pct`, `avg_call_minutes`, `dropped_call_rate`, `data_overage_count_6m`), **billing signals** (`late_payments_6m`, `billing_dispute_flag`, `price_sensitivity_score`, `estimated_ltv_12m`), and **support interactions** (`support_tickets_90d`, `unresolved_tickets`, `nps_score`, `days_since_last_contact`).
   - Simulates a historical multi-offer retention pilot with heterogeneous treatment effects across four canonical quadrants: **Persuadables**, **Sure Things**, **Lost Causes**, and **Sleeping Dogs**.

2. **Gradient Boosted Churn Prediction** (`src/models/churn_model.py`)
   - Benchmarks **LightGBM** and **HistGradientBoosting** pipelines with 5-fold stratified CV.
   - Champion (`HistGradientBoosting`): **PR-AUC = 0.8359** (baseline churn rate 0.2652), **ROC-AUC = 0.9408**, **Brier Score = 0.0900**, **Precision@Top20% = 0.8210**.

3. **Uplift Modeling (Two-Model & X-Learner)** (`src/models/uplift_model.py`)
   - Compares **Two-Model (T-Learner)** vs. **X-Learner** (propensity-weighted imputed CATE) plus per-offer X-Learners across `discount_15`, `discount_25`, `speed_upgrade`, and `loyalty_bundle`.
   - Holdout Evaluation:
     - **X-Learner**: **Qini AUC = 17.0835**, **Uplift@Top20% = +23.80 pp** (vs. Naive Churn Risk@20% = +16.08 pp)
     - **Two-Model (T-Learner)**: **Qini AUC = 14.8064**, **Uplift@Top20% = +21.14 pp**
     - Out-of-sample Top Decile observed uplift = **+32.29 pp**

4. **PuLP MILP Offer Optimization Engine** (`src/optimization/offer_optimizer.py`)
   - Maximizes expected net incremental profit $\sum (\hat{\tau}_{i,k} \cdot \text{LTV}_i - c_{i,k}) x_{i,k}$ subject to campaign budget limits and one-offer-per-customer constraints.
   - Under a **\$25,000** budget: targets **599 customers** across `Free Speed & Data Upgrade` (435), `15% Bill Discount` (102), and `VIP Care + OTT Bundle` (62), generating **\$187,893.41** expected net profit (**751.6% ROI**) vs. **\$2,835.88** (**11.35% ROI**) for Naive Churn-Risk targeting.

5. **A/B Campaign Experimentation Framework** (`src/experimentation/ab_testing.py`)
   - Stratified randomization, power analysis (80% power, $\alpha=0.05$), covariate balance diagnostics (SMD), two-proportion z-test, Welch revenue test, and segment-level incremental revenue.
   - Simulated A/B test (`\$12,500` treatment arm budget): Uplift + PuLP MILP achieves **\$42,934.97** net incremental profit vs. **\$917.86** for Naive Churn-Risk targeting.

6. **FastAPI Decisioning Engine & Streamlit Dashboard** (`src/api/main.py`, `dashboard/app.py`)
   - REST API with Swagger docs (`/docs`), single-customer real-time scoring, live PuLP optimization, and persisted A/B simulation history in PostgreSQL/SQLite.
   - 5-tab interactive Streamlit + Plotly campaign management dashboard.

---

## Project Structure

```text
├── data_raw/                    # Raw IBM Telco Customer Churn CSV
├── data/                        # Enriched & scored datasets + SQLite DB
├── artifacts/                   # Trained joblib models & evaluation JSONs
├── docs/
│   ├── ARCHITECTURE.md          # System architecture & math specifications
│   ├── API.md                   # FastAPI REST endpoints & schemas
│   └── PRESENTATION_AND_REFLECTION.md
├── src/
│   ├── config.py                # Offer catalog, paths, DB URL
│   ├── pipeline.py              # End-to-end training, optimization & DB seeding
│   ├── data/prepare_dataset.py  # Cleaning, enrichment & causal pilot generation
│   ├── models/churn_model.py    # GBDT churn prediction (PR-AUC)
│   ├── models/uplift_model.py   # Two-Model & X-Learner + Qini evaluation
│   ├── optimization/offer_optimizer.py  # PuLP MILP offer optimizer
│   ├── experimentation/ab_testing.py    # Stratified A/B simulator & stats
│   ├── db/                      # SQLAlchemy models & PostgreSQL/SQLite engine
│   └── api/                     # FastAPI application & Pydantic schemas
├── dashboard/app.py             # Interactive Streamlit campaign dashboard
├── tests/                       # Unit & FastAPI integration test suite
├── Dockerfile
└── docker-compose.yml           # PostgreSQL 16 + FastAPI + Streamlit stack
```

---

## Quickstart (Local)

```bash
# 1. Create virtual environment & install dependencies
uv venv .venv --python 3.11
.venv\Scripts\activate      # Windows (or: source .venv/bin/activate on Linux/macOS)
uv pip install -r requirements.txt

# 2. Run the end-to-end ML training, optimization & DB seeding pipeline
python -m src.pipeline

# 3. Start the FastAPI Decisioning Engine (port 8000)
uvicorn src.api.main:app --reload --port 8000

# 4. In a new terminal, launch the Interactive Streamlit Dashboard (port 8501)
streamlit run dashboard/app.py
```

Open:
- **Streamlit Dashboard**: `http://localhost:8501`
- **FastAPI OpenAPI Docs**: `http://localhost:8000/docs`

---

## Docker Compose (with PostgreSQL 16)

```bash
docker compose up --build
```

This starts PostgreSQL 16 (`5432`), FastAPI (`8000`), and the Streamlit dashboard (`8501`) automatically.

---

## Running Tests

```bash
pytest -v
```
