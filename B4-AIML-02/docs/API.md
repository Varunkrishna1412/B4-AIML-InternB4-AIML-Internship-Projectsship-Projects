# ChurnShield REST API Documentation

Base URL (local): `http://127.0.0.1:8000`
Interactive OpenAPI / Swagger UI: `http://127.0.0.1:8000/docs`

---

## Endpoints

### 1. Health Check
- **GET** `/health`
- Verifies API status, database connectivity, loaded ML artifacts, and customer row count.

### 2. Platform Overview
- **GET** `/api/v1/overview`
- Returns portfolio KPIs, segment counts, churn & uplift metrics, and latest PuLP optimization summary.

### 3. Model Evaluation Metrics
- **GET** `/api/v1/models/metrics`
- Returns Precision-Recall curve points, top feature importances, Two-Model vs. X-Learner Qini curves, and decile uplift tables.

### 4. Customer Portfolio Query
- **GET** `/api/v1/customers`
- Query parameters:
  - `segment`: `Persuadables | Sure Things | Lost Causes | Sleeping Dogs`
  - `contract`: `Month-to-month | One year | Two year`
  - `recommended_offer`: `no_offer | discount_15 | discount_25 | speed_upgrade | loyalty_bundle`
  - `min_churn`: float in `[0.0, 1.0]`
  - `search`: partial `customerID`
  - `sort_by`: column name (default `expected_net_profit`)
  - `limit` (1–500), `offset` (>=0)

### 5. Single Customer Detail
- **GET** `/api/v1/customers/{customer_id}`
- Returns complete feature profile, per-offer uplift scores, quadrant, and recommended offer.

### 6. Real-Time Customer Scoring
- **POST** `/api/v1/predict/score`
- Request body example:
```json
{
  "customerID": "CUST-NEW-001",
  "tenure": 6,
  "Contract": "Month-to-month",
  "InternetService": "Fiber optic",
  "MonthlyCharges": 89.5,
  "avg_monthly_gb": 185.0,
  "data_overage_count_6m": 2,
  "support_tickets_90d": 1,
  "unresolved_tickets": 0,
  "nps_score": 6.0
}
```
- Returns `churn_probability`, `uplift_two_model`, `uplift_x_learner`, `uplift_segment`, `recommended_offer`, and per-offer ROI evaluations.

### 7. PuLP Offer Optimization
- **POST** `/api/v1/optimize`
- Request body:
```json
{
  "budget": 25000.0,
  "min_uplift": 0.02,
  "max_offer_share": null,
  "include_frontier": true
}
```
- Solves the MILP under the given budget, persists the run, and returns offer breakdown + budget frontier vs. Naive Churn Targeting.

### 8. A/B Campaign Experimentation
- **GET** `/api/v1/experiments` — list persisted experiment runs.
- **POST** `/api/v1/experiments/simulate`
- Request body:
```json
{
  "experiment_name": "Q4 Fiber Uplift Test",
  "strategy": "uplift_optimized",
  "budget": 12500.0,
  "treatment_fraction": 0.5,
  "sample_size": 4000,
  "mde": 0.025,
  "seed": 42
}
```
- Supported `strategy` values: `uplift_optimized`, `naive_churn`, `random_discount`.
