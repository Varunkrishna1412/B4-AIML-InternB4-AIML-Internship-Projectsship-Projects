"""Integration tests for FastAPI decisioning endpoints."""

from fastapi.testclient import TestClient

from src.api.main import app


def test_fastapi_endpoints():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["customer_count"] == 7043

        overview = client.get("/api/v1/overview")
        assert overview.status_code == 200
        ov = overview.json()
        assert ov["total_customers"] == 7043
        assert ov["churn_metrics"]["pr_auc"] > 0.5

        custs = client.get("/api/v1/customers?limit=10")
        assert custs.status_code == 200
        c_data = custs.json()
        assert len(c_data["items"]) == 10

        score_resp = client.post(
            "/api/v1/predict/score",
            json={
                "customerID": "API-TEST-01",
                "tenure": 4,
                "Contract": "Month-to-month",
                "InternetService": "Fiber optic",
                "MonthlyCharges": 92.5,
                "nps_score": 5.5,
                "support_tickets_90d": 1,
                "unresolved_tickets": 0,
            },
        )
        assert score_resp.status_code == 200
        s_data = score_resp.json()
        assert 0.0 <= s_data["churn_probability"] <= 1.0
        assert len(s_data["offer_evaluations"]) == 4

        opt_resp = client.post(
            "/api/v1/optimize",
            json={"budget": 10000.0, "min_uplift": 0.02, "include_frontier": False},
        )
        assert opt_resp.status_code == 200
        o_data = opt_resp.json()
        assert o_data["budget_used"] <= 10000.0 + 1e-6
        assert o_data["expected_net_profit"] > 0

        ab_resp = client.post(
            "/api/v1/experiments/simulate",
            json={
                "experiment_name": "API Integration AB Test",
                "strategy": "uplift_optimized",
                "budget": 8000.0,
                "sample_size": 1000,
                "seed": 77,
            },
        )
        assert ab_resp.status_code == 200
        ab_data = ab_resp.json()
        assert ab_data["sample_size_total"] == 1000
