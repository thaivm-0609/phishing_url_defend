"""Kiểm thử endpoint bằng httpx.AsyncClient, không cần Redis đang chạy."""

from __future__ import annotations

import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

from src.api.main import app
from src.config import reset_settings


@pytest.fixture
async def client(tmp_path, monkeypatch):
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("PROCESSED_DATA_DIR", str(tmp_path / "processed"))
    monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("RAW_DATA_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:1/0")
    reset_settings()
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as async_client:
            yield async_client


@pytest.mark.asyncio
async def test_demo_page_lists_four_models(client):
    response = await client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    page = response.text
    assert 'id="model"' in page
    for model_name in ("xgboost", "random_forest", "decision_tree", "logistic_regression"):
        assert f'value="{model_name}"' in page


@pytest.mark.asyncio
async def test_health_reports_four_models(client):
    response = await client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert set(body["models"]) == {
        "xgboost",
        "random_forest",
        "decision_tree",
        "logistic_regression",
    }
    assert body["status"] == "degraded"
    assert body["redis"] is False


@pytest.mark.asyncio
async def test_scan_without_models_returns_503(client):
    response = await client.post(
        "/api/v1/scan",
        json={"url": "https://example.com/login", "use_network_features": False},
    )
    assert response.status_code == 503


@pytest.mark.asyncio
async def test_scan_rejects_unknown_model(client):
    response = await client.post(
        "/api/v1/scan",
        json={"url": "https://example.com", "model_override": "svm", "use_network_features": False},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_scan_and_benchmark_endpoints(client, tmp_path):
    class _FakeService:
        def predict_url(self, url, model_name, use_network):
            return {
                "url": url,
                "model_used": model_name or "xgboost",
                "risk_score": 88.0,
                "classification": "MALICIOUS",
                "threshold_used": 0.75,
                "latency_ms": 1.5,
                "is_cached": False,
                "top_contributing_factors": [
                    {"feature": "f_len_url", "contribution": 0.4, "value": 24.0}
                ],
            }

    app.state.service = _FakeService()
    response = await client.post(
        "/api/v1/scan",
        json={
            "url": "https://login.example.tk/verify",
            "use_network_features": False,
            "model_override": "random_forest",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["classification"] == "MALICIOUS"
    assert body["model_used"] == "random_forest"
    assert 0 <= body["risk_score"] <= 100

    table = pd.DataFrame(
        [
            {"Model Name": "XGBoost", "F1-Score": 0.91, "ROC-AUC": 0.95},
            {"Model Name": "Logistic Regression", "F1-Score": 0.72, "ROC-AUC": 0.80},
        ]
    )
    table.to_csv(tmp_path / "model_comparison_metrics.csv", index=False)
    benchmark = await client.get("/api/v1/models/benchmark")
    assert benchmark.status_code == 200
    summary = benchmark.json()["metrics_summary"]
    assert summary[0]["Model Name"] == "XGBoost"
    assert summary[0]["F1-Score"] == pytest.approx(0.91)
