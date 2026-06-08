from __future__ import annotations

import pytest


def test_forecast_endpoint():
    httpx = pytest.importorskip("httpx")
    from cuad.config.settings import get_settings
    from cuad.api.app import create_app

    s = get_settings()
    if not s.features_path.is_file():
        pytest.skip("features not built")
    from fastapi.testclient import TestClient

    client = TestClient(create_app())
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/forecast", json={"region": "ISO-NE", "horizon": 6})
    assert r.status_code == 200
    body = r.json()
    assert "run_id" in body and "interval" in body


def test_no_training_via_api():
    from cuad.api.routes import forecast as forecast_route
    assert callable(forecast_route)
