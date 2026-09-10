from __future__ import annotations

from cuad.mcp.server import mcp_tools_manifest, _dispatch


def test_mcp_tools_manifest():
    names = {t["name"] for t in mcp_tools_manifest()}
    assert names == {"forecast_load", "get_uncertainty_interval", "explain_drivers"}
    assert "train" not in names


def test_forecast_load_tool():
    import pytest
    from cuad.config.settings import get_settings

    if not get_settings().features_path.is_file():
        pytest.skip("features not built")
    result = _dispatch("forecast_load", {"region": "ISO-NE", "horizon": 6})
    assert "run_id" in result and "interval" in result
