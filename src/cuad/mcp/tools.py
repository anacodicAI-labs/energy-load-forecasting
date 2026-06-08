from __future__ import annotations

from cuad.config.settings import get_settings
from cuad.orchestration.audit import load_artifact
from cuad.orchestration.pipeline_runner import run_pipeline


def forecast_load(region: str, horizon: int) -> dict:
    s = get_settings()
    if not s.features_path.is_file():
        raise FileNotFoundError("features.parquet missing; run build-data first")
    state = run_pipeline(region=region, horizon=horizon, ensure_data=False)
    return {
        "run_id": state["run_id"],
        "point": state["point"],
        "interval": state["interval"],
        "attribution": state["attribution"],
    }


def get_uncertainty_interval(run_id: str) -> dict:
    r4 = load_artifact(run_id, "r4_calibrate")
    if r4 is None:
        raise FileNotFoundError(f"run {run_id} not found")
    interval = r4.get("interval", {})
    return {
        "run_id": run_id,
        "lo": interval.get("lo"),
        "hi": interval.get("hi"),
        "q_hat": r4.get("q_hat"),
        "alpha": interval.get("alpha"),
    }


def explain_drivers(run_id: str) -> dict:
    r4 = load_artifact(run_id, "r4_calibrate")
    if r4 is None:
        raise FileNotFoundError(f"run {run_id} not found")
    attr = r4.get("attribution", {})
    per = attr.get("per_agent_deviation", {})
    summary = []
    for agent, devs in per.items():
        mean_dev = sum(devs) / len(devs) if devs else 0.0
        summary.append(f"{agent}: average deviation {mean_dev:+.1f} MW from consensus")
    return {
        "run_id": run_id,
        "attribution": attr,
        "summary": summary,
    }
