from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from cuad.api.sse import sse_event_stream
from cuad.config.settings import get_settings
from cuad.orchestration.audit import load_run_bundle
from cuad.orchestration.pipeline_runner import run_pipeline


class ForecastRequest(BaseModel):
    region: str = "ISO-NE"
    horizon: int = 24
    operator_hint: str | None = None


router = APIRouter()


@router.get("/health")
def health():
    s = get_settings()
    return {
        "status": "ok",
        "features_ready": s.features_path.is_file(),
        "region": s.data_region,
    }


@router.post("/forecast")
def forecast(body: ForecastRequest):
    s = get_settings()
    if not s.features_path.is_file():
        raise HTTPException(status_code=409, detail="features.parquet missing; run build-data first")
    state = run_pipeline(
        region=body.region,
        horizon=body.horizon,
        ensure_data=False,
        operator_hint=body.operator_hint,
    )
    return {
        "run_id": state["run_id"],
        "point": state["point"],
        "interval": state["interval"],
        "attribution": state["attribution"],
    }


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    bundle = load_run_bundle(run_id)
    if not bundle:
        raise HTTPException(status_code=404, detail="run not found")
    return bundle


@router.get("/runs/{run_id}/events")
async def run_events(run_id: str):
    bundle = load_run_bundle(run_id)
    if not bundle:
        raise HTTPException(status_code=404, detail="run not found")
    meta = bundle.get("meta", {})
    region = meta.get("region", get_settings().data_region)
    horizon = meta.get("horizon", 24)

    async def replay():
        for ev in bundle.get("telemetry", []):
            yield f"data: {json.dumps(ev, default=str)}\n\n"
        yield f"data: {json.dumps({'stage': 'complete', 'run_id': run_id})}\n\n"

    return StreamingResponse(replay(), media_type="text/event-stream")


@router.get("/forecast/events")
async def forecast_sse(region: str = "ISO-NE", horizon: int = 24):
    s = get_settings()
    if not s.features_path.is_file():
        raise HTTPException(status_code=409, detail="features.parquet missing")
    return StreamingResponse(
        sse_event_stream(region, horizon),
        media_type="text/event-stream",
    )
