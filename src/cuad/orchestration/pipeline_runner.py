from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

from cuad.config.settings import get_settings
from cuad.orchestration.artifact_layout import CUAD_BUNDLE_LAYOUT, run_dir
from cuad.orchestration.audit import load_artifact
from cuad.orchestration.graph import build_graph
from cuad.orchestration.nodes import r3_aggregate, r4_calibrate, r5_output, r2_panel
from cuad.orchestration.state import ForecastState

STAGE_ORDER = ("r1_ingest", "r2_panel", "r3_aggregate", "r4_calibrate", "r5_output")
STAGE_FN = {
    "r1_ingest": None,
    "r2_panel": r2_panel,
    "r3_aggregate": r3_aggregate,
    "r4_calibrate": r4_calibrate,
    "r5_output": r5_output,
}


def resolve_stage(stage: str) -> str:
    """Map a user-facing stage name to its STAGE_ORDER entry.

    Accepts the full name ("r3_aggregate"), the short form ("r3", "R3"), the
    bare number ("3") or the suffix ("aggregate").
    """
    key = str(stage).strip().lower()
    if key in STAGE_ORDER:
        return key
    if key.isdigit():
        key = f"r{key}"
    for name in STAGE_ORDER:
        short, _, suffix = name.partition("_")
        if key in (short, suffix):
            return name
    raise ValueError(f"Unknown stage {stage!r}; expected r1..r5 or one of {STAGE_ORDER}")


def _telemetry(stage: str, detail: str = "") -> dict:
    return {"stage": stage, "ts": datetime.now(timezone.utc).isoformat(), "detail": detail}


def hydrate_from_run(from_run: str, start_stage: str) -> ForecastState:
    s = get_settings()
    idx = STAGE_ORDER.index(start_stage)
    meta_path = run_dir(s.runs_path, from_run) / "meta" / "index.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Run {from_run} not found")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    new_id = uuid.uuid4().hex[:12]
    state: ForecastState = {
        "run_id": new_id,
        "region": meta.get("region", s.data_region),
        "horizon": meta.get("horizon", 24),
        "config_hash": meta.get("config_hash"),
        "telemetry": [],
    }
    if idx == 0:
        return state
    if idx > 0:
        r1 = load_artifact(from_run, "r1_features")
        if r1:
            state["features_ref"] = r1.get("features_ref")
            state["splits_ref"] = r1.get("splits_ref")
            state["config_hash"] = r1.get("config_hash") or state.get("config_hash")
    if idx > 1:
        r2 = load_artifact(from_run, "r2_panel")
        if r2 is None:
            raise FileNotFoundError(f"r2_panel.json missing for resume at {start_stage}")
        state["agent_outputs"] = r2
    if idx > 2:
        r3 = load_artifact(from_run, "r3_aggregate")
        if r3:
            state["point"] = r3.get("point")
            state["disagreement"] = r3.get("disagreement")
    if idx > 3:
        r4 = load_artifact(from_run, "r4_calibrate")
        if r4:
            state["interval"] = r4.get("interval")
            state["attribution"] = r4.get("attribution")
            state["_q_hat"] = r4.get("q_hat")
    return state


def run_pipeline(
    *,
    region: str = "ISO-NE",
    horizon: int = 24,
    dry_run: bool = False,
    run_id: str | None = None,
    ensure_data: bool = True,
    from_run: str | None = None,
    stage: str | None = None,
    operator_hint: str | None = None,
    gate_decision: str | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> ForecastState:
    s = get_settings().model_copy(update={"data_region": region})
    run_id = run_id or uuid.uuid4().hex[:12]

    if dry_run:
        state: ForecastState = {
            "run_id": run_id,
            "region": region,
            "horizon": horizon,
            "dry_run": True,
            "telemetry": [_telemetry("dry_run", "validated wiring")],
        }
        state["audit_path"] = str(s.runs_path / run_id)
        return state

    if from_run and stage:
        start = resolve_stage(stage)
        state = hydrate_from_run(from_run, start)
        state["run_id"] = run_id
        state["region"] = region
        state["horizon"] = horizon
        idx = STAGE_ORDER.index(start)
        for st in STAGE_ORDER[idx:]:
            fn = STAGE_FN[st]
            if fn is None:
                from cuad.orchestration.nodes import r1_ingest

                state = r1_ingest(state)
            else:
                state = fn(state)
            if on_progress:
                on_progress({"stage": st, "run_id": run_id})
        return state

    state = {
        "run_id": run_id,
        "region": region,
        "horizon": horizon,
        "operator_hint": operator_hint,
        "gate_decision": gate_decision,
        "telemetry": [],
    }
    if ensure_data and not s.features_path.is_file():
        from cuad.data.feature_builder import build_dataset

        build_dataset(s)

    graph = build_graph()
    if on_progress:
        for st in STAGE_ORDER:
            on_progress({"stage": st, "status": "starting", "run_id": run_id})
    result = graph.invoke(state)
    if on_progress:
        on_progress({"stage": "done", "run_id": run_id, "audit_path": result.get("audit_path")})
    return result
