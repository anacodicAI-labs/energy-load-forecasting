from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cuad.config.settings import get_settings
from cuad.orchestration.artifact_layout import CUAD_BUNDLE_LAYOUT, index_path, run_dir


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def append_telemetry(run_path: Path, event: dict[str, Any]) -> None:
    tel = run_path / CUAD_BUNDLE_LAYOUT["telemetry"]
    tel.parent.mkdir(parents=True, exist_ok=True)
    with tel.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, default=str) + "\n")


def persist_run_bundle(run_id: str, bundle: dict[str, Any], *, manifest_extra: dict | None = None) -> tuple[str, dict]:
    s = get_settings()
    rd = run_dir(s.runs_path, run_id)
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "meta").mkdir(exist_ok=True)

    written: list[str] = []
    for key, filename in CUAD_BUNDLE_LAYOUT.items():
        if key == "telemetry":
            continue
        payload = bundle.get(key)
        if payload is None:
            continue
        _write_json(rd / filename, payload)
        written.append(filename)

    manifest = {
        "run_id": run_id,
        "layout_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifacts": written,
        **(manifest_extra or {}),
    }
    _write_json(index_path(s.runs_path, run_id), manifest)
    return str(rd), manifest


def load_artifact(run_id: str, key: str) -> Any:
    s = get_settings()
    path = run_dir(s.runs_path, run_id) / CUAD_BUNDLE_LAYOUT[key]
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_run_bundle(run_id: str) -> dict[str, Any]:
    s = get_settings()
    rd = run_dir(s.runs_path, run_id)
    if not rd.is_dir():
        return {}
    out: dict[str, Any] = {}
    for key, filename in CUAD_BUNDLE_LAYOUT.items():
        if key == "telemetry":
            tel = rd / filename
            if tel.is_file():
                out["telemetry"] = [json.loads(line) for line in tel.read_text().splitlines() if line.strip()]
            continue
        p = rd / filename
        if p.is_file():
            out[key] = json.loads(p.read_text(encoding="utf-8"))
    idx = rd / "meta" / "index.json"
    if idx.is_file():
        out["meta"] = json.loads(idx.read_text(encoding="utf-8"))
    return out
