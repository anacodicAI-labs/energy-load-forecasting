"""Forecast store: every forecast the evaluation needs, generated once.

One table per horizon, one row per (split, origin, lead):

    split        "calibration" or "test"
    origin       row position of the origin in that split
    issued_at    UTC timestamp of the first forecast hour (local midnight by default)
    lead         1 .. horizon
    timestamp    UTC timestamp of the forecast hour
    y_true       observed load
    vol24        24 h rolling std of load known at issue time (load_roll_std_24 at the origin)
    regime       the hour's operating regime (event_flag: holiday / heatwave /
                 cold_snap, else "normal"); reporting only, no model reads it
    temp_c       the hour's observed temperature, for the coverage-by-difficulty
                 report only (older stores lack it; the report joins it from the
                 feature table)
    pred__<m>    panel member m's forecast (what it returned, fallbacks included;
                 NaN if it raised)
    status__<m>  "" if usable, else "error" / "stub" / "fallback"
                 (aggregate.degraded_reason); the panel only uses ""
    ms__<m>      m's predict time for this origin, ms
    q<level>__<m> m's own quantile forecasts, where it reports them
    base__<b>    external baselines (seasonal_naive, ets, prophet, nbeats), test rows only

plus a JSON sidecar with the panel, fit times, origins, splits, settings and
hardware. ``cuad.eval.store_eval`` computes every table, interval and ablation
from this file with no further training.
"""

from __future__ import annotations

import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cuad.agents.base import FEATURE_COLS
from cuad.config.settings import Settings, get_settings
from cuad.data.splits import load_splits, slice_by_split
from cuad.eval.baselines import (
    _origin_inputs,
    _train_panel_once,
    forecast_origins,
    rolling_origin_eval,
)
from cuad.uncertainty.aggregate import degraded_reason

STORE_VERSION = 1
BASELINE_METHODS = ("seasonal_naive", "ets", "prophet", "nbeats")


def hardware_summary() -> dict:
    """Where the forecasts were made (paper Table 5): platform, cores, GPU."""
    import os
    import platform

    info = {
        "platform": platform.platform(),
        "processor": _cpu_model() or platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "nslots": os.environ.get("NSLOTS"),  # cores granted by SGE (-pe omp N)
        "gpu": None,
    }
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def _cpu_model() -> str | None:
    """The CPU's marketing name (Linux /proc/cpuinfo, macOS sysctl), for Table 5."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
            cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _git_dirty() -> bool | None:
    """True when tracked files under code/ differ from the commit ``_git_commit`` names.

    Then that commit alone does not reproduce the store. Changes outside code/
    (other projects in the repo) are ignored. None when git is unavailable.
    """
    code_root = Path(__file__).resolve().parents[3]
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", str(code_root)],
            capture_output=True, text=True, timeout=10, cwd=code_root,
        )
        if out.returncode != 0:
            return None
        return bool(out.stdout.strip())
    except Exception:
        return None


def regime_label(flag: Any) -> str:
    """event_flag -> regime name; missing means a normal hour."""
    if flag is None or (isinstance(flag, float) and math.isnan(flag)) or flag is pd.NA:
        return "normal"
    return str(flag)


def member_device(agent: Any) -> str:
    """Where a fitted member runs: its ``device`` attribute (torch members), else cpu."""
    return str(getattr(agent, "device", None) or "cpu")


def store_paths(directory: Path | str, horizon: int) -> tuple[Path, Path]:
    d = Path(directory)
    return d / f"h{horizon}.parquet", d / f"h{horizon}.meta.json"


def _panel_block(
    fitted_panel: list,
    history_df: pd.DataFrame,
    target_df: pd.DataFrame,
    horizon: int,
    split: str,
    origins: list[int],
) -> pd.DataFrame:
    """Every member's forecast at every origin of one split, one row per lead."""
    has_ts = "timestamp" in target_df.columns
    rows: list[dict[str, Any]] = []
    for o in origins:
        ctx, future = _origin_inputs(history_df, target_df, o, horizon)
        window = target_df.iloc[o: o + horizon]
        ts = list(pd.to_datetime(window["timestamp"], utc=True)) if has_ts else [pd.NaT] * horizon
        vol = float(target_df["load_roll_std_24"].iloc[o]) if "load_roll_std_24" in target_df.columns else math.nan
        flags = window["event_flag"].tolist() if "event_flag" in window.columns else [None] * horizon
        temps = window["temp_c"].astype(float).tolist() if "temp_c" in window.columns else [math.nan] * horizon
        block = [
            {
                "split": split,
                "origin": int(o),
                "issued_at": ts[0],
                "lead": k + 1,
                "timestamp": ts[k],
                "y_true": float(window["load_mw"].iloc[k]),
                "vol24": vol,
                "regime": regime_label(flags[k]),
                "temp_c": temps[k],
            }
            for k in range(horizon)
        ]
        for agent in fitted_panel:
            name = agent.name
            try:
                out = agent.predict(ctx, horizon, future=future)
            except Exception:
                for r in block:
                    r[f"pred__{name}"], r[f"status__{name}"], r[f"ms__{name}"] = math.nan, "error", math.nan
                continue
            status = degraded_reason(out)
            y_hat = list(out.y_hat)[:horizon] + [math.nan] * max(0, horizon - len(out.y_hat))
            for k, r in enumerate(block):
                r[f"pred__{name}"] = float(y_hat[k])
                r[f"status__{name}"] = status
                r[f"ms__{name}"] = float(out.latency_ms)
            for level, seq in (out.quantiles or {}).items():
                if len(seq) >= horizon:
                    for k, r in enumerate(block):
                        r[f"q{float(level):g}__{name}"] = float(seq[k])
        rows.extend(block)
    return pd.DataFrame(rows)


def _check_calibration_usable(store: pd.DataFrame, names: list[str]) -> None:
    """Fail fast: a member unusable at every calibration origin is a broken setup."""
    cal = store[(store["split"] == "calibration") & (store["lead"] == 1)]
    if cal.empty:
        return
    never = [n for n in names if (cal[f"status__{n}"] != "").all()]
    if never:
        reasons = {n: cal[f"status__{n}"].value_counts().to_dict() for n in never}
        raise RuntimeError(
            f"panel member(s) {never} produced no usable forecast at any of the {len(cal)} "
            f"calibration origins: {reasons}. Install the backend or remove them from "
            "PANELCAST_AGENTS_PANEL."
        )


def save_forecasts(store: pd.DataFrame, meta: dict, directory: Path | str) -> tuple[Path, Path]:
    data_path, meta_path = store_paths(directory, meta["horizon"])
    data_path.parent.mkdir(parents=True, exist_ok=True)
    store.to_parquet(data_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return data_path, meta_path


def load_forecasts(directory: Path | str, horizon: int) -> tuple[pd.DataFrame, dict]:
    data_path, meta_path = store_paths(directory, horizon)
    if not data_path.is_file():
        raise FileNotFoundError(f"no forecast store at {data_path}; run `python main.py forecast` first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("version") != STORE_VERSION:
        raise ValueError(f"{data_path} is store version {meta.get('version')}, this code reads {STORE_VERSION}")
    return pd.read_parquet(data_path), meta


def generate_forecasts(
    features: pd.DataFrame,
    horizon: int,
    *,
    settings: Settings | None = None,
    fitted_panel: list | None = None,
    baselines: tuple[str, ...] = BASELINE_METHODS,
    save_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Train the panel once, forecast every calibration and test origin, run the baselines.

    The store is saved after the panel (so a killed baseline run keeps it) and
    again after the baselines. A baseline that fails is left out and its error
    recorded in ``meta["baseline_errors"]``; a panel member that is unusable at
    every calibration origin stops the run before the expensive part.
    """
    s = settings or get_settings()
    spec = load_splits(s.splits_path)
    train_df = slice_by_split(features, spec, "train")
    cal_df = slice_by_split(features, spec, "calibration")
    test_df = slice_by_split(features, spec, "test")

    panel = fitted_panel if fitted_panel is not None else _train_panel_once(train_df, horizon)
    names = [a.name for a in panel]
    cal_origins, _ = forecast_origins(cal_df, horizon, s.eval_roll_step, s.origin_hour())
    test_origins, spacing = forecast_origins(test_df, horizon, s.eval_roll_step, s.origin_hour())

    print(f"[store] h={horizon}: panel {names} | {len(cal_origins)} calibration + {len(test_origins)} test origins", flush=True)
    cal_block = _panel_block(panel, train_df, cal_df, horizon, "calibration", cal_origins)
    _check_calibration_usable(cal_block, names)
    history = pd.concat([train_df, cal_df], ignore_index=True)
    test_block = _panel_block(panel, history, test_df, horizon, "test", test_origins)
    store = pd.concat([cal_block, test_block], ignore_index=True)

    meta: dict[str, Any] = {
        "version": STORE_VERSION,
        "horizon": horizon,
        "region": spec.region,
        "panel": names,
        "fit_seconds": {a.name: getattr(a, "fit_seconds", None) for a in panel},
        "devices": {a.name: member_device(a) for a in panel},
        "origins": {
            "origin_hour_local": s.origin_hour(),
            "spacing_h": spacing,
            "n_calibration": len(cal_origins),
            "n_test": len(test_origins),
        },
        "splits": spec.model_dump(),
        "feature_cols": [c for c in FEATURE_COLS if c in features.columns],
        "baselines": [],
        "baseline_errors": {},
        "settings": {
            "panel": s.panel,
            "use_tuned_params": s.use_tuned_params,
            "foundation_model": s.foundation_model,
            "seed": s.seed,
            "eval_origin_hour": s.eval_origin_hour,
            "eval_roll_step": s.eval_roll_step,
        },
        "hardware": hardware_summary(),
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "fold": s.fold or None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if save_dir is not None:
        save_forecasts(store, meta, save_dir)

    test_rows = (store["split"] == "test").to_numpy()
    y_test = store.loc[test_rows, "y_true"].to_numpy()
    for method in baselines:
        try:
            raw = rolling_origin_eval(
                method, features, horizon,
                train_df=train_df, cal_df=cal_df, test_df=test_df, step=s.eval_roll_step,
            )
            if not np.array_equal(np.asarray(raw["y_true"], dtype=float), y_test):
                raise RuntimeError("scored different hours from the panel")
            store.loc[test_rows, f"base__{method}"] = np.asarray(raw["point"], dtype=float)
            meta["baselines"].append(method)
            print(f"[store] baseline {method} done", flush=True)
        except Exception as exc:
            meta["baseline_errors"][method] = f"{type(exc).__name__}: {exc}"
            print(f"[store] baseline {method} FAILED: {exc}", flush=True)

    if save_dir is not None:
        save_forecasts(store, meta, save_dir)
    return store, meta
