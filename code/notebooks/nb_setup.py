"""Bootstrap, data and display helpers for the notebooks in this directory.

Put this at the top of every notebook::

    from pathlib import Path
    import sys

    ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src" / "cuad").is_dir())
    sys.path[:0] = [str(ROOT / "notebooks"), str(ROOT / "src"), str(ROOT)]

    import nb_setup
    nb_setup.init()

Nothing here reimplements forecasting logic. It wires up ``sys.path``, ``.env``
and logging, and wraps the two things that bite in a long-lived kernel:

* ``get_settings()`` is ``lru_cache``d and read by almost every function in
  ``cuad`` (``fit_agent``, ``build_panel``, ``spread``, the R1-R5 nodes, the
  eval runner). Assigning to a ``Settings`` object you hold changes nothing for
  them. ``use_settings(panel="ridge,lightgbm")`` sets the real environment
  variable (``PANELCAST_AGENTS_PANEL``) and clears the cache, which is what the
  test-suite fixtures do too.
* The CLI, pipeline, API and eval runner read ``features.parquet`` and
  ``splits.json`` from ``Settings.features_path``. ``use_sandbox()`` points
  ``project_root`` at ``notebooks/_sandbox/<name>`` so a notebook can stage a
  dataset, run the pipeline and write ``runs/`` and ``results/`` without
  touching ``code/data`` or ``code/results``. ``leave_sandbox()`` undoes it.

``load_frames()`` returns the train / calibration / test frames either from the
real ``features.parquet`` on disk or, when there is none, from the project's own
synthetic generators run through the same ``build_features`` +
``assert_no_leakage`` + split + ``tag_regimes`` path that ``build_dataset``
uses. The synthetic path splits 70/15/15 by rows (``make_temporal_splits``),
because 180 synthetic days can't hold the calendar-year split the real build
uses. Synthetic numbers prove the wiring, not the accuracy.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

__all__ = [
    "init",
    "repo_root",
    "use_settings",
    "use_sandbox",
    "leave_sandbox",
    "settings_report",
    "env_report",
    "have_env",
    "dependency_report",
    "agent_table",
    "panel_warnings",
    "Frames",
    "load_frames",
    "stage_dataset",
    "show",
    "md",
    "preview",
    "timed",
    "plot_window",
]

NOTEBOOK_DIR = Path(__file__).resolve().parent
SANDBOX_DIR = NOTEBOOK_DIR / "_sandbox"


def repo_root() -> Path:
    """Return the code root (the directory containing ``src/cuad``)."""
    for base in (NOTEBOOK_DIR, *NOTEBOOK_DIR.parents):
        if (base / "src" / "cuad").is_dir():
            return base
    raise RuntimeError(f"Could not locate the cuad code root from {NOTEBOOK_DIR}")


def init(*, load_env: bool = True, quiet_libs: bool = True) -> Path:
    """Load ``code/.env`` into the environment, quiet noisy libraries, return the code root.

    ``Settings`` reads ``code/.env`` on its own; loading it here as well (without
    overriding anything already set) is only so ``have_env`` and the live-check
    cells can see the same credentials the settings do.
    """
    root = repo_root()
    if load_env:
        try:
            from dotenv import load_dotenv

            load_dotenv(root / ".env", override=False)
        except ImportError:
            print("python-dotenv not installed; relying on the ambient environment")

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s", force=True)
    if quiet_libs:
        # Prophet/cmdstanpy log every fit at INFO; lightning logs every trainer.
        for name in ("cmdstanpy", "prophet", "lightning", "pytorch_lightning", "lightning_fabric", "neuralforecast"):
            logging.getLogger(name).setLevel(logging.ERROR)
        logging.getLogger("prophet.plot").setLevel(logging.CRITICAL)  # "Importing plotly failed" on import
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", message="IProgress not found")  # tqdm.auto, imported by prophet
        warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")
        try:
            from statsmodels.tools.sm_exceptions import ConvergenceWarning

            warnings.filterwarnings("ignore", category=ConvergenceWarning)
        except ImportError:
            pass

    try:
        import pandas as pd

        pd.set_option("display.width", 200)
        pd.set_option("display.max_columns", 40)
    except ImportError:
        pass
    return root


# ── settings (get_settings is lru_cached — override through the environment) ──


def _env_name(field: str) -> str:
    from cuad.config.settings import Settings

    if field not in Settings.model_fields:
        raise KeyError(f"unknown Settings field {field!r}; see cuad/config/settings.py")
    alias = Settings.model_fields[field].validation_alias
    return alias if isinstance(alias, str) else field.upper()


def use_settings(**overrides: Any):
    """Override Settings fields for every caller in this kernel, then return them.

    ``use_settings(panel="ridge,lightgbm", eval_roll_step=23)`` sets
    ``PANELCAST_AGENTS_PANEL`` / ``PANELCAST_EVAL_ROLL_STEP`` and clears the
    ``get_settings`` cache, so ``fit_agent``, ``build_panel``, the pipeline
    nodes and the eval runner all see the new values. Pass ``None`` to drop an
    override and fall back to ``code/.env`` / the default. Overrides live in
    this kernel's ``os.environ`` until you restart it.
    """
    from cuad.config.settings import get_settings

    for field, value in overrides.items():
        name = _env_name(field)
        if value is None:
            os.environ.pop(name, None)
        elif isinstance(value, bool):
            os.environ[name] = "true" if value else "false"
        else:
            os.environ[name] = str(value)
    get_settings.cache_clear()
    return get_settings()


def use_sandbox(name: str = "default", *, reset: bool = False):
    """Point ``project_root`` at ``notebooks/_sandbox/<name>`` and return Settings.

    Everything path-derived follows: ``data/processed/<region>/features.parquet``,
    ``runs/``, ``results/``, ``results/best_params.json``. ``reset=True`` deletes
    that sandbox first. ``_sandbox/`` is gitignored.
    """
    import shutil

    path = SANDBOX_DIR / name
    if reset and path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return use_settings(project_root=str(path))


def leave_sandbox():
    """Undo ``use_sandbox``: ``project_root`` goes back to the code root."""
    return use_settings(project_root=None)


def settings_report(s=None) -> list[dict[str, Any]]:
    """The settings that decide what a run actually does, with where files live."""
    from cuad.config.settings import get_settings

    s = s or get_settings()
    rows = [
        ("project_root", s.project_root),
        ("data_region", s.data_region),
        ("panel", s.panel),
        ("foundation_enabled", s.foundation_enabled),
        ("use_tuned_params", s.use_tuned_params),
        ("data_start / data_end", f"{s.data_start} / {s.data_end}"),
        ("split_mode", s.split_mode),
        ("cal_start / test_start", f"{s.cal_start} / {s.test_start}  (split_mode=calendar)"),
        ("train_frac / cal_frac", f"{s.train_frac} / {s.cal_frac}  (split_mode=fraction)"),
        ("lags", s.lags),
        ("roll_windows", s.roll_windows),
        ("weather_provider", s.weather_provider),
        ("use_synthetic_if_missing", s.use_synthetic_if_missing),
        ("alpha (miscoverage)", s.alpha),
        ("conformal_mode", s.conformal_mode),
        ("combine_method", s.combine_method),
        ("spread_metric", s.spread_metric),
        ("spread_floor", s.spread_floor),
        ("aci_gamma", s.aci_gamma),
        ("eval_roll_step", s.eval_roll_step),
        ("seed", s.seed),
        ("parallel_agents", s.parallel_agents),
        ("features_path", s.features_path),
        ("features exist", s.features_path.is_file()),
        ("splits exist", s.splits_path.is_file()),
        ("runs_path", s.runs_path),
        ("results_dir", s.results_dir),
    ]
    return [{"setting": k, "value": str(v)} for k, v in rows]


# ── credentials and optional dependencies ─────────────────────────────────────


def have_env(*names: str) -> bool:
    """True when every named environment variable is set, non-blank and not a placeholder."""
    for n in names:
        value = (os.getenv(n) or "").strip()
        if not value or value.startswith("your_") or value.endswith("......"):
            return False
    return True


def env_report() -> list[dict[str, Any]]:
    """Presence-only view of the credentials the data sources read. Never prints values."""
    groups = {
        "ISO-NE load": ("ISO_NE_USERNAME", "ISO_NE_PASSWORD"),
        "EIA load + fuel mix": ("EIA_API_KEY",),
        "NOAA weather (noaa_isd only)": ("NOAA_TOKEN",),
        "ACN EV sessions": ("ACN_API_TOKEN",),
    }
    return [
        {"used for": group, "variable": name, "set": have_env(name)}
        for group, names in groups.items()
        for name in names
    ]


_DEPENDENCIES = (
    # module, what needs it, what happens without it
    ("lightgbm", "lightgbm, quantile agents", "ImportError at fit"),
    ("statsmodels", "sarima, ets agents + ets baseline", "agents repeat the last 24 h, flagged meta.fallback (excluded from the panel)"),
    ("prophet", "prophet agent + baseline", "agent repeats the last 24 h (flagged fallback); baseline errors"),
    ("torch", "lstm agent", "seasonal naive, flagged meta.fallback: excluded; the benchmark stops if it never works"),
    ("neuralforecast", "nbeats baseline", "falls back to seasonal naive, prints [WARN]"),
    ("chronos", "foundation_ts agent", "STUB curve (meta.stub=True): excluded; the benchmark stops if it never works"),
    ("xgboost", "xgboost agent", "fits LightGBM, flagged meta.fallback: excluded, so the panel loses a member"),
    ("langgraph", "run_pipeline (R1-R5 graph)", "pipeline cannot run"),
    ("fastapi", "REST API", "API cannot be imported"),
    ("httpx", "FastAPI TestClient in notebook 04", "API cells skip"),
    ("mcp", "MCP stdio server", "only the server needs it; cuad.mcp.tools works without"),
    ("matplotlib", "plots in these notebooks", "plot cells skip"),
    ("seaborn", "eval.plots heatmaps", "eval.plots returns None"),
    ("scipy", "DM test, MILP scheduler", "import errors"),
)


def dependency_report() -> list[dict[str, Any]]:
    """Which optional backends are importable. Uses find_spec, so nothing heavy is imported."""
    rows = []
    for module, needed_by, without in _DEPENDENCIES:
        ok = importlib.util.find_spec(module) is not None
        rows.append({"module": module, "installed": ok, "needed by": needed_by, "without it": "" if ok else without})
    return rows


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


_AGENT_BACKEND = {
    "lstm": "torch",
    "foundation_ts": "chronos",
    "sarima": "statsmodels",
    "ets": "statsmodels",
    "prophet": "prophet",
    "nbeats": "neuralforecast",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "quantile": "lightgbm",
    "ridge": "sklearn",
}

# Read from the agent source, not inferred: these predict() methods never look
# at the context frame they are handed, so every origin gets the forecast that
# follows the END OF TRAINING. Notebook 02 measures this directly.
_IGNORES_CONTEXT = {"ets", "prophet"}


def agent_table(s=None) -> list[dict[str, Any]]:
    """Every registered agent: family, whether it reads exogenous features, backend, panel membership."""
    from cuad.agents.registry import AGENT_CLASSES, AGENT_FAMILIES, EXOGENOUS_FEATURE_AGENTS
    from cuad.config.settings import get_settings

    s = s or get_settings()
    panel = s.panel_names()
    rows = []
    for name, cls in AGENT_CLASSES.items():
        backend = _AGENT_BACKEND.get(name, "")
        rows.append(
            {
                "agent": name,
                "class": cls.__name__,
                "family": AGENT_FAMILIES.get(name, ""),
                "exogenous X": name in EXOGENOUS_FEATURE_AGENTS,
                "backend": backend,
                "backend installed": _has(backend) if backend else True,
                "in panel": name in panel,
            }
        )
    return rows


def panel_warnings(s=None) -> list[str]:
    """Configuration combinations that run without error but produce misleading numbers."""
    from cuad.config.settings import get_settings

    s = s or get_settings()
    panel = s.panel_names()
    out: list[str] = []
    if "foundation_ts" in panel and s.foundation_enabled and not _has("chronos"):
        out.append(
            "foundation_ts is in the panel but chronos is not installed: its output is a stub curve, "
            "excluded from the panel, and the benchmark (cuad_interval) stops because it is never usable."
        )
    if "lstm" in panel and not _has("torch"):
        out.append("lstm is in the panel but torch is missing: it returns a flagged seasonal-naive fallback, "
                   "excluded from the panel; the benchmark stops.")
    if "xgboost" in panel and not _has("xgboost"):
        out.append("xgboost is in the panel but not installed: its LightGBM stand-in is flagged and excluded, "
                   "so the panel is one member short; the benchmark stops.")
    for name in sorted(_IGNORES_CONTEXT & set(panel)):
        out.append(
            f"{name} is in the panel: its predict() ignores the context it is given, so every origin "
            "gets the hours right after the training data, not the hours being forecast."
        )
    if len([n for n in panel if not (n == "foundation_ts" and not s.foundation_enabled)]) < 2:
        out.append("panel has fewer than 2 agents: there is no disagreement to calibrate.")
    short = [h for h in s.eval_horizon_list() if h < 24]
    if s.origin_hour() is not None and short:
        out.append(
            f"horizons {short} with daily origins at local hour {s.origin_hour()}: those rows only ever "
            "score the hours right after the origin. For them set eval_origin_hour=none and an "
            "eval_roll_step that is not a multiple of 24 (e.g. 23)."
        )
    if s.origin_hour() is None and s.eval_roll_step % 24 == 0 and short:
        out.append(
            f"eval_roll_step={s.eval_roll_step} is a multiple of 24: origins always land on the same hour "
            "of day, so the short-horizon rows only ever score the same few clock hours."
        )
    if s.use_tuned_params and not s.best_params_path.is_file():
        out.append(f"use_tuned_params is true but {s.best_params_path} does not exist: defaults are used.")
    if s.data_region.upper() not in {"ISO-NE", "ISNE", ".Z.ISONE"} and s.use_synthetic_if_missing and not have_env("EIA_API_KEY"):
        out.append(
            f"region {s.data_region} with no EIA_API_KEY and use_synthetic_if_missing=true: build-data "
            "will cache SYNTHETIC load under data/raw/eia/ with a real-looking filename."
        )
    if s.data_region.upper() not in {"ISO-NE", "ISNE", ".Z.ISONE"} and s.weather_provider == "open_meteo":
        out.append(f"region {s.data_region} still gets Boston weather: fetch_open_meteo hard-codes Boston lat/lon.")
    return out


# ── data ──────────────────────────────────────────────────────────────────────


@dataclass
class Frames:
    """Feature table, its split spec, and the three temporal slices."""

    features: Any
    spec: Any
    train: Any
    cal: Any
    test: Any
    source: str

    def summary(self):
        import pandas as pd

        rows = []
        for name, df in (("train", self.train), ("calibration", self.cal), ("test", self.test)):
            ts = pd.to_datetime(df["timestamp"], utc=True)
            rows.append(
                {
                    "split": name,
                    "rows": len(df),
                    "start": ts.min(),
                    "end": ts.max(),
                    "mean load_mw": round(float(df["load_mw"].mean()), 1),
                }
            )
        return pd.DataFrame(rows)


def _slice(features, spec) -> tuple[Any, Any, Any]:
    from cuad.data.splits import slice_by_split

    return (
        slice_by_split(features, spec, "train"),
        slice_by_split(features, spec, "calibration"),
        slice_by_split(features, spec, "test"),
    )


def _synthetic_frames(days: int, region: str, seed: int, s) -> Frames:
    """Same steps as build_dataset, with the project's synthetic sources and nothing written."""
    import pandas as pd

    from cuad.data.cache import config_hash
    from cuad.data.feature_builder import DataConfig, build_features
    from cuad.data.leakage_audit import assert_no_leakage
    from cuad.data.regimes import tag_regimes
    from cuad.data.sources.synthetic import generate_synthetic_load, generate_synthetic_weather
    from cuad.data.splits import make_temporal_splits

    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    load = generate_synthetic_load(start, hours=days * 24, region=region, seed=seed)
    weather = generate_synthetic_weather(pd.DatetimeIndex(load["timestamp"]), seed=seed)
    cfg = DataConfig(
        region=region,
        lags=tuple(s.lag_hours()),
        roll_windows=tuple(s.roll_hour_windows()),
        train_frac=s.train_frac,
        cal_frac=s.cal_frac,
    )
    features = build_features(load, weather, cfg)
    report = assert_no_leakage(features)
    if not report.passed:
        raise ValueError(f"Leakage audit failed on synthetic features: {report.violations}")
    payload = {
        "region": cfg.region,
        "lags": cfg.lags,
        "roll_windows": cfg.roll_windows,
        "train_frac": cfg.train_frac,
        "cal_frac": cfg.cal_frac,
    }
    spec = make_temporal_splits(features, cfg.train_frac, cfg.cal_frac, region, config_hash(payload))
    spec.leakage_audit = "passed"
    # Regime labels, thresholds fitted on the train split only (as build_dataset does).
    train_mask = pd.to_datetime(features["timestamp"], utc=True) <= pd.Timestamp(spec.train.end)
    features, spec.regime_thresholds = tag_regimes(features, train_mask)
    return Frames(features, spec, *_slice(features, spec), source=f"synthetic ({days} days, seed={seed})")


def load_frames(
    source: str = "auto",
    *,
    days: int = 180,
    region: str | None = None,
    seed: int | None = None,
    tail_days: int | None = None,
) -> Frames:
    """Feature table + splits, from disk or synthetic.

    source:
        ``"disk"``      read ``Settings.features_path`` / ``splits_path`` (what the CLI wrote).
        ``"synthetic"`` generate ``days`` of demo load + weather and build features in memory.
        ``"auto"``      disk when ``features.parquet`` exists, otherwise synthetic.
    tail_days:
        Disk only. Keep the last N days and RE-SPLIT them 70/15/15 so cells run
        fast on a 4-year table. That is an exploration split, not the benchmark's.
    """
    import pandas as pd

    from cuad.config.settings import get_settings
    from cuad.data.cache import config_hash
    from cuad.data.splits import load_splits, make_temporal_splits

    s = get_settings()
    region = region or s.data_region
    seed = s.seed if seed is None else seed

    if source == "auto":
        source = "disk" if s.features_path.is_file() and s.splits_path.is_file() else "synthetic"

    if source == "synthetic":
        frames = _synthetic_frames(days, region, seed, s)
    elif source == "disk":
        if not s.features_path.is_file():
            raise FileNotFoundError(f"{s.features_path} missing; run `python main.py build-data` or use source='synthetic'")
        features = pd.read_parquet(s.features_path)
        spec = load_splits(s.splits_path)
        label = f"disk: {s.features_path}"
        if tail_days:
            ts = pd.to_datetime(features["timestamp"], utc=True)
            features = features.loc[ts >= ts.max() - pd.Timedelta(days=tail_days)].reset_index(drop=True)
            spec = make_temporal_splits(
                features, s.train_frac, s.cal_frac, spec.region, config_hash({"tail_days": tail_days, "base": spec.config_hash})
            )
            spec.leakage_audit = "passed"
            label += f" (last {tail_days} days, re-split)"
        frames = Frames(features, spec, *_slice(features, spec), source=label)
    else:
        raise ValueError("source must be 'auto', 'disk' or 'synthetic'")

    print(f"data source: {frames.source} | {len(frames.features)} rows | region={frames.spec.region}")
    return frames


def stage_dataset(frames: Frames) -> dict[str, str]:
    """Write ``frames`` to the CURRENT Settings paths, for code that reads from disk.

    Refuses to write into the real ``code/data`` directory: call ``use_sandbox()``
    first. That keeps synthetic data from ever landing where ``build-data`` output
    lives and being mistaken for it.
    """
    from cuad.config.settings import get_settings
    from cuad.data.splits import save_splits

    s = get_settings()
    if SANDBOX_DIR not in Path(s.project_root).resolve().parents:
        raise RuntimeError("stage_dataset only writes inside notebooks/_sandbox; call nb_setup.use_sandbox() first")
    s.region_processed_dir.mkdir(parents=True, exist_ok=True)
    frames.features.to_parquet(s.features_path, index=False)
    save_splits(frames.spec, s.splits_path)
    return {"features": str(s.features_path), "splits": str(s.splits_path)}


# ── display ───────────────────────────────────────────────────────────────────


def show(rows: Iterable[dict[str, Any]] | Any, columns: Sequence[str] | None = None, *, max_width: int = 80):
    """List of dicts (or a DataFrame) -> DataFrame, optionally column-ordered."""
    import pandas as pd

    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if frame.empty:
        print("(no rows)")
        return None
    if columns is not None:
        frame = frame[[c for c in columns if c in frame.columns]]
    pd.set_option("display.max_colwidth", max_width)
    return frame


def md(text: str):
    """Render markdown (e.g. ``eval.results.render_markdown_table``) inline."""
    try:
        from IPython.display import Markdown, display

        display(Markdown(text))
    except ImportError:
        print(text)


def preview(text: Any, limit: int = 600) -> str:
    """Collapse whitespace and truncate long output for inline printing."""
    body = " ".join(str(text or "").split())
    return body if len(body) <= limit else body[:limit] + f" …[+{len(body) - limit} chars]"


@contextmanager
def timed(label: str) -> Iterator[dict[str, float]]:
    """Time a block: ``with timed("fit") as t: ...`` then read ``t["s"]``."""
    marker: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield marker
    finally:
        marker["s"] = time.perf_counter() - start
        print(f"{label}: {marker['s']:.1f} s")


def plot_window(
    timestamps,
    y_true=None,
    point=None,
    lo=None,
    hi=None,
    *,
    agents: dict[str, Sequence[float]] | None = None,
    title: str = "",
    ylabel: str = "load (MW)",
    ax=None,
):
    """Truth, point forecast, interval band and optional per-agent lines on one axis."""
    if not _has("matplotlib"):
        print("matplotlib not installed; skipping plot")
        return None
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(11, 3.8))
    if lo is not None and hi is not None:
        ax.fill_between(timestamps, lo, hi, alpha=0.2, label="interval")
    for name, values in (agents or {}).items():
        ax.plot(timestamps, values, lw=1, alpha=0.75, label=name)
    if point is not None:
        ax.plot(timestamps, point, lw=2, label="point (panel mean)")
    if y_true is not None:
        ax.plot(timestamps, y_true, "k.-", lw=1, ms=3, label="actual")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, ls=":", alpha=0.6)
    ax.legend(loc="upper left", fontsize=8, ncol=3)
    return ax
