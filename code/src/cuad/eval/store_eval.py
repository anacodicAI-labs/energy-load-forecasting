"""Every benchmark number, computed from a forecast store (no training).

Each function takes the store (``forecast_store``) and Settings and returns
plain data. Panel arithmetic matches the live code exactly: a member is used
at an origin only if its status is "" (``aggregate.degraded_reason``), the
point is the mean (or median) of the usable members, the spread their
population std floored at ``spread_floor``, and the calibration-split origins
with fewer than two usable members are skipped, as ``_panel_origin_outputs``
does. The equivalence with the per-method path is tested in
tests/store/test_store_equivalence.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from cuad.agents.registry import EXOGENOUS_FEATURE_AGENTS
from cuad.config.settings import Settings
from cuad.eval.metrics import block_bootstrap_origins, dm_test, hourly_scores, mape, metric_cis, picp, pinaw, r2, sharpness, winkler
from cuad.uncertainty.aggregate import MIN_PANEL
from cuad.uncertainty.conformal import (
    aci_by_lead,
    apply_constant_width,
    apply_interval,
    apply_per_lead,
    apply_two_sided,
    conformal_quantile,
    fit_constant_width,
    fit_per_lead,
    fit_split_conformal,
    fit_two_sided,
    resolve_beta,
)

CUAD_VARIANTS = ("cuad", "cuad_pooled", "cuad_aci")
# Interval methods on the panel mean: they share CUAD's point forecast, so a
# DM test against CUAD would compare a forecast with itself (no DM row).
SAME_POINT = frozenset({*CUAD_VARIANTS, "constant_width", "constant_width_lead", "raw_spread", "volatility_scaled"})
ENSEMBLE_METHODS = SAME_POINT
# The member whose own 5 % / 95 % LightGBM quantile bands CQR conformalizes.
CQR_MEMBER = "quantile"


def members(meta: dict) -> list[str]:
    return list(meta["panel"])


def boot_indices(meta: dict, s: Settings, n_rows: int) -> np.ndarray:
    """The origin resample every CI of one store uses (same days for every method).

    Moving blocks of ``PANELCAST_EVAL_BOOTSTRAP_BLOCK_DAYS`` worth of origins,
    ``PANELCAST_EVAL_BOOTSTRAP_N`` draws, seeded by ``PANELCAST_SEED``.
    """
    h = int(meta["horizon"])
    block = s.bootstrap_block_origins(int(meta["origins"]["spacing_h"]))
    return block_bootstrap_origins(n_rows // h, block=block, n_bootstrap=s.eval_bootstrap_n, seed=s.seed)


def bootstrap_info(meta: dict, s: Settings) -> dict[str, Any]:
    return {
        "scheme": "moving-block bootstrap over forecast origins, percentile intervals",
        "block_origins": s.bootstrap_block_origins(int(meta["origins"]["spacing_h"])),
        "block_days": s.eval_bootstrap_block_days,
        "n_bootstrap": s.eval_bootstrap_n,
        "confidence": 0.95,
        "seed": s.seed,
    }


def _split(store: pd.DataFrame, split: str) -> pd.DataFrame:
    return store[store["split"] == split].sort_values(["origin", "lead"]).reset_index(drop=True)


def panel_arrays(
    store: pd.DataFrame,
    split: str,
    horizon: int,
    s: Settings,
    *,
    use: list[str],
    spread_metric: str | None = None,
) -> dict[str, np.ndarray]:
    """Point, spread and truth over one split from the usable members in ``use``.

    Returns flat arrays in (origin, lead) order plus the per-origin count of
    usable members. Calibration origins with fewer than two usable members are
    dropped; a test origin like that raises (it would score different hours
    from every other method).
    """
    part = _split(store, split)
    preds = np.column_stack([part[f"pred__{m}"].to_numpy(dtype=float) for m in use])
    ok = np.column_stack([(part[f"status__{m}"] == "").to_numpy() for m in use]) & np.isfinite(preds)
    masked = np.where(ok, preds, np.nan)
    n_used = ok.sum(axis=1)

    # exclusion is per origin, so every lead of an origin has the same count
    origin_n = n_used.reshape(-1, horizon)[:, 0]
    keep_origin = origin_n >= MIN_PANEL
    if split == "test" and not keep_origin.all():
        bad = part["origin"].to_numpy().reshape(-1, horizon)[~keep_origin, 0]
        raise RuntimeError(f"fewer than {MIN_PANEL} usable panel forecasts at test origin(s) {list(bad)[:5]}")
    keep = np.repeat(keep_origin, horizon)
    masked, y = masked[keep], part["y_true"].to_numpy(dtype=float)[keep]

    point = np.nanmedian(masked, axis=1) if s.combine_method == "median" else np.nanmean(masked, axis=1)
    metric = spread_metric or s.spread_metric
    if metric == "quantile_range":
        sp = np.nanquantile(masked, 0.9, axis=1) - np.nanquantile(masked, 0.1, axis=1)
    elif metric == "iqr":
        sp = np.nanquantile(masked, 0.75, axis=1) - np.nanquantile(masked, 0.25, axis=1)
    elif metric == "range":
        sp = np.nanmax(masked, axis=1) - np.nanmin(masked, axis=1)
    else:
        sp = np.nanstd(masked, axis=1)  # population std, as disagreement.spread
    return {
        "point": point,
        "spread": np.maximum(sp, s.spread_floor),
        "y_true": y,
        "origins_dropped": int((~keep_origin).sum()),
        "vol24": part["vol24"].to_numpy(dtype=float)[keep],
    }


def cuad_intervals(store: pd.DataFrame, meta: dict, s: Settings, *, use: list[str] | None = None) -> dict[str, Any]:
    """CUAD's point and every interval variant on the test split.

    Keys: y_true, point, spread, lo/hi (per lead + beta, the paper's method),
    pooled_lo/hi, aci_lo/hi, cw_lo/hi (constant width), beta, q_hat_by_lead,
    pooled_q_hat, cw_q_hat.
    """
    h = int(meta["horizon"])
    use = use or members(meta)
    cal = panel_arrays(store, "calibration", h, s, use=use)
    test = panel_arrays(store, "test", h, s, use=use)
    cp, cs, cy = cal["point"].tolist(), cal["spread"].tolist(), cal["y_true"].tolist()
    tp, ts, ty = test["point"].tolist(), test["spread"].tolist(), test["y_true"].tolist()

    beta = resolve_beta(s.spread_beta, cs)
    lead_cal = fit_per_lead(cp, cs, cy, h, s.alpha, beta=beta)
    per_lead = apply_per_lead(tp, ts, lead_cal, alpha=s.alpha)
    pooled_q = fit_split_conformal(cp, cs, cy, s.alpha, beta=beta)
    pooled = apply_interval(tp, ts, pooled_q, alpha=s.alpha, beta=beta)
    aci_lo, aci_hi = aci_by_lead(
        (cp, cs, cy), (tp, ts, ty), h, int(meta["origins"]["spacing_h"]), s.alpha, s.aci_gamma, beta=beta
    )
    cw_q = fit_constant_width(cp, cy, s.alpha)
    cw = apply_constant_width(tp, cw_q, alpha=s.alpha)
    return {
        "y_true": ty, "point": tp, "spread": ts,
        "lo": per_lead.lo, "hi": per_lead.hi,
        "pooled_lo": pooled.lo, "pooled_hi": pooled.hi,
        "aci_lo": aci_lo, "aci_hi": aci_hi,
        "cw_lo": cw.lo, "cw_hi": cw.hi,
        "beta": beta, "q_hat_by_lead": list(lead_cal.q_hat), "pooled_q_hat": pooled_q, "cw_q_hat": cw_q,
        "calibration_origins_dropped": cal["origins_dropped"],
        "_cal": (cp, cs, cy),
        "_cal_vol": cal["vol24"], "_test_vol": test["vol24"],
    }


def _cqr(store: pd.DataFrame, meta: dict, s: Settings) -> dict[str, Any] | None:
    """Conformalized quantile regression (Romano et al. 2019), one correction per lead.

    Base bands: the CQR_MEMBER's own 5 % / 95 % LightGBM quantile forecasts
    (q0.05__ / q0.95__ columns). Score E = max(lo - y, y - hi) on the
    calibration split; Q_h is the ceil((n_h+1)(1-alpha))-th smallest of lead
    h's scores; the interval is [lo - Q_h, hi + Q_h]. The point forecast is
    the member's median. None when the member or its bands are missing.
    """
    lo_c, hi_c, pred_c, st_c = (f"q0.05__{CQR_MEMBER}", f"q0.95__{CQR_MEMBER}",
                                f"pred__{CQR_MEMBER}", f"status__{CQR_MEMBER}")
    if not {lo_c, hi_c, pred_c, st_c} <= set(store.columns):
        return None
    h = int(meta["horizon"])

    cal = _split(store, "calibration")
    ok = ((cal[st_c] == "") & cal[[lo_c, hi_c]].notna().all(axis=1)).to_numpy().reshape(-1, h).all(axis=1)
    lo = cal[lo_c].to_numpy(dtype=float).reshape(-1, h)[ok]
    hi = cal[hi_c].to_numpy(dtype=float).reshape(-1, h)[ok]
    y = cal["y_true"].to_numpy(dtype=float).reshape(-1, h)[ok]
    scores = np.maximum(lo - y, y - hi)
    q = np.array([conformal_quantile(scores[:, k], s.alpha) for k in range(h)])

    test = _split(store, "test")
    t_lo, t_hi = test[lo_c].to_numpy(dtype=float), test[hi_c].to_numpy(dtype=float)
    if not (np.isfinite(t_lo).all() and np.isfinite(t_hi).all()):
        return None
    q_rows = np.tile(q, len(test) // h)
    return {
        "point": test[pred_c].to_numpy(dtype=float).tolist(),
        "lo": (t_lo - q_rows).tolist(),
        "hi": (t_hi + q_rows).tolist(),
        "q_hat_by_lead": q.tolist(),
        "n_calibration_origins": int(ok.sum()),
    }


def interval_baselines(store: pd.DataFrame, meta: dict, s: Settings, cu: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The comparison intervals of paper Table 3, on CUAD's own forecasts where they share them.

    raw_spread          point +- z_(1-alpha/2) * spread: the disagreement taken
                        at face value, no calibration
    constant_width_lead |y - point| calibrated per lead: per-lead calibration
                        WITHOUT disagreement, so CUAD vs this isolates what
                        disagreement adds
    volatility_scaled   CUAD with the panel spread replaced by the 24 h load
                        volatility known at issue time (vol24), same beta rule
                        and per-lead factors: does disagreement add anything
                        beyond recent volatility? (RQ1)
    cqr                 conformalized quantile regression on the CQR_MEMBER
    """
    h = int(meta["horizon"])
    cp, _, cy = cu["_cal"]
    tp, ts = np.asarray(cu["point"]), np.asarray(cu["spread"])
    out: dict[str, dict[str, Any]] = {}

    z = float(norm.ppf(1 - s.alpha / 2))
    out["raw_spread"] = {"point": cu["point"], "lo": (tp - z * ts).tolist(), "hi": (tp + z * ts).tolist(), "z": z}

    ones_cal, ones_test = [1.0] * len(cp), [1.0] * len(tp)
    cw = fit_per_lead(cp, ones_cal, cy, h, s.alpha, beta=0.0)
    iv = apply_per_lead(cu["point"], ones_test, cw, alpha=s.alpha)
    out["constant_width_lead"] = {"point": cu["point"], "lo": iv.lo, "hi": iv.hi, "q_hat_by_lead": list(cw.q_hat)}

    cal_vol, test_vol = np.asarray(cu["_cal_vol"], dtype=float), np.asarray(cu["_test_vol"], dtype=float)
    if np.isfinite(cal_vol).all() and np.isfinite(test_vol).all():
        beta_v = resolve_beta(s.spread_beta, cal_vol)
        vol_cal = fit_per_lead(cp, cal_vol.tolist(), cy, h, s.alpha, beta=beta_v)
        iv = apply_per_lead(cu["point"], test_vol.tolist(), vol_cal, alpha=s.alpha)
        out["volatility_scaled"] = {
            "point": cu["point"], "lo": iv.lo, "hi": iv.hi, "beta": beta_v, "q_hat_by_lead": list(vol_cal.q_hat),
        }

    cqr = _cqr(store, meta, s)
    if cqr is not None:
        out["cqr"] = cqr
    return out


def method_raws(store: pd.DataFrame, meta: dict, s: Settings) -> tuple[dict[str, dict], dict[str, Any]]:
    """{method: {"y_true", "point"[, "lo", "hi"]}} for every benchmark row, and notes.

    Rows: the external baselines, each panel member alone (fallback forecasts
    included, as a single-model row always reported them; refused only if
    every origin was a fallback, or if it raised anywhere), the comparison
    intervals (``interval_baselines``: raw_spread, constant_width_lead,
    volatility_scaled, cqr), constant_width, cuad, cuad_pooled, cuad_aci.
    All are scored on the same test hours.
    """
    h = int(meta["horizon"])
    test = _split(store, "test")
    y = test["y_true"].to_numpy(dtype=float)
    raws: dict[str, dict] = {}
    notes: dict[str, Any] = {"skipped": {}}

    for b in meta.get("baselines", []):
        raws[b] = {"y_true": y.tolist(), "point": test[f"base__{b}"].to_numpy(dtype=float).tolist()}

    for m in members(meta):
        pred = test[f"pred__{m}"].to_numpy(dtype=float)
        status = test[f"status__{m}"].to_numpy()
        if not np.isfinite(pred).all():
            notes["skipped"][f"{m}_alone"] = "raised at some test origins"
            continue
        if (status != "").all():
            notes["skipped"][f"{m}_alone"] = "every test forecast was a fallback"
            continue
        raw: dict[str, Any] = {"y_true": y.tolist(), "point": pred.tolist()}
        lo_col, hi_col = f"q0.05__{m}", f"q0.95__{m}"
        if lo_col in test.columns and hi_col in test.columns and test[[lo_col, hi_col]].notna().all().all():
            raw["lo"], raw["hi"] = test[lo_col].tolist(), test[hi_col].tolist()  # its own, uncalibrated
        raws[f"{m}_alone"] = raw

    cu = cuad_intervals(store, meta, s)
    point = cu["point"]
    extra = interval_baselines(store, meta, s, cu)
    for name in ("raw_spread", "constant_width_lead", "volatility_scaled", "cqr"):
        if name in extra:
            raws[name] = {"y_true": cu["y_true"], "point": extra[name]["point"], "lo": extra[name]["lo"], "hi": extra[name]["hi"]}
        else:
            notes["skipped"][name] = (
                f"no usable {CQR_MEMBER} quantile bands" if name == "cqr" else "vol24 missing or not finite"
            )
    notes["interval_baselines"] = extra
    raws["constant_width"] = {"y_true": cu["y_true"], "point": point, "lo": cu["cw_lo"], "hi": cu["cw_hi"]}
    raws["cuad"] = {"y_true": cu["y_true"], "point": point, "lo": cu["lo"], "hi": cu["hi"]}
    raws["cuad_pooled"] = {"y_true": cu["y_true"], "point": point, "lo": cu["pooled_lo"], "hi": cu["pooled_hi"]}
    raws["cuad_aci"] = {"y_true": cu["y_true"], "point": point, "lo": cu["aci_lo"], "hi": cu["aci_hi"]}
    notes["cuad"] = cu
    return raws, notes


def _n_predictors(method: str, meta: dict) -> int:
    present = len(meta.get("feature_cols", []))
    if present == 0:
        return 0
    if method in ENSEMBLE_METHODS:
        return present if any(m in EXOGENOUS_FEATURE_AGENTS for m in members(meta)) else 0
    if method.endswith("_alone"):
        return present if method[: -len("_alone")] in EXOGENOUS_FEATURE_AGENTS else 0
    if method == "cqr":
        return present if CQR_MEMBER in EXOGENOUS_FEATURE_AGENTS else 0
    return 0  # external baselines are univariate


def exclusions(store: pd.DataFrame, meta: dict) -> dict[str, dict[str, dict[str, int]]]:
    """{split: {member: {reason: origins}}} for every member left out anywhere."""
    out: dict[str, dict[str, dict[str, int]]] = {}
    for split in ("calibration", "test"):
        first = store[(store["split"] == split) & (store["lead"] == 1)]
        per: dict[str, dict[str, int]] = {}
        for m in members(meta):
            counts = first[f"status__{m}"][first[f"status__{m}"] != ""].value_counts().to_dict()
            if counts:
                per[m] = {str(k): int(v) for k, v in counts.items()}
        out[split] = per
    return out


def cost(store: pd.DataFrame, meta: dict) -> dict[str, dict[str, float | int | None]]:
    """Per member: fit seconds and predict ms per origin over its usable forecasts (Table 5)."""
    first = store[store["lead"] == 1]
    out = {}
    for m in members(meta):
        ms = first.loc[first[f"status__{m}"] == "", f"ms__{m}"].to_numpy(dtype=float)
        ms = ms[np.isfinite(ms)]
        out[m] = {
            "fit_s": meta.get("fit_seconds", {}).get(m),
            "predict_ms_mean": float(ms.mean()) if ms.size else None,
            "predict_ms_median": float(np.median(ms)) if ms.size else None,
            "n_predictions": int(ms.size),
        }
    return out


def evaluate_store(
    store: pd.DataFrame,
    meta: dict,
    s: Settings,
    *,
    dataset: str = "iso_ne",
    raws_notes: tuple[dict, dict] | None = None,
) -> tuple[list[dict], dict]:
    """Benchmark rows (with DM tests against CUAD) and CUAD details for one horizon.

    ``raws_notes`` is ``method_raws``' output when the caller already has it.
    Every row's CIs come from the same origin resample (``boot_indices``).
    """
    from cuad.eval.runner import score_row

    h = int(meta["horizon"])
    raws, notes = raws_notes or method_raws(store, meta, s)
    idx = boot_indices(meta, s, len(raws["cuad"]["y_true"]))
    rows = [
        score_row(
            name, h, raw, n_predictors=_n_predictors(name, meta), dataset=dataset,
            alpha=s.alpha, seed=s.seed, boot_idx=idx,
        )
        for name, raw in raws.items()
    ]
    cuad_point, y = raws["cuad"]["point"], raws["cuad"]["y_true"]
    for row in rows:
        if row["method"] in SAME_POINT:
            row["DM_stat"] = row["DM_p_value"] = None
            continue
        dm = dm_test(y, cuad_point, raws[row["method"]]["point"], h=h, crit="MAE")
        row["DM_stat"], row["DM_p_value"] = dm["DM_stat"], dm["p_value"]

    cu = notes["cuad"]
    extra = notes["interval_baselines"]
    details = {
        "agents": members(meta),
        "beta": cu["beta"],
        "q_hat_by_lead": cu["q_hat_by_lead"],
        "pooled_q_hat": cu["pooled_q_hat"],
        "constant_width_q_hat": cu["cw_q_hat"],
        "interval_baselines": {
            name: {k: v for k, v in d.items() if k not in ("point", "lo", "hi")} for name, d in extra.items()
        },
        "exclusions": exclusions(store, meta),
        "calibration_origins_dropped": cu["calibration_origins_dropped"],
        "cost": cost(store, meta),
        "origins": meta["origins"],
        "baseline_errors": meta.get("baseline_errors", {}),
        "rows_skipped": notes["skipped"],
        "bootstrap": bootstrap_info(meta, s),
    }
    return rows, details


# --- ablations ----------------------------------------------------------------


def _interval_metrics(y, lo, hi, alpha) -> dict[str, float]:
    return {"PICP": picp(y, lo, hi), "PINAW": pinaw(y, lo, hi), "Winkler": winkler(y, lo, hi, alpha=alpha)}


def agent_variants(names: list[str]) -> dict[str, tuple[str | None, list[str]]]:
    """{label: (removed member or None, members used)}: the full panel, then leave-one-out."""
    variants: dict[str, tuple[str | None, list[str]]] = {"Full Panel": (None, list(names))}
    if len(names) > MIN_PANEL:
        variants.update({f"w/o {n}": (n, [m for m in names if m != n]) for n in names})
    return variants


def agent_ablation(store: pd.DataFrame, meta: dict, s: Settings) -> dict[str, Any]:
    """Leave one member out: re-fit beta and the per-lead factors on the rest, re-score."""
    names = members(meta)
    results = []
    for label, (_, use) in agent_variants(names).items():
        cu = cuad_intervals(store, meta, s, use=use)
        results.append({
            "Variant": label,
            "MAPE": mape(cu["y_true"], cu["point"]),
            "R2": r2(cu["y_true"], cu["point"]),
            **_interval_metrics(cu["y_true"], cu["lo"], cu["hi"], s.alpha),
        })
    return {"results": results, "agents": names}


def conformal_ablation(store: pd.DataFrame, meta: dict, s: Settings) -> dict[str, Any]:
    """Every interval method on the same panel forecasts (and the quantile member's own bands)."""
    cu = cuad_intervals(store, meta, s)
    y, tp, ts = cu["y_true"], cu["point"], cu["spread"]
    cp, cs, cy = cu["_cal"]
    q_lo, q_hi = fit_two_sided(cp, cs, cy, s.alpha, beta=cu["beta"])
    two = apply_two_sided(tp, ts, q_lo, q_hi, alpha=s.alpha, beta=cu["beta"])
    results = [
        {"Mode": "Split Conformal, per lead (CUAD)", **_interval_metrics(y, cu["lo"], cu["hi"], s.alpha)},
        {"Mode": "Split Conformal, pooled", **_interval_metrics(y, cu["pooled_lo"], cu["pooled_hi"], s.alpha)},
        {"Mode": "Two-sided Conformal", **_interval_metrics(y, two.lo, two.hi, s.alpha)},
        {"Mode": "Adaptive Conformal (ACI)", **_interval_metrics(y, cu["aci_lo"], cu["aci_hi"], s.alpha)},
        {"Mode": "Constant Width CP", **_interval_metrics(y, cu["cw_lo"], cu["cw_hi"], s.alpha)},
    ]
    test = _split(store, "test")
    if {"q0.05__quantile", "q0.95__quantile"} <= set(test.columns):
        ok = test[["q0.05__quantile", "q0.95__quantile"]].notna().all(axis=1).to_numpy()
        yq = test["y_true"].to_numpy(dtype=float)[ok]
        results.append({
            "Mode": "Direct Quantile Regression",
            **_interval_metrics(yq, test["q0.05__quantile"].to_numpy()[ok], test["q0.95__quantile"].to_numpy()[ok], s.alpha),
        })
    return {"results": results, "beta": cu["beta"], "q_hat_by_lead": cu["q_hat_by_lead"]}


# Paper Table 4: each row changes one choice from the default (std spread,
# median beta, one factor per lead time).
DESIGN_VARIANTS: tuple[tuple[str, dict[str, str]], ...] = (
    ("Default", {}),
    ("Spread = interquartile range", {"spread_metric": "iqr"}),
    ("Spread = range", {"spread_metric": "range"}),
    ("Floor beta = 0", {"spread_beta": "0"}),
    ("Floor beta = 10th percentile", {"spread_beta": "p10"}),
)


def _design_row(
    label: str, y, lo, hi, alpha: float, beta: float, q: list[float], *, horizon: int, idx: np.ndarray
) -> dict[str, Any]:
    cis = metric_cis(hourly_scores(y, None, lo, hi, alpha=alpha), horizon=horizon, idx=idx)
    row: dict[str, Any] = {
        "Variant": label,
        **_interval_metrics(y, lo, hi, alpha),
        "Width_MW": sharpness(lo, hi),
        "beta": beta,
        "q_hat_min": float(min(q)),
        "q_hat_max": float(max(q)),
    }
    for metric in ("PICP", "Width_MW", "Winkler"):
        row[f"{metric}_CI_lower"], row[f"{metric}_CI_upper"] = cis[metric]
    return row


def design_ablation(store: pd.DataFrame, meta: dict, s: Settings) -> dict[str, Any]:
    """Spread measure, floor and pooling, one change at a time, on the same forecasts."""
    h = int(meta["horizon"])
    results = []
    default = None
    idx = None
    for label, update in DESIGN_VARIANTS:
        cu = cuad_intervals(store, meta, s.model_copy(update=update))
        default = default or cu
        idx = boot_indices(meta, s, len(cu["y_true"])) if idx is None else idx
        results.append(_design_row(
            label, cu["y_true"], cu["lo"], cu["hi"], s.alpha, cu["beta"], cu["q_hat_by_lead"], horizon=h, idx=idx,
        ))
    results.append(_design_row(
        "Pooled factor over lead times", default["y_true"], default["pooled_lo"], default["pooled_hi"],
        s.alpha, default["beta"], [default["pooled_q_hat"]], horizon=h, idx=idx,
    ))
    return {
        "results": results,
        "default": {"spread_metric": s.spread_metric, "spread_beta": s.spread_beta, "calibration": "per lead"},
        "bootstrap": bootstrap_info(meta, s),
    }


def calibration_mape(store: pd.DataFrame, meta: dict) -> dict[str, float]:
    """Each member's MAPE over its usable calibration-year forecasts.

    Picks the "best single panel member" of Table 2 without looking at the test year.
    """
    cal = _split(store, "calibration")
    y = cal["y_true"].to_numpy(dtype=float)
    out = {}
    for m in members(meta):
        pred = cal[f"pred__{m}"].to_numpy(dtype=float)
        ok = (cal[f"status__{m}"] == "").to_numpy() & np.isfinite(pred)
        if ok.any():
            out[m] = mape(y[ok], pred[ok])
    return out
