"""Paper outputs from one forecast store: every table and figure source, as CSV.

``write_report(store, meta, s, out_dir)`` scores the TEST split of the store
(no training, no data) and writes, into ``out_dir`` (``results/`` by default):

    benchmark_main.csv           Tables 2-3. Every method: point and interval
                                 metrics, each with a 95 % CI, and the DM test
                                 against CUAD's point forecast
    coverage_by_horizon.csv      Fig 6. Coverage, width, Winkler and the fitted
                                 factor at each lead time, per interval method
    spread_vs_error.csv          Fig 7. |error| of the panel mean per decile of
                                 panel spread (with CIs), and coverage per decile
    spread_error_correlation.csv RQ1. Spearman rho(spread, |error|) over all
                                 hours, within each lead time, and controlling
                                 for 24 h load volatility; rho(vol24, |error|)
                                 for reference. All with CIs
    coverage_by_regime.csv       Fig 8. Coverage, width and Winkler per regime
    coverage_rolling.csv         Fig 9. Trailing 30-day coverage on each test day
    coverage_by_difficulty.csv   Fig 11. Coverage per decile of three difficulty
                                 measures (disagreement within lead, vol24,
                                 |temperature - 18 C|) and on the hardest /
                                 easiest 20 % of hours, with CUAD's paired lead
    panel_test_week.csv          Fig 1. The test week with the most heatwave hours
    ablation_design.csv          Table 4
    ablation_agents.csv          Fig 10. Leave one member out, with paired CIs
    ablation_conformal.csv       Calibration modes (supplementary)
    cost_latency.csv             Table 5
    headline.json                The numbers the abstract and conclusion quote
    report_meta.json             Store provenance, bootstrap scheme, selection rules

All CIs are percentile intervals from one moving-block bootstrap over forecast
origins (``store_eval.boot_indices``), shared by every method, so a difference
between two methods is a paired comparison. ``scripts/check_numbers.py``
recomputes the headline numbers from these files and writes the LaTeX macros.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from cuad.config.settings import Settings
from cuad.data.sources.calendar import LOCAL_TZ
from cuad.eval import store_eval
from cuad.eval.forecast_store import regime_label
from cuad.eval.metrics import hourly_scores, origin_means, percentile_ci

# Display names, used by the figures and by scripts/check_numbers.py.
LABELS: dict[str, str] = {
    "seasonal_naive": "Seasonal naive",
    "ets": "ETS",
    "prophet": "Prophet",
    "nbeats": "N-BEATS",
    "ridge": "Ridge",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "lstm": "LSTM",
    "sarima": "SARIMA",
    "quantile": "LightGBM quantile",
    "foundation_ts": "Chronos",
    "ets_agent": "ETS",
    "prophet_agent": "Prophet",
    "nbeats_agent": "N-BEATS",
    "raw_spread": "Raw panel spread (uncalibrated)",
    "volatility_scaled": "Volatility-scaled conformal",
    "constant_width": "Constant-width conformal, pooled factor",
    "constant_width_lead": "Constant-width conformal, per-lead-time factor",
    "cqr": "CQR (LightGBM quantile)",
    "cuad_pooled": "CUAD, pooled factor",
    "cuad": "CUAD, per-lead-time factor",
    "cuad_aci": "CUAD, adaptive (ACI)",
}

# Paper Table 3, in order.
INTERVAL_METHODS = (
    "raw_spread", "volatility_scaled", "constant_width", "constant_width_lead",
    "cqr", "cuad_pooled", "cuad", "cuad_aci",
)
# The constant-width interval the headline compares CUAD with: the one
# calibrated per lead time like CUAD, so the comparison isolates what scaling
# by disagreement adds (the pooled one would also credit per-lead calibration).
HEADLINE_BASELINE = "constant_width_lead"
REGIMES = ("all", "normal", "holiday", "heatwave", "cold_snap", "stress")
STRESS = frozenset({"holiday", "heatwave", "cold_snap"})
ROLLING_DAYS = 30
WEEK_ORIGINS = 7
# Coverage on easy vs hard hours (coverage_by_difficulty.csv), fixed before
# the first look at it: deciles of three difficulty measures, and the hardest /
# easiest two deciles (20 % of hours) as the summary groups.
DECILES = 10
HARD_DECILES = 2
TEMP_BASE_C = 18.0
DIFFICULTY_METHODS = ("cuad", "cuad_aci", "constant_width_lead", "constant_width", "volatility_scaled", "cqr")


def label(method: str) -> str:
    if method.endswith("_alone"):
        member = method[: -len("_alone")]
        return f"{LABELS.get(member, member)} alone"
    return LABELS.get(method, method)


def _ci(samples: np.ndarray) -> tuple[float, float]:
    return percentile_ci(samples, 0.95)


def _num(x: Any) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


# --- test-split context ---------------------------------------------------------


def test_context(store: pd.DataFrame, meta: dict, s: Settings) -> dict[str, Any]:
    """Per-row context of the test split, in the (origin, lead) order every raw uses."""
    test = store_eval._split(store, "test")
    h = int(meta["horizon"])
    if "regime" in test.columns:
        regime = test["regime"].map(regime_label).to_numpy(dtype=object)
    else:
        regime = _regimes_from_features(test, s)
    issued = pd.to_datetime(test["issued_at"], utc=True)
    if "temp_c" in test.columns and test["temp_c"].notna().all():
        temp = test["temp_c"].to_numpy(dtype=float)
    else:
        looked_up = _from_features(test, s, "temp_c")
        temp = None if looked_up is None else np.asarray(looked_up.tolist(), dtype=float)
    return {
        "test": test,
        "h": h,
        "lead": test["lead"].to_numpy(dtype=int),
        "timestamp": pd.to_datetime(test["timestamp"], utc=True),
        "origin_date": issued.dt.tz_convert(LOCAL_TZ).dt.date.to_numpy().reshape(-1, h)[:, 0]
        if issued.notna().all() else None,
        "regime": regime,
        "vol24": test["vol24"].to_numpy(dtype=float),
        "temp_c": temp,
    }


def _from_features(test: pd.DataFrame, s: Settings, column: str) -> pd.Series | None:
    """One feature-table column at the test hours, for stores written before it was stored."""
    if not s.features_path.is_file() or test["timestamp"].isna().any():
        return None
    feats = pd.read_parquet(s.features_path)
    if column not in feats.columns:
        return None
    values = feats.set_index(pd.to_datetime(feats["timestamp"], utc=True))[column]
    return values.reindex(pd.to_datetime(test["timestamp"], utc=True))


def _regimes_from_features(test: pd.DataFrame, s: Settings) -> np.ndarray | None:
    """Stores written before the regime column: join event_flag from the feature table."""
    looked_up = _from_features(test, s, "event_flag")
    if looked_up is None:
        return None
    return np.array([regime_label(f) for f in looked_up.tolist()], dtype=object)


# --- tables ---------------------------------------------------------------------


def benchmark_table(rows: list[dict], cal_mape: dict[str, float]) -> pd.DataFrame:
    """Every row of the benchmark, with display labels.

    ``calibration_MAPE`` (member rows only) is the calibration-year MAPE that
    picks Table 2's best single member, so the choice can be checked from this file.
    """
    df = pd.DataFrame(rows)
    df.insert(1, "label", [label(m) for m in df["method"]])
    df.insert(2, "kind", ["interval" if r.get("PICP") is not None else "point" for r in rows])
    df["calibration_MAPE"] = [
        cal_mape.get(m[: -len("_alone")]) if m.endswith("_alone") else None for m in df["method"]
    ]
    return df


def coverage_by_horizon(raws: dict, notes: dict, ctx: dict, alpha: float) -> pd.DataFrame:
    h = ctx["h"]
    q_by_method = _q_hat_by_lead(notes, h)
    out = []
    for m, raw in raws.items():
        if "lo" not in raw:
            continue
        sc = hourly_scores(raw["y_true"], None, raw["lo"], raw["hi"], alpha=alpha)
        cov = sc["covered"].reshape(-1, h).mean(axis=0)
        wid = sc["width"].reshape(-1, h).mean(axis=0)
        wink = sc["winkler"].reshape(-1, h).mean(axis=0)
        for k in range(h):
            q = q_by_method.get(m)
            out.append({
                "method": m, "label": label(m), "h": k + 1,
                "picp": float(cov[k]), "mean_width": float(wid[k]), "winkler": float(wink[k]),
                "q_hat": None if q is None else float(q[k]),
                "n": int(len(raw["y_true"]) // h),
            })
    return pd.DataFrame(out)


def _q_hat_by_lead(notes: dict, h: int) -> dict[str, list[float]]:
    cu = notes["cuad"]
    out = {"cuad": cu["q_hat_by_lead"], "cuad_pooled": [cu["pooled_q_hat"]] * h,
           "constant_width": [cu["cw_q_hat"]] * h}
    for name, d in notes["interval_baselines"].items():
        if "q_hat_by_lead" in d:
            out[name] = d["q_hat_by_lead"]
    return out


def spread_vs_error(raws: dict, notes: dict, ctx: dict, idx: np.ndarray, alpha: float, bins: int = 10) -> pd.DataFrame:
    """Mean |error| of the panel mean per decile of panel spread, plus coverage per decile."""
    h = ctx["h"]
    y = np.asarray(raws["cuad"]["y_true"])
    err = np.abs(y - np.asarray(raws["cuad"]["point"]))
    spread = np.asarray(notes["cuad"]["spread"], dtype=float)
    edges = np.quantile(spread, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges[1:-1], spread, side="right"), 0, bins - 1)
    cov = {
        m: hourly_scores(y, None, raws[m]["lo"], raws[m]["hi"], alpha=alpha)["covered"]
        for m in ("cuad", HEADLINE_BASELINE) if m in raws
    }
    out = []
    for b in range(bins):
        mask = which == b
        n = int(mask.sum())
        if n == 0:
            continue
        row = {
            "spread_bin": b + 1,
            "spread_lo": float(edges[b]), "spread_hi": float(edges[b + 1]),
            "spread_mid": float(np.median(spread[mask])),
            "mae": float(err[mask].mean()),
            "n": n,
        }
        row["mae_lo"], row["mae_hi"] = _ci(_masked_boot(err, mask, h, idx))
        for m, c in cov.items():
            row[f"picp_{m}"] = float(c[mask].mean())
            row[f"picp_{m}_lo"], row[f"picp_{m}_hi"] = _ci(_masked_boot(c, mask, h, idx))
        out.append(row)
    cols = ["spread_bin", "spread_mid", "mae", "mae_lo", "mae_hi", "n", "spread_lo", "spread_hi"]
    df = pd.DataFrame(out)
    return df[cols + [c for c in df.columns if c not in cols]]


def _masked_boot(values: np.ndarray, mask: np.ndarray, h: int, idx: np.ndarray) -> np.ndarray:
    """Bootstrap mean of ``values`` over the hours in ``mask``, resampling whole origins."""
    sums = np.where(mask, values, 0.0).reshape(-1, h).sum(axis=1)
    counts = mask.reshape(-1, h).sum(axis=1).astype(float)
    num, den = sums[idx].sum(axis=1), counts[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _pearson(x: np.ndarray, y: np.ndarray, axis: int) -> np.ndarray:
    xm = x - x.mean(axis=axis, keepdims=True)
    ym = y - y.mean(axis=axis, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (xm * ym).sum(axis=axis) / np.sqrt((xm**2).sum(axis=axis) * (ym**2).sum(axis=axis))


def _correlations(sp: np.ndarray, er: np.ndarray, vol: np.ndarray | None) -> dict[str, np.ndarray]:
    """Rank correlations for a batch of resamples, arrays shaped (batch, origins, lead)."""
    b = sp.shape[0]
    flat = lambda a: rankdata(a.reshape(b, -1), axis=1)  # noqa: E731
    out = {"spearman_all": _pearson(flat(sp), flat(er), axis=1)}
    rs, re_ = rankdata(sp, axis=1), rankdata(er, axis=1)
    r_se = _pearson(rs, re_, axis=1)  # (batch, lead)
    out["spearman_within_lead"] = np.nanmean(r_se, axis=1)
    if vol is not None:
        rv = rankdata(vol, axis=1)
        r_sv, r_ve = _pearson(rs, rv, axis=1), _pearson(rv, re_, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            partial = (r_se - r_sv * r_ve) / np.sqrt((1 - r_sv**2) * (1 - r_ve**2))
        out["partial_spearman_given_vol24_within_lead"] = np.nanmean(partial, axis=1)
        out["spearman_vol24_within_lead"] = np.nanmean(r_ve, axis=1)
    return out


DESCRIPTIONS = {
    "spearman_all": "rho(panel spread, |error|) over all test hours",
    "spearman_within_lead": "rho(panel spread, |error|) within each lead time, averaged over leads",
    "partial_spearman_given_vol24_within_lead": (
        "partial rho(panel spread, |error|) given 24 h load volatility, within each lead, averaged"
    ),
    "spearman_vol24_within_lead": "rho(24 h load volatility, |error|) within each lead, averaged (reference)",
}


def spread_error_correlation(raws: dict, notes: dict, ctx: dict, idx: np.ndarray, chunk: int = 100) -> pd.DataFrame:
    """RQ1: does disagreement rank the hours by how wrong the forecast is?

    Errors and spread both grow with lead time, so the pooled correlation
    partly reflects lead time; the within-lead version removes that. The
    partial version asks whether spread still ranks errors once recent load
    volatility is known.
    """
    h = ctx["h"]
    sp = np.asarray(notes["cuad"]["spread"], dtype=float).reshape(-1, h)
    er = np.abs(np.asarray(raws["cuad"]["y_true"]) - np.asarray(raws["cuad"]["point"])).reshape(-1, h)
    vol = ctx["vol24"].reshape(-1, h)
    vol = vol if np.isfinite(vol).all() else None

    point = {k: float(v[0]) for k, v in _correlations(sp[None], er[None], None if vol is None else vol[None]).items()}
    boots: dict[str, list[np.ndarray]] = {k: [] for k in point}
    for start in range(0, len(idx), chunk):
        sub = idx[start: start + chunk]
        res = _correlations(sp[sub], er[sub], None if vol is None else vol[sub])
        for k, v in res.items():
            boots[k].append(v)
    rows = []
    for k, v in point.items():
        lo, hi = _ci(np.concatenate(boots[k]))
        rows.append({"measure": k, "rho": v, "ci_lo": lo, "ci_hi": hi, "n_hours": int(sp.size),
                     "description": DESCRIPTIONS[k]})
    return pd.DataFrame(rows)


def coverage_by_regime(raws: dict, ctx: dict, idx: np.ndarray, alpha: float) -> pd.DataFrame:
    regime = ctx["regime"]
    h = ctx["h"]
    masks = {
        "all": np.ones(len(regime), dtype=bool),
        "normal": regime == "normal",
        "holiday": regime == "holiday",
        "heatwave": regime == "heatwave",
        "cold_snap": regime == "cold_snap",
        "stress": np.isin(regime, list(STRESS)),
    }
    out = []
    for m, raw in raws.items():
        if "lo" not in raw:
            continue
        sc = hourly_scores(raw["y_true"], None, raw["lo"], raw["hi"], alpha=alpha)
        for r in REGIMES:
            mask = masks[r]
            n = int(mask.sum())
            row: dict[str, Any] = {"method": m, "label": label(m), "regime": r, "n": n}
            if n:
                row["picp"] = float(sc["covered"][mask].mean())
                row["picp_lo"], row["picp_hi"] = _ci(_masked_boot(sc["covered"], mask, h, idx))
                row["mean_width"] = float(sc["width"][mask].mean())
                row["winkler"] = float(sc["winkler"][mask].mean())
                row["winkler_lo"], row["winkler_hi"] = _ci(_masked_boot(sc["winkler"], mask, h, idx))
            out.append(row)
    return pd.DataFrame(out)


def _decile(x: np.ndarray) -> np.ndarray:
    """0..9, equal-count bins by rank; ties broken by position, so it is deterministic."""
    r = rankdata(x, method="ordinal") - 1
    return (r * DECILES // len(x)).astype(int)


def difficulty_deciles(notes: dict, ctx: dict) -> dict[str, np.ndarray]:
    """Decile (0 = easiest, 9 = hardest) of every test hour under each difficulty measure.

    disagreement  the panel spread, ranked within each lead time (spread grows
                  with lead, so a pooled ranking would mostly sort by lead)
    volatility    vol24 at the issue time, one value per forecast origin
    temperature   |temperature - 18 C|, the degree-day base the features use;
                  independent of every interval method
    A measure whose input is missing or not finite is left out.
    """
    h, lead = ctx["h"], ctx["lead"]
    spread = np.asarray(notes["cuad"]["spread"], dtype=float)
    out: dict[str, np.ndarray] = {}
    dis = np.empty(len(spread), dtype=int)
    for k in np.unique(lead):
        m = lead == k
        dis[m] = _decile(spread[m])
    out["disagreement"] = dis
    vol = ctx["vol24"]
    if np.isfinite(vol).all():
        out["volatility"] = np.repeat(_decile(vol.reshape(-1, h)[:, 0]), h)
    temp = ctx.get("temp_c")
    if temp is not None and np.isfinite(temp).all():
        out["temperature"] = _decile(np.abs(temp - TEMP_BASE_C))
    return out


def coverage_by_difficulty(raws: dict, notes: dict, ctx: dict, idx: np.ndarray, alpha: float) -> pd.DataFrame:
    """Coverage on easy vs hard hours: per decile of three difficulty measures.

    Added after the first full evaluation (Nov 2026); the three measures and the
    "hardest / easiest 20 %" groups were fixed before this table was first
    computed, and all three are always reported. Rows: one per
    (difficulty, group, method), group = D1..D10, hardest_20pct, easiest_20pct.
    ``mae_point`` is the |error| of CUAD's point forecast in that group (are the
    hours really harder?). ``cuad_minus_picp`` is CUAD's coverage minus the
    method's on the same hours, with a paired CI from the shared bootstrap.
    """
    h = ctx["h"]
    y = np.asarray(raws["cuad"]["y_true"], dtype=float)
    err = np.abs(y - np.asarray(raws["cuad"]["point"], dtype=float))
    methods = [m for m in DIFFICULTY_METHODS if m in raws and "lo" in raws[m]]
    sc = {m: hourly_scores(raws[m]["y_true"], None, raws[m]["lo"], raws[m]["hi"], alpha=alpha) for m in methods}
    out = []
    for name, dec in difficulty_deciles(notes, ctx).items():
        groups = [(f"D{d + 1}", dec == d) for d in range(DECILES)]
        groups += [("hardest_20pct", dec >= DECILES - HARD_DECILES), ("easiest_20pct", dec < HARD_DECILES)]
        for group, mask in groups:
            n = int(mask.sum())
            if n == 0:
                continue
            for m in methods:
                c = sc[m]["covered"]
                row: dict[str, Any] = {
                    "difficulty": name, "group": group, "method": m, "label": label(m), "n": n,
                    "picp": float(c[mask].mean()),
                    "mean_width": float(sc[m]["width"][mask].mean()),
                    "mae_point": float(err[mask].mean()),
                }
                row["picp_lo"], row["picp_hi"] = _ci(_masked_boot(c, mask, h, idx))
                if m != "cuad":
                    d = sc["cuad"]["covered"] - c
                    row["cuad_minus_picp"] = float(d[mask].mean())
                    row["cuad_minus_lo"], row["cuad_minus_hi"] = _ci(_masked_boot(d, mask, h, idx))
                out.append(row)
    cols = ["difficulty", "group", "method", "label", "n", "picp", "picp_lo", "picp_hi", "mean_width",
            "mae_point", "cuad_minus_picp", "cuad_minus_lo", "cuad_minus_hi"]
    df = pd.DataFrame(out)
    return df.reindex(columns=cols)


def coverage_rolling(raws: dict, ctx: dict, alpha: float, days: int = ROLLING_DAYS) -> pd.DataFrame:
    """Coverage over the trailing ``days`` calendar days, for every test day.

    ``picp_30d`` is empty until the window is full (the first ``days`` - 1
    days); those rows are kept so the day's regime can still be shaded.
    """
    dates = ctx["origin_date"]
    if dates is None:
        return pd.DataFrame(columns=["date", "method", "label", "picp_30d", "n_hours", "regime_of_day"])
    h = ctx["h"]
    day = pd.to_datetime(pd.Series(dates))
    reg = pd.DataFrame(ctx["regime"].reshape(-1, h)).mode(axis=1)[0].to_numpy()
    first = day.iloc[0]
    out = []
    for m, raw in raws.items():
        if "lo" not in raw:
            continue
        cov = hourly_scores(raw["y_true"], None, raw["lo"], raw["hi"], alpha=alpha)["covered"].reshape(-1, h)
        hits = pd.Series(cov.sum(axis=1), index=day)
        hours = pd.Series(np.full(len(day), h, dtype=float), index=day)
        win = f"{days}D"
        rate = hits.rolling(win).sum() / hours.rolling(win).sum()
        n = hours.rolling(win).sum()
        for i, d in enumerate(day):
            full = (d - first).days >= days - 1
            out.append({"date": d.date().isoformat(), "method": m, "label": label(m),
                        "picp_30d": float(rate.iloc[i]) if full else None,
                        "n_hours": int(n.iloc[i]), "regime_of_day": reg[i]})
    return pd.DataFrame(out)


def panel_test_week(store: pd.DataFrame, meta: dict, raws: dict, ctx: dict) -> tuple[pd.DataFrame, dict]:
    """Fig 1: the WEEK_ORIGINS consecutive test origins with the most heatwave hours.

    Ties go to the earliest week. With no heatwave hour in the test year, the
    week with the highest observed load is used instead. The rule is fixed
    here, before any forecast is looked at.
    """
    h = ctx["h"]
    test = ctx["test"]
    n_o = len(test) // h
    w = min(WEEK_ORIGINS, n_o)
    heat = (ctx["regime"] == "heatwave").reshape(-1, h).sum(axis=1)
    window = np.convolve(heat, np.ones(w, dtype=int), mode="valid")
    if window.max() > 0:
        start, rule = int(np.argmax(window)), f"{w} consecutive test origins with the most heatwave hours (earliest on ties)"
    else:
        peak = test["y_true"].to_numpy(dtype=float).reshape(-1, h).max(axis=1)
        start = int(np.argmax(np.convolve(peak, np.ones(w), mode="valid")))
        rule = f"no heatwave hour in the test year: the {w} consecutive origins with the highest daily peaks"
    rows = slice(start * h, (start + w) * h)

    df = pd.DataFrame({
        "timestamp": ctx["timestamp"][rows].astype(str).to_numpy(),
        "issued_at": test["issued_at"].iloc[rows].astype(str).to_numpy(),
        "lead": ctx["lead"][rows],
        "regime": ctx["regime"][rows],
        "y_true": np.asarray(raws["cuad"]["y_true"])[rows],
        "point": np.asarray(raws["cuad"]["point"])[rows],
        "lo_cuad": np.asarray(raws["cuad"]["lo"])[rows],
        "hi_cuad": np.asarray(raws["cuad"]["hi"])[rows],
        "lo_const": np.asarray(raws[HEADLINE_BASELINE]["lo"])[rows],
        "hi_const": np.asarray(raws[HEADLINE_BASELINE]["hi"])[rows],
    })
    for m in store_eval.members(meta):
        pred = test[f"pred__{m}"].to_numpy(dtype=float)[rows]
        usable = (test[f"status__{m}"] == "").to_numpy()[rows]
        df[f"pred_{m}"] = np.where(usable, pred, np.nan)  # what the panel actually used
    in_cuad = (df["y_true"] >= df["lo_cuad"]) & (df["y_true"] <= df["hi_cuad"])
    in_const = (df["y_true"] >= df["lo_const"]) & (df["y_true"] <= df["hi_const"])
    df["inside_cuad_only"] = in_cuad & ~in_const
    df["inside_const_only"] = in_const & ~in_cuad
    return df, {"rule": rule, "first_origin": str(df["issued_at"].iloc[0]), "heatwave_hours": int(window.max())}


def ablation_agents(store: pd.DataFrame, meta: dict, s: Settings, idx: np.ndarray, full: dict) -> pd.DataFrame:
    """Leave one member out: change in Winkler, coverage, width and MAPE vs the full panel.

    Positive d_winkler means the panel got worse without the member, i.e. the
    member earns its place. Differences are paired (same resampled days).
    """
    h = int(meta["horizon"])
    cost = store_eval.cost(store, meta)
    base = hourly_scores(full["y_true"], full["point"], full["lo"], full["hi"], alpha=s.alpha)
    out = []
    for name, (removed, use) in store_eval.agent_variants(store_eval.members(meta)).items():
        if removed is None:
            continue
        row: dict[str, Any] = {"removed": removed, "label": LABELS.get(removed, removed), "variant": name}
        try:
            cu = store_eval.cuad_intervals(store, meta, s, use=use)
        except RuntimeError as exc:  # fewer than two usable members left at some test origin
            row["error"] = str(exc)
            out.append(row)
            continue
        sc = hourly_scores(cu["y_true"], cu["point"], cu["lo"], cu["hi"], alpha=s.alpha)
        for key, metric, scale in (("winkler", "winkler", 1.0), ("covered", "picp", 100.0),
                                   ("width", "width_mw", 1.0), ("ape", "mape", 1.0)):
            d = (sc[key] - base[key]) * scale
            row[f"d_{metric}"] = float(d.mean())
            row[f"d_{metric}_lo"], row[f"d_{metric}_hi"] = _ci(origin_means(d, h)[idx].mean(axis=1))
        row["picp"] = float(sc["covered"].mean())
        row["winkler"] = float(sc["winkler"].mean())
        row["latency_ms"] = cost[removed]["predict_ms_mean"]
        row["fit_s"] = cost[removed]["fit_s"]
        out.append(row)
    return pd.DataFrame(out)


def cost_latency(store: pd.DataFrame, meta: dict) -> pd.DataFrame:
    hw = meta.get("hardware") or {}
    devices = meta.get("devices") or {}
    cores = hw.get("nslots") or hw.get("cpu_count")
    out = []
    for m, c in store_eval.cost(store, meta).items():
        device = devices.get(m) or ("cuda" if m in ("lstm", "foundation_ts") and hw.get("gpu") else "cpu")
        where = f"GPU ({hw.get('gpu')})" if str(device).startswith("cuda") else f"CPU ({hw.get('processor')}, {cores} cores)"
        out.append({
            "model": m, "label": LABELS.get(m, m),
            "train_s": c["fit_s"], "forecast_ms_per_origin": c["predict_ms_mean"],
            "forecast_ms_median": c["predict_ms_median"], "n_forecasts": c["n_predictions"],
            "device": device, "hardware": where,
        })
    return pd.DataFrame(out)


# --- headline -------------------------------------------------------------------


def _with_ci(value: float, lo: float, hi: float) -> dict[str, float | None]:
    return {"value": _num(value), "lo": _num(lo), "hi": _num(hi)}


def _row_metric(rows: dict[str, dict], method: str, metric: str) -> dict[str, float | None]:
    r = rows[method]
    return _with_ci(r[metric], r[f"{metric}_CI_lower"], r[f"{metric}_CI_upper"])


def _paired_reduction(raws: dict, a: str, b: str, key: str, h: int, idx: np.ndarray, alpha: float) -> dict:
    """100 * (1 - mean_a / mean_b): how much lower method a's score is than b's, paired CI."""
    sa = hourly_scores(raws[a]["y_true"], raws[a]["point"], raws[a].get("lo"), raws[a].get("hi"), alpha=alpha)[key]
    sb = hourly_scores(raws[b]["y_true"], raws[b]["point"], raws[b].get("lo"), raws[b].get("hi"), alpha=alpha)[key]
    ma, mb = origin_means(sa, h), origin_means(sb, h)
    boot = 100 * (1 - ma[idx].mean(axis=1) / mb[idx].mean(axis=1))
    return _with_ci(100 * (1 - sa.mean() / sb.mean()), *_ci(boot))


def headline(
    rows: list[dict], details: dict, raws: dict, regime_df: pd.DataFrame, corr: pd.DataFrame,
    cal_mape: dict[str, float], ctx: dict, idx: np.ndarray, s: Settings,
    difficulty: pd.DataFrame | None = None,
) -> dict[str, Any]:
    h = ctx["h"]
    by = {r["method"]: r for r in rows}
    out: dict[str, Any] = {
        "horizon": h,
        "nominal_coverage": 1 - s.alpha,
        "n_test_hours": len(raws["cuad"]["y_true"]),
        "n_test_origins": len(raws["cuad"]["y_true"]) // h,
        "test_first_day": str(ctx["origin_date"][0]) if ctx["origin_date"] is not None else None,
        "test_last_day": str(ctx["origin_date"][-1]) if ctx["origin_date"] is not None else None,
        "baseline": HEADLINE_BASELINE,
        "beta_mw": details["beta"],
        "q_hat_min": min(details["q_hat_by_lead"]),
        "q_hat_max": max(details["q_hat_by_lead"]),
        "pooled_q_hat": details["pooled_q_hat"],
    }
    for m in INTERVAL_METHODS:
        if m in by:
            out[m] = {k: _row_metric(by, m, k) for k in ("PICP", "Width_MW", "Winkler", "Pinball")}
    for other in (HEADLINE_BASELINE, "volatility_scaled", "cqr", "constant_width"):
        if other in raws:
            out[f"winkler_reduction_vs_{other}_pct"] = _paired_reduction(raws, "cuad", other, "winkler", h, idx, s.alpha)
            out[f"width_reduction_vs_{other}_pct"] = _paired_reduction(raws, "cuad", other, "width", h, idx, s.alpha)

    if not regime_df.empty:
        reg = regime_df.set_index(["method", "regime"])
        out["regime_hours"] = {r: int(reg.loc[("cuad", r), "n"]) for r in REGIMES if ("cuad", r) in reg.index}
        for m in ("cuad", HEADLINE_BASELINE, "cqr", "volatility_scaled", "cuad_aci"):
            if (m, "stress") in reg.index and reg.loc[(m, "stress"), "n"] > 0:
                r = reg.loc[(m, "stress")]
                out[f"stress_coverage_{m}"] = _with_ci(r["picp"], r["picp_lo"], r["picp_hi"])

    members_alone = {m: v for m, v in cal_mape.items() if f"{m}_alone" in by}
    if members_alone:
        best = min(members_alone, key=members_alone.get)
        b = by[f"{best}_alone"]
        out["best_single_member"] = {
            "member": best,
            "label": LABELS.get(best, best),
            "selected_by": "lowest calibration-year MAPE",
            "calibration_mape": members_alone[best],
            "MAPE": _row_metric(by, f"{best}_alone", "MAPE"),
            "RMSE": _row_metric(by, f"{best}_alone", "RMSE"),
            "MAE": _row_metric(by, f"{best}_alone", "MAE"),
            "dm_stat_vs_cuad": b["DM_stat"], "dm_p_vs_cuad": b["DM_p_value"],
        }
        out["mape_reduction_vs_best_single_pct"] = _paired_reduction(raws, "cuad", f"{best}_alone", "ape", h, idx, s.alpha)
    out["panel_mean"] = {k: _row_metric(by, "cuad", k) for k in ("MAPE", "RMSE", "MAE")}
    out["correlation"] = {
        r["measure"]: _with_ci(r["rho"], r["ci_lo"], r["ci_hi"]) for r in corr.to_dict("records")
    }
    if difficulty is not None and not difficulty.empty:
        out["coverage_by_difficulty"] = difficulty_headline(difficulty, 1 - s.alpha)
    return out


def difficulty_headline(difficulty: pd.DataFrame, nominal: float) -> dict[str, Any]:
    """Per difficulty measure and method: hardest / easiest 20 % coverage, CUAD's paired
    lead on the hardest 20 %, and the mean |decile coverage - nominal| (0 = equally
    honest on easy and hard hours)."""
    out: dict[str, Any] = {}
    for name, sub in difficulty.groupby("difficulty", sort=False):
        per: dict[str, Any] = {}
        for m, g in sub.groupby("method", sort=False):
            g = g.set_index("group")
            dec = g.loc[[f"D{d + 1}" for d in range(DECILES) if f"D{d + 1}" in g.index], "picp"]
            e: dict[str, Any] = {
                grp: _with_ci(g.loc[grp, "picp"], g.loc[grp, "picp_lo"], g.loc[grp, "picp_hi"])
                for grp in ("hardest_20pct", "easiest_20pct") if grp in g.index
            }
            e["decile_gap"] = _num(np.mean(np.abs(dec.to_numpy() - nominal)))
            if m != "cuad" and "hardest_20pct" in g.index:
                r = g.loc["hardest_20pct"]
                e["cuad_minus_hardest_20pct"] = _with_ci(r["cuad_minus_picp"], r["cuad_minus_lo"], r["cuad_minus_hi"])
            per[m] = e
        out[name] = per
    return out


# --- driver ---------------------------------------------------------------------


def write_report(store: pd.DataFrame, meta: dict, s: Settings, out_dir: Path | str | None = None) -> dict[str, Path]:
    """Write every paper table / figure source for one store; returns {name: path}."""
    out = Path(out_dir) if out_dir is not None else s.results_dir
    out.mkdir(parents=True, exist_ok=True)
    raws, notes = store_eval.method_raws(store, meta, s)
    rows, details = store_eval.evaluate_store(store, meta, s, raws_notes=(raws, notes))
    ctx = test_context(store, meta, s)
    idx = store_eval.boot_indices(meta, s, len(raws["cuad"]["y_true"]))
    alpha = s.alpha
    written: dict[str, Path] = {}

    def save(name: str, df: pd.DataFrame) -> None:
        path = out / f"{name}.csv"
        df.to_csv(path, index=False)
        written[name] = path

    cal_mape = store_eval.calibration_mape(store, meta)
    save("benchmark_main", benchmark_table(rows, cal_mape))
    save("coverage_by_horizon", coverage_by_horizon(raws, notes, ctx, alpha))
    save("spread_vs_error", spread_vs_error(raws, notes, ctx, idx, alpha))
    corr = spread_error_correlation(raws, notes, ctx, idx)
    save("spread_error_correlation", corr)

    regime_df = pd.DataFrame()
    week_info: dict[str, Any] = {"skipped": "no regime labels (store without a regime column and no feature table)"}
    if ctx["regime"] is not None:
        regime_df = coverage_by_regime(raws, ctx, idx, alpha)
        save("coverage_by_regime", regime_df)
        if ctx["origin_date"] is not None:
            week, week_info = panel_test_week(store, meta, raws, ctx)
            save("panel_test_week", week)
    else:
        ctx["regime"] = np.full(len(raws["cuad"]["y_true"]), "normal", dtype=object)
    save("coverage_rolling", coverage_rolling(raws, ctx, alpha))
    difficulty = coverage_by_difficulty(raws, notes, ctx, idx, alpha)
    save("coverage_by_difficulty", difficulty)

    design = store_eval.design_ablation(store, meta, s)
    save("ablation_design", pd.DataFrame(design["results"]))
    save("ablation_agents", ablation_agents(store, meta, s, idx, raws["cuad"]))
    save("ablation_conformal", pd.DataFrame(store_eval.conformal_ablation(store, meta, s)["results"]))
    save("cost_latency", cost_latency(store, meta))

    head = headline(rows, details, raws, regime_df, corr, cal_mape, ctx, idx, s, difficulty)
    (out / "headline.json").write_text(json.dumps(head, indent=2, default=_json_default), encoding="utf-8")
    written["headline"] = out / "headline.json"

    report_meta = {
        "store": {k: meta.get(k) for k in ("version", "horizon", "region", "panel", "created_at", "git_commit", "git_dirty", "fold", "hardware")},
        "origins": meta.get("origins"),
        "bootstrap": store_eval.bootstrap_info(meta, s),
        "alpha": alpha,
        "headline_baseline": HEADLINE_BASELINE,
        "test_week": week_info,
        "rows_skipped": details["rows_skipped"],
        "exclusions": details["exclusions"],
        "baseline_errors": details["baseline_errors"],
        "files": {k: v.name for k, v in written.items()},
    }
    (out / "report_meta.json").write_text(json.dumps(report_meta, indent=2, default=_json_default), encoding="utf-8")
    written["report_meta"] = out / "report_meta.json"
    return written


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


__all__ = ["write_report", "LABELS", "INTERVAL_METHODS", "HEADLINE_BASELINE", "REGIMES", "label"]
