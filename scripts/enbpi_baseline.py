"""EnbPI (Xu and Xie, 2021) baseline for the day-ahead store.

A bootstrap ensemble of LightGBM regressors is trained on the training split
with the same features and hyperparameters as the panel's LightGBM member, on
moving-block (one-week) resamples. The point forecast is the ensemble mean,
rolled forward 24 h like any panel member. Intervals use signed residuals per
lead time: the window starts with the calibration-year residuals and, after each
test origin, drops the oldest day and adds that day's residuals. The quantile
split (beta, 1 - alpha + beta) is the one giving the narrowest interval.
Residuals are out of sample, so leave-one-out aggregation is not needed.

    PYTHONPATH=src python scripts/enbpi_baseline.py [--results results]
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

from cuad.agents.tools import fit_agent, future_context, predict_context
from cuad.config.settings import get_settings
from cuad.eval import report, store_eval as se
from cuad.eval.baselines import CONTEXT_HOURS
from cuad.eval.metrics import picp, pinaw, point_metrics, winkler

H, B, BLOCK = 24, 25, 168
ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--features", default="data/processed/ISO-NE/features.parquet")
a = ap.parse_args()
s = get_settings()
res = Path(a.results)

feats = pd.read_parquet(a.features)
feats["timestamp"] = pd.to_datetime(feats["timestamp"], utc=True)
feats = feats.sort_values("timestamp").reset_index(drop=True)
store = pd.read_parquet(res / "forecasts/h24.parquet")
meta = json.loads((res / "forecasts/h24.meta.json").read_text())
store["timestamp"] = pd.to_datetime(store["timestamp"], utc=True)
store = store.sort_values(["split", "origin", "lead"])
train = feats[feats.timestamp < store.timestamp.min()]
rows_of = pd.Series(feats.index, index=feats.timestamp)

base = fit_agent("lightgbm", train, H)


def forecast(agent, predict_fn, first_ts):
    o = int(rows_of[first_ts])
    ctx = predict_context(feats.iloc[max(0, o - CONTEXT_HOURS):o])
    fut = future_context(feats.iloc[o:o + H])
    return agent._recursive_multi_step(ctx, H, predict_fn, history=ctx["load_mw"], future=fut)


firsts = store[store.lead == store.lead.min()]
# Check: the rebuilt single LightGBM member must reproduce the stored forecasts.
for _, r in firsts.iloc[::90].iterrows():
    mine = forecast(base, base._predict_row, r.timestamp)
    saved = store[(store.split == r.split) & (store.origin == r.origin)]["pred__lightgbm"].to_numpy()
    gap = float(np.max(np.abs(np.array(mine) - saved)))
    print(f"check {r.split} {r.timestamp.date()} max gap {gap:.3f} MW", flush=True)

# Block-bootstrap ensemble.
X = train[base.cols + ["load_mw"]].dropna().reset_index(drop=True)
rng = np.random.default_rng(s.seed)
boosters = []
for b in range(B):
    starts = rng.integers(0, len(X) - BLOCK, size=len(X) // BLOCK + 1)
    idx = np.concatenate([np.arange(i, i + BLOCK) for i in starts])[:len(X)]
    mdl = type(base.model)(**base.model.get_params())
    mdl.fit(X.iloc[idx][base.cols], X.iloc[idx]["load_mw"])
    boosters.append(mdl.booster_)


def ensemble_row(row_df):
    x = row_df[base.cols].to_numpy(dtype=float)
    return float(np.mean([bst.predict(x)[0] for bst in boosters]))


pred = {}
for n, (_, r) in enumerate(firsts.iterrows()):
    pred[(r.split, r.origin)] = forecast(base, ensemble_row, r.timestamp)
    if n % 100 == 0:
        print("origin", n, flush=True)


def arrays(split):
    d = store[store.split == split]
    y = d.y_true.to_numpy(dtype=float).reshape(-1, H)
    p = np.array([pred[(split, o)] for o in d.origin.to_numpy()[::H]])
    return y, p


y_cal, p_cal = arrays("calibration")
y, p = arrays("test")
window = y_cal - p_cal
betas = np.linspace(0.0, s.alpha, 21)
lo, hi = np.empty_like(p), np.empty_like(p)
for d in range(len(p)):
    q_lo = np.quantile(window, betas, axis=0, method="lower")
    q_hi = np.quantile(window, 1 - s.alpha + betas, axis=0, method="higher")
    best = np.argmin(q_hi - q_lo, axis=0)
    k = np.arange(H)
    lo[d], hi[d] = p[d] + q_lo[best, k], p[d] + q_hi[best, k]
    window = np.vstack([window[1:], y[d] - p[d]])

raws, notes = se.method_raws(store.reset_index(drop=True), meta, s)
cu = raws["cuad"]
assert np.allclose(cu["y_true"], y.ravel()), "test hours differ"
raws["enbpi"] = {"y_true": y.ravel().tolist(), "point": p.ravel().tolist(),
                 "lo": lo.ravel().tolist(), "hi": hi.ravel().tolist()}
idx = se.boot_indices(meta, s, len(y.ravel()))
out = res / "enbpi"
out.mkdir(exist_ok=True)
pd.DataFrame({"y_true": y.ravel(), "point": p.ravel(), "lo": lo.ravel(), "hi": hi.ravel()}).to_csv(out / "enbpi_intervals.csv", index=False)

# Paired block bootstrap of the Winkler difference, CUAD minus EnbPI.
def score(r):
    t, l, h = (np.asarray(r[k], float) for k in ("y_true", "lo", "hi"))
    return (h - l) + (2 / s.alpha) * (np.maximum(l - t, 0) + np.maximum(t - h, 0))

summary = {}
for name in ("enbpi", "cuad", "constant_width_lead"):
    r = raws[name]
    pm = point_metrics(r["y_true"], r["point"])
    print(f"{name}: MAPE {pm['MAPE']:.3f} RMSE {pm['RMSE']:.1f} PICP {picp(r['y_true'], r['lo'], r['hi']):.4f} "
          f"PINAW {pinaw(r['y_true'], r['lo'], r['hi']):.4f} Winkler {winkler(r['y_true'], r['lo'], r['hi'], alpha=s.alpha):.1f}")
    summary[name] = {"MAPE": pm["MAPE"], "PICP": picp(r["y_true"], r["lo"], r["hi"]), "PINAW": pinaw(r["y_true"], r["lo"], r["hi"]),
                     "Winkler": winkler(r["y_true"], r["lo"], r["hi"], alpha=s.alpha)}
diff = (score(cu) - score(raws["enbpi"])).reshape(-1, H).mean(axis=1)
boot = diff[np.asarray(idx)].mean(axis=1)
print("Winkler CUAD - EnbPI", round(diff.mean(), 1), "95% CI", np.round(np.percentile(boot, [2.5, 97.5]), 1))

spread = np.asarray(notes["cuad"]["spread"], float)
lead = np.tile(np.arange(H), len(y))
rank = np.empty(len(spread), int)
for k in range(H):
    m = lead == k
    rank[m] = report._decile(spread[m])
for label, mask in (("hardest", rank >= 8), ("easiest", rank < 2)):
    for name in ("enbpi", "cuad", "constant_width_lead"):
        r = raws[name]
        t, l, h = (np.asarray(r[k], float) for k in ("y_true", "lo", "hi"))
        print(f"{label} disagreement {name}: coverage {((t >= l) & (t <= h))[mask].mean():.4f} width {(h - l)[mask].mean():.0f}")
        summary[name][f"PICP_{label}_20pct"] = float(((t >= l) & (t <= h))[mask].mean())

summary["winkler_cuad_minus_enbpi"] = {"value": float(diff.mean()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}
(out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
