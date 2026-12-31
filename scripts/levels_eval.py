"""Calibration across nominal levels, quantile score and coverage tests.

Reads a forecast store and writes, next to the other results:
  levels_reliability.csv    observed coverage per method and nominal level, with bootstrap intervals
  levels_quantile_score.csv mean pinball loss over the 99 percentiles, and paired differences to CUAD
  levels_tests.csv          Kupiec and Christoffersen tests at the 90% level, one per lead time
and, with --tex, LaTeX macros for the paper.

  python scripts/levels_eval.py results [--tex out.tex --prefix Rep]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

MEMBERS = ["ridge", "lightgbm", "xgboost", "lstm", "sarima", "quantile", "foundation_ts"]
LEVELS = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
TAUS = np.arange(1, 100) / 100
BLOCK, N_BOOT, SEED = 7, 1000, 42


def conformal_quantile(scores, level):
    s = np.sort(scores)
    k = math.ceil((len(s) + 1) * level - 1e-9)
    return s[min(max(k, 1), len(s)) - 1]


def half_widths(cal, test, scale, level):
    """Half-width per test hour: one conformal factor per lead time."""
    out = np.empty(len(test))
    for h in range(1, 25):
        c = cal["lead"].values == h
        t = test["lead"].values == h
        r = np.abs(cal["y_true"].values - cal["point"].values)[c] / cal[scale].values[c]
        out[t] = conformal_quantile(r, level) * test[scale].values[t]
    return out


def cqr_interval(cal, test, level=0.90):
    lo, hi = np.empty(len(test)), np.empty(len(test))
    for h in range(1, 25):
        c, t = cal["lead"].values == h, test["lead"].values == h
        e = np.maximum(cal["q0.05__quantile"] - cal["y_true"], cal["y_true"] - cal["q0.95__quantile"]).values[c]
        q = conformal_quantile(e, level)
        lo[t] = test["q0.05__quantile"].values[t] - q
        hi[t] = test["q0.95__quantile"].values[t] + q
    return lo, hi


def block_index(n, rng):
    starts = rng.integers(0, n - BLOCK + 1, size=(N_BOOT, math.ceil(n / BLOCK)))
    return (starts[:, :, None] + np.arange(BLOCK)).reshape(N_BOOT, -1)[:, :n]


def lr_tests(hit):
    """Kupiec (unconditional) and Christoffersen (conditional coverage) p-values at 90%."""
    miss = (~hit).astype(int)
    n, x, p = len(miss), int(miss.sum()), 0.10

    def ll(k, m, q):  # k misses among m, probability q
        return (k * math.log(q) if k else 0.0) + ((m - k) * math.log(1 - q) if m - k else 0.0)

    uc = -2 * (ll(x, n, p) - ll(x, n, x / n if x else 0.5 if n == 0 else 1e-12))
    a, b = miss[:-1], miss[1:]
    n0, n1 = int((a == 0).sum()), int((a == 1).sum())
    k0, k1 = int(b[a == 0].sum()), int(b[a == 1].sum())
    pi = (k0 + k1) / (n0 + n1)
    ind = -2 * (ll(k0 + k1, n0 + n1, pi) - ll(k0, n0, k0 / n0) - (ll(k1, n1, k1 / n1) if n1 else 0.0))
    return chi2.sf(uc, 1), chi2.sf(uc + ind, 2)


def main(root: Path, tex: Path | None, prefix: str):
    df = pd.read_parquet(root / "forecasts" / "h24.parquet").sort_values(["split", "origin", "lead"])
    p = df[[f"pred__{m}" for m in MEMBERS]].to_numpy()
    df["point"], df["spread"] = p.mean(1), p.std(1)
    cal, test = (df[df["split"] == s].reset_index(drop=True) for s in ("calibration", "test"))
    beta, beta_v = np.median(cal["spread"]), np.median(cal["vol24"])
    for d in (cal, test):
        d["s_cuad"], d["s_const"], d["s_vol"] = d["spread"] + beta, 1.0, d["vol24"] + beta_v
    methods = {"cuad": "s_cuad", "constant_width_lead": "s_const", "volatility_scaled": "s_vol"}

    y, mu = test["y_true"].values, test["point"].values
    codes, _ = pd.factorize(test["origin"])
    n_o = codes.max() + 1
    size = np.bincount(codes)
    idx = block_index(n_o, np.random.default_rng(SEED))

    def boot(v):
        s = np.bincount(codes, weights=v)
        b = s[idx].sum(1) / size[idx].sum(1)
        return v.mean(), *np.percentile(b, [2.5, 97.5])

    rel, hits90, wink = [], {}, {}
    for m, sc in methods.items():
        for lv in LEVELS:
            hit = np.abs(y - mu) <= half_widths(cal, test, sc, lv)
            rel.append((m, lv, *boot(hit.astype(float))))
            if lv == 0.90:
                hits90[m] = hit
                hw = half_widths(cal, test, sc, lv)
                wink[m] = (2 * hw + 20 * np.maximum(np.abs(y - mu) - hw, 0)).mean()
    lo, hi = cqr_interval(cal, test)
    hits90["cqr"] = (y >= lo) & (y <= hi)
    wink["cqr"] = (hi - lo + 20 * np.maximum(lo - y, 0) + 20 * np.maximum(y - hi, 0)).mean()
    rel = pd.DataFrame(rel, columns=["method", "nominal", "coverage", "lo", "hi"])

    loss = {}
    for m, sc in methods.items():
        tot = np.zeros(len(y))
        for tau in TAUS:
            q = mu if tau == 0.5 else mu + np.sign(tau - 0.5) * half_widths(cal, test, sc, abs(2 * tau - 1))
            tot += np.maximum(tau * (y - q), (tau - 1) * (y - q))
        loss[m] = tot / len(TAUS)
    qs = pd.DataFrame([(m, *boot(v), *boot(100 * (v - loss["cuad"]) / loss["cuad"].mean())) for m, v in loss.items()],
                      columns=["method", "score", "lo", "hi", "excess_pct", "excess_lo", "excess_hi"])

    lead = test["lead"].values
    ts = [(m, h, *lr_tests(hit[lead == h])) for m, hit in hits90.items() for h in range(1, 25)]
    ts = pd.DataFrame(ts, columns=["method", "lead", "kupiec_p", "christoffersen_p"])

    rel.to_csv(root / "levels_reliability.csv", index=False)
    qs.to_csv(root / "levels_quantile_score.csv", index=False)
    ts.to_csv(root / "levels_tests.csv", index=False)
    passed = ts.assign(k=ts.kupiec_p > 0.05, c=ts.christoffersen_p > 0.05).groupby("method")[["k", "c"]].sum()
    print("90% check:", {m: (round(100 * h.mean(), 2), round(wink[m], 1)) for m, h in hits90.items()})
    print(rel.assign(coverage=(100 * rel.coverage).round(1)).pivot(index="method", columns="nominal", values="coverage"))
    print(qs.round(2).to_string(index=False)); print(passed)

    if tex:
        nm = {"cuad": "Cuad", "constant_width_lead": "Base", "volatility_scaled": "Vol", "cqr": "Cqr"}
        lv = {0.5: "Fifty", 0.6: "Sixty", 0.7: "Seventy", 0.8: "Eighty", 0.9: "Ninety", 0.95: "NinetyFive"}
        L = ["% Written by scripts/levels_eval.py; do not edit."]
        add = lambda k, v: L.append(f"\\newcommand{{\\{prefix}{k}}}{{{v}}}")
        for r in rel.itertuples():
            for s, v in (("", r.coverage), ("Lo", r.lo), ("Hi", r.hi)):
                add(f"Lev{lv[r.nominal]}{nm[r.method]}{s}", f"{100 * v:.1f}")
        for m in methods:
            g = rel[rel.method == m]
            add(f"LevMaxGap{nm[m]}", f"{100 * (g.coverage - g.nominal).abs().max():.1f}")
        for r in qs.itertuples():
            add(f"Qs{nm[r.method]}", f"{r.score:.1f}")
            if r.method != "cuad":
                for s, v in (("", r.excess_pct), ("Lo", r.excess_lo), ("Hi", r.excess_hi)):
                    add(f"QsExcess{nm[r.method]}{s}", f"{v:.1f}".replace("-0.0", "0.0"))
        for m, r in passed.iterrows():
            add(f"Kup{nm[m]}", int(r.k)); add(f"Chr{nm[m]}", int(r.c))
        tex.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path); a.add_argument("--tex", type=Path); a.add_argument("--prefix", default="")
    n = a.parse_args(); main(n.root, n.tex, n.prefix)
