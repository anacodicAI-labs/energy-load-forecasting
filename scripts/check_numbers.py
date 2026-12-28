#!/usr/bin/env python3
"""Recompute the paper's numbers from the result files and write them as LaTeX.

Reads only the files `python main.py report` writes into results/ (CSV and
JSON; no forecast store, no model code), so a reader can check every number
in the paper from the released files alone:

    python scripts/check_numbers.py [--results results] [--out results/paper] [--prefix Rep]

1. Checks: each headline number in headline.json is recomputed from the CSVs
   (e.g. the Winkler reduction from the two Winkler scores in
   benchmark_main.csv), and the files are checked against each other
   (coverage by lead, by regime and by difficulty decile average back to the
   overall coverage).
   Any mismatch is listed and the exit code is 1.
2. Writes:
     numbers.tex       \\newcommand macros for every number quoted in the text
     table2.tex ...    the body rows of Tables 2-5, to \\input into a tabular
     provenance.csv    every macro: value, source file, row/column (Table A1)

Cells are "value [lower, upper]" with the 95 % bootstrap interval.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

TOL = 1e-6
TABLE2_BASELINES = {"seasonal_naive": "Seasonal naive", "ets": "ETS", "prophet": "Prophet", "nbeats": "N-BEATS"}
TABLE3 = (
    "raw_spread", "volatility_scaled", "constant_width", "constant_width_lead",
    "cqr", "cuad_pooled", "cuad", "cuad_aci",
)
TABLE5_ORDER = ("ridge", "lightgbm", "xgboost", "lstm", "sarima", "quantile", "foundation_ts")


class Book:
    """Collects macros, their provenance, and failed checks."""

    def __init__(self) -> None:
        self.macros: list[tuple[str, str, str, str]] = []  # name, value, file, selector
        self.failures: list[str] = []
        self.checks = 0

    def macro(self, name: str, value: str, file: str, selector: str) -> None:
        if not name.isalpha():
            raise ValueError(f"LaTeX macro names are letters only: {name}")
        self.macros.append((name, value, file, selector))

    def check(self, what: str, got: float | None, expected: float | None, tol: float = TOL) -> None:
        self.checks += 1
        if got is None or expected is None:
            if got is not expected:
                self.failures.append(f"{what}: {got} vs {expected}")
            return
        if not math.isclose(float(got), float(expected), rel_tol=tol, abs_tol=tol):
            self.failures.append(f"{what}: recomputed {got!r}, file says {expected!r}")


def tex_escape(text: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(a, b)
    return text


def fmt(x, digits: int) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    v = round(float(x), digits)
    return f"{0.0 if v == 0 else v:.{digits}f}"  # no "-0.0"


def cell(v, lo, hi, digits: int, scale: float = 1.0) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    s = lambda x: None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x) * scale  # noqa: E731
    if s(lo) is None or s(hi) is None:
        return fmt(s(v), digits)
    return f"{fmt(s(v), digits)} [{fmt(s(lo), digits)}, {fmt(s(hi), digits)}]"


def row_cell(r: pd.Series, metric: str, digits: int, scale: float = 1.0) -> str:
    return cell(r.get(metric), r.get(f"{metric}_CI_lower"), r.get(f"{metric}_CI_upper"), digits, scale)


def ci_macros(book: Book, stem: str, d: dict, digits: int, file: str, selector: str, scale: float = 1.0) -> None:
    book.macro(stem, fmt(None if d["value"] is None else d["value"] * scale, digits), file, selector)
    book.macro(stem + "Lo", fmt(None if d["lo"] is None else d["lo"] * scale, digits), file, selector + " (CI lower)")
    book.macro(stem + "Hi", fmt(None if d["hi"] is None else d["hi"] * scale, digits), file, selector + " (CI upper)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=None, help="default: <results>/paper")
    ap.add_argument(
        "--prefix", default="",
        help="prepended to every macro name, so a second run's numbers can sit beside the main run's "
             "in one paper (e.g. --prefix Rep for the replication fold: \\RepCuadCov)",
    )
    args = ap.parse_args(argv)
    if args.prefix and not args.prefix.isalpha():
        ap.error(f"--prefix must be letters only (a LaTeX macro name), got {args.prefix!r}")
    res: Path = args.results
    out: Path = args.out or res / "paper"
    out.mkdir(parents=True, exist_ok=True)

    head = json.loads((res / "headline.json").read_text(encoding="utf-8"))
    rmeta = json.loads((res / "report_meta.json").read_text(encoding="utf-8"))
    bench = pd.read_csv(res / "benchmark_main.csv")
    bench = bench[bench["horizon"] == head["horizon"]].set_index("method")
    byh = pd.read_csv(res / "coverage_by_horizon.csv")
    corr = pd.read_csv(res / "spread_error_correlation.csv").set_index("measure")
    regime = pd.read_csv(res / "coverage_by_regime.csv") if (res / "coverage_by_regime.csv").is_file() else None
    book = Book()
    base = head["baseline"]

    # --- checks: headline.json against the CSVs, and the CSVs against each other ---
    for m in TABLE3:
        if m in head and m in bench.index:
            for k in ("PICP", "Width_MW", "Winkler", "Pinball"):
                book.check(f"{m} {k}", bench.loc[m, k], head[m][k]["value"])
    for other in (base, "volatility_scaled", "cqr", "constant_width"):
        key = f"winkler_reduction_vs_{other}_pct"
        if key in head:
            book.check(key, 100 * (1 - bench.loc["cuad", "Winkler"] / bench.loc[other, "Winkler"]), head[key]["value"])
    for m in byh["method"].unique():  # every lead has the same number of hours
        if m in bench.index:
            book.check(f"{m} mean coverage over leads", byh.loc[byh["method"] == m, "picp"].mean(), bench.loc[m, "PICP"])
    cu = byh[byh["method"] == "cuad"]
    book.check("q_hat min", cu["q_hat"].min(), head["q_hat_min"])
    book.check("q_hat max", cu["q_hat"].max(), head["q_hat_max"])
    for k, d in head["correlation"].items():
        book.check(f"correlation {k}", corr.loc[k, "rho"], d["value"])
    if regime is not None:
        reg = regime.set_index(["method", "regime"])
        for m in bench.index:
            if (m, "all") in reg.index:
                book.check(f"{m} coverage, all regimes", reg.loc[(m, "all"), "picp"], bench.loc[m, "PICP"])
        for m in ("cuad", base):
            key = f"stress_coverage_{m}"
            if key in head:
                book.check(key, reg.loc[(m, "stress"), "picp"], head[key]["value"])
    diff = pd.read_csv(res / "coverage_by_difficulty.csv") if (res / "coverage_by_difficulty.csv").is_file() else None
    if diff is not None:
        for (name, m), g in diff.groupby(["difficulty", "method"]):
            g = g.set_index("group")
            dec = g.loc[[i for i in g.index if i.startswith("D")]]
            if m in bench.index:  # the ten deciles partition the test hours
                book.check(f"{name}/{m}: deciles average to overall coverage",
                           (dec["picp"] * dec["n"]).sum() / dec["n"].sum(), bench.loc[m, "PICP"])
            for grp, members in (("hardest_20pct", ("D9", "D10")), ("easiest_20pct", ("D1", "D2"))):
                if grp in g.index:
                    part = g.loc[list(members)]
                    book.check(f"{name}/{m}: {grp} = its two deciles",
                               (part["picp"] * part["n"]).sum() / part["n"].sum(), g.loc[grp, "picp"])
            hd = head.get("coverage_by_difficulty", {}).get(name, {}).get(m)
            if hd is not None:
                for grp in ("hardest_20pct", "easiest_20pct"):
                    if grp in hd:
                        book.check(f"headline {name}/{m} {grp}", g.loc[grp, "picp"], hd[grp]["value"])
                book.check(f"headline {name}/{m} decile gap",
                           (dec["picp"] - head["nominal_coverage"]).abs().mean(), hd["decile_gap"])
        cu_diff = diff[diff["method"] == "cuad"].set_index(["difficulty", "group"])["picp"]
        for r in diff[diff["method"] != "cuad"].itertuples():
            book.check(f"{r.difficulty}/{r.method}/{r.group}: CUAD minus method",
                       cu_diff.loc[(r.difficulty, r.group)] - r.picp, r.cuad_minus_picp)
    if "best_single_member" in head:
        b = head["best_single_member"]
        cal = bench["calibration_MAPE"].dropna()
        book.check("best single member = lowest calibration MAPE", float(cal.idxmin() == f"{b['member']}_alone"), 1.0)
        book.check("best single member test MAPE", bench.loc[f"{b['member']}_alone", "MAPE"], b["MAPE"]["value"])
        book.check("mape reduction vs best single",
                   100 * (1 - bench.loc["cuad", "MAPE"] / bench.loc[f"{b['member']}_alone", "MAPE"]),
                   head["mape_reduction_vs_best_single_pct"]["value"])

    # --- macros quoted in the text ---------------------------------------------------
    B, H, R, C = "benchmark_main.csv", "headline.json", "coverage_by_regime.csv", "spread_error_correlation.csv"
    book.macro("TestHours", str(head["n_test_hours"]), H, "n_test_hours")
    book.macro("TestOrigins", str(head["n_test_origins"]), H, "n_test_origins")
    book.macro("NominalCov", fmt(100 * head["nominal_coverage"], 0), H, "nominal_coverage")
    ci_macros(book, "CuadCov", head["cuad"]["PICP"], 1, B, "method=cuad, PICP x 100", scale=100)
    ci_macros(book, "CuadWidth", head["cuad"]["Width_MW"], 0, B, "method=cuad, Width_MW")
    ci_macros(book, "CuadWinkler", head["cuad"]["Winkler"], 0, B, "method=cuad, Winkler")
    if base in head:
        ci_macros(book, "BaseCov", head[base]["PICP"], 1, B, f"method={base}, PICP x 100", scale=100)
        ci_macros(book, "BaseWinkler", head[base]["Winkler"], 0, B, f"method={base}, Winkler")
    named = {base: "Base", "volatility_scaled": "Vol", "cqr": "Cqr", "constant_width": "PooledBase"}
    for other, stem in named.items():
        key = f"winkler_reduction_vs_{other}_pct"
        if key in head:
            ci_macros(book, f"WinklerRed{stem}", head[key], 1, H, key + " (paired bootstrap)")
        key = f"width_reduction_vs_{other}_pct"
        if key in head:
            ci_macros(book, f"WidthRed{stem}", head[key], 1, H, key + " (paired bootstrap)")
    for m, stem in (("cuad", "Cuad"), (base, "Base"), ("cqr", "Cqr"), ("volatility_scaled", "Vol"), ("cuad_aci", "Aci")):
        key = f"stress_coverage_{m}"
        if key in head:
            ci_macros(book, f"StressCov{stem}", head[key], 1, R, f"method={m}, regime=stress, picp x 100", scale=100)
    for r, stem in (("stress", "Stress"), ("heatwave", "Heatwave"), ("cold_snap", "ColdSnap"), ("holiday", "Holiday")):
        if r in head.get("regime_hours", {}):
            book.macro(f"{stem}Hours", str(head["regime_hours"][r]), R, f"method=cuad, regime={r}, n")
    book.macro("BetaMW", fmt(head["beta_mw"], 0), H, "beta_mw (median calibration spread)")
    book.macro("QhatMin", fmt(head["q_hat_min"], 2), "coverage_by_horizon.csv", "method=cuad, min q_hat")
    book.macro("QhatMax", fmt(head["q_hat_max"], 2), "coverage_by_horizon.csv", "method=cuad, max q_hat")
    book.macro("QhatPooled", fmt(head["pooled_q_hat"], 2), H, "pooled_q_hat")
    for k, stem in (("spearman_within_lead", "RhoLead"), ("spearman_all", "RhoAll"),
                    ("partial_spearman_given_vol24_within_lead", "RhoPartialVol"),
                    ("spearman_vol24_within_lead", "RhoVolLead")):
        if k in head["correlation"]:
            ci_macros(book, stem, head["correlation"][k], 2, C, f"measure={k}")
    ci_macros(book, "PanelMAPE", head["panel_mean"]["MAPE"], 2, B, "method=cuad, MAPE")
    if "best_single_member" in head:
        b = head["best_single_member"]
        book.macro("BestSingleName", tex_escape(b["label"]), B, "lowest calibration_MAPE among *_alone rows")
        ci_macros(book, "BestSingleMAPE", b["MAPE"], 2, B, f"method={b['member']}_alone, MAPE")
        ci_macros(book, "MapeRedBest", head["mape_reduction_vs_best_single_pct"], 1, H,
                  "mape_reduction_vs_best_single_pct (paired bootstrap)")
        p = b["dm_p_vs_cuad"]
        book.macro("BestSingleDMp", "<0.001" if p is not None and p < 0.001 else fmt(p, 3), B,
                   f"method={b['member']}_alone, DM_p_value")
    D = "coverage_by_difficulty.csv"
    method_stem = {"cuad": "Cuad", base: "Base", "volatility_scaled": "Volsc", "cqr": "Cqr",
                   "cuad_aci": "Aci", "constant_width": "PooledBase"}
    for name, dstem in (("disagreement", "Dis"), ("volatility", "Vol"), ("temperature", "Temp")):
        for m, d in head.get("coverage_by_difficulty", {}).get(name, {}).items():
            if m not in method_stem:
                continue
            mstem = method_stem[m]
            for grp, gstem in (("hardest_20pct", "Hard"), ("easiest_20pct", "Easy")):
                if grp in d:
                    ci_macros(book, f"{gstem}{dstem}Cov{mstem}", d[grp], 1, D,
                              f"difficulty={name}, group={grp}, method={m}, picp x 100", scale=100)
            if "cuad_minus_hardest_20pct" in d:
                ci_macros(book, f"Hard{dstem}Lead{mstem}", d["cuad_minus_hardest_20pct"], 1, D,
                          f"difficulty={name}, group=hardest_20pct, method={m}, cuad_minus_picp x 100 (points)",
                          scale=100)
            book.macro(f"Gap{dstem}{mstem}", fmt(None if d["decile_gap"] is None else 100 * d["decile_gap"], 1), D,
                       f"difficulty={name}, method={m}, mean |decile picp - nominal| x 100")
    boot = rmeta["bootstrap"]
    book.macro("BootBlockDays", str(boot["block_days"]), "report_meta.json", "bootstrap.block_days")
    book.macro("BootN", str(boot["n_bootstrap"]), "report_meta.json", "bootstrap.n_bootstrap")

    # Regimes, lead times, the year, the panel and the test week. A regime with
    # no test hours (2023 has no heatwave) gets "--", so every fold defines the
    # same macro names.
    def num(x) -> float | None:
        return None if x is None or pd.isna(x) else float(x)

    def pct(x) -> str:
        return fmt(None if num(x) is None else 100 * num(x), 1)

    reg_stem = {"cuad": "Cuad", base: "Base", "cqr": "Cqr", "volatility_scaled": "Vol", "cuad_aci": "Aci",
                "constant_width": "PooledBase"}
    if regime is not None:
        reg = regime.set_index(["method", "regime"])
        for m, mstem in reg_stem.items():
            for r, rstem in (("normal", "Normal"), ("holiday", "Holiday"), ("heatwave", "Heatwave"),
                             ("cold_snap", "ColdSnap")):
                row = reg.loc[(m, r)] if (m, r) in reg.index and reg.loc[(m, r), "n"] > 0 else None
                sel = f"method={m}, regime={r}, picp x 100"
                for suffix, col in (("", "picp"), ("Lo", "picp_lo"), ("Hi", "picp_hi")):
                    book.macro(f"RegCov{rstem}{mstem}{suffix}", pct(None if row is None else row[col]), R,
                               sel + {"": "", "Lo": " (CI lower)", "Hi": " (CI upper)"}[suffix])
    L = "coverage_by_horizon.csv"
    lead_stem = {"cuad": "Cuad", "cuad_pooled": "Pooled", base: "Base", "constant_width": "PooledBase",
                 "cuad_aci": "Aci", "volatility_scaled": "Vol", "cqr": "Cqr"}
    for m, mstem in lead_stem.items():
        g = byh[byh["method"] == m].sort_values("h")
        if g.empty:
            continue
        lo_i, hi_i = g["picp"].idxmin(), g["picp"].idxmax()
        book.macro(f"LeadMinCov{mstem}", pct(g.loc[lo_i, "picp"]), L, f"method={m}, min picp over h, x 100")
        book.macro(f"LeadMinH{mstem}", str(int(g.loc[lo_i, "h"])), L, f"method={m}, h of min picp")
        book.macro(f"LeadMaxCov{mstem}", pct(g.loc[hi_i, "picp"]), L, f"method={m}, max picp over h, x 100")
        book.macro(f"LeadMaxH{mstem}", str(int(g.loc[hi_i, "h"])), L, f"method={m}, h of max picp")
        book.macro(f"WidthFirst{mstem}", fmt(g["mean_width"].iloc[0], 0), L, f"method={m}, h=1, mean_width")
        book.macro(f"WidthLast{mstem}", fmt(g["mean_width"].iloc[-1], 0), L, f"method={m}, h=max, mean_width")
    roll_file = res / "coverage_rolling.csv"
    if roll_file.is_file():
        roll = pd.read_csv(roll_file).dropna(subset=["picp_30d"])
        for m, mstem in (("cuad", "Cuad"), ("cuad_aci", "Aci"), (base, "Base")):
            g = roll[roll["method"] == m]
            if g.empty:
                continue
            lo_i, hi_i = g["picp_30d"].idxmin(), g["picp_30d"].idxmax()
            for stem, i, word in (("Min", lo_i, "min"), ("Max", hi_i, "max")):
                book.macro(f"Roll{stem}Cov{mstem}", pct(g.loc[i, "picp_30d"]), "coverage_rolling.csv",
                           f"method={m}, {word} picp_30d x 100")
                book.macro(f"Roll{stem}Date{mstem}", pd.Timestamp(g.loc[i, "date"]).strftime("%-d %B %Y"),
                           "coverage_rolling.csv", f"method={m}, date of {word} picp_30d")
    loo_file = res / "ablation_agents.csv"
    if loo_file.is_file():
        loo = pd.read_csv(loo_file).set_index("removed")
        loo_stem = {"ridge": "Ridge", "lightgbm": "Lightgbm", "xgboost": "Xgboost", "lstm": "Lstm",
                    "sarima": "Sarima", "quantile": "Quantile", "foundation_ts": "Chronos"}
        for a, astem in loo_stem.items():
            if a not in loo.index:
                continue
            r = loo.loc[a]
            book.check(f"leave out {a}: d_winkler = its Winkler - CUAD's", r["winkler"] - bench.loc["cuad", "Winkler"],
                       r["d_winkler"], tol=1e-4)
            for metric, mstem, digits in (("d_winkler", "Winkler", 0), ("d_mape", "Mape", 2), ("d_picp", "Cov", 1),
                                          ("d_width_mw", "Width", 0)):
                for suffix, col in (("", metric), ("Lo", f"{metric}_lo"), ("Hi", f"{metric}_hi")):
                    book.macro(f"Loo{mstem}{astem}{suffix}", fmt(num(r[col]), digits), "ablation_agents.csv",
                               f"removed={a}, {col}")
    week_file = res / "panel_test_week.csv"
    if week_file.is_file():
        wk = pd.read_csv(week_file)
        ts = pd.to_datetime(wk["timestamp"], utc=True).dt.tz_convert("US/Eastern")
        W = "panel_test_week.csv"
        book.macro("WeekStart", ts.min().strftime("%-d %B"), W, "first timestamp, US/Eastern")
        book.macro("WeekEnd", ts.max().strftime("%-d %B %Y"), W, "last timestamp, US/Eastern")
        book.macro("WeekHeatwaveHours", str(int((wk["regime"] == "heatwave").sum())), W, "rows with regime=heatwave")
        book.macro("WeekInsideCuadOnly", str(int(wk["inside_cuad_only"].sum())), W, "sum inside_cuad_only")
        book.macro("WeekInsideConstOnly", str(int(wk["inside_const_only"].sum())), W, "sum inside_const_only")
    sve_file = res / "spread_vs_error.csv"
    if sve_file.is_file():
        sve = pd.read_csv(sve_file).sort_values("spread_bin")
        S = "spread_vs_error.csv"
        book.macro("SpreadMaeFirst", fmt(sve["mae"].iloc[0], 0), S, "lowest spread decile, mae")
        book.macro("SpreadMaeLast", fmt(sve["mae"].iloc[-1], 0), S, "highest spread decile, mae")
    book.macro("ExcludedOutputs", str(sum(len(v) for v in rmeta.get("exclusions", {}).values())), "report_meta.json",
               "members excluded at any calibration or test origin")

    # --- tables -------------------------------------------------------------------------
    t2 = []
    for m, name in TABLE2_BASELINES.items():
        if m in bench.index:
            r = bench.loc[m]
            t2.append([tex_escape(r["label"]), row_cell(r, "MAPE", 2), row_cell(r, "RMSE", 0), row_cell(r, "MAE", 0)])
        else:  # the baseline failed or was not run: report_meta.json has the reason
            t2.append([name, "--", "--", "--"])
    if "best_single_member" in head:
        b = head["best_single_member"]
        r = bench.loc[f"{b['member']}_alone"]
        t2.append([f"Best single panel member ({tex_escape(b['label'])})",
                   row_cell(r, "MAPE", 2), row_cell(r, "RMSE", 0), row_cell(r, "MAE", 0)])
    r = bench.loc["cuad"]
    t2.append(["Panel mean (CUAD point)", row_cell(r, "MAPE", 2), row_cell(r, "RMSE", 0), row_cell(r, "MAE", 0)])

    t3 = [
        [tex_escape(bench.loc[m, "label"]), row_cell(bench.loc[m], "PICP", 1, 100), row_cell(bench.loc[m], "Width_MW", 0),
         row_cell(bench.loc[m], "Winkler", 0), row_cell(bench.loc[m], "Pinball", 1)]
        for m in TABLE3 if m in bench.index
    ]
    t4 = []
    if (res / "ablation_design.csv").is_file():
        for _, r in pd.read_csv(res / "ablation_design.csv").iterrows():
            t4.append([tex_escape(str(r["Variant"])).replace("beta", r"$\beta$"), row_cell(r, "PICP", 1, 100),
                       row_cell(r, "Width_MW", 0), row_cell(r, "Winkler", 0)])
    t5 = []
    if (res / "cost_latency.csv").is_file():
        cost = pd.read_csv(res / "cost_latency.csv").set_index("model")
        for m in [m for m in TABLE5_ORDER if m in cost.index] + [m for m in cost.index if m not in TABLE5_ORDER]:
            r = cost.loc[m]
            t5.append([tex_escape(r["label"]), fmt(r["train_s"], 2), fmt(r["forecast_ms_per_origin"], 1), tex_escape(str(r["hardware"]))])

    for name, rows in (("table2", t2), ("table3", t3), ("table4", t4), ("table5", t5)):
        (out / f"{name}.tex").write_text("".join(" & ".join(r) + " \\\\\n" for r in rows), encoding="utf-8")

    lines = [
        "% Generated by scripts/check_numbers.py from results/. Do not edit by hand.",
        f"% store created {rmeta['store'].get('created_at')} at commit {rmeta['store'].get('git_commit')}"
        + (" + uncommitted changes" if rmeta["store"].get("git_dirty") else "")
        + (f", fold {rmeta['store']['fold']}" if rmeta["store"].get("fold") else ""),
    ]
    macros = [(args.prefix + n, v, f, sel) for n, v, f, sel in book.macros]
    lines += [f"\\newcommand{{\\{n}}}{{{v}}}" for n, v, _, _ in macros]
    (out / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(macros, columns=["macro", "value", "file", "selector"]).to_csv(out / "provenance.csv", index=False)

    print(f"{len(book.macros)} macros, tables 2-5 -> {out}/")
    print(f"{book.checks} checks, {len(book.failures)} failed")
    for f in book.failures:
        print(f"  MISMATCH {f}")
    return 1 if book.failures else 0


if __name__ == "__main__":
    sys.exit(main())
