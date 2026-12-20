from __future__ import annotations

import argparse
import sys
from datetime import date


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cuad", description="CUAD short-term load forecasting")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-data", help="PRD-1: fetch + features + splits")
    p_build.add_argument(
        "--days", type=int, default=None,
        help="Last N days instead of the study period (needs PANELCAST_DATA_SPLIT_MODE=fraction)",
    )
    p_build.add_argument("--start", type=date.fromisoformat, default=None, help="First day, YYYY-MM-DD (default PANELCAST_DATA_START)")
    p_build.add_argument("--end", type=date.fromisoformat, default=None, help="Last day, YYYY-MM-DD (default PANELCAST_DATA_END)")

    p_run = sub.add_parser("run", help="Full pipeline R1-R5")
    p_run.add_argument("--region", default="ISO-NE")
    p_run.add_argument("--horizon", type=int, default=24)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--from-run", dest="from_run", default=None)
    p_run.add_argument("--stage", default=None, help="Resume stage: r1..r5")

    p_fc = sub.add_parser("forecast", help="Train the panel once and write the forecast store(s) to results/forecasts/")
    p_fc.add_argument("--horizon", type=int, default=None, help="One horizon (default: PANELCAST_EVAL_HORIZONS)")

    p_rep = sub.add_parser(
        "report", help="Paper tables (CSV), figures and LaTeX numbers from a forecast store; no training"
    )
    p_rep.add_argument("--horizon", type=int, default=24, help="Which store to report (default 24, the paper's)")
    p_rep.add_argument("--no-figures", dest="figures", action="store_false", help="CSVs and numbers only")

    p_eval = sub.add_parser("eval", help="Run evaluation metrics + benchmark table")
    p_eval.add_argument("--benchmark", action="store_true")
    p_eval.add_argument("--ablation", action="store_true", help="Run agent and conformal ablation studies")
    p_eval.add_argument("--multiregion", action="store_true", help="Run multi-region evaluation across ISO-NE, PJM, MISO")
    p_eval.add_argument(
        "--from-store", dest="from_store", action="store_true",
        help="Score existing results/forecasts/ stores only: no data, no training",
    )

    p_cv_eval = sub.add_parser("cv-eval", help="Time-series CV evaluation on train split")
    p_cv_eval.add_argument("--agent", default=None, help="Single agent (default: full panel)")
    p_cv_eval.add_argument("--folds", type=int, default=None)
    p_cv_eval.add_argument("--step", type=int, default=None)
    p_cv_eval.add_argument(
        "--horizon", type=int, default=None,
        help="Hours ahead scored per origin (default PANELCAST_CV_HORIZON=24)",
    )
    p_cv_eval.add_argument("--fast", action="store_true", help="Fewer folds / coarser step for dev")

    p_cv_tune = sub.add_parser("cv-tune", help="Hyperparameter tuning via time-series CV")
    p_cv_tune.add_argument("--agent", default=None, help="Single agent (default: tunable panel)")
    p_cv_tune.add_argument("--metric", default=None, choices=["MAPE", "RMSE", "MAE"])
    p_cv_tune.add_argument("--fast", action="store_true")

    p_serve = sub.add_parser("serve", help="Start FastAPI server")
    p_serve.add_argument("--mcp", action="store_true", help="Also document MCP stdio entry")

    sub.add_parser("mcp", help="Start MCP stdio server")

    args = parser.parse_args(argv)

    if args.cmd == "build-data":
        from cuad.config.settings import get_settings
        from cuad.data.feature_builder import build_dataset, dataset_summary
        from cuad.data.schemas import SplitSpec

        features, splits = build_dataset(days=args.days, start=args.start, end=args.end)
        spec = SplitSpec.model_validate(splits)
        print(f"Built {len(features)} rows → {get_settings().features_path}")
        print(f"Split rule={spec.rule}  config_hash={spec.config_hash}")
        print("\n".join(dataset_summary(features, spec)))
        return 0

    if args.cmd == "run":
        from cuad.orchestration.pipeline_runner import run_pipeline

        state = run_pipeline(
            region=args.region,
            horizon=args.horizon,
            dry_run=args.dry_run,
            from_run=args.from_run,
            stage=args.stage,
        )
        print(f"run_id={state['run_id']} audit={state.get('audit_path')}")
        if state.get("point"):
            print(f"point[0]={state['point'][0]:.2f}")
        if state.get("interval"):
            print(f"interval lo/hi = {state['interval']['lo'][0]:.2f} / {state['interval']['hi'][0]:.2f}")
        return 0

    if args.cmd == "eval":
        import pandas as pd
        from cuad.config.settings import get_settings
        s = get_settings()

        if args.ablation:
            import json
            from cuad.eval.forecast_store import generate_forecasts, load_forecasts
            from cuad.eval.runner import forecasts_dir
            from cuad.eval.store_eval import agent_ablation, conformal_ablation, design_ablation

            # Ablations re-score the 24 h forecast store; they never retrain.
            try:
                store, meta = load_forecasts(forecasts_dir(s), 24)
                print(f"Using forecast store {forecasts_dir(s) / 'h24.parquet'} (created {meta.get('created_at')})")
            except FileNotFoundError:
                if args.from_store:
                    raise
                from cuad.data.feature_builder import build_dataset

                if not s.features_path.is_file():
                    build_dataset(s)
                features = pd.read_parquet(s.features_path)
                store, meta = generate_forecasts(features, 24, settings=s, save_dir=forecasts_dir(s))
            print("Running Agent Ablation Study...")
            agent_res = agent_ablation(store, meta, s)
            print("Running Conformal Mode Ablation Study...")
            conf_res = conformal_ablation(store, meta, s)
            print("Running Design Ablation (spread measure, floor, pooling)...")
            design_res = design_ablation(store, meta, s)

            ablation_dir = s.results_dir
            ablation_dir.mkdir(parents=True, exist_ok=True)
            for name, res in (("ablation_agent", agent_res), ("ablation_conformal", conf_res), ("ablation_design", design_res)):
                with open(ablation_dir / f"{name}.json", "w", encoding="utf-8") as f:
                    json.dump(res, f, indent=2)
                
            print("\n### Agent Ablation Results ###")
            print("| Variant | MAPE | R2 | PICP | PINAW | Winkler |")
            print("|---|---|---|---|---|---|")
            for r in agent_res["results"]:
                print(f"| {r['Variant']} | {r['MAPE']:.2f} | {r['R2']:.3f} | {r['PICP']:.3f} | {r['PINAW']:.3f} | {r['Winkler']:.2f} |")
                
            print("\n### Conformal Mode Ablation Results ###")
            print("| Mode | PICP | PINAW | Winkler |")
            print("|---|---|---|---|")
            for r in conf_res["results"]:
                print(f"| {r['Mode']} | {r['PICP']:.3f} | {r['PINAW']:.3f} | {r['Winkler']:.2f} |")

            print("\n### Design Ablation Results (paper Table 4) ###")
            print("| Variant | PICP | Width MW | Winkler | beta MW | q_hat range |")
            print("|---|---|---|---|---|---|")
            for r in design_res["results"]:
                print(f"| {r['Variant']} | {r['PICP']:.3f} | {r['Width_MW']:.0f} | {r['Winkler']:.2f} | "
                      f"{r['beta']:.0f} | {r['q_hat_min']:.2f}-{r['q_hat_max']:.2f} |")

            print(f"\nSaved JSON results to {ablation_dir}/")
            return 0
            
        if args.multiregion:
            from scripts.run_multiregion import run_multiregion
            run_multiregion()
            return 0

        from cuad.eval.runner import run_evaluation

        payload = run_evaluation(write_table=True, from_store=args.from_store)
        print(f"Wrote {s.results_dir / 'cuad_metrics.json'} and {s.results_dir / 'RESULTS.md'}")
        for h, d in payload["cuad_details"].items():
            print(f"  h={h}: beta={d['beta']:.1f} MW, q_hat by lead {min(d['q_hat_by_lead']):.2f}-{max(d['q_hat_by_lead']):.2f}, "
                  f"excluded {d['exclusions']}, skipped rows {d['rows_skipped'] or 'none'}")
        return 0

    if args.cmd == "forecast":
        from cuad.config.settings import get_settings
        from cuad.data.feature_builder import build_dataset
        from cuad.eval.forecast_store import generate_forecasts, store_paths
        from cuad.eval.runner import forecasts_dir

        s = get_settings()
        if not s.features_path.is_file():
            build_dataset(s)
        import pandas as pd

        features = pd.read_parquet(s.features_path)
        for h in [args.horizon] if args.horizon else s.eval_horizon_list():
            store, meta = generate_forecasts(features, h, settings=s, save_dir=forecasts_dir(s))
            data_path, meta_path = store_paths(forecasts_dir(s), h)
            print(f"Wrote {data_path} ({len(store)} rows) and {meta_path.name}")
            print(f"  baselines ok: {meta['baselines']}  failed: {meta['baseline_errors'] or 'none'}")
        return 0

    if args.cmd == "report":
        import subprocess
        from pathlib import Path

        from cuad.config.settings import get_settings
        from cuad.eval.forecast_store import load_forecasts
        from cuad.eval.report import write_report
        from cuad.eval.runner import forecasts_dir

        s = get_settings()
        store, meta = load_forecasts(forecasts_dir(s), args.horizon)
        dirty = " + uncommitted changes" if meta.get("git_dirty") else ""
        fold = f", fold {meta['fold']}" if meta.get("fold") else ""
        print(f"Forecast store h={args.horizon}: created {meta.get('created_at')}, commit {meta.get('git_commit')}{dirty}{fold}")
        written = write_report(store, meta, s)
        for path in written.values():
            print(f"  {path}")
        if args.figures:
            from cuad.eval.figures import make_figures

            figs = make_figures(s.results_dir)
            print(f"  {len(figs)} figure files -> {s.results_dir / 'figures'}")
        sys.stdout.flush()  # before the check script writes to the same terminal
        check = Path(__file__).resolve().parents[2] / "scripts" / "check_numbers.py"
        if not check.is_file():
            print(f"(no {check}; LaTeX numbers not written)")
            return 0
        return subprocess.run([sys.executable, str(check), "--results", str(s.results_dir)]).returncode

    if args.cmd == "cv-eval":
        from cuad.config.settings import get_settings
        from cuad.eval.time_series_cv import run_cv_eval_all, run_cv_evaluation

        s = get_settings()
        agents = [args.agent] if args.agent else None
        if args.agent:
            cv = run_cv_evaluation(
                args.agent,
                n_folds=args.folds or (3 if args.fast else None),
                step=args.step or (48 if args.fast else None),
                min_train_rows=500 if args.fast else None,
                val_rows=100 if args.fast else None,
                horizon=args.horizon,
            )
            print(cv.model_dump_json(indent=2))
        else:
            payload = run_cv_eval_all(agents=agents, fast=args.fast, horizon=args.horizon)
            print(f"Wrote {s.results_dir / 'cv_eval.json'}")
            for row in payload["agents"]:
                agg = row["aggregate"]
                print(f"  {row['agent']}: MAPE={agg.get('MAPE_mean', 0):.2f} ± {agg.get('MAPE_std', 0):.2f}")
        return 0

    if args.cmd == "cv-tune":
        from cuad.agents.tuning import run_cv_tune

        agents = [args.agent] if args.agent else None
        result = run_cv_tune(agents=agents, metric=args.metric, fast=args.fast)
        print(f"Wrote {result['tune_path']}")
        print(f"Wrote {result['best_params_path']}")
        for row in result["agents"]:
            print(f"  {row['agent']}: best={row['best_hyperparams']} score={row['best_score']:.4f}")
        return 0

    if args.cmd == "serve":
        import uvicorn
        from cuad.config.settings import get_settings

        s = get_settings()
        if args.mcp:
            print("MCP: run `cuad mcp` in a separate process (stdio transport)")
        uvicorn.run("cuad.api.app:app", host="0.0.0.0", port=s.api_port, reload=False)
        return 0

    if args.cmd == "mcp":
        from cuad.mcp.server import main as mcp_main

        mcp_main()
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
