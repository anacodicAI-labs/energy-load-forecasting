from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cuad", description="CUAD short-term load forecasting")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-data", help="PRD-1: fetch + features + splits")
    p_build.add_argument("--days", type=int, default=None)

    p_run = sub.add_parser("run", help="Full pipeline R1-R5")
    p_run.add_argument("--region", default="ISO-NE")
    p_run.add_argument("--horizon", type=int, default=24)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--from-run", dest="from_run", default=None)
    p_run.add_argument("--stage", default=None, help="Resume stage: r1..r5")

    p_eval = sub.add_parser("eval", help="Run evaluation metrics + benchmark table")
    p_eval.add_argument("--benchmark", action="store_true")

    p_serve = sub.add_parser("serve", help="Start FastAPI server")
    p_serve.add_argument("--mcp", action="store_true", help="Also document MCP stdio entry")

    sub.add_parser("mcp", help="Start MCP stdio server")

    args = parser.parse_args(argv)

    if args.cmd == "build-data":
        from cuad.data.feature_builder import build_dataset

        features, splits = build_dataset(days=args.days)
        print(f"Built {len(features)} rows → features.parquet")
        print(f"Splits version={splits.get('version')}")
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
        from cuad.eval.runner import run_benchmark, run_evaluation

        if args.benchmark:
            path = run_benchmark()
            print(f"Wrote {path}")
        else:
            print(run_evaluation())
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
