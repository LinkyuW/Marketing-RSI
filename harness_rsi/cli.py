"""Command line interface (`harness-rsi`) for Marketing-RSI v2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from harness_rsi.backend.app import cli_main as server_cli_main
from harness_rsi.backend.app import default_provider_config
from harness_rsi.evolution import EvolutionContext, EvolutionEngine, build_strategy
from harness_rsi.gating import HarnessGate
from harness_rsi.holdout import evaluate_holdout, verify_holdout_run
from harness_rsi.models import HarnessTree
from harness_rsi.providers import ProviderError, build_provider
from harness_rsi.runtime import HarnessAgentRuntime
from harness_rsi.seed import build_baseline_harness
from harness_rsi.traces import TraceFilesystem
from medicalrsi.marketing.contracts import ContractError, read_json
from medicalrsi.marketing.dataset import load_dataset
from medicalrsi.marketing.fixtures import generate


def _load_harness_config(path: str | Path | None) -> dict[str, Any]:
    cfg = default_provider_config()
    if path and Path(path).is_file():
        loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            cfg.update(loaded)
    return cfg


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness-rsi",
        description="Marketing-RSI v2: Harness RSI evolution, paired holdout evaluation, and agent backend server",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-demo", help="Generate synthetic VOC dataset and seed baseline v0 harness")
    p_init.add_argument("--dataset", default="data/harness_demo/synthetic-v1")
    p_init.add_argument("--workspace", default="runs/harness_demo/v0_harness")
    p_init.add_argument("--seed", type=int, default=20261208)

    p_evolve = sub.add_parser("evolve", help="Run Harness RSI evolution without loading holdout gold")
    p_evolve.add_argument("--strategy", choices=["meta_harness", "gepa_pareto", "harness2_ppc"], default="meta_harness")
    p_evolve.add_argument("--dataset", required=True)
    p_evolve.add_argument("--out", required=True, help="Output workspace directory for evolved harness and trace archive")
    p_evolve.add_argument("--provider", choices=["replay", "ollama", "openai"], default="replay")
    p_evolve.add_argument("--config", default="configs/harness_rsi.yaml")
    p_evolve.add_argument("--rounds", type=int, default=1)
    p_evolve.add_argument("--candidates", type=int, default=3)

    p_eval = sub.add_parser("evaluate", help="Run paired A/B evaluation on isolated holdout split")
    p_eval.add_argument("--run-dir", required=True, help="Evolution workspace directory containing frozen_harness/")
    p_eval.add_argument("--dataset", required=True)
    p_eval.add_argument("--provider", choices=["replay", "ollama", "openai"], default="replay")
    p_eval.add_argument("--config", default="configs/harness_rsi.yaml")

    p_verify = sub.add_parser("verify", help="Independently recompute and SHA-256 verify holdout results")
    p_verify.add_argument("--run-dir", required=True, help="Evolution workspace or holdout directory")
    p_verify.add_argument("--dataset")

    p_diff = sub.add_parser("diff", help="Show component-level unified diffs between two harness directories")
    p_diff.add_argument("--left", required=True)
    p_diff.add_argument("--right", required=True)

    p_serve = sub.add_parser("serve", help="Start the FastAPI Control Plane & Data Plane server")
    p_serve.add_argument("--config", default="configs/harness_rsi.yaml")
    p_serve.add_argument("--dataset", default="data/harness_demo/synthetic-v1")
    p_serve.add_argument("--db", default="runs/harness_control_plane.sqlite")
    p_serve.add_argument("--runs-root", default="runs/harness_rsi")
    p_serve.add_argument("--provider", choices=["replay", "ollama", "openai"], default="replay")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "init-demo":
            manifest = generate(args.dataset, args.seed)
            baseline = build_baseline_harness()
            ws = Path(args.workspace)
            baseline.write_to_dir(ws)
            print(
                json.dumps(
                    {
                        "dataset_id": manifest["dataset_id"],
                        "dataset_dir": str(Path(args.dataset).resolve()),
                        "baseline_hash": baseline.content_hash(),
                        "workspace": str(ws.resolve()),
                    },
                    ensure_ascii=False,
                )
            )
            return 0

        if args.command == "evolve":
            cfg = _load_harness_config(args.config)
            dataset = load_dataset(args.dataset, include_holdout_gold=False)
            holdout_ids = {c["case_id"] for c in dataset.cases_for("holdout")}
            provider = build_provider(args.provider, cfg, dataset)
            runtime = HarnessAgentRuntime(cfg.get("limits"))
            gate = HarnessGate(cfg.get("gate"))
            out = Path(args.out).resolve()
            trace_fs = TraceFilesystem(out / "trace_fs", holdout_case_ids=holdout_ids)
            evo_cfg = cfg.get("evolution", {})
            ctx = EvolutionContext(
                dataset=dataset,
                provider=provider,
                runtime=runtime,
                gate=gate,
                trace_fs=trace_fs,
                workspace_dir=out,
                rounds=args.rounds,
                candidates_per_round=args.candidates,
                validation_seed=int(evo_cfg.get("validation_seed", 101)),
                confirm_seed=int(evo_cfg.get("confirm_seed", 202)),
            )
            final_harness, result = EvolutionEngine(build_strategy(args.strategy)).run(ctx)
            print(
                json.dumps(
                    {
                        "strategy": result.strategy,
                        "improved": result.improved,
                        "final_version": result.final_version,
                        "baseline_hash": result.baseline_hash,
                        "final_hash": final_harness.content_hash(),
                        "pareto_frontier_size": len(result.pareto_frontier),
                        "promoted_regression_cases": result.promoted_regression_cases,
                        "out_dir": str(out),
                    },
                    ensure_ascii=False,
                )
            )
            return 0

        if args.command == "evaluate":
            cfg = _load_harness_config(args.config)
            run_dir = Path(args.run_dir).resolve()
            frozen_meta = read_json(run_dir / "frozen_harness.json")
            candidate_harness = HarnessTree.from_files(run_dir / "frozen_harness")
            if candidate_harness.content_hash() != frozen_meta["harness_hash"]:
                raise ContractError("frozen_harness directory hash mismatch")
            dataset_holdout = load_dataset(args.dataset, include_holdout_gold=True)
            provider = build_provider(args.provider, cfg, dataset_holdout)
            runtime = HarnessAgentRuntime(cfg.get("limits"))
            eval_cfg = cfg.get("evaluation", {})
            holdout_dir = run_dir / "holdout"
            metrics = evaluate_holdout(
                baseline_harness=build_baseline_harness(),
                candidate_harness=candidate_harness,
                dataset_root=args.dataset,
                provider=provider,
                runtime=runtime,
                out_dir=holdout_dir,
                seed=int(eval_cfg.get("seed", 20261208)),
                bootstrap_samples=int(eval_cfg.get("bootstrap_samples", 200)),
                bootstrap_seed=int(eval_cfg.get("bootstrap_seed", 20261208)),
            )
            print(
                json.dumps(
                    {
                        "run_dir": str(run_dir),
                        "holdout_dir": str(holdout_dir),
                        "assigned_cases": metrics["assigned_cases"],
                        "A_passed": metrics["arms"]["A"]["passed"],
                        "B_passed": metrics["arms"]["B"]["passed"],
                        "delta_percentage_points": metrics["delta_percentage_points"],
                        "token_savings_percent": metrics["token_savings_percent"],
                    },
                    ensure_ascii=False,
                )
            )
            return 0

        if args.command == "verify":
            run_dir = Path(args.run_dir).resolve()
            target = run_dir / "holdout" if (run_dir / "holdout" / "manifest.json").is_file() else run_dir
            metrics = verify_holdout_run(target, args.dataset)
            print(
                json.dumps(
                    {
                        "verified": True,
                        "holdout_dir": str(target),
                        "assigned_cases": metrics["assigned_cases"],
                        "A_passed": metrics["arms"]["A"]["passed"],
                        "B_passed": metrics["arms"]["B"]["passed"],
                        "delta_percentage_points": metrics["delta_percentage_points"],
                    },
                    ensure_ascii=False,
                )
            )
            return 0

        if args.command == "diff":
            left = HarnessTree.from_files(Path(args.left))
            right = HarnessTree.from_files(Path(args.right))
            print(
                json.dumps(
                    {
                        "left_hash": left.content_hash(),
                        "right_hash": right.content_hash(),
                        "changed_components": right.changed_components(left),
                        "diffs": right.diff_from(left),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        if args.command == "serve":
            forwarded = [
                "--config",
                args.config,
                "--dataset",
                args.dataset,
                "--db",
                args.db,
                "--runs-root",
                args.runs_root,
                "--provider",
                args.provider,
                "--host",
                args.host,
                "--port",
                str(args.port),
            ]
            return server_cli_main(forwarded)

        return 2
    except ContractError as exc:
        print(f"Contract error: {exc}", file=sys.stderr)
        return 4 if args.command == "verify" else 2
    except ProviderError as exc:
        print(f"Provider error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
