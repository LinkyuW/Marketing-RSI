"""Command line entry point for the isolated MarketingRSI workflow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from medicalrsi.marketing.backend import BackendError, OllamaBackend, ReplayBackend
from medicalrsi.marketing.contracts import ContractError, digest, file_sha, load_config, resource_json, validate_run_id
from medicalrsi.marketing.dataset import build_index, load_dataset
from medicalrsi.marketing.evaluate import evaluate_run
from medicalrsi.marketing.fixtures import generate
from medicalrsi.marketing.improve import improve_run
from medicalrsi.marketing.report import verify_run
from medicalrsi.marketing.scoring import grade
from medicalrsi.marketing.solver import solve_case
from medicalrsi.marketing.tools import ToolRunner


def _backend(name: str, config: dict[str, Any], dataset: Any) -> Any:
    if name == "replay":
        return ReplayBackend(dataset)
    if name == "ollama":
        return OllamaBackend(config)
    raise ContractError(f"unsupported backend: {name}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="marketingrsi", description="Local marketing VOC diagnosis and auditable skill experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("fixtures", help="generate or verify the deterministic synthetic benchmark")
    fixture.add_argument("--out", required=True)
    fixture.add_argument("--seed", type=int, default=20261208)
    daily = commands.add_parser("daily", help="prepare WorkBuddy Xiaohongshu daily exports for review")
    daily_commands = daily.add_subparsers(dest="daily_command", required=True)
    for name in ("sample", "snapshot"):
        command = daily_commands.add_parser(name)
        command.add_argument("--profile", default="configs/workbuddy_xhs.yaml")
        command.add_argument("--daily-dir", required=True)
        command.add_argument("--as-of", required=True, help="local report date YYYY-MM-DD")
        if name == "snapshot":
            command.add_argument("--out", required=True)
    daily_ingest = daily_commands.add_parser("ingest", help="archive one day's account and search crawler exports")
    daily_ingest.add_argument("--profile", default="configs/workbuddy_xhs.yaml")
    daily_ingest.add_argument("--daily-dir", required=True)
    daily_ingest.add_argument("--date", required=True, help="local collection date YYYY-MM-DD")
    daily_ingest.add_argument("--account", help="official account JSONL export")
    daily_ingest.add_argument("--search", help="WorkBuddy keyword search JSONL export")
    daily_ingest.add_argument("--account-status", choices=["complete", "partial"], default="complete")
    daily_ingest.add_argument("--search-status", choices=["complete", "partial"], default="complete")
    daily_ingest.add_argument("--collected-at-utc", help="UTC collection timestamp; defaults to now")
    daily_report = daily_commands.add_parser("report")
    daily_report.add_argument("--snapshot", required=True)
    daily_report.add_argument("--run-dir", required=True)
    daily_report.add_argument("--out", required=True)
    for name in ("doctor", "improve", "evaluate", "analyze"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True)
        command.add_argument("--dataset", required=True)
        command.add_argument("--backend", choices=["replay", "ollama", "peft"] if name == "evaluate" else ["replay", "ollama"], required=True)
        if name == "doctor":
            command.add_argument("--probe-case")
        else:
            command.add_argument("--run-id", required=True)
            command.add_argument("--resume", action="store_true")
            if name == "evaluate":
                command.add_argument("--experiment", choices=["skill-ab", "lora-2x2"], default="skill-ab")
                command.add_argument("--adapter-run-id")
                command.add_argument("--skill-run-id")
            if name == "analyze":
                command.add_argument("--skill-run-id")
            if name == "improve":
                command.add_argument("--reviewed-feedback-db", help="include reviewed local chat corrections as Improver input")
    verify = commands.add_parser("verify", help="recompute a completed paired evaluation")
    verify.add_argument("--run-id", required=True)
    verify.add_argument("--expect-backend", choices=["replay", "ollama", "peft"], required=True)
    verify.add_argument("--expect-experiment", choices=["skill-ab", "lora-2x2", "analysis"], default="skill-ab")
    verify.add_argument("--config")
    verify.add_argument("--dataset")
    lora = commands.add_parser("lora", help="prepare, train and assess a marketing-only adapter")
    lora_commands = lora.add_subparsers(dest="lora_command", required=True)
    lora_doctor = lora_commands.add_parser("doctor")
    lora_doctor.add_argument("--config", required=True)
    lora_prepare = lora_commands.add_parser("prepare")
    lora_prepare.add_argument("--config")
    lora_prepare.add_argument("--source", required=True)
    lora_prepare.add_argument("--out", required=True)
    lora_train = lora_commands.add_parser("train")
    lora_train.add_argument("--config", required=True)
    lora_train.add_argument("--train-data", required=True)
    lora_train.add_argument("--run-id", required=True)
    lora_verify = lora_commands.add_parser("verify")
    lora_verify.add_argument("--config", required=True)
    lora_verify.add_argument("--run-id", required=True)
    lora_evaluate = lora_commands.add_parser("evaluate")
    lora_evaluate.add_argument("--config", required=True)
    lora_evaluate.add_argument("--dataset", required=True)
    lora_evaluate.add_argument("--backend", choices=["replay", "peft"], required=True)
    lora_evaluate.add_argument("--skill-run-id", required=True)
    lora_evaluate.add_argument("--adapter-run-id")
    lora_evaluate.add_argument("--run-id", required=True)
    lora_evaluate.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse one marketing command and return a documented process exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "evaluate" and args.experiment == "lora-2x2":
            if not args.skill_run_id:
                raise ContractError("--skill-run-id is required for lora-2x2")
            forwarded = ["lora", "evaluate", "--config", args.config, "--dataset", args.dataset, "--backend", args.backend, "--skill-run-id", args.skill_run_id, "--run-id", args.run_id]
            if args.adapter_run_id:
                forwarded += ["--adapter-run-id", args.adapter_run_id]
            if args.resume:
                forwarded.append("--resume")
            return main(forwarded)
        if args.command == "fixtures":
            manifest = generate(args.out, args.seed)
            print(json.dumps({"dataset_id": manifest["dataset_id"], "files": len(manifest["files"]), "groups": 20, "cases": 60}, ensure_ascii=False))
            return 0
        if args.command == "daily":
            from medicalrsi.marketing.daily import build_snapshot, generate_sample, ingest_day, render_report
            if args.daily_command == "report":
                result = render_report(args.snapshot, args.run_dir, args.out)
            elif args.daily_command == "sample":
                result = generate_sample(args.profile, args.daily_dir, args.as_of)
            elif args.daily_command == "ingest":
                result = ingest_day(args.profile, args.daily_dir, args.date, args.account, args.search, account_status=args.account_status, search_status=args.search_status, collected_at_utc=args.collected_at_utc)
            else:
                result = build_snapshot(args.profile, args.daily_dir, args.as_of, args.out)
            print(json.dumps(result, ensure_ascii=False))
            return 0
        if args.command == "lora":
            from medicalrsi.marketing.contracts import read_json
            from medicalrsi.marketing.lora.experiment import ScriptedAdapterBackend, run_factorial
            from medicalrsi.marketing.lora.prepare import prepare
            from medicalrsi.marketing.lora.train import doctor as lora_doctor, load_lora_config, train_adapter, verify_adapter
            if args.lora_command == "prepare":
                prepared = prepare(args.source, args.out)
                print(json.dumps({"source_kind": prepared["source_kind"], "train_actions": prepared["files"]["train_actions.jsonl"]["rows"], "validation_actions": prepared["files"]["validation_actions.jsonl"]["rows"]}, ensure_ascii=False))
                return 0
            lora_config = load_lora_config(args.config)
            if args.lora_command == "doctor":
                status = lora_doctor(lora_config)
                print(json.dumps(status, ensure_ascii=False))
                return 0 if status["ready"] else 3
            if args.lora_command == "train":
                trained = train_adapter(lora_config, args.train_data, args.run_id)
                print(json.dumps({"adapter_id": trained["run_id"], "steps": trained["optimizer_steps"], "source_kind": trained["source_kind"]}, ensure_ascii=False))
                return 0
            if args.lora_command == "verify":
                identity = verify_adapter(Path(lora_config["runs_root"]) / validate_run_id(args.run_id))
                print(json.dumps(identity, ensure_ascii=False))
                return 0
            skill_dir = Path(lora_config["evaluation_runs_root"]) / validate_run_id(args.skill_run_id)
            frozen = read_json(skill_dir / "frozen_skill.json")
            if args.backend == "peft":
                if not args.adapter_run_id:
                    raise ContractError("--adapter-run-id is required for PEFT evaluation")
                from medicalrsi.marketing.lora.backend import PeftBackend
                adapter_dir = Path(lora_config["runs_root"]) / validate_run_id(args.adapter_run_id)
                adapter_identity = verify_adapter(adapter_dir)
                base_backend = PeftBackend(lora_config)
                adapter_backend = PeftBackend(lora_config, adapter_dir)
            else:
                adapter_identity = {"source_kind": "synthetic", "simulated": True, "trained_weights": False}
                base_backend = None
                adapter_backend = None
            dataset = load_dataset(args.dataset, include_holdout_gold=True)
            if args.backend == "replay":
                base_backend = ReplayBackend(dataset)
                adapter_backend = ScriptedAdapterBackend(dataset)
            run_dir = Path(lora_config["evaluation_runs_root"]) / validate_run_id(args.run_id)
            metrics = run_factorial(lora_config, dataset, frozen, base_backend, adapter_backend, adapter_identity, run_dir, resume=args.resume)
            print(json.dumps({"run_id": args.run_id, "engineering_only": metrics["engineering_only"], "assigned_cases": metrics["assigned_cases"], "arm_passes": {arm: metrics["arms"][arm]["passed"] for arm in "ABCD"}}, ensure_ascii=False))
            return 0
        if args.command == "verify" and args.expect_experiment == "lora-2x2":
            from medicalrsi.marketing.lora.experiment import verify_factorial
            from medicalrsi.marketing.lora.train import load_lora_config
            lora_config = load_lora_config(args.config or "configs/marketing_lora.yaml")
            run_dir = Path(lora_config["evaluation_runs_root"]) / validate_run_id(args.run_id)
            metrics = verify_factorial(run_dir, args.expect_backend, Path(args.dataset) if args.dataset else None)
            print(json.dumps({"verified": True, "experiment": "lora-2x2", "assigned_cases": metrics["assigned_cases"], "engineering_only": metrics["engineering_only"]}, ensure_ascii=False))
            return 0
        if args.command == "verify" and args.expect_experiment == "analysis":
            from medicalrsi.marketing.analyze import verify_analysis
            config = load_config(args.config or "configs/marketing_voc.yaml")
            run_dir = Path(config["runs_root"]).parent / "marketing-analysis" / validate_run_id(args.run_id)
            summary = verify_analysis(run_dir, args.expect_backend)
            print(json.dumps({"verified": True, "experiment": "analysis", **summary}, ensure_ascii=False))
            return 0
        config = load_config(args.config) if getattr(args, "config", None) else load_config("configs/marketing_voc.yaml")
        if args.command == "verify":
            run_dir = Path(config["runs_root"]) / validate_run_id(args.run_id)
            metrics = verify_run(run_dir, args.expect_backend, Path(args.dataset) if args.dataset else None)
            print(json.dumps({"verified": True, "assigned_cases": metrics["assigned_cases"], "delta_percentage_points": metrics["delta_percentage_points"]}, ensure_ascii=False))
            return 0
        dataset = load_dataset(args.dataset, for_analysis=args.command == "analyze")
        backend = _backend(args.backend, config, dataset)
        if args.command == "analyze":
            from medicalrsi.marketing.analyze import analyze_run
            from medicalrsi.marketing.contracts import read_json
            skill = resource_json("baseline_skill.json")
            if args.skill_run_id:
                skill_dir = Path(config["runs_root"]) / validate_run_id(args.skill_run_id)
                frozen = read_json(skill_dir / "frozen_skill.json")
                if frozen["skill_hash"] != digest(frozen["skill"]):
                    raise ContractError("analysis skill hash mismatch")
                skill = frozen["skill"]
            run_dir = Path(config["runs_root"]).parent / "marketing-analysis" / validate_run_id(args.run_id)
            summary = analyze_run(config, dataset, backend, skill, run_dir, resume=args.resume)
            print(json.dumps({"run_id": args.run_id, **summary}, ensure_ascii=False))
            return 0
        if args.command == "doctor":
            index = build_index(dataset)
            identity = backend.identity()
            result: dict[str, Any] = {"dataset_id": dataset.manifest["dataset_id"], "groups": len(dataset.groups), "cases": len(dataset.cases), "index": str(index), "model": identity}
            if args.probe_case:
                cases = {case["case_id"]: case for case in dataset.cases_for("feedback")}
                if args.probe_case not in cases:
                    raise ContractError("probe case must belong to feedback")
                case = cases[args.probe_case]
                episode = solve_case(case, resource_json("baseline_skill.json"), backend, ToolRunner(dataset, case), config["limits"], seed=11)
                result["probe"] = {"case_id": case["case_id"], "status": episode["status"], "model_calls": episode["model_calls"], "elapsed_ms": episode["elapsed_ms"], "grade": grade(case, dataset.gold[case["case_id"]], episode)}
                if episode["status"] != "complete":
                    print(json.dumps(result, ensure_ascii=False))
                    return 3
            print(json.dumps(result, ensure_ascii=False))
            return 0
        run_dir = Path(config["runs_root"]) / validate_run_id(args.run_id)
        if args.command == "improve":
            reviewed_feedback = None
            feedback_store = None
            if args.reviewed_feedback_db:
                from medicalrsi.marketing.web.feedback import FeedbackStore

                feedback_store = FeedbackStore(args.reviewed_feedback_db)
                feedback_snapshot = run_dir / "reviewed_feedback.jsonl"
                if args.resume and feedback_snapshot.is_file():
                    reviewed_feedback = [json.loads(line) for line in feedback_snapshot.read_text(encoding="utf-8").splitlines() if line]
                else:
                    settings = config["improvement"]
                    capacity = max(1, settings["max_feedback_items"] // 2) * settings["rounds"]
                    reviewed_feedback = feedback_store.approved_rsi_items(
                        exclude_dataset_sha=file_sha(dataset.root / "dataset.json"),
                        limit=capacity, only_unlinked=True,
                    )
                if not reviewed_feedback:
                    raise ContractError("no unused, reviewed skill corrections from a separate dataset")
            frozen = improve_run(config, dataset, backend, run_dir, resume=args.resume, reviewed_feedback=reviewed_feedback)
            used_ids = frozen.get("reviewed_feedback_used_ids", [])
            if feedback_store is not None:
                feedback_store.link_experiment(args.run_id, used_ids)
            print(json.dumps({"run_id": args.run_id, "stage": "improved", "frozen_version": frozen["version"], "skill_hash": frozen["skill_hash"], "reviewed_feedback_selected": len(reviewed_feedback or []), "reviewed_feedback_used": len(used_ids)}, ensure_ascii=False))
            return 0
        metrics = evaluate_run(config, args.dataset, backend, run_dir, resume=args.resume)
        print(json.dumps({"run_id": args.run_id, "stage": "evaluated", "assigned_cases": metrics["assigned_cases"], "A_pass": metrics["arms"]["A"]["passed"], "B_pass": metrics["arms"]["B"]["passed"], "engineering_only": metrics["engineering_only"]}, ensure_ascii=False))
        return 0
    except ContractError as exc:
        print(f"Input or contract error: {exc}", file=sys.stderr)
        return 4 if args.command == "verify" or args.command == "lora" and args.lora_command == "verify" else 2
    except BackendError as exc:
        print(f"Model backend unavailable: {exc}", file=sys.stderr)
        return 3
    except (OSError, RuntimeError) as exc:
        print(f"Technical failure: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
