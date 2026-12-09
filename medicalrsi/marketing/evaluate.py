"""Evaluate a frozen skill on untouched holdout cases in paired order."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from medicalrsi.marketing.contracts import ContractError, digest, file_sha, read_json, resource_json
from medicalrsi.marketing.dataset import load_dataset
from medicalrsi.marketing.improve import _episode, run_manifest
from medicalrsi.marketing.report import export_run
from medicalrsi.marketing.store import RunStore


def evaluate_run(config: dict[str, Any], dataset_root: str | Path, backend: Any, run_dir: Path, *, resume: bool = False) -> dict[str, Any]:
    """Open holdout truth only after a valid frozen skill has been recorded."""
    frozen_path = run_dir / "frozen_skill.json"
    if not frozen_path.is_file():
        raise ContractError("improve and freeze the skill before evaluating holdout")
    frozen = read_json(frozen_path)
    if digest(frozen["skill"]) != frozen["skill_hash"]:
        raise ContractError("frozen skill hash mismatch")
    dataset = load_dataset(dataset_root, include_holdout_gold=True)
    stored_manifest = read_json(run_dir / "manifest.json")
    reviewed_sha = stored_manifest.get("inputs", {}).get("reviewed_feedback_sha")
    if reviewed_sha is not None and (not (run_dir / "reviewed_feedback.jsonl").is_file() or file_sha(run_dir / "reviewed_feedback.jsonl") != reviewed_sha):
        raise ContractError("reviewed feedback snapshot changed")
    manifest = run_manifest(config, dataset, backend, reviewed_feedback_sha=reviewed_sha)
    if frozen["base_fp"] != manifest["base_fp"]:
        raise ContractError("frozen skill and current run fingerprint differ")
    baseline = resource_json("baseline_skill.json")
    seed_root = config["evaluation"]["seed"]
    cases = dataset.cases_for("holdout")
    order: list[dict[str, Any]] = []
    for case in cases:
        case_seed = int(digest({"case_id": case["case_id"], "seed": seed_root})[:8], 16)
        arms = ("A", "B") if case_seed % 2 else ("B", "A")
        order.extend({"case_id": case["case_id"], "arm": arm, "seed": case_seed} for arm in arms)
    plan_fp = digest({"base_fp": manifest["base_fp"], "frozen_skill_hash": frozen["skill_hash"], "holdout_gold_sha": file_sha(dataset.root / "gold-holdout.jsonl"), "order": order})
    with RunStore(run_dir, manifest, resume=True) as store:
        if store.manifest.get("eval_plan_fp") not in {None, plan_fp}:
            raise ContractError("evaluation plan changed; use a new run ID")
        store.update_manifest({"eval_plan_fp": plan_fp, "eval_order": order, "eval_assigned_cases": len(cases), "holdout_gold_actual_sha": file_sha(dataset.root / "gold-holdout.jsonl")})
        by_id = {case["case_id"]: case for case in cases}
        for item in order:
            arm = item["arm"]
            skill = baseline if arm == "A" else frozen["skill"]
            _episode(store, dataset, backend, config, by_id[item["case_id"]], skill, phase="holdout", round_number=0, seed=item["seed"], arm=arm)
        store.update_manifest({"stage": "evaluated", "evaluated_dataset_sha": manifest["inputs"]["dataset_manifest_sha"]})
        return export_run(store, dataset)
