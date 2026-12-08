"""Review-ready batch analysis for snapshots without reference answers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from medicalrsi.marketing.contracts import ContractError, canonical_bytes, digest, file_sha, read_json, validate_skill, write_json
from medicalrsi.marketing.dataset import Dataset
from medicalrsi.marketing.improve import source_fingerprint
from medicalrsi.marketing.solver import solve_case
from medicalrsi.marketing.store import RunStore
from medicalrsi.marketing.tools import ToolRunner


def _summary(rows: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "assigned_cases": manifest["assigned_cases"], "recorded_cases": len(rows),
        "completed": sum(row["status"] == "complete" for row in rows),
        "insufficient_data": sum(row["answer"] is not None and row["answer"]["status"] == "insufficient_data" for row in rows),
        "execution_failures": sum(row["status"] != "complete" for row in rows),
        "backend": manifest["backend"], "engineering_only": manifest["backend"] == "replay", "review_required": True,
    }


def analyze_run(config: dict[str, Any], dataset: Dataset, backend: Any, skill: dict[str, Any], run_dir: Path, *, resume: bool = False) -> dict[str, Any]:
    """Persist one answer per assigned case without opening any gold file."""
    validate_skill(skill)
    cases = dataset.cases_for("operational")
    if not cases:
        raise ContractError("operational snapshot contains no cases")
    bound = {"dataset_sha": file_sha(dataset.root / "dataset.json"), "skill_hash": digest(skill), "config": config, "model": backend.identity(), "source_sha": source_fingerprint()}
    manifest = {"schema_version": 1, "experiment": "analysis", "backend": backend.name, "base_fp": digest(bound), "bound": bound, "stage": "planned", "assigned_cases": len(cases)}
    with RunStore(run_dir, manifest, resume=resume) as store:
        for case in cases:
            seed = int(digest({"case_id": case["case_id"], "base_fp": manifest["base_fp"]})[:8], 16)
            if store.get_episode("analysis", 0, digest(skill), "", case["case_id"], seed):
                continue
            episode = solve_case(case, skill, backend, ToolRunner(dataset, case), config["limits"], seed=seed)
            store.record_episode("analysis", 0, digest(skill), "", case["case_id"], seed, episode, {"review_required": True})
        rows = [{
            "case_id": row["case_id"], "status": row["episode"]["status"], "answer": row["episode"]["answer"],
            "evidence_ids": [item["id"] for item in row["episode"]["answer"]["evidence"]] if row["episode"]["answer"] else [],
            "model_calls": row["episode"]["model_calls"], "tool_calls": row["episode"]["tool_calls"],
            "elapsed_ms": row["episode"]["elapsed_ms"], "review_required": True,
        } for row in store.episodes("analysis")]
        if len(rows) != len(cases):
            raise ContractError("operational analysis is incomplete")
        summary = _summary(rows, store.manifest)
        tmp = run_dir / "analysis_results.jsonl.tmp"
        tmp.write_bytes(b"".join(canonical_bytes(row) for row in rows))
        tmp.replace(run_dir / "analysis_results.jsonl")
        write_json(run_dir / "analysis_summary.json", summary)
        write_json(run_dir / "skill.json", {"skill_hash": digest(skill), "skill": skill})
        store.update_manifest({"stage": "analyzed"})
        return summary


def verify_analysis(run_dir: Path, expected_backend: str) -> dict[str, Any]:
    """Compare analysis exports with the transactional episode store."""
    manifest = read_json(run_dir / "manifest.json")
    if manifest.get("experiment") != "analysis" or manifest.get("stage") != "analyzed" or manifest.get("backend") != expected_backend:
        raise ContractError("analysis run identity mismatch")
    if digest(manifest["bound"]) != manifest["base_fp"]:
        raise ContractError("analysis fingerprint mismatch")
    skill = read_json(run_dir / "skill.json")
    if digest(skill["skill"]) != skill["skill_hash"] or skill["skill_hash"] != manifest["bound"]["skill_hash"]:
        raise ContractError("analysis skill mismatch")
    rows = [json.loads(line) for line in (run_dir / "analysis_results.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != manifest["assigned_cases"] or len({row["case_id"] for row in rows}) != len(rows):
        raise ContractError("analysis result count mismatch")
    rows.sort(key=lambda row: row["case_id"])
    if _summary(rows, manifest) != read_json(run_dir / "analysis_summary.json"):
        raise ContractError("analysis summary mismatch")
    with sqlite3.connect((run_dir / "state.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        records = db.execute("SELECT case_id,episode_json FROM episodes WHERE phase='analysis' ORDER BY case_id").fetchall()
    if len(records) != len(rows):
        raise ContractError("analysis state count mismatch")
    for row, (case_id, raw) in zip(rows, records):
        episode = json.loads(raw)
        if row["case_id"] != case_id or row["status"] != episode["status"] or row["answer"] != episode["answer"]:
            raise ContractError(f"analysis state mismatch: {case_id}")
    return read_json(run_dir / "analysis_summary.json")
