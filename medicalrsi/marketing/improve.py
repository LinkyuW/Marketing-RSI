"""Generate, pair, confirm and freeze bounded workflow skills."""

from __future__ import annotations

import json
import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

from medicalrsi.marketing.contracts import ContractError, canonical_bytes, digest, file_sha, resource_json, resource_text, validate_skill, write_json
from medicalrsi.marketing.dataset import Dataset
from medicalrsi.marketing.scoring import P0, grade
from medicalrsi.marketing.solver import solve_case
from medicalrsi.marketing.store import RunStore
from medicalrsi.marketing.tools import ToolRunner


def source_fingerprint() -> str:
    """Fingerprint the implementation used for a recorded experiment."""
    root = Path(__file__).parent
    paths = sorted([*root.rglob("*.py"), *root.joinpath("resources").glob("*.json"), *root.joinpath("resources").glob("*.txt")])
    return digest({path.relative_to(root).as_posix(): file_sha(path) for path in paths})


def run_manifest(config: dict[str, Any], dataset: Dataset, backend: Any, *, reviewed_feedback_sha: str | None = None) -> dict[str, Any]:
    """Bind data, model, prompts, tools, budgets and source to a run ID."""
    identity = backend.identity()
    base = {
        "dataset_manifest_sha": file_sha(dataset.root / "dataset.json"),
        "holdout_gold_expected_sha": next(row["sha256"] for row in dataset.manifest["files"] if row["path"] == "gold-holdout.jsonl"),
        "config": config, "model": identity, "marketing_source_sha": source_fingerprint(),
        "baseline_skill_sha": digest(resource_json("baseline_skill.json")),
    }
    if reviewed_feedback_sha is not None:
        base["reviewed_feedback_sha"] = reviewed_feedback_sha
    return {"schema_version": 1, "experiment": "skill-ab", "backend": backend.name, "base_fp": digest(base), "inputs": base, "stage": "planned"}


def _episode(store: RunStore, dataset: Dataset, backend: Any, config: dict[str, Any], case: dict[str, Any], skill: dict[str, Any], *, phase: str, round_number: int, seed: int, arm: str = "") -> dict[str, Any]:
    skill_hash = digest(skill)
    existing = store.get_episode(phase, round_number, skill_hash, arm, case["case_id"], seed)
    if existing:
        return existing
    episode = solve_case(case, skill, backend, ToolRunner(dataset, case), config["limits"], seed=seed)
    result = grade(case, dataset.gold[case["case_id"]], episode)
    return store.record_episode(phase, round_number, skill_hash, arm, case["case_id"], seed, episode, result)


def _validation(store: RunStore, dataset: Dataset, backend: Any, config: dict[str, Any], skill: dict[str, Any], seed: int, *, confirm: bool = False) -> list[dict[str, Any]]:
    phase = "validation_confirm" if confirm else "validation"
    return [_episode(store, dataset, backend, config, case, skill, phase=phase, round_number=0, seed=seed) for case in dataset.cases_for("validation")]


def _passes(records: list[dict[str, Any]]) -> int:
    return sum(bool(row["grade"]["passed"]) for row in records)


def _runtime_failures(records: list[dict[str, Any]]) -> int:
    return sum(row["episode"]["status"] in {"backend_error", "timeout", "invalid_output"} for row in records)


def _new_p0(incumbent: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> bool:
    current = {row["case_id"]: set(row["grade"]["hard_errors"]) for row in incumbent}
    return any(set(row["grade"]["hard_errors"]) - current[row["case_id"]] for row in candidate)


def _feedback_items(records: list[dict[str, Any]], dataset: Dataset, maximum: int) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    items: list[dict[str, Any]] = []
    for row in records:
        if row["grade"]["passed"]:
            continue
        codes = [code for code in row["grade"]["failure_codes"] if counts[code] < 2]
        if not codes:
            continue
        case = next(case for case in dataset.cases if case["case_id"] == row["case_id"])
        items.append({
            "task_type": case["task_type"], "question": case["question"], "failure_codes": codes,
            "expected": dataset.gold[row["case_id"]]["expected"],
            "actual": row["episode"]["answer"], "tool_trace": row["episode"]["trace"],
        })
        counts.update(codes)
        if len(items) >= maximum:
            break
    return items


def _candidate(backend: Any, incumbent: dict[str, Any], items: list[dict[str, Any]], *, round_number: int, index: int) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": resource_text("improver.txt")},
        {"role": "user", "content": json.dumps({"skill": incumbent, "feedback": items}, ensure_ascii=False)[:20000]},
    ]
    reply = backend.complete("improver", messages, resource_json("skill.schema.json"), {"skill": incumbent, "feedback": items, "round": round_number, "candidate_index": index, "seed": 1000 + 10 * round_number + index, "timeout": 120})
    return validate_skill(reply.payload)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(b"".join(canonical_bytes(row) for row in rows))
    tmp.replace(path)


def improve_run(config: dict[str, Any], dataset: Dataset, backend: Any, run_dir: Path, *, resume: bool = False, reviewed_feedback: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run feedback improvement without reading the holdout answers."""
    if any(case["case_id"] in dataset.gold for case in dataset.cases_for("holdout")):
        raise ContractError("improve must not load holdout answers")
    if any(config["improvement"].get(key, 0) < 1 for key in ("rounds", "candidates", "max_feedback_items")):
        raise ContractError("improvement rounds, candidates and feedback capacity must be positive")
    dataset_sha = file_sha(dataset.root / "dataset.json")
    if reviewed_feedback is not None and (
        len({row.get("feedback_id") for row in reviewed_feedback}) != len(reviewed_feedback)
        or any(
            row.get("source_dataset_sha") == dataset_sha
            or row.get("task_type") not in {"trend", "version", "claim"}
            or not row.get("feedback_id")
            or row.get("review_status") != "approved"
            or row.get("review_target") != "skill"
            or not row.get("reviewed_at_utc")
            for row in reviewed_feedback
        )
    ):
        raise ContractError("reviewed chat feedback must be structured and separate from the evaluation dataset")
    external_per_round = max(1, config["improvement"]["max_feedback_items"] // 2)
    external_capacity = external_per_round * config["improvement"]["rounds"]
    if len(reviewed_feedback or []) > external_capacity:
        raise ContractError(f"too many reviewed corrections for one run; maximum {external_capacity}")
    feedback_bytes = b"".join(canonical_bytes(row) for row in reviewed_feedback) if reviewed_feedback is not None else None
    reviewed_sha = hashlib.sha256(feedback_bytes).hexdigest() if feedback_bytes is not None else None
    manifest = run_manifest(config, dataset, backend, reviewed_feedback_sha=reviewed_sha)
    with RunStore(run_dir, manifest, resume=resume) as store:
        if feedback_bytes is not None:
            feedback_path = run_dir / "reviewed_feedback.jsonl"
            if feedback_path.exists() and feedback_path.read_bytes() != feedback_bytes:
                raise ContractError("reviewed feedback changed; use a new run ID")
            if not feedback_path.exists():
                feedback_path.write_bytes(feedback_bytes)
        frozen_path = run_dir / "frozen_skill.json"
        if frozen_path.exists():
            frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
            if digest(frozen["skill"]) != frozen["skill_hash"]:
                raise ContractError("frozen skill hash mismatch")
            return frozen
        current = validate_skill(resource_json("baseline_skill.json"))
        current_hash = digest(current)
        store.save_skill(current_hash, "v0", None, current)
        current_version = "v0"
        validation_seed = config["improvement"]["validation_seed"]
        confirm_seed = config["improvement"]["confirm_seed"]
        _validation(store, dataset, backend, config, current, validation_seed)
        history: list[dict[str, Any]] = []
        used_feedback_ids: list[str] = []
        for round_number in range(1, config["improvement"]["rounds"] + 1):
            feedback = [_episode(store, dataset, backend, config, case, current, phase="feedback", round_number=round_number, seed=validation_seed) for case in dataset.cases_for("feedback")]
            maximum = config["improvement"]["max_feedback_items"]
            start = (round_number - 1) * external_per_round
            external = (reviewed_feedback or [])[start:start + external_per_round]
            remaining = maximum - len(external)
            items = external + (_feedback_items(feedback, dataset, remaining) if remaining else [])
            if not items:
                history.append({"round": round_number, "decision": "no_feedback_failures"})
                break
            used_feedback_ids.extend(row["feedback_id"] for row in external)
            incumbent_results = _validation(store, dataset, backend, config, current, validation_seed)
            candidate_options: list[tuple[dict[str, Any], str, str, list[dict[str, Any]]]] = []
            for index in range(config["improvement"]["candidates"]):
                candidate_id = f"r{round_number}-c{index + 1}"
                try:
                    proposed = _candidate(backend, current, items, round_number=round_number, index=index)
                    proposed_hash = digest(proposed)
                    if proposed_hash == current_hash:
                        raise ContractError("same as incumbent")
                    if any(option[1] == proposed_hash for option in candidate_options):
                        raise ContractError("duplicate candidate")
                    results = _validation(store, dataset, backend, config, proposed, validation_seed)
                    gain = _passes(results) - _passes(incumbent_results)
                    eligible = gain >= 1 and not _new_p0(incumbent_results, results) and _runtime_failures(results) <= _runtime_failures(incumbent_results)
                    decision = {"status": "eligible" if eligible else "rejected", "gain": gain, "passes": _passes(results), "new_p0": _new_p0(incumbent_results, results), "runtime_failures": _runtime_failures(results)}
                    store.record_candidate(candidate_id, round_number, current_hash, proposed_hash, decision)
                    if eligible:
                        candidate_options.append((proposed, proposed_hash, candidate_id, results))
                except (ContractError, ValueError, TypeError, RuntimeError) as exc:
                    store.record_candidate(candidate_id, round_number, current_hash, None, {"status": "rejected", "reason": str(exc)[:200]})
            if not candidate_options:
                history.append({"round": round_number, "decision": "no_eligible_candidate"})
                break
            candidate_options.sort(key=lambda item: (-_passes(item[3]), sum(len(row["grade"]["hard_errors"]) for row in item[3]), sum(row["episode"]["tool_calls"] for row in item[3]), item[2]))
            proposed, proposed_hash, candidate_id, _ = candidate_options[0]
            incumbent_confirm = _validation(store, dataset, backend, config, current, confirm_seed, confirm=True)
            proposed_confirm = _validation(store, dataset, backend, config, proposed, confirm_seed, confirm=True)
            confirmed = _passes(proposed_confirm) - _passes(incumbent_confirm) >= 1 and not _new_p0(incumbent_confirm, proposed_confirm) and _runtime_failures(proposed_confirm) <= _runtime_failures(incumbent_confirm)
            store.record_candidate(candidate_id, round_number, current_hash, proposed_hash, {"status": "promoted" if confirmed else "rejected", "reason": "confirmation_passed" if confirmed else "confirmation_failed", "validation_gain": _passes(proposed_confirm) - _passes(incumbent_confirm)})
            history.append({"round": round_number, "candidate_id": candidate_id, "decision": "promoted" if confirmed else "confirmation_failed"})
            if not confirmed:
                break
            parent_hash = current_hash
            current, current_hash = proposed, proposed_hash
            current_version = f"v{round_number}"
            store.save_skill(current_hash, current_version, parent_hash, current)
        frozen = {"version": current_version, "skill_hash": current_hash, "skill": current, "base_fp": manifest["base_fp"], "history": history, "reviewed_feedback_used_ids": used_feedback_ids}
        write_json(frozen_path, frozen)
        _write_jsonl(run_dir / "candidates.jsonl", store.candidates())
        store.set_meta("frozen_skill_hash", current_hash)
        store.update_manifest({"stage": "improved", "frozen_skill_hash": current_hash, "frozen_skill_version": current_version})
        return frozen
