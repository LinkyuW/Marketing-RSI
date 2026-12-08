"""Prepare reviewed Solver actions without exposing holdout truth to training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from medicalrsi.marketing.backend import ReplayBackend
from medicalrsi.marketing.contracts import ContractError, canonical_bytes, digest, file_sha, read_json, resource_json, resource_text, validate_action, write_json
from medicalrsi.marketing.dataset import load_dataset
from medicalrsi.marketing.scoring import grade
from medicalrsi.marketing.tools import ToolRunner


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _valid_sample(row: dict[str, Any]) -> None:
    required = {"sample_id", "group_id", "case_id", "task_type", "messages", "target_action"}
    if set(row) != required or row["task_type"] not in {"trend", "version", "claim"}:
        raise ContractError("invalid LoRA action sample fields")
    if not isinstance(row["messages"], list) or not row["messages"] or any(set(message) != {"role", "content"} or not isinstance(message["content"], str) for message in row["messages"]):
        raise ContractError("invalid LoRA message history")
    validate_action(row["target_action"])


def _synthetic_samples(source: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    dataset = load_dataset(source)
    if dataset.manifest["source_kind"] != "synthetic":
        raise ContractError("automatic teacher generation is allowed only for synthetic data")
    skill = resource_json("baseline_skill.json")
    skill["checks"] = [*skill["checks"], "require_denom", "separate_unknown"]
    backend = ReplayBackend(dataset)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for phase, target in (("feedback", "train"), ("validation", "validation")):
        for case in dataset.cases_for(phase):
            messages = [
                {"role": "system", "content": resource_text("solver.txt")},
                {"role": "user", "content": json.dumps({"case": case, "skill": skill}, ensure_ascii=False)},
            ]
            observations: list[dict[str, Any]] = []
            trace: list[dict[str, Any]] = []
            tools = ToolRunner(dataset, case)
            for index in range(6):
                action = validate_action(backend.complete("solver", messages, resource_json("action.schema.json"), {"case": case, "skill": skill, "observations": observations}).payload)
                sample = {"sample_id": f"{case['case_id']}-turn{index}", "group_id": case["group_id"], "case_id": case["case_id"], "task_type": case["task_type"], "messages": list(messages), "target_action": action}
                _valid_sample(sample)
                splits[target].append(sample)
                if action["type"] == "final":
                    result = grade(case, dataset.gold[case["case_id"]], {"status": "complete", "answer": action["answer"], "trace": trace})
                    if not result["passed"]:
                        raise ContractError(f"synthetic teacher failed {case['case_id']}: {result['failure_codes']}")
                    break
                observation = tools.dispatch(action["name"], action["arguments"])
                observations.append({"name": action["name"], "arguments": action["arguments"], "result": observation})
                ids = [item["post_id"] for item in observation.get("items", [])]
                ids += [observation[kind]["claim_id"] for kind in ("creative", "terms") if isinstance(observation.get(kind), dict)]
                trace.append({"type": "tool", "ids": ids})
                messages.append({"role": "assistant", "content": json.dumps(action, ensure_ascii=False)})
                messages.append({"role": "user", "content": "Tool observation: " + json.dumps(observation, ensure_ascii=False)[:8000]})
            else:
                raise ContractError(f"synthetic teacher exceeded action limit: {case['case_id']}")
    return splits["train"], splits["validation"], {
        "source_kind": "synthetic", "source_dataset_sha": file_sha(source / "dataset.json"),
        "train_groups": dataset.split["feedback"], "validation_groups": dataset.split["validation"],
    }


def _reviewed_samples(source: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    manifest = read_json(source / "lora_source_manifest.json")
    if manifest.get("source_kind") != "authorized_snapshot" or manifest.get("authorized_for_training") is not True or manifest.get("deidentified") is not True:
        raise ContractError("reviewed training source requires authorization and deidentification records")
    path = source / "reviewed_trajectories.jsonl"
    if file_sha(path) != manifest.get("sha256"):
        raise ContractError("reviewed trajectory hash mismatch")
    rows = _read_jsonl(path)
    train, validation = [], []
    for row in rows:
        if not isinstance(row.get("reviewed_by"), str) or not row["reviewed_by"].strip() or row.get("split") not in {"train", "validation"}:
            raise ContractError("reviewed trajectory lacks reviewer or split")
        sample = {key: row[key] for key in ("sample_id", "group_id", "case_id", "task_type", "messages", "target_action")}
        _valid_sample(sample)
        (train if row["split"] == "train" else validation).append(sample)
    train_groups = {row["group_id"] for row in train}
    val_groups = {row["group_id"] for row in validation}
    if not train or not validation or train_groups & val_groups:
        raise ContractError("reviewed source needs nonempty group-disjoint train and validation splits")
    return train, validation, {"source_kind": "authorized_snapshot", "source_manifest_sha": file_sha(source / "lora_source_manifest.json"), "train_groups": sorted(train_groups), "validation_groups": sorted(val_groups)}


def prepare(source: str | Path, out: str | Path) -> dict[str, Any]:
    """Freeze schema-valid train/validation actions from a local source."""
    source, out = Path(source).resolve(), Path(out)
    if out.exists():
        raise ContractError("prepared LoRA destination already exists")
    if (source / "dataset.json").exists():
        train, validation, provenance = _synthetic_samples(source)
    else:
        train, validation, provenance = _reviewed_samples(source)
    train_ids = {row["sample_id"] for row in train}
    if len(train_ids) != len(train) or len({row["sample_id"] for row in validation}) != len(validation) or train_ids & {row["sample_id"] for row in validation}:
        raise ContractError("duplicate LoRA sample IDs")
    if set(provenance["train_groups"]) & set(provenance["validation_groups"]):
        raise ContractError("train/validation groups overlap")
    out.mkdir(parents=True)
    files = {}
    for name, rows in (("train_actions.jsonl", train), ("validation_actions.jsonl", validation)):
        content = b"".join(canonical_bytes(row) for row in rows)
        (out / name).write_bytes(content)
        files[name] = {"sha256": file_sha(out / name), "rows": len(rows)}
    prepared = {"schema_version": 1, **provenance, "files": files, "training_claim": "engineering_only" if provenance["source_kind"] == "synthetic" else "authorized_data_not_yet_evaluated"}
    write_json(out / "lora_prepared_manifest.json", prepared)
    return prepared


def load_prepared(root: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Recheck every prepared input before training begins."""
    root = Path(root)
    manifest = read_json(root / "lora_prepared_manifest.json")
    if manifest.get("schema_version") != 1:
        raise ContractError("unsupported prepared LoRA manifest")
    rows = []
    for name in ("train_actions.jsonl", "validation_actions.jsonl"):
        path = root / name
        meta = manifest["files"][name]
        if file_sha(path) != meta["sha256"]:
            raise ContractError(f"changed prepared file: {name}")
        selected = _read_jsonl(path)
        if len(selected) != meta["rows"]:
            raise ContractError(f"wrong prepared row count: {name}")
        for row in selected:
            _valid_sample(row)
        rows.append(selected)
    if set(manifest["train_groups"]) & set(manifest["validation_groups"]):
        raise ContractError("prepared groups overlap")
    if {row["group_id"] for row in rows[0]} != set(manifest["train_groups"]) or {row["group_id"] for row in rows[1]} != set(manifest["validation_groups"]):
        raise ContractError("prepared group membership changed")
    return manifest, rows[0], rows[1]
