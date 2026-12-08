"""Pre-register and verify a four-arm marketing adapter experiment."""

from __future__ import annotations

import csv
import io
import json
import random
import sqlite3
from pathlib import Path
from typing import Any

from medicalrsi.marketing.backend import ReplayBackend
from medicalrsi.marketing.contracts import ContractError, canonical_bytes, digest, file_sha, read_json, resource_json, write_json
from medicalrsi.marketing.dataset import Dataset, load_dataset
from medicalrsi.marketing.improve import source_fingerprint
from medicalrsi.marketing.scoring import grade
from medicalrsi.marketing.solver import solve_case
from medicalrsi.marketing.store import RunStore
from medicalrsi.marketing.tools import ToolRunner


class ScriptedAdapterBackend(ReplayBackend):
    """Engineering-only replay variant; it is not a trained LoRA model."""

    def identity(self) -> dict[str, Any]:
        return {"backend": "replay", "variant": "scripted-adapter", "trained_weights": False}

    def complete(self, role: str, messages: list[dict[str, str]], schema: dict[str, Any], context: dict[str, Any]) -> Any:
        copied = dict(context)
        skill = json.loads(json.dumps(context["skill"]))
        skill["checks"] = list(dict.fromkeys([*skill["checks"], "require_denom", "separate_unknown"]))
        copied["skill"] = skill
        return super().complete(role, messages, schema, copied)


def _atomic(path: Path, content: bytes) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(content)
    temp.replace(path)


def _rows(store: RunStore, dataset: Dataset) -> list[dict[str, Any]]:
    cases = {case["case_id"]: case for case in dataset.cases_for("holdout")}
    return sorted([{
        "case_id": row["case_id"], "group_id": cases[row["case_id"]]["group_id"], "task_type": cases[row["case_id"]]["task_type"],
        "arm": row["arm"], "skill_hash": row["skill_hash"], "seed": row["seed"], "episode": row["episode"], "grade": row["grade"],
    } for row in store.episodes("lora_holdout")], key=lambda row: (row["case_id"], row["arm"]))


def _pairs(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["case_id"], {})[row["arm"]] = row
    result: list[dict[str, str]] = []
    for case_id, arms in sorted(grouped.items()):
        if set(arms) != {"A", "B", "C", "D"}:
            raise ContractError(f"incomplete four-arm case: {case_id}")
        if len({(row["group_id"], row["task_type"], row["seed"]) for row in arms.values()}) != 1:
            raise ContractError(f"four-arm scope mismatch: {case_id}")
        result.append({"case_id": case_id, "group_id": arms["A"]["group_id"], "task_type": arms["A"]["task_type"], **{f"{arm}_pass": str(int(arms[arm]["grade"]["passed"])) for arm in "ABCD"}})
    return result


def _csv_bytes(pairs: list[dict[str, str]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=["case_id", "group_id", "task_type", "A_pass", "B_pass", "C_pass", "D_pass"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(pairs)
    return stream.getvalue().encode("utf-8")


def _metrics(rows: list[dict[str, Any]], pairs: list[dict[str, str]], manifest: dict[str, Any]) -> dict[str, Any]:
    count = len(pairs)
    if count == 0 or len(rows) != 4 * count:
        raise ContractError("four-arm denominator is incomplete")
    arms = {}
    for arm in "ABCD":
        subset = [row for row in rows if row["arm"] == arm]
        arms[arm] = {
            "assigned": count, "passed": sum(bool(row["grade"]["passed"]) for row in subset),
            "evidence_errors": sum(bool(set(row["grade"]["failure_codes"]) & {"invalid_evidence", "unsupported_structured_claim"}) for row in subset),
            "runtime_failures": sum(row["episode"]["status"] in {"timeout", "backend_error", "invalid_output"} for row in subset),
            "model_calls": sum(row["episode"]["model_calls"] for row in subset),
            "tool_calls": sum(row["episode"]["tool_calls"] for row in subset),
        }
        arms[arm]["pass_rate_percent"] = round(100 * arms[arm]["passed"] / count, 4)
    groups: dict[str, list[dict[str, str]]] = {}
    for row in pairs:
        groups.setdefault(row["group_id"], []).append(row)
    rng = random.Random(manifest["config"]["inference"]["bootstrap_seed"])
    samples = manifest["config"]["inference"]["bootstrap_samples"]
    group_ids = sorted(groups)
    contrasts = {}
    for left, right in (("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")):
        delta = round(100 * (arms[right]["passed"] - arms[left]["passed"]) / count, 4)
        bootstrap = []
        for _ in range(samples):
            chosen = [row for group_id in rng.choices(group_ids, k=len(group_ids)) for row in groups[group_id]]
            bootstrap.append(100 * sum(int(row[f"{right}_pass"]) - int(row[f"{left}_pass"]) for row in chosen) / len(chosen))
        bootstrap.sort()
        interval = [round(bootstrap[int(0.025 * (samples - 1))], 4), round(bootstrap[int(0.975 * (samples - 1))], 4)] if samples else None
        contrasts[f"{right}-{left}"] = {"delta_percentage_points": delta, "cluster_bootstrap_95_percent_pp": interval}
    return {
        "experiment": "lora-2x2", "engineering_only": manifest["backend"] == "replay" or manifest["dataset_source_kind"] == "synthetic" or manifest["adapter_source_kind"] == "synthetic",
        "backend": manifest["backend"], "assigned_cases": count, "groups": len(groups), "arms": arms, "contrasts": contrasts,
        "interaction_percentage_points": round(100 * (arms["D"]["passed"] - arms["B"]["passed"] - arms["C"]["passed"] + arms["A"]["passed"]) / count, 4),
    }


def _report(metrics: dict[str, Any], manifest: dict[str, Any]) -> str:
    label = "Scripted adapter replay; no LoRA weights or model benefit were tested." if manifest["backend"] == "replay" else "Local PEFT model experiment."
    body = ["# MarketingRSI four-arm evaluation", "", label, "", f"Cases per arm: {metrics['assigned_cases']}; independent groups in this dataset: {metrics['groups']}.", "", "| Arm | Model | Skill | Passed / assigned | Evidence errors | Runtime failures |", "|---|---|---|---:|---:|---:|"]
    for arm, model, skill in (("A", "base", "human SOP"), ("B", "base", "frozen skill"), ("C", "marketing adapter", "human SOP"), ("D", "marketing adapter", "frozen skill")):
        item = metrics["arms"][arm]
        body.append(f"| {arm} | {model} | {skill} | {item['passed']}/{item['assigned']} | {item['evidence_errors']} | {item['runtime_failures']} |")
    body += ["", "Contrasts in percentage points (exploratory group intervals):", ""]
    for name, value in metrics["contrasts"].items():
        body.append(f"- {name}: {value['delta_percentage_points']} pp; interval {value['cluster_bootstrap_95_percent_pp']}")
    body += ["", f"Interaction: {metrics['interaction_percentage_points']} pp.", "", "All assigned cases, including model failures, remain in each arm denominator. Synthetic evaluation does not establish business effectiveness.", ""]
    return "\n".join(body)


def run_factorial(config: dict[str, Any], dataset: Dataset, frozen: dict[str, Any], base_backend: Any, adapter_backend: Any, adapter_identity: dict[str, Any], run_dir: Path, *, resume: bool = False) -> dict[str, Any]:
    """Run four arms with identical case seeds, tools, limits and grader."""
    if digest(frozen["skill"]) != frozen["skill_hash"]:
        raise ContractError("frozen skill hash mismatch")
    cases = dataset.cases_for("holdout")
    base_skill = resource_json("baseline_skill.json")
    identity = {"base": base_backend.identity(), "adapter": adapter_backend.identity()}
    backend_name = base_backend.name
    if adapter_backend.name != backend_name:
        raise ContractError("both model variants must use the same backend stack")
    bound = {
        "source_sha": source_fingerprint(), "dataset_sha": file_sha(dataset.root / "dataset.json"),
        "holdout_gold_sha": file_sha(dataset.root / "gold-holdout.jsonl"), "skill_hash": frozen["skill_hash"],
        "adapter_identity": adapter_identity, "backend_identity": identity, "config": config,
    }
    manifest = {
        "schema_version": 1, "experiment": "lora-2x2", "backend": backend_name, "base_fp": digest(bound),
        "bound": bound, "config": config, "dataset_source_kind": dataset.manifest["source_kind"],
        "adapter_source_kind": adapter_identity.get("source_kind", "synthetic" if backend_name == "replay" else "unknown"),
        "stage": "planned", "assigned_cases": len(cases),
    }
    order = []
    for case in cases:
        seed = int(digest({"case_id": case["case_id"], "seed": config["training"]["seed"]})[:8], 16)
        arms = list("ABCD")
        random.Random(seed).shuffle(arms)
        order.extend({"case_id": case["case_id"], "arm": arm, "seed": seed} for arm in arms)
    plan_fp = digest({"base_fp": manifest["base_fp"], "order": order})
    with RunStore(run_dir, manifest, resume=resume) as store:
        if store.manifest.get("plan_fp") not in {None, plan_fp}:
            raise ContractError("four-arm plan changed")
        store.update_manifest({"plan_fp": plan_fp, "order": order})
        by_id = {case["case_id"]: case for case in cases}
        limits = {"episode_seconds": config["inference"]["episode_seconds"], "max_model_calls": config["inference"]["max_model_calls"], "max_tool_calls": config["inference"]["max_tool_calls"]}
        for item in order:
            arm = item["arm"]
            skill = base_skill if arm in {"A", "C"} else frozen["skill"]
            backend = base_backend if arm in {"A", "B"} else adapter_backend
            case = by_id[item["case_id"]]
            skill_hash = digest(skill)
            if store.get_episode("lora_holdout", 0, skill_hash, arm, case["case_id"], item["seed"]):
                continue
            episode = solve_case(case, skill, backend, ToolRunner(dataset, case), limits, seed=item["seed"])
            result = grade(case, dataset.gold[case["case_id"]], episode)
            store.record_episode("lora_holdout", 0, skill_hash, arm, case["case_id"], item["seed"], episode, result)
        rows = _rows(store, dataset)
        pairs = _pairs(rows)
        if len(pairs) != len(cases):
            raise ContractError("four-arm results incomplete")
        metrics = _metrics(rows, pairs, store.manifest)
        _atomic(run_dir / "factorial_case_results.jsonl", b"".join(canonical_bytes(row) for row in rows))
        _atomic(run_dir / "factorial_paired.csv", _csv_bytes(pairs))
        write_json(run_dir / "factorial_metrics.json", metrics)
        _atomic(run_dir / "factorial_report.md", _report(metrics, store.manifest).encode("utf-8"))
        store.update_manifest({"stage": "evaluated"})
        return metrics


def verify_factorial(run_dir: Path, expected_backend: str, dataset_root: Path | None = None) -> dict[str, Any]:
    """Recompute four-arm exports, compare state and optionally regrade gold."""
    manifest = read_json(run_dir / "manifest.json")
    if manifest.get("experiment") != "lora-2x2" or manifest.get("backend") != expected_backend or manifest.get("stage") != "evaluated":
        raise ContractError("four-arm run identity mismatch")
    if digest(manifest["bound"]) != manifest["base_fp"] or digest({"base_fp": manifest["base_fp"], "order": manifest["order"]}) != manifest.get("plan_fp"):
        raise ContractError("four-arm run fingerprint mismatch")
    rows = [json.loads(line) for line in (run_dir / "factorial_case_results.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != manifest["assigned_cases"] * 4 or len({(row["case_id"], row["arm"]) for row in rows}) != len(rows):
        raise ContractError("four-arm result count mismatch")
    rows.sort(key=lambda row: (row["case_id"], row["arm"]))
    if sorted((row["case_id"], row["arm"], row["seed"]) for row in rows) != sorted((row["case_id"], row["arm"], row["seed"]) for row in manifest["order"]):
        raise ContractError("four-arm allocation mismatch")
    pairs = _pairs(rows)
    metrics = _metrics(rows, pairs, manifest)
    if metrics != read_json(run_dir / "factorial_metrics.json") or _csv_bytes(pairs) != (run_dir / "factorial_paired.csv").read_bytes() or _report(metrics, manifest).encode("utf-8") != (run_dir / "factorial_report.md").read_bytes():
        raise ContractError("four-arm exports do not recompute")
    with sqlite3.connect((run_dir / "state.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        records = db.execute("SELECT case_id,arm,skill_hash,seed,episode_json,grade_json FROM episodes WHERE phase='lora_holdout'").fetchall()
    state = sorted([{"case_id": row["case_id"], "arm": row["arm"], "skill_hash": row["skill_hash"], "seed": row["seed"], "episode": json.loads(row["episode_json"]), "grade": json.loads(row["grade_json"])} for row in records], key=lambda row: (row["case_id"], row["arm"]))
    if len(state) != len(rows) or any(any(a[key] != b[key] for key in ("case_id", "arm", "skill_hash", "seed", "episode", "grade")) for a, b in zip(rows, state)):
        raise ContractError("four-arm state mismatch")
    if dataset_root is not None:
        dataset = load_dataset(dataset_root, include_holdout_gold=True)
        if file_sha(dataset.root / "dataset.json") != manifest["bound"]["dataset_sha"]:
            raise ContractError("four-arm dataset hash mismatch")
        by_id = {case["case_id"]: case for case in dataset.cases_for("holdout")}
        for row in rows:
            if grade(by_id[row["case_id"]], dataset.gold[row["case_id"]], row["episode"]) != row["grade"]:
                raise ContractError(f"four-arm grade mismatch: {row['case_id']} {row['arm']}")
    return metrics
