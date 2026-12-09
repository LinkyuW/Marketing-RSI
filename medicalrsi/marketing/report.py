"""Export and independently recompute paired marketing results."""

from __future__ import annotations

import csv
import io
import json
import random
import sqlite3
from pathlib import Path
from typing import Any

from medicalrsi.marketing.contracts import ContractError, canonical_bytes, digest, file_sha, read_json, write_json
from medicalrsi.marketing.dataset import Dataset, load_dataset
from medicalrsi.marketing.scoring import grade
from medicalrsi.marketing.store import RunStore


def _jsonl(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(canonical_bytes(row) for row in rows)


def _write_bytes(path: Path, content: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


def _case_rows(store: RunStore, dataset: Dataset) -> list[dict[str, Any]]:
    cases = {case["case_id"]: case for case in dataset.cases_for("holdout")}
    result = []
    for row in store.episodes("holdout"):
        case = cases[row["case_id"]]
        result.append({
            "case_id": row["case_id"], "group_id": case["group_id"], "task_type": case["task_type"],
            "arm": row["arm"], "skill_hash": row["skill_hash"], "seed": row["seed"],
            "episode": row["episode"], "grade": row["grade"],
        })
    return sorted(result, key=lambda row: (row["case_id"], row["arm"]))


def _paired(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["case_id"], {})[row["arm"]] = row
    pairs: list[dict[str, str]] = []
    for case_id, arms in sorted(grouped.items()):
        if set(arms) != {"A", "B"}:
            raise ContractError(f"incomplete holdout pair: {case_id}")
        a, b = arms["A"], arms["B"]
        if (a["group_id"], a["task_type"], a["seed"]) != (b["group_id"], b["task_type"], b["seed"]):
            raise ContractError(f"pair scope mismatch: {case_id}")
        pairs.append({
            "case_id": case_id, "group_id": a["group_id"], "task_type": a["task_type"],
            "A_pass": str(int(a["grade"]["passed"])), "B_pass": str(int(b["grade"]["passed"])),
            "A_status": a["episode"]["status"], "B_status": b["episode"]["status"],
            "A_codes": ";".join(a["grade"]["failure_codes"]), "B_codes": ";".join(b["grade"]["failure_codes"]),
            "delta": str(int(b["grade"]["passed"]) - int(a["grade"]["passed"])),
        })
    return pairs


CSV_FIELDS = ["case_id", "group_id", "task_type", "A_pass", "B_pass", "A_status", "B_status", "A_codes", "B_codes", "delta"]


def _csv_bytes(pairs: list[dict[str, str]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(pairs)
    return stream.getvalue().encode("utf-8")


def _percentile(values: list[int], quantile: float) -> int | None:
    if not values:
        return None
    values = sorted(values)
    index = round((len(values) - 1) * quantile)
    return values[index]


def _metrics(rows: list[dict[str, Any]], pairs: list[dict[str, str]], manifest: dict[str, Any]) -> dict[str, Any]:
    assigned = len(pairs)
    if assigned == 0 or len(rows) != assigned * 2:
        raise ContractError("holdout must contain two arms per assigned case")
    arms: dict[str, Any] = {}
    for arm in ("A", "B"):
        selected = [row for row in rows if row["arm"] == arm]
        latency = [row["episode"]["elapsed_ms"] for row in selected]
        arms[arm] = {
            "assigned": assigned,
            "passed": sum(bool(row["grade"]["passed"]) for row in selected),
            "evidence_errors": sum(bool(set(row["grade"]["failure_codes"]) & {"invalid_evidence", "unsupported_structured_claim"}) for row in selected),
            "runtime_failures": sum(row["episode"]["status"] in {"timeout", "backend_error", "invalid_output"} for row in selected),
            "model_calls": sum(row["episode"]["model_calls"] for row in selected),
            "tool_calls": sum(row["episode"]["tool_calls"] for row in selected),
            "latency_p50_ms": _percentile(latency, 0.5), "latency_p95_ms": _percentile(latency, 0.95),
        }
        arms[arm]["pass_rate_percent"] = round(100 * arms[arm]["passed"] / assigned, 4)
    outcomes = {
        "A_fail_B_pass": sum(row["A_pass"] == "0" and row["B_pass"] == "1" for row in pairs),
        "A_pass_B_fail": sum(row["A_pass"] == "1" and row["B_pass"] == "0" for row in pairs),
        "both_pass": sum(row["A_pass"] == "1" and row["B_pass"] == "1" for row in pairs),
        "both_fail": sum(row["A_pass"] == "0" and row["B_pass"] == "0" for row in pairs),
    }
    groups: dict[str, list[dict[str, str]]] = {}
    for row in pairs:
        groups.setdefault(row["group_id"], []).append(row)
    samples = manifest["inputs"]["config"]["evaluation"]["bootstrap_samples"]
    rng = random.Random(manifest["inputs"]["config"]["evaluation"]["bootstrap_seed"])
    group_ids = sorted(groups)
    resampled: list[float] = []
    for _ in range(samples):
        selected = [item for group_id in rng.choices(group_ids, k=len(group_ids)) for item in groups[group_id]]
        resampled.append(100 * sum(int(row["delta"]) for row in selected) / len(selected))
    resampled.sort()
    interval = [round(resampled[int(0.025 * (samples - 1))], 4), round(resampled[int(0.975 * (samples - 1))], 4)] if samples else None
    return {
        "experiment": "skill-ab", "backend": manifest["backend"], "engineering_only": manifest["backend"] == "replay",
        "assigned_cases": assigned, "groups": len(groups), "arms": arms, "paired": outcomes,
        "delta_percentage_points": round(100 * (arms["B"]["passed"] - arms["A"]["passed"]) / assigned, 4),
        "cluster_bootstrap_95_percent_pp": interval,
        "by_task": {task: {"cases": sum(row["task_type"] == task for row in pairs), "A_pass": sum(row["task_type"] == task and row["A_pass"] == "1" for row in pairs), "B_pass": sum(row["task_type"] == task and row["B_pass"] == "1" for row in pairs)} for task in ("trend", "version", "claim")},
    }


def _markdown(metrics: dict[str, Any], manifest: dict[str, Any]) -> str:
    a, b = metrics["arms"]["A"], metrics["arms"]["B"]
    label = "Engineering replay only; no model-quality claim." if metrics["engineering_only"] else "Local model evaluation on the frozen dataset."
    return (
        "# MarketingRSI paired evaluation\n\n"
        f"{label}\n\n"
        f"Run fingerprint: `{manifest['base_fp']}`. Groups: {metrics['groups']}; cases per arm: {metrics['assigned_cases']}.\n\n"
        "| Arm | Passed / assigned | Pass rate | Evidence errors | Runtime failures | Model calls | p95 latency (ms) |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        f"| A: human SOP | {a['passed']}/{a['assigned']} | {a['pass_rate_percent']}% | {a['evidence_errors']} | {a['runtime_failures']} | {a['model_calls']} | {a['latency_p95_ms']} |\n"
        f"| B: frozen skill | {b['passed']}/{b['assigned']} | {b['pass_rate_percent']}% | {b['evidence_errors']} | {b['runtime_failures']} | {b['model_calls']} | {b['latency_p95_ms']} |\n\n"
        f"Paired change: {metrics['delta_percentage_points']} percentage points; exploratory group-bootstrap 95% interval: {metrics['cluster_bootstrap_95_percent_pp']}.\n\n"
        f"A failed/B passed: {metrics['paired']['A_fail_B_pass']}; A passed/B failed: {metrics['paired']['A_pass_B_fail']}; both passed: {metrics['paired']['both_pass']}; both failed: {metrics['paired']['both_fail']}.\n\n"
        "The case-level JSONL and paired CSV contain the complete denominator. Synthetic results do not establish real-business effectiveness.\n"
    )


def export_run(store: RunStore, dataset: Dataset) -> dict[str, Any]:
    """Derive all user-facing evidence from terminal holdout episodes."""
    assert store.manifest is not None
    rows = _case_rows(store, dataset)
    pairs = _paired(rows)
    if len(pairs) != len(dataset.cases_for("holdout")):
        raise ContractError("incomplete holdout allocation")
    metrics = _metrics(rows, pairs, store.manifest)
    _write_bytes(store.run_dir / "case_results.jsonl", _jsonl(rows))
    _write_bytes(store.run_dir / "paired.csv", _csv_bytes(pairs))
    write_json(store.run_dir / "metrics.json", metrics)
    _write_bytes(store.run_dir / "report.md", _markdown(metrics, store.manifest).encode("utf-8"))
    return metrics


def verify_run(run_dir: Path, expected_backend: str, dataset_root: Path | None = None) -> dict[str, Any]:
    """Recompute metrics and compare exports with the immutable state database."""
    manifest = read_json(run_dir / "manifest.json")
    if manifest.get("backend") != expected_backend or manifest.get("stage") != "evaluated":
        raise ContractError("backend or run stage mismatch")
    if digest(manifest["inputs"]) != manifest["base_fp"]:
        raise ContractError("run input fingerprint mismatch")
    reviewed_sha = manifest["inputs"].get("reviewed_feedback_sha")
    if reviewed_sha is not None and (not (run_dir / "reviewed_feedback.jsonl").is_file() or file_sha(run_dir / "reviewed_feedback.jsonl") != reviewed_sha):
        raise ContractError("reviewed feedback snapshot changed")
    frozen = read_json(run_dir / "frozen_skill.json")
    if digest(frozen["skill"]) != frozen["skill_hash"] or frozen["skill_hash"] != manifest.get("frozen_skill_hash"):
        raise ContractError("frozen skill mismatch")
    expected_plan = digest({"base_fp": manifest["base_fp"], "frozen_skill_hash": frozen["skill_hash"], "holdout_gold_sha": manifest["holdout_gold_actual_sha"], "order": manifest["eval_order"]})
    if expected_plan != manifest.get("eval_plan_fp"):
        raise ContractError("evaluation plan fingerprint mismatch")
    try:
        rows = [json.loads(line) for line in (run_dir / "case_results.jsonl").read_text(encoding="utf-8").splitlines() if line]
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"invalid case_results: {exc}") from exc
    if not rows or len({(row["case_id"], row["arm"]) for row in rows}) != len(rows):
        raise ContractError("empty or duplicate case results")
    rows.sort(key=lambda row: (row["case_id"], row["arm"]))
    pairs = _paired(rows)
    if len(pairs) != manifest.get("eval_assigned_cases") or sorted((row["case_id"], row["arm"], row["seed"]) for row in rows) != sorted((row["case_id"], row["arm"], row["seed"]) for row in manifest["eval_order"]):
        raise ContractError("case results do not match the frozen allocation")
    if manifest["inputs"]["dataset_manifest_sha"] != manifest.get("evaluated_dataset_sha"):
        raise ContractError("evaluated dataset identity mismatch")
    metrics = _metrics(rows, pairs, manifest)
    if metrics != read_json(run_dir / "metrics.json"):
        raise ContractError("metrics do not match case results")
    if (run_dir / "paired.csv").read_bytes() != _csv_bytes(pairs):
        raise ContractError("paired CSV does not match case results")
    if (run_dir / "report.md").read_bytes() != _markdown(metrics, manifest).encode("utf-8"):
        raise ContractError("report does not match metrics")
    with sqlite3.connect((run_dir / "state.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        db_rows = db.execute("SELECT case_id,arm,skill_hash,seed,episode_json,grade_json FROM episodes WHERE phase='holdout'").fetchall()
    from_state = sorted([{"case_id": row["case_id"], "arm": row["arm"], "skill_hash": row["skill_hash"], "seed": row["seed"], "episode": json.loads(row["episode_json"]), "grade": json.loads(row["grade_json"])} for row in db_rows], key=lambda row: (row["case_id"], row["arm"]))
    if len(from_state) != len(rows) or any(any(exported[key] != stored[key] for key in ("case_id", "arm", "skill_hash", "seed", "episode", "grade")) for exported, stored in zip(rows, from_state)):
        raise ContractError("case results do not match state database")
    if dataset_root is not None:
        dataset = load_dataset(dataset_root, include_holdout_gold=True)
        by_id = {case["case_id"]: case for case in dataset.cases_for("holdout")}
        if len(pairs) != len(by_id):
            raise ContractError("holdout count does not match dataset")
        for row in rows:
            if grade(by_id[row["case_id"]], dataset.gold[row["case_id"]], row["episode"]) != row["grade"]:
                raise ContractError(f"grade mismatch: {row['case_id']} {row['arm']}")
    return metrics
