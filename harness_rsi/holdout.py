"""Paired holdout A/B evaluation and independent tamper-verifiable verification."""

from __future__ import annotations

import csv
import io
import json
import random
from pathlib import Path
from typing import Any

from harness_rsi.gating import compute_objective_metrics
from harness_rsi.models import ExecutionTrace, HarnessTree
from harness_rsi.providers import LLMProvider
from harness_rsi.runtime import HarnessAgentRuntime
from medicalrsi.marketing.contracts import (
    ContractError,
    canonical_bytes,
    digest,
    file_sha,
    read_json,
    write_json,
)
from medicalrsi.marketing.dataset import Dataset, load_dataset
from medicalrsi.marketing.scoring import grade
from medicalrsi.marketing.tools import ToolRunner

CSV_FIELDS = [
    "case_id",
    "group_id",
    "task_type",
    "A_pass",
    "B_pass",
    "A_status",
    "B_status",
    "A_tokens",
    "B_tokens",
    "A_codes",
    "B_codes",
    "delta",
]


def _csv_bytes(pairs: list[dict[str, str]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(pairs)
    return stream.getvalue().encode("utf-8")


def _write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


def _build_pairs(
    traces: list[dict[str, Any]],
    cases_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in traces:
        grouped.setdefault(row["case_id"], {})[row["arm"]] = row
    pairs: list[dict[str, str]] = []
    for case_id, arms in sorted(grouped.items()):
        if set(arms) != {"A", "B"}:
            raise ContractError(f"incomplete holdout pair for {case_id}")
        a, b = arms["A"], arms["B"]
        case = cases_by_id[case_id]
        pairs.append(
            {
                "case_id": case_id,
                "group_id": case["group_id"],
                "task_type": case["task_type"],
                "A_pass": str(int(bool(a["grade"]["passed"]))),
                "B_pass": str(int(bool(b["grade"]["passed"]))),
                "A_status": a["trace"]["status"],
                "B_status": b["trace"]["status"],
                "A_tokens": str(a["trace"]["total_tokens"]),
                "B_tokens": str(b["trace"]["total_tokens"]),
                "A_codes": ";".join(a["grade"]["failure_codes"]),
                "B_codes": ";".join(b["grade"]["failure_codes"]),
                "delta": str(int(bool(b["grade"]["passed"])) - int(bool(a["grade"]["passed"]))),
            }
        )
    return pairs


def _compute_holdout_metrics(
    rows: list[dict[str, Any]],
    pairs: list[dict[str, str]],
    *,
    provider_name: str,
    bootstrap_samples: int = 200,
    bootstrap_seed: int = 20261208,
) -> dict[str, Any]:
    assigned = len(pairs)
    if assigned == 0 or len(rows) != assigned * 2:
        raise ContractError("holdout evaluation requires two arms per assigned case")

    arms_out: dict[str, Any] = {}
    for arm in ("A", "B"):
        arm_traces = [ExecutionTrace.model_validate(r["trace"]) for r in rows if r["arm"] == arm]
        obj = compute_objective_metrics(arm_traces)
        arms_out[arm] = {
            "assigned": assigned,
            "passed": obj.passed_cases,
            "pass_rate_percent": round(100.0 * obj.pass_rate, 4),
            "p0_errors": obj.p0_errors,
            "runtime_failures": obj.runtime_failures,
            "avg_tokens": obj.avg_tokens,
            "total_tokens": sum(t.total_tokens for t in arm_traces),
            "avg_tool_calls": obj.avg_tool_calls,
            "latency_p50_ms": obj.p50_latency_ms,
            "latency_p95_ms": obj.p95_latency_ms,
            "guardrail_interventions": obj.guardrail_interventions,
            "guardrail_recoveries": obj.guardrail_recoveries,
        }

    paired_counts = {
        "A_fail_B_pass": sum(r["A_pass"] == "0" and r["B_pass"] == "1" for r in pairs),
        "A_pass_B_fail": sum(r["A_pass"] == "1" and r["B_pass"] == "0" for r in pairs),
        "both_pass": sum(r["A_pass"] == "1" and r["B_pass"] == "1" for r in pairs),
        "both_fail": sum(r["A_pass"] == "0" and r["B_pass"] == "0" for r in pairs),
    }

    groups: dict[str, list[dict[str, str]]] = {}
    for pair in pairs:
        groups.setdefault(pair["group_id"], []).append(pair)
    rng = random.Random(bootstrap_seed)
    group_ids = sorted(groups)
    resampled: list[float] = []
    for _ in range(bootstrap_samples):
        picked = [item for gid in rng.choices(group_ids, k=len(group_ids)) for item in groups[gid]]
        resampled.append(100.0 * sum(int(r["delta"]) for r in picked) / len(picked))
    resampled.sort()
    ci = (
        [
            round(resampled[int(0.025 * (bootstrap_samples - 1))], 4),
            round(resampled[int(0.975 * (bootstrap_samples - 1))], 4),
        ]
        if bootstrap_samples and resampled
        else None
    )

    a_tok = arms_out["A"]["total_tokens"]
    b_tok = arms_out["B"]["total_tokens"]
    token_savings = round(100.0 * (a_tok - b_tok) / a_tok, 2) if a_tok > 0 else 0.0
    delta_pp = round(arms_out["B"]["pass_rate_percent"] - arms_out["A"]["pass_rate_percent"], 4)

    return {
        "experiment": "harness-ab",
        "provider": provider_name,
        "engineering_only": provider_name == "replay",
        "assigned_cases": assigned,
        "groups": len(groups),
        "arms": arms_out,
        "paired": paired_counts,
        "delta_percentage_points": delta_pp,
        "token_savings_percent": token_savings,
        "cluster_bootstrap_95_percent_pp": ci,
    }


def evaluate_holdout(
    *,
    baseline_harness: HarnessTree,
    candidate_harness: HarnessTree,
    dataset_root: str | Path,
    provider: LLMProvider,
    runtime: HarnessAgentRuntime,
    out_dir: str | Path,
    seed: int = 20261208,
    bootstrap_samples: int = 200,
    bootstrap_seed: int = 20261208,
) -> dict[str, Any]:
    """Open holdout gold answers exclusively for final paired A/B evaluation."""
    dataset: Dataset = load_dataset(dataset_root, include_holdout_gold=True)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = dataset.cases_for("holdout")
    cases_by_id = {c["case_id"]: c for c in cases}

    rows: list[dict[str, Any]] = []
    for case in cases:
        case_seed = int(digest({"case_id": case["case_id"], "seed": seed})[:8], 16)
        arms = ("A", "B") if case_seed % 2 else ("B", "A")
        for arm in arms:
            harness = baseline_harness if arm == "A" else candidate_harness
            trace = runtime.solve_case(
                case,
                harness,
                provider,
                ToolRunner(dataset, case),
                seed=case_seed,
                gold=dataset.gold[case["case_id"]],
            )
            rows.append(
                {
                    "case_id": case["case_id"],
                    "group_id": case["group_id"],
                    "task_type": case["task_type"],
                    "arm": arm,
                    "seed": case_seed,
                    "harness_hash": harness.content_hash(),
                    "trace": trace.model_dump(mode="json"),
                    "grade": trace.grade,
                }
            )

    rows.sort(key=lambda r: (r["case_id"], r["arm"]))
    pairs = _build_pairs(rows, cases_by_id)
    metrics = _compute_holdout_metrics(
        rows,
        pairs,
        provider_name=provider.name,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
    )

    case_results_bytes = b"".join(canonical_bytes(r) for r in rows)
    csv_bytes = _csv_bytes(pairs)
    _write_bytes(out / "case_results.jsonl", case_results_bytes)
    _write_bytes(out / "paired.csv", csv_bytes)
    write_json(out / "metrics.json", metrics)

    report_md = (
        f"# Harness RSI Paired Holdout Evaluation\n\n"
        f"- **Provider:** `{provider.name}` ({'deterministic replay' if provider.name == 'replay' else 'live LLM'})\n"
        f"- **Baseline (Arm A):** `{baseline_harness.content_hash()[:12]}` — {metrics['arms']['A']['passed']}/{metrics['assigned_cases']} ({metrics['arms']['A']['pass_rate_percent']}%), P0={metrics['arms']['A']['p0_errors']}, avg_tokens={metrics['arms']['A']['avg_tokens']}\n"
        f"- **Evolved Harness (Arm B):** `{candidate_harness.content_hash()[:12]}` — {metrics['arms']['B']['passed']}/{metrics['assigned_cases']} ({metrics['arms']['B']['pass_rate_percent']}%), P0={metrics['arms']['B']['p0_errors']}, avg_tokens={metrics['arms']['B']['avg_tokens']}\n"
        f"- **Paired Delta:** {metrics['delta_percentage_points']:+} pp (95% cluster bootstrap CI: {metrics['cluster_bootstrap_95_percent_pp']})\n"
        f"- **Token Savings:** {metrics['token_savings_percent']}%\n"
        f"- **Guardrail Interventions (Arm B):** {metrics['arms']['B']['guardrail_interventions']} (recoveries: {metrics['arms']['B']['guardrail_recoveries']})\n"
    )
    _write_bytes(out / "report.md", report_md.encode("utf-8"))

    manifest = {
        "schema_version": 1,
        "experiment": "harness-ab",
        "provider": provider.name,
        "dataset_root": str(dataset.root),
        "dataset_manifest_sha": file_sha(dataset.root / "dataset.json"),
        "holdout_gold_sha": file_sha(dataset.root / "gold-holdout.jsonl"),
        "baseline_hash": baseline_harness.content_hash(),
        "candidate_hash": candidate_harness.content_hash(),
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
        "artifacts": {
            "case_results.jsonl": file_sha(out / "case_results.jsonl"),
            "paired.csv": file_sha(out / "paired.csv"),
            "metrics.json": file_sha(out / "metrics.json"),
            "report.md": file_sha(out / "report.md"),
        },
    }
    write_json(out / "manifest.json", manifest)
    return metrics


def verify_holdout_run(run_dir: str | Path, dataset_root: str | Path | None = None) -> dict[str, Any]:
    """Independently recompute grades, paired CSV, metrics, and verify SHA-256 integrity."""
    out = Path(run_dir).resolve()
    manifest = read_json(out / "manifest.json")
    if manifest.get("experiment") != "harness-ab":
        raise ContractError("unexpected holdout manifest experiment type")

    for rel, expected_sha in manifest["artifacts"].items():
        path = out / rel
        if not path.is_file() or file_sha(path) != expected_sha:
            raise ContractError(f"artifact tampered or missing: {rel}")

    ds_path = Path(dataset_root) if dataset_root else Path(manifest["dataset_root"])
    dataset = load_dataset(ds_path, include_holdout_gold=True)
    if file_sha(dataset.root / "gold-holdout.jsonl") != manifest["holdout_gold_sha"]:
        raise ContractError("holdout gold SHA mismatch")

    cases_by_id = {c["case_id"]: c for c in dataset.cases_for("holdout")}
    rows = [
        json.loads(line)
        for line in (out / "case_results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for row in rows:
        case = cases_by_id.get(row["case_id"])
        if case is None:
            raise ContractError(f"unknown holdout case_id: {row['case_id']}")
        recomputed = grade(
            case,
            dataset.gold[case["case_id"]],
            {
                "status": row["trace"]["status"],
                "answer": row["trace"]["answer"],
                "trace": row["trace"]["steps"],
            },
        )
        if recomputed != row["grade"]:
            raise ContractError(f"recomputed grade mismatch for {row['case_id']} arm {row['arm']}")

    pairs = _build_pairs(rows, cases_by_id)
    if _csv_bytes(pairs) != (out / "paired.csv").read_bytes():
        raise ContractError("paired.csv content mismatch")

    recomputed_metrics = _compute_holdout_metrics(
        rows,
        pairs,
        provider_name=manifest["provider"],
        bootstrap_samples=manifest["bootstrap_samples"],
        bootstrap_seed=manifest["bootstrap_seed"],
    )
    if recomputed_metrics != read_json(out / "metrics.json"):
        raise ContractError("metrics.json recomputation mismatch")
    return recomputed_metrics
