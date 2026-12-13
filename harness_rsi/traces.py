"""Filesystem-backed Trace Archive (Meta-Harness style) and Failure Miner (Auto-Harness style)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from harness_rsi.models import ExecutionTrace, GateReport, HarnessTree, ObjectiveMetrics
from medicalrsi.marketing.contracts import (
    ContractError,
    canonical_bytes,
    read_json,
    write_json,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(b"".join(canonical_bytes(row) for row in rows))
    tmp.replace(path)


class TraceFilesystem:
    """Materializes candidate trees, raw execution traces, and diffs for proposer inspection.

    Strictly enforces holdout isolation: holdout traces or gold labels can never be written
    to the proposer-accessible filesystem.
    """

    def __init__(self, root_dir: str | Path, *, holdout_case_ids: set[str] | None = None) -> None:
        self.root = Path(root_dir).resolve()
        self.candidates_dir = self.root / "candidates"
        self.candidates_dir.mkdir(parents=True, exist_ok=True)
        self.holdout_case_ids = set(holdout_case_ids or set())
        self._manifest_path = self.root / "candidates_index.json"
        if not self._manifest_path.is_file():
            write_json(self._manifest_path, {"candidates": []})

    def _validate_candidate_id(self, candidate_id: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", candidate_id):
            raise ContractError(f"invalid candidate_id: {candidate_id}")
        return candidate_id

    def record_candidate(
        self,
        *,
        candidate_id: str,
        parent_id: str | None,
        harness: HarnessTree,
        metrics: ObjectiveMetrics,
        traces: list[ExecutionTrace],
        phase: str,
        accepted: bool,
        strategy: str,
        round_number: int,
        gate_report: GateReport | None = None,
        parent_harness: HarnessTree | None = None,
    ) -> Path:
        """Persist a candidate snapshot and its raw non-holdout traces."""
        if phase == "holdout":
            raise ContractError("holdout isolation violation: cannot record holdout traces into TraceFilesystem")
        leaked = [t.case_id for t in traces if t.case_id in self.holdout_case_ids]
        if leaked:
            raise ContractError(f"holdout isolation violation: refused holdout case_ids {leaked[:3]}")
        self._validate_candidate_id(candidate_id)

        cdir = self.candidates_dir / candidate_id
        harness.write_to_dir(cdir / "harness")
        write_json(cdir / "metrics.json", metrics.model_dump(mode="json"))
        if gate_report is not None:
            write_json(cdir / "gate_report.json", gate_report.model_dump(mode="json"))
        diffs = harness.diff_from(parent_harness) if parent_harness is not None else {}
        write_json(
            cdir / "diff_from_parent.json",
            {
                "parent_id": parent_id,
                "changed_components": harness.changed_components(parent_harness) if parent_harness else [],
                "diffs": diffs,
            },
        )
        traces_dir = cdir / "traces"
        traces_dir.mkdir(parents=True, exist_ok=True)
        failure_codes: list[str] = []
        for trace in traces:
            payload = trace.model_dump(mode="json")
            write_json(traces_dir / f"{trace.case_id}.json", payload)
            if trace.grade and not trace.grade.get("passed"):
                failure_codes.extend(trace.grade.get("failure_codes", []))
            elif trace.status != "complete":
                failure_codes.append(trace.status)

        index_data = read_json(self._manifest_path)
        entries = [row for row in index_data["candidates"] if row["candidate_id"] != candidate_id]
        entries.append(
            {
                "candidate_id": candidate_id,
                "parent_id": parent_id,
                "harness_hash": harness.content_hash(),
                "strategy": strategy,
                "round": round_number,
                "phase": phase,
                "accepted": accepted,
                "pass_rate": metrics.pass_rate,
                "passed_cases": metrics.passed_cases,
                "total_cases": metrics.total_cases,
                "p0_errors": metrics.p0_errors,
                "avg_tokens": metrics.avg_tokens,
                "p95_latency_ms": metrics.p95_latency_ms,
                "failure_codes": sorted(set(failure_codes)),
                "changed_components": harness.changed_components(parent_harness) if parent_harness else [],
            }
        )
        write_json(self._manifest_path, {"candidates": entries})
        self._rebuild_indexes(entries)
        return cdir

    def _rebuild_indexes(self, entries: list[dict[str, Any]]) -> None:
        lines = [
            "# Trace Archive Index",
            "",
            "| Candidate | Parent | Strategy | Round | Pass | P0 | Avg Tokens | Accepted | Changed |",
            "|---|---|---|---:|---:|---:|---:|:---:|---|",
        ]
        failure_index: dict[str, list[str]] = {}
        for row in entries:
            pass_str = f"{row['passed_cases']}/{row['total_cases']} ({row['pass_rate'] * 100:.1f}%)"
            changed = ", ".join(row["changed_components"]) or "-"
            lines.append(
                f"| `{row['candidate_id']}` | `{row['parent_id'] or '-'}` | {row['strategy']} | "
                f"{row['round']} | {pass_str} | {row['p0_errors']} | {row['avg_tokens']:.0f} | "
                f"{'YES' if row['accepted'] else 'NO'} | {changed} |"
            )
            for code in row["failure_codes"]:
                failure_index.setdefault(code, []).append(row["candidate_id"])
        (self.root / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        write_json(self.root / "failure_index.json", failure_index)

        accepted = [r for r in entries if r["accepted"] and r["total_cases"] > 0]
        best = (
            max(accepted, key=lambda r: (r["pass_rate"], -r["p0_errors"], -r["avg_tokens"]))
            if accepted
            else (entries[-1] if entries else None)
        )
        overview_lines = [
            "# Analysis Overview (Experience Observability Digest)",
            "",
            f"- **Total Candidates:** {len(entries)} (Accepted: {sum(1 for r in entries if r['accepted'])})",
        ]
        if best is not None:
            overview_lines.append(
                f"- **Best Incumbent:** `{best['candidate_id']}` (`{best['harness_hash'][:12]}`) — "
                f"pass={best['passed_cases']}/{best['total_cases']} ({best['pass_rate'] * 100:.1f}%), "
                f"P0={best['p0_errors']}, avg_tokens={best['avg_tokens']:.1f}"
            )
        overview_lines.extend(["", "## Failure Pattern Digest"])
        if failure_index:
            for code, cands in sorted(failure_index.items(), key=lambda item: (-len(item[1]), item[0])):
                overview_lines.append(f"- `{code}`: seen in {len(cands)} candidate(s) ({', '.join(cands[:5])})")
        else:
            overview_lines.append("- No failure codes observed across archived feedback traces.")
        (self.root / "analysis_overview.md").write_text("\n".join(overview_lines) + "\n", encoding="utf-8")

    def list_candidates(self) -> list[dict[str, Any]]:
        """Return summary records for all archived candidates."""
        return list(read_json(self._manifest_path)["candidates"])

    def read_harness_file(self, candidate_id: str, rel_path: str) -> str:
        """Read one component file from an archived candidate harness."""
        self._validate_candidate_id(candidate_id)
        base = (self.candidates_dir / candidate_id / "harness").resolve()
        target = (base / rel_path).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            raise ContractError(f"invalid harness file path: {candidate_id}/{rel_path}")
        return target.read_text(encoding="utf-8")

    def read_trace(self, candidate_id: str, case_id: str) -> dict[str, Any]:
        """Read the raw execution trace JSON for a candidate and case."""
        self._validate_candidate_id(candidate_id)
        if case_id in self.holdout_case_ids:
            raise ContractError("holdout trace access is forbidden")
        base = (self.candidates_dir / candidate_id / "traces").resolve()
        target = (base / f"{case_id}.json").resolve()
        if not target.is_relative_to(base) or not target.is_file():
            raise ContractError(f"trace not found: {candidate_id}/{case_id}")
        return read_json(target)

    def grep_traces(
        self, pattern: str, *, candidate_id: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Regex-search raw execution traces across candidates."""
        regex = re.compile(pattern)
        matches: list[dict[str, Any]] = []
        if candidate_id is not None:
            self._validate_candidate_id(candidate_id)
            dirs = [self.candidates_dir / candidate_id]
        else:
            dirs = sorted(p for p in self.candidates_dir.iterdir() if p.is_dir())
        for cdir in dirs:
            tdir = cdir / "traces"
            if not tdir.is_dir():
                continue
            for trace_path in sorted(tdir.glob("*.json")):
                text = trace_path.read_text(encoding="utf-8")
                if regex.search(text):
                    data = json.loads(text)
                    matches.append(
                        {
                            "candidate_id": cdir.name,
                            "case_id": data.get("case_id"),
                            "task_type": data.get("task_type"),
                            "status": data.get("status"),
                            "failure_codes": (data.get("grade") or {}).get("failure_codes", []),
                            "trace_ref": f"{cdir.name}:{trace_path.stem}",
                        }
                    )
                    if len(matches) >= limit:
                        return matches
        return matches

    def compare_candidates(self, c1: str, c2: str) -> dict[str, Any]:
        """Return metrics comparison and unified diffs between two archived candidates."""
        self._validate_candidate_id(c1)
        self._validate_candidate_id(c2)
        h1 = HarnessTree.from_files(self.candidates_dir / c1 / "harness")
        h2 = HarnessTree.from_files(self.candidates_dir / c2 / "harness")
        m1 = read_json(self.candidates_dir / c1 / "metrics.json")
        m2 = read_json(self.candidates_dir / c2 / "metrics.json")
        return {
            "left": c1,
            "right": c2,
            "left_metrics": m1,
            "right_metrics": m2,
            "pass_rate_delta": round(m2["pass_rate"] - m1["pass_rate"], 6),
            "avg_tokens_delta": round(m2["avg_tokens"] - m1["avg_tokens"], 2),
            "changed_components": h2.changed_components(h1),
            "diffs": h2.diff_from(h1),
        }


class FailureMiner:
    """Convert execution failures and human corrections into regression suite cases."""

    @staticmethod
    def mine_from_traces(
        traces: list[ExecutionTrace],
        *,
        holdout_case_ids: set[str] | None = None,
        origin: str = "execution_failure",
    ) -> list[dict[str, Any]]:
        holdout = set(holdout_case_ids or set())
        mined: list[dict[str, Any]] = []
        seen: set[str] = set()
        for trace in traces:
            if trace.case_id in holdout:
                raise ContractError(f"cannot mine regression cases from holdout: {trace.case_id}")
            failed = (trace.grade is not None and not trace.grade.get("passed")) or trace.status != "complete"
            if not failed or trace.case_id in seen:
                continue
            seen.add(trace.case_id)
            codes = list((trace.grade or {}).get("failure_codes", []))
            if trace.status != "complete" and trace.status not in codes:
                codes.append(trace.status)
            mined.append(
                {
                    "case_id": trace.case_id,
                    "task_type": trace.task_type,
                    "failure_codes": sorted(set(codes)),
                    "origin": origin,
                    "source_ref": trace.harness_hash[:12],
                }
            )
        return mined

    @staticmethod
    def mine_from_feedback(feedback_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Extract regression suite entries from approved human feedback records."""
        mined: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in feedback_items:
            target = item.get("review_target")
            if item.get("status") not in {"approved", None} and item.get("review_status") != "approved":
                continue
            if target not in {"harness", "skill"}:
                continue
            fid = str(item.get("id") or item.get("feedback_id") or "")
            if not fid or fid in seen:
                continue
            seen.add(fid)
            task_type = item.get("task_type") or "trend"
            mined.append(
                {
                    "case_id": f"FB-{fid[:12]}",
                    "task_type": task_type if task_type in {"trend", "version", "claim"} else "trend",
                    "failure_codes": ["reviewed_user_correction", str(item.get("category", "other"))],
                    "origin": "human_feedback",
                    "source_ref": fid,
                    "question": item.get("question", ""),
                    "correction": item.get("correction") or (item.get("expected") or {}).get("correction", ""),
                }
            )
        return mined
