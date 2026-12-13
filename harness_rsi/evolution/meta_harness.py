"""Meta-Harness strategy (stanford-iris-lab/meta-harness): filesystem trace diagnosis & branching."""

from __future__ import annotations

import json
from typing import Any

from harness_rsi.evolution.base import (
    CandidateRecord,
    EvolutionContext,
    EvolutionStrategy,
    summarize_prior_attempts,
)
from harness_rsi.models import ExecutionTrace, HarnessPatch, HarnessTree


class MetaHarnessStrategy(EvolutionStrategy):
    """Proposer explores TraceFilesystem (list, grep, read_trace) to diagnose raw execution failures."""

    name = "meta_harness"

    def _select_parent(self, archive: list[CandidateRecord]) -> CandidateRecord:
        accepted = [r for r in archive if r.accepted]
        pool = accepted or archive
        return max(
            pool,
            key=lambda r: (
                r.metrics.pass_rate,
                -r.metrics.p0_errors,
                -r.metrics.avg_tokens,
                r.round_number,
            ),
        )

    def propose_candidates(
        self,
        round_number: int,
        archive: list[CandidateRecord],
        harnesses: dict[str, HarnessTree],
        feedback_traces: dict[str, list[ExecutionTrace]],
        ctx: EvolutionContext,
    ) -> list[tuple[str, HarnessTree, HarnessPatch]]:
        parent_rec = self._select_parent(archive)
        parent_id = parent_rec.candidate_id
        parent_harness = harnesses[parent_id]

        # Stanford Meta-Harness style selective filesystem inspection
        fs_candidates = ctx.trace_fs.list_candidates()
        grep_hits = ctx.trace_fs.grep_traces(
            r"wrong_count|wrong_bucket|invalid_evidence|Guardrail Rejection|error",
            candidate_id=parent_id,
            limit=12,
        )
        inspected_refs: list[str] = []
        raw_diagnostics: list[dict[str, Any]] = []
        failure_codes: set[str] = set()

        for hit in grep_hits[:6]:
            cid = str(hit["case_id"])
            trace_data = ctx.trace_fs.read_trace(parent_id, cid)
            inspected_refs.append(hit["trace_ref"])
            codes = (trace_data.get("grade") or {}).get("failure_codes", [])
            failure_codes.update(codes)
            raw_diagnostics.append(
                {
                    "case_id": cid,
                    "task_type": trace_data.get("task_type"),
                    "failure_codes": codes,
                    "steps": trace_data.get("steps", []),
                    "answer": trace_data.get("answer"),
                }
            )

        # Fallback to feedback_traces if grep matches none (e.g., already clean parent)
        if not raw_diagnostics:
            for trace in feedback_traces.get(parent_id, []):
                if trace.grade and not trace.grade.get("passed"):
                    inspected_refs.append(f"{parent_id}:{trace.case_id}")
                    codes = trace.grade.get("failure_codes", [])
                    failure_codes.update(codes)
                    raw_diagnostics.append(
                        {
                            "case_id": trace.case_id,
                            "task_type": trace.task_type,
                            "failure_codes": codes,
                            "steps": trace.steps,
                            "answer": trace.answer,
                        }
                    )

        proposals: list[tuple[str, HarnessTree, HarnessPatch]] = []
        schema = HarnessPatch.model_json_schema()
        system_prompt = (
            "You are a Meta-Harness optimizer. Inspect the archived candidates, prior_attempts, and raw execution traces "
            "and emit a JSON HarnessPatch improving prompts, tool_guidance, sop_skill, or guardrails. "
            "Include a falsifiable manifesto (failure_evidence, root_cause, target_components, expected_fixes, "
            "at_risk_regressions). Never include case IDs (like SYN-*) or memorized answer numbers in skills or prompts."
        )
        prior_attempts = summarize_prior_attempts(archive)
        for idx in range(ctx.candidates_per_round):
            user_msg = json.dumps(
                {
                    "round": round_number,
                    "candidate_index": idx,
                    "parent_id": parent_id,
                    "archive_summary": fs_candidates[-6:],
                    "prior_attempts": prior_attempts,
                    "current_harness": parent_harness.canonical_dict(),
                    "raw_trace_diagnostics": raw_diagnostics,
                    "reviewed_feedback": ctx.reviewed_feedback[:4],
                },
                ensure_ascii=False,
            )[:24000]
            reply = ctx.provider.complete(
                "meta_proposer",
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_msg}],
                schema,
                {
                    "harness": parent_harness,
                    "round_number": round_number,
                    "candidate_index": idx,
                    "inspected_traces": inspected_refs,
                    "failure_codes": sorted(failure_codes),
                    "seed": 1000 + 17 * round_number + idx,
                    "timeout": 90,
                },
            )
            patch = HarnessPatch.model_validate(reply.payload)
            if not patch.inspected_traces:
                patch.inspected_traces = inspected_refs
            candidate_harness = parent_harness.apply_patch(patch)
            proposals.append((parent_id, candidate_harness, patch))
        return proposals
