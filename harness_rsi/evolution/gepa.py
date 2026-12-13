"""GEPA Pareto strategy (Human-Agent-Society/reef): reflective multi-objective optimization."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from harness_rsi.evolution.base import (
    CandidateRecord,
    EvolutionContext,
    EvolutionStrategy,
    summarize_prior_attempts,
)
from harness_rsi.models import ExecutionTrace, HarnessPatch, HarnessTree


def compute_pareto_frontier(archive: list[CandidateRecord]) -> list[CandidateRecord]:
    """Return non-dominated accepted candidates over (pass_rate, -p0, -avg_tokens, -p95_ms)."""
    pool = [r for r in archive if r.accepted and r.metrics.total_cases > 0]
    frontier: list[CandidateRecord] = []
    for cand in pool:
        if not any(
            other.candidate_id != cand.candidate_id and other.metrics.dominates(cand.metrics)
            for other in pool
        ):
            frontier.append(cand)
    frontier.sort(key=lambda r: (-r.metrics.pass_rate, r.metrics.avg_tokens, r.metrics.p95_latency_ms, r.candidate_id))
    return frontier


class GEPAParetoStrategy(EvolutionStrategy):
    """Pareto-frontier sampling + reflective prompt/context compaction + guardrail synthesis."""

    name = "gepa_pareto"

    def _cluster_failures(self, traces: list[ExecutionTrace]) -> dict[str, Any]:
        counts: Counter[str] = Counter()
        examples: list[dict[str, Any]] = []
        for t in traces:
            if t.grade and not t.grade.get("passed"):
                codes = t.grade.get("failure_codes", [])
                counts.update(codes)
                if len(examples) < 5:
                    examples.append(
                        {
                            "case_id": t.case_id,
                            "task_type": t.task_type,
                            "failure_codes": codes,
                            "total_tokens": t.total_tokens,
                        }
                    )
        return {"failure_counts": dict(counts), "examples": examples}

    def propose_candidates(
        self,
        round_number: int,
        archive: list[CandidateRecord],
        harnesses: dict[str, HarnessTree],
        feedback_traces: dict[str, list[ExecutionTrace]],
        ctx: EvolutionContext,
    ) -> list[tuple[str, HarnessTree, HarnessPatch]]:
        frontier = compute_pareto_frontier(archive) or [archive[-1]]
        schema = HarnessPatch.model_json_schema()
        system_prompt = (
            "You are a GEPA reflective harness optimizer. Improve both task accuracy and token/latency "
            "efficiency across the Pareto frontier by mutating solver_prompt, context_policy, sop_skill, "
            "and guardrails while avoiding failed prior_attempts. Include a falsifiable manifesto. "
            "Never leak case identifiers or memorize numbers."
        )
        prior_attempts = summarize_prior_attempts(archive)
        proposals: list[tuple[str, HarnessTree, HarnessPatch]] = []
        for idx in range(ctx.candidates_per_round):
            parent_rec = frontier[idx % len(frontier)]
            parent_id = parent_rec.candidate_id
            parent_harness = harnesses[parent_id]
            fb_list = feedback_traces.get(parent_id, [])
            clusters = self._cluster_failures(fb_list)
            inspected_refs = [f"{parent_id}:{ex['case_id']}" for ex in clusters["examples"]]

            user_msg = json.dumps(
                {
                    "round": round_number,
                    "candidate_index": idx,
                    "parent_id": parent_id,
                    "pareto_frontier": [
                        {
                            "id": r.candidate_id,
                            "pass_rate": r.metrics.pass_rate,
                            "avg_tokens": r.metrics.avg_tokens,
                            "p95_ms": r.metrics.p95_latency_ms,
                        }
                        for r in frontier
                    ],
                    "prior_attempts": prior_attempts,
                    "failure_clusters": clusters,
                    "current_harness": parent_harness.canonical_dict(),
                    "reviewed_feedback": ctx.reviewed_feedback[:4],
                },
                ensure_ascii=False,
            )[:24000]

            reply = ctx.provider.complete(
                "gepa_reflector",
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_msg}],
                schema,
                {
                    "harness": parent_harness,
                    "round_number": round_number,
                    "candidate_index": idx,
                    "inspected_traces": inspected_refs,
                    "failure_codes": sorted(clusters["failure_counts"]),
                    "seed": 2000 + 19 * round_number + idx,
                    "timeout": 90,
                },
            )
            patch = HarnessPatch.model_validate(reply.payload)
            if not patch.inspected_traces:
                patch.inspected_traces = inspected_refs
            candidate_harness = parent_harness.apply_patch(patch)
            proposals.append((parent_id, candidate_harness, patch))
        return proposals

    def select_winner(
        self,
        accepted_candidates: list[tuple[CandidateRecord, HarnessTree]],
        archive: list[CandidateRecord],
    ) -> tuple[CandidateRecord, HarnessTree] | None:
        if not accepted_candidates:
            return None
        # Prefer highest pass_rate, then lowest avg_tokens (Pareto efficiency)
        accepted_candidates.sort(
            key=lambda item: (
                -item[0].metrics.pass_rate,
                item[0].metrics.p0_errors,
                item[0].metrics.avg_tokens,
                item[0].metrics.p95_latency_ms,
                item[0].candidate_id,
            )
        )
        return accepted_candidates[0]
