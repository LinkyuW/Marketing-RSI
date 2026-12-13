"""Harness2 Propose-Probe-Compose & Experience Library R strategy (google-research/harness2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harness_rsi.evolution.base import (
    CandidateRecord,
    EvolutionContext,
    EvolutionStrategy,
    summarize_prior_attempts,
)
from harness_rsi.models import ExecutionTrace, HarnessPatch, HarnessTree
from medicalrsi.marketing.contracts import read_json, write_json
from medicalrsi.marketing.tools import ToolRunner


class Harness2PPCStrategy(EvolutionStrategy):
    """Dual-level recursion: Task-level Propose-Probe-Compose + persistent Experience Library R."""

    name = "harness2_ppc"

    @staticmethod
    def _behavioral_contrast_score(traces: list[ExecutionTrace]) -> dict[str, Any]:
        """Contrastive probe summary computed WITHOUT reading ground-truth gold labels."""
        total = max(1, len(traces))
        complete = sum(1 for t in traces if t.status == "complete")
        interventions = sum(len(t.guardrail_interventions) for t in traces)
        recoveries = sum(1 for t in traces for i in t.guardrail_interventions if i.recovered)
        avg_tokens = sum(t.total_tokens for t in traces) / total
        avg_tools = sum(t.tool_calls for t in traces) / total
        return {
            "total_probed": len(traces),
            "completion_rate": round(complete / total, 4),
            "guardrail_interventions": interventions,
            "guardrail_recoveries": recoveries,
            "avg_tokens": round(avg_tokens, 2),
            "avg_tool_calls": round(avg_tools, 2),
        }

    def propose_candidates(
        self,
        round_number: int,
        archive: list[CandidateRecord],
        harnesses: dict[str, HarnessTree],
        feedback_traces: dict[str, list[ExecutionTrace]],
        ctx: EvolutionContext,
    ) -> list[tuple[str, HarnessTree, HarnessPatch]]:
        parent_rec = max(
            [r for r in archive if r.accepted] or archive,
            key=lambda r: (r.metrics.pass_rate, -r.metrics.p0_errors, -r.metrics.avg_tokens),
        )
        parent_id = parent_rec.candidate_id
        parent_harness = harnesses[parent_id]

        # Select probe minibatch (failing feedback cases + 1 representative per task_type, never holdout)
        fb_cases = ctx.dataset.cases_for("feedback")
        failing_ids = {
            t.case_id for t in feedback_traces.get(parent_id, []) if t.grade and not t.grade.get("passed")
        }
        probe_cases = [c for c in fb_cases if c["case_id"] in failing_ids]
        for task_type in ("trend", "version", "claim"):
            extra = next((c for c in fb_cases if c["task_type"] == task_type and c not in probe_cases), None)
            if extra is not None:
                probe_cases.append(extra)
        probe_cases = probe_cases[:6]
        inspected_refs = [f"{parent_id}:{c['case_id']}" for c in probe_cases]
        prior_attempts = summarize_prior_attempts(archive)

        schema = HarnessPatch.model_json_schema()
        branches: list[tuple[str, HarnessTree, HarnessPatch, dict[str, Any]]] = []

        # Step 1 & 2: Propose general + domain branches, then Probe each on minibatch without gold labels
        for b_idx, focus in enumerate(("general", "domain")):
            reply = ctx.provider.complete(
                "harness2_proposer",
                [
                    {
                        "role": "system",
                        "content": (
                            f"You are a Harness2 {focus} branch proposer. Return a HarnessPatch JSON with a falsifiable manifesto targeting "
                            + ("sop_skill and solver_prompt." if focus == "general" else "guardrails and tool_guidance.")
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "round": round_number,
                                "branch_focus": focus,
                                "prior_attempts": prior_attempts,
                                "current_harness": parent_harness.canonical_dict(),
                                "probe_case_ids": [c["case_id"] for c in probe_cases],
                                "reviewed_feedback": ctx.reviewed_feedback[:4],
                            },
                            ensure_ascii=False,
                        )[:20000],
                    },
                ],
                schema,
                {
                    "harness": parent_harness,
                    "round_number": round_number,
                    "candidate_index": 0,
                    "branch_focus": focus,
                    "inspected_traces": inspected_refs,
                    "seed": 3000 + 23 * round_number + b_idx,
                    "timeout": 90,
                },
            )
            patch = HarnessPatch.model_validate(reply.payload)
            branch_tree = parent_harness.apply_patch(patch)
            probe_traces = [
                ctx.runtime.solve_case(
                    c,
                    branch_tree,
                    ctx.provider,
                    ToolRunner(ctx.dataset, c),
                    seed=ctx.validation_seed,
                    gold=None,  # Contrastive probing runs WITHOUT ground-truth labels
                )
                for c in probe_cases
            ]
            contrast = self._behavioral_contrast_score(probe_traces)
            branches.append((focus, branch_tree, patch, contrast))

        # Step 3: Compose merged candidate + synthesize ExperienceEntry items for Experience Library R
        comp_reply = ctx.provider.complete(
            "harness2_composer",
            [
                {
                    "role": "system",
                    "content": (
                        "You are a Harness2 Composer. Merge the strongest general & domain edits from probed "
                        "branches based on behavioral contrasts, emit a falsifiable manifesto, and synthesize ExperienceEntry lessons for Library R."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "round": round_number,
                            "prior_attempts": prior_attempts,
                            "parent_harness": parent_harness.canonical_dict(),
                            "branches": [
                                {
                                    "focus": focus,
                                    "patch": p.model_dump(mode="json"),
                                    "behavioral_contrast": c,
                                }
                                for focus, _, p, c in branches
                            ],
                        },
                        ensure_ascii=False,
                    )[:24000],
                },
            ],
            schema,
            {
                "harness": parent_harness,
                "round_number": round_number,
                "candidate_index": 0,
                "target_version": f"v{round_number}",
                "inspected_traces": inspected_refs,
                "seed": 3100 + round_number,
                "timeout": 90,
            },
        )
        composed_patch = HarnessPatch.model_validate(comp_reply.payload)
        if not composed_patch.inspected_traces:
            composed_patch.inspected_traces = inspected_refs
        composed_tree = parent_harness.apply_patch(composed_patch)

        proposals: list[tuple[str, HarnessTree, HarnessPatch]] = [
            (parent_id, composed_tree, composed_patch),
        ]
        # Also return individual probed branches if candidate budget allows
        for _, b_tree, b_patch, _ in branches:
            if len(proposals) >= ctx.candidates_per_round:
                break
            if b_tree.content_hash() != composed_tree.content_hash():
                proposals.append((parent_id, b_tree, b_patch))
        return proposals[: ctx.candidates_per_round]

    def select_winner(
        self,
        accepted_candidates: list[tuple[CandidateRecord, HarnessTree]],
        archive: list[CandidateRecord],
    ) -> tuple[CandidateRecord, HarnessTree] | None:
        if not accepted_candidates:
            return None
        accepted_candidates.sort(
            key=lambda item: (
                -item[0].metrics.pass_rate,
                item[0].metrics.p0_errors,
                -len(item[1].experience_memory),
                -len(item[0].changed_components),
                item[0].metrics.avg_tokens,
                item[0].candidate_id,
            )
        )
        return accepted_candidates[0]

    def on_candidate_accepted(
        self,
        record: CandidateRecord,
        harness: HarnessTree,
        ctx: EvolutionContext,
    ) -> None:
        """Persist adopted harness and EXPERIENCE.md into Harness2 Experience Library R."""
        lib_dir = Path(ctx.workspace_dir) / "experience_library" / "marketing_voc"
        entry_dir = lib_dir / "harnesses" / record.candidate_id
        harness.write_to_dir(entry_dir / "harness")
        write_json(
            entry_dir / "meta.json",
            {
                "version": record.version,
                "candidate_id": record.candidate_id,
                "pass_rate": record.metrics.pass_rate,
                "experience_count": len(harness.experience_memory),
            },
        )
        exp_lines = [
            f"# Experience Record: {record.candidate_id} ({record.version})",
            "",
            f"- **Parent:** `{record.parent_id}`",
            f"- **Harness Hash:** `{record.harness_hash}`",
            f"- **Validation Pass Rate:** {record.metrics.passed_cases}/{record.metrics.total_cases} ({record.metrics.pass_rate * 100:.1f}%)",
            f"- **Rationale:** {record.rationale}",
            "",
            "## Adopted Lessons",
        ]
        for entry in harness.experience_memory:
            exp_lines.append(
                f"- `{entry.entry_id}` [{entry.task_type}] Cue: {entry.cue} -> {entry.lesson} (evidence: `{entry.evidence_trace_id}`)"
            )
        (entry_dir / "EXPERIENCE.md").write_text("\n".join(exp_lines) + "\n", encoding="utf-8")

        entries_root = lib_dir / "harnesses"
        idx_lines = ["# Experience Library R Index", "", "| Version | Candidate | Pass Rate | Entries |", "|---|---|---:|---:|"]
        for d in sorted(p for p in entries_root.iterdir() if p.is_dir()):
            meta_path = d / "meta.json"
            if meta_path.is_file():
                meta = read_json(meta_path)
                ver = meta.get("version", record.version)
                pr = float(meta.get("pass_rate", record.metrics.pass_rate)) * 100.0
                cnt = int(meta.get("experience_count", len(harness.experience_memory)))
            else:
                ver = record.version
                pr = record.metrics.pass_rate * 100.0
                cnt = len(harness.experience_memory)
            idx_lines.append(f"| `{ver}` | `{d.name}` | {pr:.1f}% | {cnt} |")
        (lib_dir / "INDEX.md").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")
