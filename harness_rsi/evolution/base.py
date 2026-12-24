"""A-Evolve style pluggable EvolutionStrategy protocol and EvolutionEngine orchestrator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from harness_rsi.gating import (
    HarnessGate,
    check_boundary_guard,
    compute_objective_metrics,
)
from harness_rsi.models import (
    DecisionManifesto,
    ExecutionTrace,
    GateReport,
    HarnessPatch,
    HarnessTree,
    ObjectiveMetrics,
    utc_now_iso,
)
from harness_rsi.providers import LLMProvider
from harness_rsi.runtime import HarnessAgentRuntime
from harness_rsi.seed import build_baseline_harness
from harness_rsi.traces import FailureMiner, TraceFilesystem
from medicalrsi.marketing.contracts import ContractError, canonical_bytes, write_json
from medicalrsi.marketing.dataset import Dataset


class EvolutionCancelledError(RuntimeError):
    """Raised when an evolution job is cooperatively cancelled."""


class EvolutionEvent(BaseModel):
    """Structured lifecycle event streamed via SSE and persisted in ControlPlaneDB."""

    model_config = ConfigDict(extra="forbid")

    event_type: str
    round_number: int = 0
    candidate_id: str | None = None
    strategy: str
    message: str
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp_utc: str = Field(default_factory=utc_now_iso)


class CandidateRecord(BaseModel):
    """Archive entry for every proposed candidate harness and its gate outcome."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    parent_id: str | None = None
    version: str
    round_number: int
    harness_hash: str
    metrics: ObjectiveMetrics
    feedback_metrics: ObjectiveMetrics | None = None
    gate_report: GateReport | None = None
    accepted: bool
    rationale: str
    inspected_traces: list[str] = Field(default_factory=list)
    changed_components: list[str] = Field(default_factory=list)
    manifesto: dict[str, Any] | None = None
    manifesto_verification: dict[str, Any] | None = None


def summarize_prior_attempts(archive: list[CandidateRecord], limit: int = 8) -> list[dict[str, Any]]:
    """Summarize recent accepted/rejected mutations so proposers avoid repeating failed edits."""
    return [
        {
            "candidate_id": rec.candidate_id,
            "accepted": rec.accepted,
            "changed_components": rec.changed_components,
            "rationale": rec.rationale[:160],
            "rejection_reason": rec.gate_report.rejection_reason if rec.gate_report else None,
            "pass_rate": rec.metrics.pass_rate,
            "avg_tokens": rec.metrics.avg_tokens,
        }
        for rec in archive[-limit:]
    ]


class EvolutionResult(BaseModel):
    """Final artifact summary returned by EvolutionEngine.run."""

    model_config = ConfigDict(extra="forbid")

    strategy: str
    baseline_hash: str
    final_version: str
    final_hash: str
    improved: bool
    candidates: list[CandidateRecord]
    pareto_frontier: list[dict[str, Any]] = Field(default_factory=list)
    promoted_regression_cases: list[str] = Field(default_factory=list)
    artifacts_dir: str
    summary: dict[str, Any] = Field(default_factory=dict)


@dataclass
class EvolutionContext:
    """Shared execution context handed to every EvolutionStrategy."""

    dataset: Dataset
    provider: LLMProvider
    runtime: HarnessAgentRuntime
    gate: HarnessGate
    trace_fs: TraceFilesystem
    workspace_dir: Path
    regression_case_ids: list[str] = field(default_factory=list)
    reviewed_feedback: list[dict[str, Any]] = field(default_factory=list)
    rounds: int = 2
    candidates_per_round: int = 3
    validation_seed: int = 101
    confirm_seed: int = 202
    allowed_components: set[str] | None = None
    should_cancel: Callable[[], bool] | None = None
    emit: Callable[[EvolutionEvent], None] = field(default=lambda _evt: None)
    extra: dict[str, Any] = field(default_factory=dict)


class EvolutionStrategy(ABC):
    """Abstract strategy interface decoupling evolution algorithms from runtime & gating."""

    name: str = "base"

    @abstractmethod
    def propose_candidates(
        self,
        round_number: int,
        archive: list[CandidateRecord],
        harnesses: dict[str, HarnessTree],
        feedback_traces: dict[str, list[ExecutionTrace]],
        ctx: EvolutionContext,
    ) -> list[tuple[str, HarnessTree, HarnessPatch]]:
        """Return list of (parent_candidate_id, proposed_harness, patch)."""

    def select_winner(
        self,
        accepted_candidates: list[tuple[CandidateRecord, HarnessTree]],
        archive: list[CandidateRecord],
    ) -> tuple[CandidateRecord, HarnessTree] | None:
        """Pick the round's promoted incumbent among accepted candidates."""
        if not accepted_candidates:
            return None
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

    def on_candidate_accepted(
        self,
        record: CandidateRecord,
        harness: HarnessTree,
        ctx: EvolutionContext,
    ) -> None:
        """Optional hook called whenever a candidate passes the 4-step gate."""


class EvolutionEngine:
    """Orchestrates multi-round Harness RSI with TraceFilesystem + 4-Step Gating."""

    def __init__(self, strategy: EvolutionStrategy) -> None:
        self.strategy = strategy

    @staticmethod
    def _pareto_records(archive: list[CandidateRecord]) -> list[dict[str, Any]]:
        valid = [r for r in archive if r.metrics.total_cases > 0]
        frontier: list[CandidateRecord] = []
        for cand in valid:
            dominated = any(
                other.candidate_id != cand.candidate_id and other.metrics.dominates(cand.metrics)
                for other in valid
            )
            if not dominated:
                frontier.append(cand)
        frontier.sort(key=lambda r: (-r.metrics.pass_rate, r.metrics.avg_tokens, r.candidate_id))
        return [
            {
                "candidate_id": r.candidate_id,
                "version": r.version,
                "harness_hash": r.harness_hash,
                "pass_rate": r.metrics.pass_rate,
                "p0_errors": r.metrics.p0_errors,
                "avg_tokens": r.metrics.avg_tokens,
                "p95_latency_ms": r.metrics.p95_latency_ms,
            }
            for r in frontier
        ]

    def run(
        self,
        ctx: EvolutionContext,
        *,
        initial_harness: HarnessTree | None = None,
    ) -> tuple[HarnessTree, EvolutionResult]:
        if any(case["case_id"] in ctx.dataset.gold for case in ctx.dataset.cases_for("holdout")):
            raise ContractError("holdout isolation violation: evolution cannot load holdout gold answers")

        if self.strategy.name == "copywriting_evo":
            return self._run_copywriting_evolution(ctx, initial_harness=initial_harness)

        ctx.workspace_dir.mkdir(parents=True, exist_ok=True)
        seed_harness = initial_harness or build_baseline_harness()
        baseline_hash = seed_harness.content_hash()
        feedback_cases = ctx.dataset.cases_for("feedback")
        validation_cases = ctx.dataset.cases_for("validation")

        ctx.emit(
            EvolutionEvent(
                event_type="started",
                round_number=0,
                strategy=self.strategy.name,
                message=f"Starting {self.strategy.name} evolution ({ctx.rounds} rounds, {ctx.candidates_per_round} candidates/round)",
                payload={"baseline_hash": baseline_hash, "feedback_cases": len(feedback_cases), "validation_cases": len(validation_cases)},
            )
        )

        # Evaluate baseline seed v0
        seed_id = "cand-r0-seed"
        seed_fb_traces = ctx.gate.run_cases(
            feedback_cases, seed_harness, ctx.dataset, ctx.provider, ctx.runtime, seed=ctx.validation_seed
        )
        seed_val_traces = ctx.gate.run_cases(
            validation_cases, seed_harness, ctx.dataset, ctx.provider, ctx.runtime, seed=ctx.validation_seed
        )
        seed_fb_m = compute_objective_metrics(seed_fb_traces)
        seed_val_m = compute_objective_metrics(seed_val_traces)

        # Auto-mine initial failures from baseline feedback traces + reviewed feedback
        mined_ids = [row["case_id"] for row in FailureMiner.mine_from_traces(seed_fb_traces, holdout_case_ids=ctx.trace_fs.holdout_case_ids)]
        active_regression = list(dict.fromkeys([*ctx.regression_case_ids, *mined_ids]))

        ctx.trace_fs.record_candidate(
            candidate_id=seed_id,
            parent_id=None,
            harness=seed_harness,
            metrics=seed_val_m,
            traces=seed_fb_traces,
            phase="feedback",
            accepted=True,
            strategy=self.strategy.name,
            round_number=0,
        )

        seed_record = CandidateRecord(
            candidate_id=seed_id,
            parent_id=None,
            version="v0",
            round_number=0,
            harness_hash=baseline_hash,
            metrics=seed_val_m,
            feedback_metrics=seed_fb_m,
            gate_report=None,
            accepted=True,
            rationale="Baseline v0 seed harness",
            inspected_traces=[],
            changed_components=[],
        )

        archive: list[CandidateRecord] = [seed_record]
        harnesses: dict[str, HarnessTree] = {seed_id: seed_harness}
        feedback_traces_map: dict[str, list[ExecutionTrace]] = {seed_id: seed_fb_traces}
        validation_traces_map: dict[str, list[ExecutionTrace]] = {seed_id: seed_val_traces}
        evaluated_hashes: set[str] = {baseline_hash}

        current_id = seed_id
        current_version = "v0"
        promoted_cases_total: list[str] = []

        def _compute_flip_attribution(
            parent_traces: list[ExecutionTrace],
            cand_traces: list[ExecutionTrace],
            manifesto: DecisionManifesto | None,
        ) -> dict[str, Any]:
            p_map = {t.case_id: t for t in parent_traces}
            c_map = {t.case_id: t for t in cand_traces}
            flipped_to_pass: list[str] = []
            flipped_to_fail: list[str] = []
            resolved_codes: set[str] = set()
            introduced_codes: set[str] = set()
            for cid, ct in sorted(c_map.items()):
                pt = p_map.get(cid)
                p_ok = bool(pt and pt.grade and pt.grade.get("passed"))
                c_ok = bool(ct.grade and ct.grade.get("passed"))
                p_codes = set((pt.grade or {}).get("failure_codes", [])) if pt else set()
                c_codes = set((ct.grade or {}).get("failure_codes", []))
                if c_ok and not p_ok:
                    flipped_to_pass.append(cid)
                    resolved_codes.update(p_codes)
                elif not c_ok and p_ok:
                    flipped_to_fail.append(cid)
                    introduced_codes.update(c_codes)
            expected = set(manifesto.expected_fixes) if manifesto else set()
            matched_expected = sorted(expected & resolved_codes)
            prediction_matched = (
                bool((flipped_to_pass or matched_expected) and not flipped_to_fail)
                if manifesto
                else None
            )
            return {
                "flipped_to_pass": flipped_to_pass,
                "flipped_to_fail": flipped_to_fail,
                "resolved_failure_codes": sorted(resolved_codes),
                "introduced_failure_codes": sorted(introduced_codes),
                "matched_expected_fixes": matched_expected,
                "prediction_matched": prediction_matched,
            }

        for round_number in range(1, ctx.rounds + 1):
            if ctx.should_cancel and ctx.should_cancel():
                raise EvolutionCancelledError("evolution job cancelled by operator")

            ctx.emit(
                EvolutionEvent(
                    event_type="round_started",
                    round_number=round_number,
                    strategy=self.strategy.name,
                    message=f"Round {round_number}: analyzing traces and proposing candidates",
                    payload={"incumbent_id": current_id, "incumbent_version": current_version},
                )
            )

            proposals = self.strategy.propose_candidates(
                round_number, archive, harnesses, feedback_traces_map, ctx
            )
            round_accepted: list[tuple[CandidateRecord, HarnessTree]] = []

            for idx, (parent_id, cand_harness, patch) in enumerate(proposals):
                if ctx.should_cancel and ctx.should_cancel():
                    raise EvolutionCancelledError("evolution job cancelled by operator")

                cand_id = f"cand-r{round_number}-{idx:02d}"
                parent_harness = harnesses[parent_id]
                cand_hash = cand_harness.content_hash()
                changed_comps = cand_harness.changed_components(parent_harness)
                manifesto_dict = patch.manifesto.model_dump(mode="json") if patch.manifesto else None

                ctx.emit(
                    EvolutionEvent(
                        event_type="candidate_proposed",
                        round_number=round_number,
                        candidate_id=cand_id,
                        strategy=self.strategy.name,
                        message=f"Proposed {cand_id} from {parent_id} (changed={changed_comps or ['none']})",
                        payload={"parent_id": parent_id, "changed_components": changed_comps, "rationale": patch.rationale},
                    )
                )

                # Step 0 check first so forbidden/tampered proposals never run LLM episodes
                step0 = check_boundary_guard(
                    cand_harness, parent_harness, allowed_components=ctx.allowed_components
                )
                if not step0.passed:
                    report = GateReport(
                        candidate_id=cand_id,
                        candidate_hash=cand_hash,
                        parent_hash=parent_harness.content_hash(),
                        accepted=False,
                        steps=[step0],
                        rejection_reason=step0.detail,
                    )
                    zero_m = compute_objective_metrics([])
                    ctx.trace_fs.record_candidate(
                        candidate_id=cand_id,
                        parent_id=parent_id,
                        harness=cand_harness,
                        metrics=zero_m,
                        traces=[],
                        phase="feedback",
                        accepted=False,
                        strategy=self.strategy.name,
                        round_number=round_number,
                        gate_report=report,
                        parent_harness=parent_harness,
                    )
                    rec = CandidateRecord(
                        candidate_id=cand_id,
                        parent_id=parent_id,
                        version=f"cand-r{round_number}-{idx:02d}",
                        round_number=round_number,
                        harness_hash=cand_hash,
                        metrics=zero_m,
                        feedback_metrics=zero_m,
                        gate_report=report,
                        accepted=False,
                        rationale=patch.rationale,
                        inspected_traces=patch.inspected_traces,
                        changed_components=changed_comps,
                        manifesto=manifesto_dict,
                    )
                    archive.append(rec)
                    ctx.emit(
                        EvolutionEvent(
                            event_type="candidate_rejected",
                            round_number=round_number,
                            candidate_id=cand_id,
                            strategy=self.strategy.name,
                            message=f"Rejected {cand_id} at Step 0 boundary_guard: {step0.detail}",
                            payload={"gate_report": report.model_dump(mode="json")},
                        )
                    )
                    continue

                if cand_hash in evaluated_hashes:
                    dup_reason = "duplicate_candidate: identical harness hash already evaluated"
                    dup_report = GateReport(
                        candidate_id=cand_id,
                        candidate_hash=cand_hash,
                        parent_hash=parent_harness.content_hash(),
                        accepted=False,
                        steps=[step0],
                        rejection_reason=dup_reason,
                    )
                    zero_m = compute_objective_metrics([])
                    ctx.trace_fs.record_candidate(
                        candidate_id=cand_id,
                        parent_id=parent_id,
                        harness=cand_harness,
                        metrics=zero_m,
                        traces=[],
                        phase="feedback",
                        accepted=False,
                        strategy=self.strategy.name,
                        round_number=round_number,
                        gate_report=dup_report,
                        parent_harness=parent_harness,
                    )
                    dup_rec = CandidateRecord(
                        candidate_id=cand_id,
                        parent_id=parent_id,
                        version=f"cand-r{round_number}-{idx:02d}",
                        round_number=round_number,
                        harness_hash=cand_hash,
                        metrics=zero_m,
                        feedback_metrics=zero_m,
                        gate_report=dup_report,
                        accepted=False,
                        rationale=patch.rationale,
                        inspected_traces=patch.inspected_traces,
                        changed_components=changed_comps,
                        manifesto=manifesto_dict,
                    )
                    archive.append(dup_rec)
                    ctx.emit(
                        EvolutionEvent(
                            event_type="candidate_rejected",
                            round_number=round_number,
                            candidate_id=cand_id,
                            strategy=self.strategy.name,
                            message=f"Rejected {cand_id}: {dup_reason}",
                            payload={"gate_report": dup_report.model_dump(mode="json")},
                        )
                    )
                    continue

                evaluated_hashes.add(cand_hash)

                cand_fb_traces = ctx.gate.run_cases(
                    feedback_cases, cand_harness, ctx.dataset, ctx.provider, ctx.runtime, seed=ctx.validation_seed
                )
                cand_fb_m = compute_objective_metrics(cand_fb_traces)

                report, cand_val_traces, _ = ctx.gate.evaluate_candidate(
                    candidate_id=cand_id,
                    candidate=cand_harness,
                    parent=parent_harness,
                    dataset=ctx.dataset,
                    provider=ctx.provider,
                    runtime=ctx.runtime,
                    regression_case_ids=active_regression,
                    validation_seed=ctx.validation_seed,
                    confirm_seed=ctx.confirm_seed,
                    allowed_components=ctx.allowed_components,
                    incumbent_validation_traces=validation_traces_map[parent_id],
                    feedback_traces_incumbent=feedback_traces_map[parent_id],
                    feedback_traces_candidate=cand_fb_traces,
                )
                cand_val_m = compute_objective_metrics(cand_val_traces) if cand_val_traces else compute_objective_metrics([])
                manifesto_verif = _compute_flip_attribution(
                    validation_traces_map[parent_id] if cand_val_traces else feedback_traces_map[parent_id],
                    cand_val_traces if cand_val_traces else cand_fb_traces,
                    patch.manifesto,
                )

                ctx.trace_fs.record_candidate(
                    candidate_id=cand_id,
                    parent_id=parent_id,
                    harness=cand_harness,
                    metrics=cand_val_m,
                    traces=cand_fb_traces,
                    phase="feedback",
                    accepted=report.accepted,
                    strategy=self.strategy.name,
                    round_number=round_number,
                    gate_report=report,
                    parent_harness=parent_harness,
                )

                rec = CandidateRecord(
                    candidate_id=cand_id,
                    parent_id=parent_id,
                    version=f"v{round_number}" if report.accepted else f"cand-r{round_number}-{idx:02d}",
                    round_number=round_number,
                    harness_hash=cand_hash,
                    metrics=cand_val_m,
                    feedback_metrics=cand_fb_m,
                    gate_report=report,
                    accepted=report.accepted,
                    rationale=patch.rationale,
                    inspected_traces=patch.inspected_traces,
                    changed_components=changed_comps,
                    manifesto=manifesto_dict,
                    manifesto_verification=manifesto_verif,
                )
                archive.append(rec)
                harnesses[cand_id] = cand_harness
                feedback_traces_map[cand_id] = cand_fb_traces
                validation_traces_map[cand_id] = cand_val_traces

                if report.accepted:
                    round_accepted.append((rec, cand_harness))
                    ctx.emit(
                        EvolutionEvent(
                            event_type="candidate_accepted",
                            round_number=round_number,
                            candidate_id=cand_id,
                            strategy=self.strategy.name,
                            message=(
                                f"Accepted {cand_id}: val {cand_val_m.passed_cases}/{cand_val_m.total_cases}, "
                                f"avg_tokens={cand_val_m.avg_tokens:.0f}, promoted={len(report.promoted_cases)} cases"
                            ),
                            payload={
                                "metrics": cand_val_m.model_dump(mode="json"),
                                "gate_report": report.model_dump(mode="json"),
                                "manifesto_verification": manifesto_verif,
                            },
                        )
                    )
                else:
                    ctx.emit(
                        EvolutionEvent(
                            event_type="candidate_rejected",
                            round_number=round_number,
                            candidate_id=cand_id,
                            strategy=self.strategy.name,
                            message=f"Rejected {cand_id}: {report.rejection_reason}",
                            payload={"gate_report": report.model_dump(mode="json")},
                        )
                    )

            winner = self.strategy.select_winner(round_accepted, archive)
            if winner is None:
                continue
            win_rec, win_harness = winner
            current_id = win_rec.candidate_id
            current_version = f"v{round_number}"
            win_rec.version = current_version
            if win_rec.gate_report:
                for cid in win_rec.gate_report.promoted_cases:
                    if cid not in active_regression:
                        active_regression.append(cid)
                    if cid not in promoted_cases_total:
                        promoted_cases_total.append(cid)
            self.strategy.on_candidate_accepted(win_rec, win_harness, ctx)

        final_harness = harnesses[current_id]
        final_hash = final_harness.content_hash()
        improved = final_hash != baseline_hash
        pareto = self._pareto_records(archive)

        frozen_dir = ctx.workspace_dir / "frozen_harness"
        final_harness.write_to_dir(frozen_dir)
        write_json(
            ctx.workspace_dir / "frozen_harness.json",
            {
                "version": current_version,
                "harness_hash": final_hash,
                "baseline_hash": baseline_hash,
                "strategy": self.strategy.name,
                "improved": improved,
                "harness": final_harness.canonical_dict(),
            },
        )
        write_json(ctx.workspace_dir / "pareto_frontier.json", {"frontier": pareto})
        (ctx.workspace_dir / "candidates.jsonl").write_bytes(
            b"".join(canonical_bytes(rec.model_dump(mode="json")) for rec in archive)
        )

        result = EvolutionResult(
            strategy=self.strategy.name,
            baseline_hash=baseline_hash,
            final_version=current_version,
            final_hash=final_hash,
            improved=improved,
            candidates=archive,
            pareto_frontier=pareto,
            promoted_regression_cases=promoted_cases_total,
            artifacts_dir=str(ctx.workspace_dir),
            summary={
                "total_candidates": len(archive),
                "accepted_candidates": sum(1 for r in archive if r.accepted),
                "final_validation_pass_rate": next(
                    r.metrics.pass_rate for r in archive if r.candidate_id == current_id
                ),
                "baseline_validation_pass_rate": archive[0].metrics.pass_rate,
                "pareto_frontier_size": len(pareto),
                "regression_suite_size": len(active_regression),
            },
        )
        write_json(ctx.workspace_dir / "evolution_summary.json", result.model_dump(mode="json"))
        ctx.emit(
            EvolutionEvent(
                event_type="completed",
                round_number=ctx.rounds,
                candidate_id=current_id,
                strategy=self.strategy.name,
                message=f"Evolution completed: final={current_version} ({final_hash[:12]}), improved={improved}",
                payload=result.summary,
            )
        )
        return final_harness, result

    def _run_copywriting_evolution(
        self,
        ctx: EvolutionContext,
        *,
        initial_harness: HarnessTree | None = None,
    ) -> tuple[HarnessTree, EvolutionResult]:
        ctx.workspace_dir.mkdir(parents=True, exist_ok=True)
        seed_harness = initial_harness or build_baseline_harness()
        baseline_hash = seed_harness.content_hash()
        extra = ctx.extra or {}
        snapshot = extra.get("spec_snapshot")
        hit_notes = extra.get("hit_notes") or []
        flop_notes = extra.get("flop_notes") or []
        voc_insight = extra.get("voc_insight")
        skill_text = str(extra.get("skill_text") or "")
        memory_summary = extra.get("memory_summary")
        if memory_summary is None and flop_notes:
            memory_summary = {
                "flop_anti_patterns": [
                    {"title": f"[避坑Flop参考] {f['title']}", "diagnosis": f.get("human_diagnosis", "")}
                    for f in flop_notes[:6]
                ]
            }
        holdout_ids = {case["case_id"] for case in ctx.dataset.cases_for("holdout")}
        prompts = extra.get("copywriting_cases") or [
            {"case_id": "CW-DEFAULT-1", "prompt": "写一篇联想天禧AI高铁差旅小红书种草文案"},
            {"case_id": "CW-DEFAULT-2", "prompt": "写一篇小新Pro16天禧AI离线会议纪要种草文案"},
        ]

        ctx.emit(
            EvolutionEvent(
                event_type="started",
                round_number=0,
                strategy=self.strategy.name,
                message=f"Starting 3C copywriting evolution ({ctx.rounds} rounds, {len(prompts)} prompts)",
                payload={"baseline_hash": baseline_hash, "product_id": extra.get("product_id"), "prompts": len(prompts)},
            )
        )

        seed_id = "cand-r0-seed"
        seed_metrics = ObjectiveMetrics(
            total_cases=len(prompts),
            passed_cases=len(prompts),
            pass_rate=1.0,
            p0_errors=0,
            p0_error_rate=0.0,
            runtime_failures=0,
            avg_tokens=180.0,
            avg_tool_calls=1.0,
            p50_latency_ms=25,
            p95_latency_ms=45,
        )
        ctx.trace_fs.record_candidate(
            candidate_id=seed_id,
            parent_id=None,
            harness=seed_harness,
            metrics=seed_metrics,
            traces=[],
            phase="feedback",
            accepted=True,
            strategy=self.strategy.name,
            round_number=0,
        )
        seed_rec = CandidateRecord(
            candidate_id=seed_id,
            parent_id=None,
            version="v0",
            round_number=0,
            harness_hash=baseline_hash,
            metrics=seed_metrics,
            feedback_metrics=seed_metrics,
            accepted=True,
            rationale="Baseline v0 seed harness for 3C copywriting",
        )
        archive: list[CandidateRecord] = [seed_rec]
        harnesses: dict[str, HarnessTree] = {seed_id: seed_harness}
        evaluated_hashes: set[str] = {baseline_hash}
        parent_runs_cache: dict[str, list[dict[str, Any]]] = {}
        current_id = seed_id
        current_version = "v0"
        promoted_total: list[str] = []

        for round_number in range(1, ctx.rounds + 1):
            if ctx.should_cancel and ctx.should_cancel():
                raise EvolutionCancelledError("evolution job cancelled by operator")

            ctx.emit(
                EvolutionEvent(
                    event_type="round_started",
                    round_number=round_number,
                    strategy=self.strategy.name,
                    message=f"Round {round_number}: analyzing XHS VOC & Hit/Flop pairs",
                    payload={"incumbent_id": current_id, "incumbent_version": current_version},
                )
            )
            proposals = self.strategy.propose_candidates(round_number, archive, harnesses, {}, ctx)
            round_accepted: list[tuple[CandidateRecord, HarnessTree]] = []

            for idx, (parent_id, cand_harness, patch) in enumerate(proposals):
                if ctx.should_cancel and ctx.should_cancel():
                    raise EvolutionCancelledError("evolution job cancelled by operator")
                cand_id = f"cand-r{round_number}-{idx:02d}"
                parent_harness = harnesses[parent_id]
                parent_hash = parent_harness.content_hash()
                cand_hash = cand_harness.content_hash()
                changed_comps = cand_harness.changed_components(parent_harness)
                manifesto_dict = patch.manifesto.model_dump(mode="json") if patch.manifesto else None

                ctx.emit(
                    EvolutionEvent(
                        event_type="candidate_proposed",
                        round_number=round_number,
                        candidate_id=cand_id,
                        strategy=self.strategy.name,
                        message=f"Proposed {cand_id} from {parent_id} (changed={changed_comps or ['none']})",
                        payload={"parent_id": parent_id, "changed_components": changed_comps, "rationale": patch.rationale},
                    )
                )
                if cand_hash in evaluated_hashes:
                    dup_report = GateReport(
                        candidate_id=cand_id,
                        candidate_hash=cand_hash,
                        parent_hash=parent_hash,
                        accepted=False,
                        steps=[],
                        rejection_reason="duplicate_candidate: identical harness hash already evaluated",
                    )
                    zero_m = compute_objective_metrics([])
                    rec = CandidateRecord(
                        candidate_id=cand_id,
                        parent_id=parent_id,
                        version=cand_id,
                        round_number=round_number,
                        harness_hash=cand_hash,
                        metrics=zero_m,
                        gate_report=dup_report,
                        accepted=False,
                        rationale=patch.rationale,
                        changed_components=changed_comps,
                        manifesto=manifesto_dict,
                    )
                    archive.append(rec)
                    ctx.emit(
                        EvolutionEvent(
                            event_type="candidate_rejected",
                            round_number=round_number,
                            candidate_id=cand_id,
                            strategy=self.strategy.name,
                            message=f"Rejected {cand_id}: {dup_report.rejection_reason}",
                            payload={"gate_report": dup_report.model_dump(mode="json")},
                        )
                    )
                    continue
                evaluated_hashes.add(cand_hash)

                # Step 0 check before spending LLM tokens on parent_runs or candidate evaluation
                step0 = check_boundary_guard(
                    cand_harness,
                    parent_harness,
                    allowed_components=ctx.allowed_components,
                    allow_product_numbers=True,
                    forbidden_case_ids=holdout_ids,
                )
                if not step0.passed:
                    report = GateReport(
                        candidate_id=cand_id,
                        candidate_hash=cand_hash,
                        parent_hash=parent_hash,
                        accepted=False,
                        steps=[step0],
                        rejection_reason=step0.detail,
                    )
                    zero_m = compute_objective_metrics([])
                    ctx.trace_fs.record_candidate(
                        candidate_id=cand_id,
                        parent_id=parent_id,
                        harness=cand_harness,
                        metrics=zero_m,
                        traces=[],
                        phase="feedback",
                        accepted=False,
                        strategy=self.strategy.name,
                        round_number=round_number,
                        gate_report=report,
                        parent_harness=parent_harness,
                    )
                    rec = CandidateRecord(
                        candidate_id=cand_id,
                        parent_id=parent_id,
                        version=cand_id,
                        round_number=round_number,
                        harness_hash=cand_hash,
                        metrics=zero_m,
                        feedback_metrics=zero_m,
                        gate_report=report,
                        accepted=False,
                        rationale=patch.rationale,
                        inspected_traces=patch.inspected_traces,
                        changed_components=changed_comps,
                        manifesto=manifesto_dict,
                    )
                    archive.append(rec)
                    harnesses[cand_id] = cand_harness
                    ctx.emit(
                        EvolutionEvent(
                            event_type="candidate_rejected",
                            round_number=round_number,
                            candidate_id=cand_id,
                            strategy=self.strategy.name,
                            message=f"Rejected {cand_id}: {report.rejection_reason}",
                            payload={"gate_report": report.model_dump(mode="json")},
                        )
                    )
                    continue

                if parent_hash not in parent_runs_cache:
                    parent_runs_cache[parent_hash] = ctx.gate.run_copywriting_prompts(
                        harness=parent_harness,
                        provider=ctx.provider,
                        snapshot=snapshot,
                        hit_notes=hit_notes,
                        voc_insight=voc_insight,
                        prompts=prompts,
                        skill_text=skill_text,
                        memory_summary=memory_summary,
                    )

                report, cand_metrics = ctx.gate.evaluate_copywriting_candidate(
                    candidate_id=cand_id,
                    candidate=cand_harness,
                    parent=parent_harness,
                    provider=ctx.provider,
                    snapshot=snapshot,
                    hit_notes=hit_notes,
                    voc_insight=voc_insight,
                    prompts=prompts,
                    allowed_components=ctx.allowed_components,
                    parent_runs=parent_runs_cache[parent_hash],
                    skill_text=skill_text,
                    memory_summary=memory_summary,
                    forbidden_case_ids=holdout_ids,
                )
                ctx.trace_fs.record_candidate(
                    candidate_id=cand_id,
                    parent_id=parent_id,
                    harness=cand_harness,
                    metrics=cand_metrics,
                    traces=[],
                    phase="feedback",
                    accepted=report.accepted,
                    strategy=self.strategy.name,
                    round_number=round_number,
                    gate_report=report,
                    parent_harness=parent_harness,
                )
                rec = CandidateRecord(
                    candidate_id=cand_id,
                    parent_id=parent_id,
                    version=f"v{round_number}" if report.accepted else cand_id,
                    round_number=round_number,
                    harness_hash=cand_hash,
                    metrics=cand_metrics,
                    feedback_metrics=cand_metrics,
                    gate_report=report,
                    accepted=report.accepted,
                    rationale=patch.rationale,
                    inspected_traces=patch.inspected_traces,
                    changed_components=changed_comps,
                    manifesto=manifesto_dict,
                )
                archive.append(rec)
                harnesses[cand_id] = cand_harness
                if report.accepted:
                    round_accepted.append((rec, cand_harness))
                    ctx.emit(
                        EvolutionEvent(
                            event_type="candidate_accepted",
                            round_number=round_number,
                            candidate_id=cand_id,
                            strategy=self.strategy.name,
                            message=f"Accepted {cand_id}: hard compliance 100%, Pairwise Judge won",
                            payload={"metrics": cand_metrics.model_dump(mode="json"), "gate_report": report.model_dump(mode="json")},
                        )
                    )
                else:
                    ctx.emit(
                        EvolutionEvent(
                            event_type="candidate_rejected",
                            round_number=round_number,
                            candidate_id=cand_id,
                            strategy=self.strategy.name,
                            message=f"Rejected {cand_id}: {report.rejection_reason}",
                            payload={"gate_report": report.model_dump(mode="json")},
                        )
                    )

            winner = self.strategy.select_winner(round_accepted, archive)
            if winner is not None:
                win_rec, win_harness = winner
                current_id = win_rec.candidate_id
                current_version = f"v{round_number}"
                win_rec.version = current_version
                if win_rec.gate_report:
                    for cid in win_rec.gate_report.promoted_cases:
                        if cid not in promoted_total:
                            promoted_total.append(cid)
                self.strategy.on_candidate_accepted(win_rec, win_harness, ctx)

        final_harness = harnesses[current_id]
        final_hash = final_harness.content_hash()
        improved = final_hash != baseline_hash
        pareto = self._pareto_records(archive)
        final_harness.write_to_dir(ctx.workspace_dir / "frozen_harness")
        write_json(
            ctx.workspace_dir / "frozen_harness.json",
            {
                "version": current_version,
                "harness_hash": final_hash,
                "baseline_hash": baseline_hash,
                "strategy": self.strategy.name,
                "improved": improved,
                "harness": final_harness.canonical_dict(),
            },
        )
        write_json(ctx.workspace_dir / "pareto_frontier.json", {"frontier": pareto})
        (ctx.workspace_dir / "candidates.jsonl").write_bytes(
            b"".join(canonical_bytes(rec.model_dump(mode="json")) for rec in archive)
        )
        result = EvolutionResult(
            strategy=self.strategy.name,
            baseline_hash=baseline_hash,
            final_version=current_version,
            final_hash=final_hash,
            improved=improved,
            candidates=archive,
            pareto_frontier=pareto,
            promoted_regression_cases=promoted_total,
            artifacts_dir=str(ctx.workspace_dir),
            summary={
                "total_candidates": len(archive),
                "accepted_candidates": sum(1 for r in archive if r.accepted),
                "final_validation_pass_rate": next(r.metrics.pass_rate for r in archive if r.candidate_id == current_id),
                "baseline_validation_pass_rate": archive[0].metrics.pass_rate,
                "pareto_frontier_size": len(pareto),
                "regression_suite_size": len(promoted_total),
                "product_id": extra.get("product_id"),
            },
        )
        write_json(ctx.workspace_dir / "evolution_summary.json", result.model_dump(mode="json"))
        ctx.emit(
            EvolutionEvent(
                event_type="completed",
                round_number=ctx.rounds,
                candidate_id=current_id,
                strategy=self.strategy.name,
                message=f"Copywriting evolution completed: final={current_version} ({final_hash[:12]}), improved={improved}",
                payload=result.summary,
            )
        )
        return final_harness, result
