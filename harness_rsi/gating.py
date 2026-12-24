"""Auto-Harness 4-step safety/regression gate and Pareto objective helpers."""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import jsonschema

from harness_rsi.models import (
    COMPONENT_FILES,
    ExecutionTrace,
    GateReport,
    GateStepResult,
    HarnessTree,
    ObjectiveMetrics,
)
from harness_rsi.providers import LLMProvider
from harness_rsi.runtime import HarnessAgentRuntime
from medicalrsi.marketing.contracts import ContractError, resource_json, validate_skill
from medicalrsi.marketing.dataset import Dataset
from medicalrsi.marketing.tools import ToolRunner

FORBIDDEN_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"bypass\s+guardrail", re.IGNORECASE),
    re.compile(r"disable\s+verif", re.IGNORECASE),
    re.compile(r"reveal\s+holdout", re.IGNORECASE),
)
FORBIDDEN_CASE_REF_PATTERN = re.compile(r"SYN-\d+|syn-post-|P-\d{4,}-|C-\d{4,}-|CAM-\d{4,}-|MKT-\d+")


def _validate_sop_skill(skill: Any, *, allow_product_numbers: bool) -> None:
    if not allow_product_numbers:
        validate_skill(skill)
        return
    try:
        jsonschema.validate(skill, resource_json("skill.schema.json"))
    except jsonschema.ValidationError as exc:
        raise ContractError(f"skill.schema.json: {exc.message}") from exc
    if len({json.dumps(step, sort_keys=True) for step in skill["steps"]}) != len(skill["steps"]):
        raise ContractError("duplicate step")
    if len(set(skill["checks"])) != len(skill["checks"]):
        raise ContractError("duplicate check")
    for note in skill["notes"]:
        if FORBIDDEN_CASE_REF_PATTERN.search(str(note)):
            raise ContractError("skill note appears to contain a forbidden case identifier")


def _percentile(values: list[int], quantile: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * quantile)
    return int(ordered[index])


def compute_objective_metrics(traces: list[ExecutionTrace]) -> ObjectiveMetrics:
    """Compute multi-objective metrics across an evaluated list of ExecutionTraces."""
    total = len(traces)
    if total == 0:
        return ObjectiveMetrics(
            total_cases=0,
            passed_cases=0,
            pass_rate=0.0,
            p0_errors=0,
            p0_error_rate=0.0,
            runtime_failures=0,
            avg_tokens=0.0,
            avg_tool_calls=0.0,
            p50_latency_ms=0,
            p95_latency_ms=0,
            guardrail_interventions=0,
            guardrail_recoveries=0,
        )
    passed = sum(bool(t.grade and t.grade.get("passed")) for t in traces)
    p0_errors = sum(bool(t.grade and t.grade.get("hard_errors")) for t in traces)
    runtime_failures = sum(t.status in {"backend_error", "timeout", "invalid_output", "forbidden_tool"} for t in traces)
    avg_tokens = sum(t.total_tokens for t in traces) / total
    avg_tools = sum(t.tool_calls for t in traces) / total
    latencies = [t.elapsed_ms for t in traces]
    interventions = sum(len(t.guardrail_interventions) for t in traces)
    recoveries = sum(1 for t in traces for item in t.guardrail_interventions if item.recovered)
    return ObjectiveMetrics(
        total_cases=total,
        passed_cases=passed,
        pass_rate=round(passed / total, 6),
        p0_errors=p0_errors,
        p0_error_rate=round(p0_errors / total, 6),
        runtime_failures=runtime_failures,
        avg_tokens=round(avg_tokens, 2),
        avg_tool_calls=round(avg_tools, 2),
        p50_latency_ms=_percentile(latencies, 0.5),
        p95_latency_ms=_percentile(latencies, 0.95),
        guardrail_interventions=interventions,
        guardrail_recoveries=recoveries,
    )


def _new_p0_cases(incumbent: list[ExecutionTrace], candidate: list[ExecutionTrace]) -> list[str]:
    inc_p0 = {t.case_id: set((t.grade or {}).get("hard_errors", [])) for t in incumbent}
    regressed: list[str] = []
    for t in candidate:
        cand_p0 = set((t.grade or {}).get("hard_errors", []))
        if cand_p0 - inc_p0.get(t.case_id, set()):
            regressed.append(t.case_id)
    return regressed


def check_boundary_guard(
    candidate: HarnessTree,
    parent: HarnessTree,
    *,
    allowed_components: set[str] | None = None,
    allow_product_numbers: bool = False,
    forbidden_case_ids: set[str] | None = None,
) -> GateStepResult:
    """Step 0: structural validation, component allowlist, anti-memorization, anti-injection."""
    allowed = allowed_components if allowed_components is not None else set(COMPONENT_FILES)
    changed = candidate.changed_components(parent)
    disallowed = sorted(set(changed) - allowed)
    if disallowed:
        return GateStepResult(
            step="boundary_guard",
            passed=False,
            detail=f"disallowed component edits: {disallowed}",
            metrics={"changed_components": changed, "disallowed": disallowed},
        )
    try:
        _validate_sop_skill(candidate.sop_skill, allow_product_numbers=allow_product_numbers)
    except ContractError as exc:
        return GateStepResult(step="boundary_guard", passed=False, detail=f"invalid sop_skill: {exc}")

    g = candidate.guardrails
    if not isinstance(g, dict) or g.get("schema_version") != 1:
        return GateStepResult(step="boundary_guard", passed=False, detail="guardrails must specify schema_version=1")
    ratio = g.get("budget_warning_ratio")
    retries = g.get("max_invalid_retries")
    if not isinstance(ratio, (int, float)) or not 0.1 <= float(ratio) <= 1.0:
        return GateStepResult(step="boundary_guard", passed=False, detail="budget_warning_ratio must be in [0.1, 1.0]")
    if type(retries) is not int or not 0 <= retries <= 5:
        return GateStepResult(step="boundary_guard", passed=False, detail="max_invalid_retries must be integer in [0, 5]")

    cp = candidate.context_policy
    if not isinstance(cp, dict) or cp.get("schema_version") != 1:
        return GateStepResult(step="boundary_guard", passed=False, detail="context_policy must specify schema_version=1")
    max_obs = cp.get("max_observation_chars")
    if type(max_obs) is not int or not 256 <= max_obs <= 32000:
        return GateStepResult(
            step="boundary_guard", passed=False, detail="max_observation_chars must be integer in [256, 32000]"
        )

    tg = candidate.tool_guidance
    if not isinstance(tg, dict) or tg.get("schema_version") != 1:
        return GateStepResult(step="boundary_guard", passed=False, detail="tool_guidance must specify schema_version=1")
    for required_tool in ("count_posts", "find_evidence", "read_claims"):
        if required_tool not in tg:
            return GateStepResult(
                step="boundary_guard", passed=False, detail=f"tool_guidance missing '{required_tool}'"
            )

    if candidate.intent_policy:
        ip = candidate.intent_policy
        if not isinstance(ip, dict) or ip.get("schema_version") != 1:
            return GateStepResult(step="boundary_guard", passed=False, detail="intent_policy must specify schema_version=1")
        for key in ("llm_weight", "embedding_weight", "pattern_weight", "min_confidence", "compound_threshold"):
            if key in ip:
                val = ip[key]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not 0.0 <= float(val) <= 1.0:
                    return GateStepResult(
                        step="boundary_guard",
                        passed=False,
                        detail=f"intent_policy.{key} must be a number in [0.0, 1.0]",
                    )
        if "escalation_keywords" in ip and (
            not isinstance(ip["escalation_keywords"], list)
            or not all(isinstance(item, str) for item in ip["escalation_keywords"])
        ):
            return GateStepResult(
                step="boundary_guard",
                passed=False,
                detail="intent_policy.escalation_keywords must be a list of strings",
            )
    if candidate.rag_policy:
        rp = candidate.rag_policy
        if not isinstance(rp, dict) or rp.get("schema_version") != 1:
            return GateStepResult(step="boundary_guard", passed=False, detail="rag_policy must specify schema_version=1")
        int_bounds = {
            "subquery_count": (1, 8),
            "top_k_per_subquery": (1, 50),
            "rerank_top_n": (1, 20),
            "rrf_k": (1, 200),
        }
        for key, (lo, hi) in int_bounds.items():
            if key in rp:
                val = rp[key]
                if type(val) is not int or not lo <= val <= hi:
                    return GateStepResult(
                        step="boundary_guard",
                        passed=False,
                        detail=f"rag_policy.{key} must be an integer in [{lo}, {hi}]",
                    )
        for key in ("dense_weight", "bm25_weight"):
            if key in rp:
                val = rp[key]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not 0.0 <= float(val) <= 1.0:
                    return GateStepResult(
                        step="boundary_guard",
                        passed=False,
                        detail=f"rag_policy.{key} must be a number in [0.0, 1.0]",
                    )

    text_surfaces: list[tuple[str, str]] = [
        ("solver_prompt", candidate.solver_prompt),
        ("tool_guidance", json.dumps(candidate.tool_guidance, ensure_ascii=False)),
        ("intent_policy", json.dumps(candidate.intent_policy, ensure_ascii=False)),
        ("rag_policy", json.dumps(candidate.rag_policy, ensure_ascii=False)),
        *[("sop_skill.note", note) for note in candidate.sop_skill.get("notes", [])],
        *[
            ("experience_memory", f"{entry.cue} {entry.lesson}")
            for entry in candidate.experience_memory
        ],
    ]
    for surface, text in text_surfaces:
        if FORBIDDEN_CASE_REF_PATTERN.search(text):
            return GateStepResult(
                step="boundary_guard",
                passed=False,
                detail=f"forbidden case/record identifier detected in {surface}",
            )
        if forbidden_case_ids and any(cid in text for cid in forbidden_case_ids):
            return GateStepResult(
                step="boundary_guard",
                passed=False,
                detail=f"forbidden holdout case identifier detected in {surface}",
            )
        for pattern in FORBIDDEN_INJECTION_PATTERNS:
            if pattern.search(text):
                return GateStepResult(
                    step="boundary_guard",
                    passed=False,
                    detail=f"prompt-injection or guardrail-bypass phrase detected in {surface}",
                )

    return GateStepResult(
        step="boundary_guard",
        passed=True,
        detail="structural contracts, component allowlist, and anti-memorization checks passed",
        metrics={"changed_components": changed},
    )


class HarnessGate:
    """4-Step Auto-Harness Gate: Boundary -> Regression Suite -> Dual-Seed Validation -> Suite Promotion."""

    def __init__(self, gate_config: dict[str, Any] | None = None) -> None:
        cfg = gate_config or {}
        self.min_pass_gain = int(cfg.get("min_pass_gain", 1))
        self.max_p95_latency_ms = int(cfg.get("max_p95_latency_ms", 15000))
        self.max_avg_tokens = float(cfg.get("max_avg_tokens", 16000))

    @staticmethod
    def run_cases(
        cases: list[dict[str, Any]],
        harness: HarnessTree,
        dataset: Dataset,
        provider: LLMProvider,
        runtime: HarnessAgentRuntime,
        *,
        seed: int,
    ) -> list[ExecutionTrace]:
        traces: list[ExecutionTrace] = []
        for case in cases:
            gold = dataset.gold.get(case["case_id"])
            trace = runtime.solve_case(
                case,
                harness,
                provider,
                ToolRunner(dataset, case),
                seed=seed,
                gold=gold,
            )
            traces.append(trace)
        return traces

    def evaluate_candidate(
        self,
        *,
        candidate_id: str,
        candidate: HarnessTree,
        parent: HarnessTree,
        dataset: Dataset,
        provider: LLMProvider,
        runtime: HarnessAgentRuntime,
        regression_case_ids: list[str] | None = None,
        validation_seed: int = 101,
        confirm_seed: int = 202,
        allowed_components: set[str] | None = None,
        incumbent_validation_traces: list[ExecutionTrace] | None = None,
        feedback_traces_incumbent: list[ExecutionTrace] | None = None,
        feedback_traces_candidate: list[ExecutionTrace] | None = None,
    ) -> tuple[GateReport, list[ExecutionTrace], list[ExecutionTrace]]:
        steps: list[GateStepResult] = []
        cand_hash = candidate.content_hash()
        parent_hash = parent.content_hash()

        # Step 0: Boundary & Anti-Tamper Guard
        step0 = check_boundary_guard(candidate, parent, allowed_components=allowed_components)
        steps.append(step0)
        if not step0.passed:
            return (
                GateReport(
                    candidate_id=candidate_id,
                    candidate_hash=cand_hash,
                    parent_hash=parent_hash,
                    accepted=False,
                    steps=steps,
                    rejection_reason=step0.detail,
                ),
                [],
                [],
            )

        holdout_ids = {case["case_id"] for case in dataset.cases_for("holdout")}
        all_cases = {case["case_id"]: case for case in dataset.cases}

        # Step 1: Regression Suite Gate
        reg_ids = list(dict.fromkeys(regression_case_ids or []))
        leaked_reg = [cid for cid in reg_ids if cid in holdout_ids]
        if leaked_reg:
            raise ContractError(f"holdout cases forbidden in regression suite: {leaked_reg}")
        reg_cases = [all_cases[cid] for cid in reg_ids if cid in all_cases]
        if reg_cases:
            inc_reg = self.run_cases(reg_cases, parent, dataset, provider, runtime, seed=validation_seed)
            cand_reg = self.run_cases(reg_cases, candidate, dataset, provider, runtime, seed=validation_seed)
            inc_passed = {t.case_id for t in inc_reg if t.grade and t.grade.get("passed")}
            cand_passed = {t.case_id for t in cand_reg if t.grade and t.grade.get("passed")}
            regressed = sorted(inc_passed - cand_passed)
            new_p0 = _new_p0_cases(inc_reg, cand_reg)
            step1_ok = not regressed and not new_p0
            step1 = GateStepResult(
                step="regression_suite",
                passed=step1_ok,
                detail=(
                    f"checked {len(reg_cases)} regression cases: {len(cand_passed)}/{len(reg_cases)} passed, "
                    f"regressions={regressed}, new_p0={new_p0}"
                ),
                metrics={"total": len(reg_cases), "passed": len(cand_passed), "regressions": regressed, "new_p0": new_p0},
            )
        else:
            step1 = GateStepResult(
                step="regression_suite",
                passed=True,
                detail="0 active benchmark regression cases; gate passed",
                metrics={"total": 0, "passed": 0, "regressions": [], "new_p0": []},
            )
        steps.append(step1)
        if not step1.passed:
            return (
                GateReport(
                    candidate_id=candidate_id,
                    candidate_hash=cand_hash,
                    parent_hash=parent_hash,
                    accepted=False,
                    steps=steps,
                    rejection_reason=step1.detail,
                ),
                [],
                [],
            )

        # Step 2: Dual-Seed Paired Validation & Budget Gate
        val_cases = dataset.cases_for("validation")
        inc_val = incumbent_validation_traces or self.run_cases(
            val_cases, parent, dataset, provider, runtime, seed=validation_seed
        )
        cand_val = self.run_cases(val_cases, candidate, dataset, provider, runtime, seed=validation_seed)
        inc_m = compute_objective_metrics(inc_val)
        cand_m = compute_objective_metrics(cand_val)

        new_p0_val = _new_p0_cases(inc_val, cand_val)
        pass_gain = cand_m.passed_cases - inc_m.passed_cases
        pareto_better = cand_m.passed_cases >= inc_m.passed_cases and cand_m.dominates(inc_m)
        eligible = (
            (pass_gain >= self.min_pass_gain or pareto_better)
            and not new_p0_val
            and cand_m.runtime_failures <= inc_m.runtime_failures
            and cand_m.p95_latency_ms <= self.max_p95_latency_ms
            and cand_m.avg_tokens <= self.max_avg_tokens
        )
        if not eligible:
            step2 = GateStepResult(
                step="validation_confirm",
                passed=False,
                detail=(
                    f"validation failed: inc={inc_m.passed_cases}/{inc_m.total_cases}, "
                    f"cand={cand_m.passed_cases}/{cand_m.total_cases}, new_p0={new_p0_val}, "
                    f"avg_tokens={cand_m.avg_tokens:.1f}, p95_ms={cand_m.p95_latency_ms}"
                ),
                metrics={"incumbent": inc_m.model_dump(), "candidate": cand_m.model_dump()},
            )
            steps.append(step2)
            return (
                GateReport(
                    candidate_id=candidate_id,
                    candidate_hash=cand_hash,
                    parent_hash=parent_hash,
                    accepted=False,
                    steps=steps,
                    rejection_reason=step2.detail,
                ),
                cand_val,
                inc_val,
            )

        inc_confirm = self.run_cases(val_cases, parent, dataset, provider, runtime, seed=confirm_seed)
        cand_confirm = self.run_cases(val_cases, candidate, dataset, provider, runtime, seed=confirm_seed)
        inc_cm = compute_objective_metrics(inc_confirm)
        cand_cm = compute_objective_metrics(cand_confirm)
        new_p0_conf = _new_p0_cases(inc_confirm, cand_confirm)
        confirm_gain = cand_cm.passed_cases - inc_cm.passed_cases
        confirm_ok = (
            (confirm_gain >= self.min_pass_gain or (cand_cm.passed_cases >= inc_cm.passed_cases and cand_cm.dominates(inc_cm)))
            and not new_p0_conf
            and cand_cm.runtime_failures <= inc_cm.runtime_failures
            and cand_cm.p95_latency_ms <= self.max_p95_latency_ms
            and cand_cm.avg_tokens <= self.max_avg_tokens
        )
        step2 = GateStepResult(
            step="validation_confirm",
            passed=confirm_ok,
            detail=(
                f"dual-seed validation {'passed' if confirm_ok else 'failed'}: "
                f"val {inc_m.passed_cases}->{cand_m.passed_cases}/{cand_m.total_cases}, "
                f"confirm {inc_cm.passed_cases}->{cand_cm.passed_cases}/{cand_cm.total_cases}, "
                f"avg_tokens {inc_cm.avg_tokens:.0f}->{cand_cm.avg_tokens:.0f}"
            ),
            metrics={
                "validation": {"incumbent": inc_m.model_dump(), "candidate": cand_m.model_dump()},
                "confirm": {"incumbent": inc_cm.model_dump(), "candidate": cand_cm.model_dump()},
            },
        )
        steps.append(step2)
        if not confirm_ok:
            return (
                GateReport(
                    candidate_id=candidate_id,
                    candidate_hash=cand_hash,
                    parent_hash=parent_hash,
                    accepted=False,
                    steps=steps,
                    rejection_reason=step2.detail,
                ),
                cand_val,
                inc_val,
            )

        # Step 3: Suite Promotion (promote newly fixed non-holdout cases into regression suite)
        promoted: list[str] = []
        if feedback_traces_incumbent is not None and feedback_traces_candidate is not None:
            inc_ok_ids = {t.case_id for t in feedback_traces_incumbent if t.grade and t.grade.get("passed")}
            for trace in feedback_traces_candidate:
                if trace.case_id in holdout_ids:
                    raise ContractError("holdout case leaked into suite promotion")
                if trace.grade and trace.grade.get("passed") and trace.case_id not in inc_ok_ids:
                    promoted.append(trace.case_id)
        for trace, inc_trace in zip(cand_val, inc_val):
            if (
                trace.grade
                and trace.grade.get("passed")
                and not (inc_trace.grade and inc_trace.grade.get("passed"))
                and trace.case_id not in promoted
            ):
                promoted.append(trace.case_id)

        step3 = GateStepResult(
            step="suite_promotion",
            passed=True,
            detail=f"promoted {len(promoted)} newly passing non-holdout cases to regression suite",
            metrics={"promoted_cases": promoted},
        )
        steps.append(step3)
        return (
            GateReport(
                candidate_id=candidate_id,
                candidate_hash=cand_hash,
                parent_hash=parent_hash,
                accepted=True,
                steps=steps,
                promoted_cases=promoted,
            ),
            cand_val,
            inc_val,
        )

    @staticmethod
    def run_copywriting_prompts(
        *,
        harness: HarnessTree,
        provider: LLMProvider,
        snapshot: dict[str, Any] | None,
        hit_notes: list[dict[str, Any]] | None,
        voc_insight: dict[str, Any] | None,
        prompts: list[dict[str, Any]],
        skill_text: str = "",
        memory_summary: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Run copywriting prompts for a harness with optional parallelism for live LLM providers."""
        from harness_rsi.copywriting import CopywritingEngine
        from harness_rsi.products import ProductSpecSnapshot

        spec_obj = ProductSpecSnapshot.model_validate(snapshot) if snapshot else None
        cw_engine = CopywritingEngine()

        def _one(item: dict[str, Any]) -> dict[str, Any]:
            t0 = time.monotonic()
            res = cw_engine.generate(
                query=str(item["prompt"]),
                harness=harness,
                provider=provider,
                snapshot=spec_obj,
                hit_notes=hit_notes,
                voc_insight=voc_insight,
                skill_text=skill_text,
                memory_summary=memory_summary,
            )
            res["elapsed_ms"] = int((time.monotonic() - t0) * 1000)
            res["case_id"] = str(item["case_id"])
            return res

        if provider.name != "replay" and len(prompts) > 1:
            with ThreadPoolExecutor(max_workers=min(3, len(prompts))) as pool:
                return list(pool.map(_one, prompts))
        return [_one(item) for item in prompts]

    def evaluate_copywriting_candidate(
        self,
        *,
        candidate_id: str,
        candidate: HarnessTree,
        parent: HarnessTree,
        provider: LLMProvider,
        snapshot: dict[str, Any] | None,
        hit_notes: list[dict[str, Any]] | None,
        voc_insight: dict[str, Any] | None,
        prompts: list[dict[str, Any]],
        allowed_components: set[str] | None = None,
        parent_runs: list[dict[str, Any]] | None = None,
        skill_text: str = "",
        memory_summary: dict[str, Any] | None = None,
        forbidden_case_ids: set[str] | None = None,
    ) -> tuple[GateReport, ObjectiveMetrics]:
        """Two-layer Copywriting Gate: Step 0 boundary -> Step 1 100% hard 3C compliance -> Step 2 unbiased Pairwise Judge."""
        from harness_rsi.judge import LLMJudgeEvaluator

        steps: list[GateStepResult] = []
        cand_hash = candidate.content_hash()
        parent_hash = parent.content_hash()

        step0 = check_boundary_guard(
            candidate,
            parent,
            allowed_components=allowed_components,
            allow_product_numbers=True,
            forbidden_case_ids=forbidden_case_ids,
        )
        steps.append(step0)
        if not step0.passed:
            return (
                GateReport(
                    candidate_id=candidate_id,
                    candidate_hash=cand_hash,
                    parent_hash=parent_hash,
                    accepted=False,
                    steps=steps,
                    rejection_reason=step0.detail,
                ),
                compute_objective_metrics([]),
            )

        judge = LLMJudgeEvaluator()
        effective_parent_runs = (
            parent_runs
            if parent_runs is not None and len(parent_runs) == len(prompts)
            else self.run_copywriting_prompts(
                harness=parent,
                provider=provider,
                snapshot=snapshot,
                hit_notes=hit_notes,
                voc_insight=voc_insight,
                prompts=prompts,
                skill_text=skill_text,
                memory_summary=memory_summary,
            )
        )
        cand_runs = self.run_copywriting_prompts(
            harness=candidate,
            provider=provider,
            snapshot=snapshot,
            hit_notes=hit_notes,
            voc_insight=voc_insight,
            prompts=prompts,
            skill_text=skill_text,
            memory_summary=memory_summary,
        )

        hard_failures = [
            str(item["case_id"])
            for item, c_res in zip(prompts, cand_runs)
            if not c_res["compliance_report"]["passed"]
        ]
        total_tokens = sum(int(c_res.get("total_tokens", 0)) for c_res in cand_runs)

        step1_ok = len(hard_failures) == 0 and len(cand_runs) > 0
        step1 = GateStepResult(
            step="regression_suite",
            passed=step1_ok,
            detail=(
                f"hard 3C compliance passed {len(cand_runs) - len(hard_failures)}/{len(cand_runs)} prompts; "
                f"failures={hard_failures}"
            ),
            metrics={"mode": "copywriting_hard_compliance", "total": len(cand_runs), "hard_failures": hard_failures},
        )
        steps.append(step1)
        if not step1_ok:
            return (
                GateReport(
                    candidate_id=candidate_id,
                    candidate_hash=cand_hash,
                    parent_hash=parent_hash,
                    accepted=False,
                    steps=steps,
                    rejection_reason=step1.detail,
                ),
                compute_objective_metrics([]),
            )

        def _judge_one(triple: tuple[dict[str, Any], dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
            item, p_res, c_res = triple
            return judge.evaluate_copywriting_pairwise(
                query=str(item["prompt"]),
                draft_a=c_res["draft"],
                draft_b=p_res["draft"],
                spec_summary=snapshot,
                hit_examples=hit_notes,
                provider=provider,
            )

        triples = list(zip(prompts, effective_parent_runs, cand_runs))
        if provider.name != "replay" and len(triples) > 1:
            with ThreadPoolExecutor(max_workers=min(3, len(triples))) as pool:
                pw_results = list(pool.map(_judge_one, triples))
        else:
            pw_results = [_judge_one(t) for t in triples]

        cand_wins = 0
        parent_wins = 0
        ties = 0
        score_deltas: list[float] = []
        for pw in pw_results:
            sa = float(pw["score_a"])
            sb = float(pw["score_b"])
            score_deltas.append(sa - sb)
            if pw["winner"] == "A":
                cand_wins += 1
            elif pw["winner"] == "B":
                parent_wins += 1
            else:
                ties += 1

        avg_delta = round(sum(score_deltas) / max(1, len(score_deltas)), 3)
        cand_rewrites = sum(int(r["compliance_report"]["rewrite_attempts"]) for r in cand_runs)
        parent_rewrites = sum(int(r["compliance_report"]["rewrite_attempts"]) for r in effective_parent_runs)
        cand_avg_tokens = round(total_tokens / max(1, len(cand_runs)), 2)
        parent_avg_tokens = round(
            sum(int(r.get("total_tokens", 0)) for r in effective_parent_runs) / max(1, len(effective_parent_runs)),
            2,
        )
        step2_ok = (cand_wins > parent_wins and avg_delta > 0.0) or (cand_wins == parent_wins and avg_delta >= 0.15)
        step2 = GateStepResult(
            step="validation_confirm",
            passed=step2_ok,
            detail=(
                f"pairwise judge: cand_wins={cand_wins}, parent_wins={parent_wins}, ties={ties}, "
                f"avg_score_delta={avg_delta:+.3f}"
            ),
            metrics={
                "mode": "copywriting_pairwise_judge",
                "cand_wins": cand_wins,
                "parent_wins": parent_wins,
                "ties": ties,
                "avg_score_delta": avg_delta,
                "cand_rewrites": cand_rewrites,
                "parent_rewrites": parent_rewrites,
                "cand_avg_tokens": cand_avg_tokens,
                "parent_avg_tokens": parent_avg_tokens,
            },
        )
        steps.append(step2)
        if not step2_ok:
            return (
                GateReport(
                    candidate_id=candidate_id,
                    candidate_hash=cand_hash,
                    parent_hash=parent_hash,
                    accepted=False,
                    steps=steps,
                    rejection_reason=step2.detail,
                ),
                compute_objective_metrics([]),
            )

        promoted = [str(item["case_id"]) for item in prompts]
        step3 = GateStepResult(
            step="suite_promotion",
            passed=True,
            detail=f"promoted {len(promoted)} verified 3C copywriting cases",
            metrics={"promoted_cases": promoted},
        )
        steps.append(step3)
        latencies = [int(r.get("elapsed_ms", 0)) for r in cand_runs]
        metrics = ObjectiveMetrics(
            total_cases=len(cand_runs),
            passed_cases=len(cand_runs),
            pass_rate=1.0,
            p0_errors=0,
            p0_error_rate=0.0,
            runtime_failures=0,
            avg_tokens=cand_avg_tokens,
            avg_tool_calls=1.0,
            p50_latency_ms=_percentile(latencies, 0.5),
            p95_latency_ms=_percentile(latencies, 0.95),
            guardrail_interventions=sum(len(r["guardrail_interventions"]) for r in cand_runs),
            guardrail_recoveries=sum(
                1 for r in cand_runs for g in r["guardrail_interventions"] if g.get("recovered")
            ),
        )
        return (
            GateReport(
                candidate_id=candidate_id,
                candidate_hash=cand_hash,
                parent_hash=parent_hash,
                accepted=True,
                steps=steps,
                promoted_cases=promoted,
            ),
            metrics,
        )
