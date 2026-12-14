"""Core data models for the 8-component HarnessTree, traces, objectives, and gating."""

from __future__ import annotations

import copy
import difflib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from medicalrsi.marketing.contracts import ContractError, canonical_bytes, digest

COMPONENT_FILES: dict[str, str] = {
    "solver_prompt": "prompts/solver_system.md",
    "tool_guidance": "tool_guidance/tools.yaml",
    "sop_skill": "skills/sop.json",
    "guardrails": "guardrails/verifiers.yaml",
    "context_policy": "context/policy.yaml",
    "experience_memory": "memory/experience_library.jsonl",
    "intent_policy": "routing/intent_policy.yaml",
    "rag_policy": "rag/policy.yaml",
}


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


class ExperienceEntry(BaseModel):
    """One verified lesson persisted in Harness2-style experience memory R."""

    model_config = ConfigDict(extra="forbid")

    entry_id: str
    task_type: Literal["trend", "version", "claim", "compliance", "copywriting", "general"]
    cue: str = Field(min_length=3, max_length=240)
    lesson: str = Field(min_length=3, max_length=400)
    evidence_trace_id: str = Field(min_length=1, max_length=120)
    adopted_from_version: str = Field(min_length=1, max_length=64)
    created_at_utc: str = Field(default_factory=utc_now_iso)


class DecisionManifesto(BaseModel):
    """AHE-style falsifiable decision manifesto attached to every HarnessPatch."""

    model_config = ConfigDict(extra="forbid")

    failure_evidence: list[str] = Field(default_factory=list)
    root_cause: str = ""
    target_components: list[str] = Field(default_factory=list)
    expected_fixes: list[str] = Field(default_factory=list)
    at_risk_regressions: list[str] = Field(default_factory=list)


class HarnessPatch(BaseModel):
    """Structured multi-component patch emitted by an EvolutionStrategy."""

    model_config = ConfigDict(extra="forbid")

    rationale: str = Field(min_length=1, max_length=1000)
    inspected_traces: list[str] = Field(default_factory=list)
    manifesto: DecisionManifesto | None = None
    solver_prompt: str | None = None
    tool_guidance: dict[str, Any] | None = None
    sop_skill: dict[str, Any] | None = None
    guardrails: dict[str, Any] | None = None
    context_policy: dict[str, Any] | None = None
    intent_policy: dict[str, Any] | None = None
    rag_policy: dict[str, Any] | None = None
    append_experience: list[ExperienceEntry] = Field(default_factory=list)


class HarnessTree(BaseModel):
    """8-component evolvable execution harness around a frozen backbone model."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    solver_prompt: str = Field(min_length=1)
    tool_guidance: dict[str, Any]
    sop_skill: dict[str, Any]
    guardrails: dict[str, Any]
    context_policy: dict[str, Any]
    experience_memory: list[ExperienceEntry] = Field(default_factory=list)
    intent_policy: dict[str, Any] = Field(default_factory=dict)
    rag_policy: dict[str, Any] = Field(default_factory=dict)

    def canonical_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def content_hash(self) -> str:
        """Deterministic SHA-256 content address over all 8 components."""
        return digest(self.canonical_dict())

    def to_files(self) -> dict[str, str]:
        """Serialize the 8 components to canonical relative file paths."""
        memory_lines = "".join(
            json.dumps(entry.model_dump(mode="json"), ensure_ascii=False, sort_keys=True) + "\n"
            for entry in self.experience_memory
        )
        return {
            COMPONENT_FILES["solver_prompt"]: self.solver_prompt.rstrip() + "\n",
            COMPONENT_FILES["tool_guidance"]: yaml.safe_dump(self.tool_guidance, allow_unicode=True, sort_keys=True),
            COMPONENT_FILES["sop_skill"]: json.dumps(self.sop_skill, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            COMPONENT_FILES["guardrails"]: yaml.safe_dump(self.guardrails, allow_unicode=True, sort_keys=True),
            COMPONENT_FILES["context_policy"]: yaml.safe_dump(self.context_policy, allow_unicode=True, sort_keys=True),
            COMPONENT_FILES["experience_memory"]: memory_lines,
            COMPONENT_FILES["intent_policy"]: yaml.safe_dump(self.intent_policy, allow_unicode=True, sort_keys=True),
            COMPONENT_FILES["rag_policy"]: yaml.safe_dump(self.rag_policy, allow_unicode=True, sort_keys=True),
        }

    def write_to_dir(self, root: Path) -> None:
        """Persist all 8 component files atomically under root."""
        root = Path(root)
        for rel_path, content in self.to_files().items():
            target = root / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".tmp")
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(target)

    @classmethod
    def from_files(cls, root: Path) -> HarnessTree:
        """Reconstruct and validate a HarnessTree from a directory on disk."""
        root = Path(root)
        missing = [rel for rel in COMPONENT_FILES.values() if not (root / rel).is_file()]
        if missing:
            raise ContractError(f"harness directory missing files: {missing}")
        solver_prompt = (root / COMPONENT_FILES["solver_prompt"]).read_text(encoding="utf-8").strip()
        tool_guidance = yaml.safe_load((root / COMPONENT_FILES["tool_guidance"]).read_text(encoding="utf-8"))
        sop_skill = json.loads((root / COMPONENT_FILES["sop_skill"]).read_text(encoding="utf-8"))
        guardrails = yaml.safe_load((root / COMPONENT_FILES["guardrails"]).read_text(encoding="utf-8"))
        context_policy = yaml.safe_load((root / COMPONENT_FILES["context_policy"]).read_text(encoding="utf-8"))
        intent_policy = yaml.safe_load((root / COMPONENT_FILES["intent_policy"]).read_text(encoding="utf-8"))
        rag_policy = yaml.safe_load((root / COMPONENT_FILES["rag_policy"]).read_text(encoding="utf-8"))
        raw_memory = (root / COMPONENT_FILES["experience_memory"]).read_text(encoding="utf-8")
        memory = [
            ExperienceEntry.model_validate_json(line)
            for line in raw_memory.splitlines()
            if line.strip()
        ]
        return cls(
            solver_prompt=solver_prompt,
            tool_guidance=tool_guidance,
            sop_skill=sop_skill,
            guardrails=guardrails,
            context_policy=context_policy,
            experience_memory=memory,
            intent_policy=intent_policy,
            rag_policy=rag_policy,
        )

    def component_bytes(self) -> dict[str, bytes]:
        data = self.canonical_dict()
        return {name: canonical_bytes(data[name]) for name in COMPONENT_FILES}

    def changed_components(self, other: HarnessTree) -> list[str]:
        """Return component names whose canonical bytes differ from other."""
        mine = self.component_bytes()
        theirs = other.component_bytes()
        return [name for name in COMPONENT_FILES if mine[name] != theirs[name]]

    def diff_from(self, other: HarnessTree) -> dict[str, str]:
        """Compute unified diffs per changed file relative to other."""
        old_files = other.to_files()
        new_files = self.to_files()
        diffs: dict[str, str] = {}
        for rel_path in COMPONENT_FILES.values():
            old_text = old_files[rel_path]
            new_text = new_files[rel_path]
            if old_text == new_text:
                continue
            lines = difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
            )
            diffs[rel_path] = "".join(lines)
        return diffs

    def apply_patch(self, patch: HarnessPatch) -> HarnessTree:
        """Apply a HarnessPatch without mutating self."""
        data = copy.deepcopy(self.canonical_dict())
        if patch.solver_prompt is not None:
            data["solver_prompt"] = patch.solver_prompt.strip()
        if patch.tool_guidance is not None:
            data["tool_guidance"] = copy.deepcopy(patch.tool_guidance)
        if patch.sop_skill is not None:
            data["sop_skill"] = copy.deepcopy(patch.sop_skill)
        if patch.guardrails is not None:
            data["guardrails"] = copy.deepcopy(patch.guardrails)
        if patch.context_policy is not None:
            data["context_policy"] = copy.deepcopy(patch.context_policy)
        if patch.intent_policy is not None:
            data["intent_policy"] = copy.deepcopy(patch.intent_policy)
        if patch.rag_policy is not None:
            data["rag_policy"] = copy.deepcopy(patch.rag_policy)
        existing_ids = {row["entry_id"] for row in data["experience_memory"]}
        for entry in patch.append_experience:
            if entry.entry_id not in existing_ids:
                data["experience_memory"].append(entry.model_dump(mode="json"))
                existing_ids.add(entry.entry_id)
        return HarnessTree.model_validate(data)


class GuardrailIntervention(BaseModel):
    """Audit event emitted by deterministic guardrail middleware during runtime."""

    model_config = ConfigDict(extra="forbid")

    rule: str
    action: Literal["warn", "reject_and_retry", "sanitize"]
    detail: str
    step_index: int
    recovered: bool = False


class ExecutionTrace(BaseModel):
    """Complete execution trace and telemetry for one runtime episode."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    task_type: str
    harness_hash: str
    status: str
    answer: dict[str, Any] | None = None
    steps: list[dict[str, Any]] = Field(default_factory=list)
    guardrail_interventions: list[GuardrailIntervention] = Field(default_factory=list)
    model_calls: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_prompt_tokens: int = 0
    compacted_turns: int = 0
    estimated_cost_usd: float = 0.0
    elapsed_ms: int = 0
    grade: dict[str, Any] | None = None
    otel_attributes: dict[str, Any] = Field(default_factory=dict)


class ObjectiveMetrics(BaseModel):
    """Multi-objective summary used by GEPA Pareto selection and 4-step gating."""

    model_config = ConfigDict(extra="forbid")

    total_cases: int
    passed_cases: int
    pass_rate: float
    p0_errors: int
    p0_error_rate: float
    runtime_failures: int
    avg_tokens: float
    avg_tool_calls: float
    p50_latency_ms: int
    p95_latency_ms: int
    guardrail_interventions: int = 0
    guardrail_recoveries: int = 0

    def objective_vector(self) -> tuple[float, float, float, float]:
        """Higher-is-better 4D vector: (pass_rate, -p0_error_rate, -avg_tokens, -p95_latency_ms)."""
        return (
            round(self.pass_rate, 6),
            round(-self.p0_error_rate, 6),
            round(-self.avg_tokens, 2),
            float(-self.p95_latency_ms),
        )

    def dominates(self, other: ObjectiveMetrics) -> bool:
        """True iff self >= other on all objectives and strictly > on at least one."""
        mine = self.objective_vector()
        theirs = other.objective_vector()
        return all(a >= b for a, b in zip(mine, theirs)) and any(a > b for a, b in zip(mine, theirs))


class GateStepResult(BaseModel):
    """Outcome of one stage in the 4-step Auto-Harness safety/regression gate."""

    model_config = ConfigDict(extra="forbid")

    step: Literal["boundary_guard", "regression_suite", "validation_confirm", "suite_promotion"]
    passed: bool
    detail: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class GateReport(BaseModel):
    """Full auditable gate report attached to every evaluated candidate harness."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    candidate_hash: str
    parent_hash: str
    accepted: bool
    steps: list[GateStepResult]
    promoted_cases: list[str] = Field(default_factory=list)
    rejection_reason: str | None = None
