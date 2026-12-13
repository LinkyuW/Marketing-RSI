"""Marketing-RSI v2: Harness Recursive Self-Improvement & Production Agent Backend."""

from __future__ import annotations

from harness_rsi.models import (
    COMPONENT_FILES,
    DecisionManifesto,
    ExecutionTrace,
    ExperienceEntry,
    GateReport,
    GateStepResult,
    GuardrailIntervention,
    HarnessPatch,
    HarnessTree,
    ObjectiveMetrics,
)
from harness_rsi.seed import build_baseline_harness

__all__ = [
    "COMPONENT_FILES",
    "DecisionManifesto",
    "ExecutionTrace",
    "ExperienceEntry",
    "GateReport",
    "GateStepResult",
    "GuardrailIntervention",
    "HarnessPatch",
    "HarnessTree",
    "ObjectiveMetrics",
    "build_baseline_harness",
]
