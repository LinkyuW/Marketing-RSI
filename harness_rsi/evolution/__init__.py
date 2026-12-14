"""Pluggable Harness RSI evolution strategies (Meta-Harness, GEPA Pareto, Harness2 PPC)."""

from __future__ import annotations

from harness_rsi.evolution.base import (
    CandidateRecord,
    EvolutionContext,
    EvolutionEngine,
    EvolutionEvent,
    EvolutionResult,
    EvolutionStrategy,
)
from harness_rsi.evolution.copywriting_evo import CopywritingEvoStrategy
from harness_rsi.evolution.gepa import GEPAParetoStrategy, compute_pareto_frontier
from harness_rsi.evolution.harness2 import Harness2PPCStrategy
from harness_rsi.evolution.meta_harness import MetaHarnessStrategy

__all__ = [
    "CandidateRecord",
    "CopywritingEvoStrategy",
    "EvolutionContext",
    "EvolutionEngine",
    "EvolutionEvent",
    "EvolutionResult",
    "EvolutionStrategy",
    "GEPAParetoStrategy",
    "Harness2PPCStrategy",
    "MetaHarnessStrategy",
    "build_strategy",
    "compute_pareto_frontier",
]


def build_strategy(name: str) -> EvolutionStrategy:
    """Instantiate one of the built-in Harness RSI strategies by name."""
    if name == "meta_harness":
        return MetaHarnessStrategy()
    if name == "gepa_pareto":
        return GEPAParetoStrategy()
    if name == "harness2_ppc":
        return Harness2PPCStrategy()
    if name == "copywriting_evo":
        return CopywritingEvoStrategy()
    raise ValueError(f"unknown evolution strategy: {name}")
