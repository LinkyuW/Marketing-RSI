"""Pluggable Harness RSI evolution strategies (Harness2 PPC and Copywriting Experience Distillation)."""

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
from harness_rsi.evolution.harness2 import Harness2PPCStrategy

__all__ = [
    "CandidateRecord",
    "CopywritingEvoStrategy",
    "EvolutionContext",
    "EvolutionEngine",
    "EvolutionEvent",
    "EvolutionResult",
    "EvolutionStrategy",
    "Harness2PPCStrategy",
    "build_strategy",
]


def build_strategy(name: str) -> EvolutionStrategy:
    """Instantiate one of the built-in Harness RSI strategies by name."""
    if name == "harness2_ppc":
        return Harness2PPCStrategy()
    if name == "copywriting_evo":
        return CopywritingEvoStrategy()
    raise ValueError(f"unknown evolution strategy: {name}")
