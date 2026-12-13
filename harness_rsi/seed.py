"""Baseline v0 HarnessTree seeded from existing marketing resources + intent & RAG policies."""

from __future__ import annotations

from harness_rsi.models import HarnessTree
from medicalrsi.marketing.contracts import resource_json, resource_text


def build_baseline_harness() -> HarnessTree:
    """Build the initial v0 8-component HarnessTree."""
    solver_prompt = resource_text("solver.txt").strip()
    sop_skill = resource_json("baseline_skill.json")
    tool_guidance = {
        "schema_version": 1,
        "count_posts": {
            "purpose": "Return canonical or raw post counts for current/reference window.",
            "rules": [
                "Always pass dedupe='canonical' unless auditing duplicates.",
                "Use group_by='version' on version tasks and group_by='none' on trend tasks.",
            ],
        },
        "find_evidence": {
            "purpose": "Retrieve bounded post excerpts and post_id citations.",
            "rules": [
                "Call find_evidence for each nonzero issue window or version bucket.",
                "For group_by='version', limit must equal 5.",
            ],
        },
        "read_claims": {
            "purpose": "Read latest effective creative and terms claims for claim tasks.",
            "rules": ["Pass empty arguments {} and call only on claim tasks."],
        },
    }
    guardrails = {
        "schema_version": 1,
        "require_canonical_dedupe": True,
        "enforce_denominator_integrity": False,
        "enforce_unknown_bucket_separation": False,
        "enforce_evidence_grounding": True,
        "enforce_claim_type_preservation": True,
        "enforce_coverage_honesty": True,
        "budget_warning_ratio": 0.75,
        "max_invalid_retries": 1,
    }
    context_policy = {
        "schema_version": 1,
        "max_observation_chars": 8000,
        "retrieval_top_k": 6,
        "experience_top_k": 3,
        "compact_history_after_turns": 6,
    }
    intent_policy = {
        "schema_version": 1,
        "llm_weight": 0.45,
        "embedding_weight": 0.30,
        "pattern_weight": 0.25,
        "min_confidence": 0.35,
        "compound_threshold": 0.22,
        "escalation_keywords": ["虚假宣传", "行政处罚", "市监局", "起诉", "转人工", "P0", "大规模崩溃"],
    }
    rag_policy = {
        "schema_version": 1,
        "subquery_count": 3,
        "dense_weight": 0.55,
        "bm25_weight": 0.45,
        "rrf_k": 60,
        "top_k_per_subquery": 6,
        "rerank_top_n": 5,
    }
    return HarnessTree(
        solver_prompt=solver_prompt,
        tool_guidance=tool_guidance,
        sop_skill=sop_skill,
        guardrails=guardrails,
        context_policy=context_policy,
        experience_memory=[],
        intent_policy=intent_policy,
        rag_policy=rag_policy,
    )
