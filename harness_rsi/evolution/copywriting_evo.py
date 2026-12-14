"""CopywritingEvoStrategy: 3C Xiaohongshu copywriting self-evolution driven by VOC comments, Hit/Flop pairs & human feedback."""

from __future__ import annotations

import copy
import json
from typing import Any

from harness_rsi.evolution.base import (
    CandidateRecord,
    EvolutionContext,
    EvolutionStrategy,
    summarize_prior_attempts,
)
from harness_rsi.models import (
    DecisionManifesto,
    ExecutionTrace,
    ExperienceEntry,
    HarnessPatch,
    HarnessTree,
)

COPYWRITING_PATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "add_sop_notes": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "max_invalid_retries": {"type": "integer", "minimum": 1, "maximum": 5},
        "rag_rerank_top_n": {"type": "integer", "minimum": 3, "maximum": 12},
        "rag_subquery_count": {"type": "integer", "minimum": 2, "maximum": 6},
        "experience_cues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cue": {"type": "string"},
                    "lesson": {"type": "string"},
                },
                "required": ["cue", "lesson"],
                "additionalProperties": False,
            },
            "maxItems": 3,
        },
        "manifesto": {
            "type": "object",
            "properties": {
                "failure_evidence": {"type": "array", "items": {"type": "string"}},
                "root_cause": {"type": "string"},
                "target_components": {"type": "array", "items": {"type": "string"}},
                "expected_fixes": {"type": "array", "items": {"type": "string"}},
                "at_risk_regressions": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["failure_evidence", "root_cause", "target_components", "expected_fixes"],
            "additionalProperties": False,
        },
    },
    "required": ["rationale", "add_sop_notes", "manifesto"],
    "additionalProperties": False,
}


class CopywritingEvoStrategy(EvolutionStrategy):
    """Evolves 3C copywriting SOP, guardrails, RAG weights, and Experience Library R from VOC + human feedback."""

    name = "copywriting_evo"

    def propose_candidates(
        self,
        round_number: int,
        archive: list[CandidateRecord],
        harnesses: dict[str, HarnessTree],
        feedback_traces: dict[str, list[ExecutionTrace]],
        ctx: EvolutionContext,
    ) -> list[tuple[str, HarnessTree, HarnessPatch]]:
        del feedback_traces
        accepted = [r for r in archive if r.accepted]
        parent_rec = accepted[-1] if accepted else archive[0]
        parent = harnesses[parent_rec.candidate_id]

        extra = ctx.extra or {}
        product_id = str(extra.get("product_id") or "lenovo_tianxi_ai_2026")
        voc_insight = extra.get("voc_insight") or {}
        flop_notes = extra.get("flop_notes") or []
        pain_topics = [p.get("topic", "产品实测") for p in voc_insight.get("top_pain_questions", [])[:3]]
        backfire = voc_insight.get("backfire_claims") or []
        prior_attempts = summarize_prior_attempts(archive)

        proposals: list[tuple[str, HarnessTree, HarnessPatch]] = []

        # Live OpenAI/DeepSeek proposer when provider is not replay
        if ctx.provider.name != "replay":
            try:
                sys_prompt = (
                    "You are evolving a 3C hardware Xiaohongshu copywriting HarnessTree. "
                    "Analyze VOC backfire claims, pain questions, Flop diagnoses, human feedback, and prior_attempts, "
                    "then emit a JSON patch with DecisionManifesto targeting sop_skill notes, guardrails, rag_policy, and experience cues."
                )
                user_payload = {
                    "product_id": product_id,
                    "pain_topics": pain_topics,
                    "backfire_claims": backfire[:4],
                    "flop_diagnoses": [n.get("human_diagnosis", "") for n in flop_notes[:3]],
                    "reviewed_feedback": ctx.reviewed_feedback[:4],
                    "prior_attempts": prior_attempts,
                }
                reply = ctx.provider.complete(
                    "propose",
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)}],
                    COPYWRITING_PATCH_SCHEMA,
                    {"round": round_number, "timeout": 35},
                ).payload
                sop = copy.deepcopy(parent.sop_skill)
                notes = list(sop.get("notes", []))
                for note in reply.get("add_sop_notes", []):
                    cleaned = str(note).strip()[:190]
                    if cleaned and cleaned not in notes and len(notes) < 6:
                        notes.append(cleaned)
                sop["notes"] = notes[:6]
                guard = copy.deepcopy(parent.guardrails)
                guard["enforce_claim_type_preservation"] = True
                if "max_invalid_retries" in reply:
                    guard["max_invalid_retries"] = int(reply["max_invalid_retries"])
                rag_p = copy.deepcopy(parent.rag_policy)
                if "rag_rerank_top_n" in reply:
                    rag_p["rerank_top_n"] = int(reply["rag_rerank_top_n"])
                if "rag_subquery_count" in reply:
                    rag_p["subquery_count"] = int(reply["rag_subquery_count"])
                entries = [
                    ExperienceEntry(
                        entry_id=f"EXP-CW-R{round_number}-{idx}",
                        task_type="copywriting",
                        cue=str(c["cue"])[:220],
                        lesson=str(c["lesson"])[:380],
                        evidence_trace_id=f"voc:{product_id}",
                        adopted_from_version=parent_rec.version,
                    )
                    for idx, c in enumerate(reply.get("experience_cues", []), start=1)
                ]
                man_raw = reply.get("manifesto") or {}
                patch = HarnessPatch(
                    rationale=str(reply.get("rationale") or "DeepSeek VOC-driven 3C copywriting evolution"),
                    manifesto=DecisionManifesto(
                        failure_evidence=[str(x) for x in man_raw.get("failure_evidence", [])],
                        root_cause=str(man_raw.get("root_cause", "")),
                        target_components=[str(x) for x in man_raw.get("target_components", [])],
                        expected_fixes=[str(x) for x in man_raw.get("expected_fixes", [])],
                        at_risk_regressions=[str(x) for x in man_raw.get("at_risk_regressions", [])],
                    ),
                    sop_skill=sop,
                    guardrails=guard,
                    rag_policy=rag_p,
                    append_experience=entries,
                )
                proposals.append((parent_rec.candidate_id, parent.apply_patch(patch), patch))
            except (ValueError, KeyError, TypeError, RuntimeError):
                pass

        # Deterministic candidate 1: VOC pain-point hook + spec condition SOP + backfire experience memory
        sop1 = copy.deepcopy(parent.sop_skill)
        notes1 = list(sop1.get("notes", []))
        pain_label = "、".join(pain_topics[:2]) if pain_topics else "噪音续航与机型适配"
        new_notes1 = [
            f"前三行先回应近期评论高频痛点（{pain_label}），禁止参数说明书开头。",
            "引用算力/续航等实测数值必须紧跟适配机型或150nit测试前提，严禁过期话术。",
        ]
        for n in new_notes1:
            if n[:190] not in notes1 and len(notes1) < 6:
                notes1.append(n[:190])
        sop1["notes"] = notes1[:6]

        guard1 = copy.deepcopy(parent.guardrails)
        guard1["enforce_claim_type_preservation"] = True
        guard1["enforce_evidence_grounding"] = True
        guard1["max_invalid_retries"] = max(2, int(guard1.get("max_invalid_retries", 1)))

        exp1: list[ExperienceEntry] = [
            ExperienceEntry(
                entry_id=f"EXP-CW-VOC-R{round_number}-1",
                task_type="copywriting",
                cue=f"{product_id} 评论区痛点回应 ({pain_label})",
                lesson="把评论区追问的真实使用顾虑（风扇声/老款适配/断网续航）前置为首段种草钩子，提升真实感并避免打脸。",
                evidence_trace_id=backfire[0]["item_id"] if backfire else f"voc:{product_id}",
                adopted_from_version=parent_rec.version,
            )
        ]
        if backfire:
            exp1.append(
                ExperienceEntry(
                    entry_id=f"EXP-CW-BF-R{round_number}-2",
                    task_type="copywriting",
                    cue=str(backfire[0].get("text", "评论区质疑条件缺失"))[:120],
                    lesson=str(backfire[0].get("lesson_cue") or "务必标注实测前提与适配机型限制"),
                    evidence_trace_id=str(backfire[0].get("item_id") or f"voc:{product_id}"),
                    adopted_from_version=parent_rec.version,
                )
            )
        patch1 = HarnessPatch(
            rationale="Inject live XHS comment-section pain points into SOP, harden 3C prerequisite guardrails, and distill VOC backfire lessons into Experience Library R",
            inspected_traces=[str(b.get("item_id")) for b in backfire[:2]],
            manifesto=DecisionManifesto(
                failure_evidence=[str(b.get("text", ""))[:100] for b in backfire[:2]] or ["历史 Flop 笔记缺少痛点钩子与前置条件"],
                root_cause="基线 SOP 仅约束统计查数，缺少 3C 种草痛点开篇规则及评论区打脸避坑经验。",
                target_components=["sop_skill", "guardrails", "experience_memory"],
                expected_fixes=["copywriting_hard_compliance", "voc_painpoint_alignment"],
                at_risk_regressions=["avg_tokens"],
            ),
            sop_skill=sop1,
            guardrails=guard1,
            append_experience=exp1,
        )
        proposals.append((parent_rec.candidate_id, parent.apply_patch(patch1), patch1))

        # Deterministic candidate 2: Tune RAG + context compaction alongside SOP/guardrails
        rag2 = copy.deepcopy(parent.rag_policy)
        rag2["subquery_count"] = min(6, max(3, int(rag2.get("subquery_count", 3)) + 1))
        rag2["rerank_top_n"] = min(10, max(6, int(rag2.get("rerank_top_n", 5)) + 1))
        cp2 = copy.deepcopy(parent.context_policy)
        cp2["compact_history_after_turns"] = 4
        patch2 = HarnessPatch(
            rationale="Expand Hybrid RAG top-N & multi-query recall for active ProductSpecSnapshot + Hit notes + VOC pain cards",
            inspected_traces=[str(n.get("note_id")) for n in flop_notes[:2]],
            manifesto=DecisionManifesto(
                failure_evidence=["爆款结构与最新评论痛点在默认 top_n=5 下容易被挤出"],
                root_cause="RAG 检索窗口偏窄且未同步融合人设改写经验。",
                target_components=["sop_skill", "guardrails", "rag_policy", "context_policy", "experience_memory"],
                expected_fixes=["copywriting_hard_compliance", "hit_style_fidelity"],
                at_risk_regressions=["latency_p95"],
            ),
            sop_skill=sop1,
            guardrails=guard1,
            rag_policy=rag2,
            context_policy=cp2,
            append_experience=exp1,
        )
        proposals.append((parent_rec.candidate_id, parent.apply_patch(patch2), patch2))

        # Deterministic candidate 3: Human feedback alignment focus
        if ctx.reviewed_feedback:
            fb_cue = str(ctx.reviewed_feedback[0].get("issue", "人工反馈口吻偏硬广"))[:160]
            fb_lesson = str(ctx.reviewed_feedback[0].get("correction", "改为真实体验分享口吻"))[:280]
            exp3 = [
                *exp1,
                ExperienceEntry(
                    entry_id=f"EXP-CW-FB-R{round_number}-3",
                    task_type="copywriting",
                    cue=fb_cue,
                    lesson=fb_lesson,
                    evidence_trace_id=str(ctx.reviewed_feedback[0].get("feedback_id", "fb-manual")),
                    adopted_from_version=parent_rec.version,
                ),
            ]
            patch3 = HarnessPatch(
                rationale=f"Incorporate reviewed operator copywriting feedback ({fb_cue[:40]})",
                manifesto=DecisionManifesto(
                    failure_evidence=[fb_cue],
                    root_cause="缺少人工审稿偏好条目注入经验库 R。",
                    target_components=["sop_skill", "guardrails", "experience_memory"],
                    expected_fixes=["operator_preference_alignment"],
                    at_risk_regressions=[],
                ),
                sop_skill=sop1,
                guardrails=guard1,
                append_experience=exp3,
            )
            proposals.append((parent_rec.candidate_id, parent.apply_patch(patch3), patch3))

        return proposals[: max(1, ctx.candidates_per_round)]
