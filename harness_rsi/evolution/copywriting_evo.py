"""CopywritingEvoStrategy: product-scoped writing style & anti-flop experience distillation for 3C Xiaohongshu."""

from __future__ import annotations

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
        "experience_cues": {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "cue": {"type": "string"},
                    "lesson": {"type": "string"},
                },
                "required": ["cue", "lesson"],
                "additionalProperties": False,
            },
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
    "required": ["rationale", "experience_cues", "manifesto"],
    "additionalProperties": False,
}


class CopywritingEvoStrategy(EvolutionStrategy):
    """Distills product-scoped writing style, anti-flop, and human-feedback rules into experience_memory only."""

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
        hit_notes = extra.get("hit_notes") or []
        flop_notes = extra.get("flop_notes") or []
        backfire = voc_insight.get("backfire_claims") or []
        prior_attempts = summarize_prior_attempts(archive)

        proposals: list[tuple[str, HarnessTree, HarnessPatch]] = []

        if ctx.provider.name != "replay":
            try:
                sys_prompt = (
                    "You are distilling reusable Xiaohongshu 3C copywriting craft rules into product-scoped experience_memory. "
                    "Do NOT repeat raw hardware specs or raw VOC topics already injected per request. "
                    "Instead, analyze Hit vs Flop diagnoses, backfire patterns, operator reviewed_feedback (highest priority), "
                    "and prior_attempts, then distill 2-3 high-leverage, reusable writing craft / tone / anti-flop / human-preference "
                    "experience_cues (each lesson <= 140 Chinese chars) that make drafts sound more human, eliminate store-ad tone, "
                    "and preserve Hit structure and operator preferences. Target ONLY experience_memory."
                )
                user_payload = {
                    "product_id": product_id,
                    "hit_diagnoses": [str(n.get("human_diagnosis", ""))[:220] for n in hit_notes[:4] if n.get("human_diagnosis")],
                    "flop_diagnoses": [str(n.get("human_diagnosis", ""))[:220] for n in flop_notes[:4] if n.get("human_diagnosis")],
                    "backfire_cues": [
                        {
                            "lesson_cue": str(b.get("lesson_cue", ""))[:140],
                            "excerpt": str(b.get("text", ""))[:100],
                        }
                        for b in backfire[:4]
                    ],
                    "reviewed_feedback": ctx.reviewed_feedback[:6],
                    "prior_attempts": prior_attempts,
                }
                reply = ctx.provider.complete(
                    "propose",
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                    ],
                    COPYWRITING_PATCH_SCHEMA,
                    {"round": round_number, "timeout": 60},
                ).payload
                entries = [
                    ExperienceEntry(
                        entry_id=f"EXP-CW-R{round_number}-{idx}",
                        task_type="copywriting",
                        cue=str(c["cue"]).strip()[:220],
                        lesson=str(c["lesson"]).strip()[:280],
                        evidence_trace_id=f"product:{product_id}:llm-r{round_number}",
                        adopted_from_version=parent_rec.version,
                    )
                    for idx, c in enumerate(reply.get("experience_cues", [])[:3], start=1)
                    if str(c.get("cue", "")).strip() and str(c.get("lesson", "")).strip()
                ]
                if entries:
                    man_raw = reply.get("manifesto") or {}
                    patch = HarnessPatch(
                        rationale=str(reply.get("rationale") or "Product-scoped writing craft distillation"),
                        manifesto=DecisionManifesto(
                            failure_evidence=[str(x) for x in man_raw.get("failure_evidence", [])],
                            root_cause=str(man_raw.get("root_cause", "")),
                            target_components=["experience_memory"],
                            expected_fixes=[str(x) for x in man_raw.get("expected_fixes", [])],
                            at_risk_regressions=[str(x) for x in man_raw.get("at_risk_regressions", [])],
                        ),
                        append_experience=entries,
                    )
                    proposals.append((parent_rec.candidate_id, parent.apply_patch(patch), patch))
            except (ValueError, KeyError, TypeError, RuntimeError):
                pass

            # Only emit a 2nd live candidate when operator reviewed_feedback exists
            if ctx.reviewed_feedback and ctx.candidates_per_round >= 2:
                fb_entries: list[ExperienceEntry] = []
                for idx, fb in enumerate(ctx.reviewed_feedback[:3], start=1):
                    fb_id = str(fb.get("feedback_id") or f"fb-{idx}")
                    fb_cue = str(fb.get("issue") or "人工反馈写作偏好").strip()[:220]
                    fb_lesson = str(fb.get("correction") or "按人工审稿偏好调整口吻与结构").strip()[:280]
                    fb_entries.append(
                        ExperienceEntry(
                            entry_id=f"EXP-CW-FB-R{round_number}-{idx}",
                            task_type="copywriting",
                            cue=fb_cue,
                            lesson=fb_lesson,
                            evidence_trace_id=f"product:{product_id}:feedback-{fb_id}",
                            adopted_from_version=parent_rec.version,
                        )
                    )
                if fb_entries:
                    fb_patch = HarnessPatch(
                        rationale=f"Distill operator reviewed_feedback into product-scoped experience_memory for {product_id}",
                        inspected_traces=[str(fb.get("feedback_id") or "fb-manual") for fb in ctx.reviewed_feedback[:3]],
                        manifesto=DecisionManifesto(
                            failure_evidence=[e.cue[:100] for e in fb_entries],
                            root_cause="人工审稿打回的风格/表达偏好尚未沉淀为产品级经验条目。",
                            target_components=["experience_memory"],
                            expected_fixes=["operator_preference_alignment"],
                            at_risk_regressions=[],
                        ),
                        append_experience=fb_entries,
                    )
                    proposals.append((parent_rec.candidate_id, parent.apply_patch(fb_patch), fb_patch))

            return proposals[: max(1, ctx.candidates_per_round)]

        # Offline replay mode: 1 deterministic candidate touching ONLY product-scoped experience_memory
        replay_entries: list[ExperienceEntry] = []
        idx = 1
        if ctx.reviewed_feedback:
            fb = ctx.reviewed_feedback[0]
            replay_entries.append(
                ExperienceEntry(
                    entry_id=f"EXP-CW-R{round_number}-{idx}",
                    task_type="copywriting",
                    cue=str(fb.get("issue") or "人工反馈口吻偏硬广").strip()[:220],
                    lesson=str(fb.get("correction") or "改为真实体验分享口吻").strip()[:280],
                    evidence_trace_id=f"product:{product_id}:replay",
                    adopted_from_version=parent_rec.version,
                )
            )
            idx += 1
        if flop_notes and flop_notes[0].get("human_diagnosis"):
            diag_lesson = str(flop_notes[0]["human_diagnosis"]).strip()[:280]
            for bad in ("全网最强", "行业第一", "绝对", "唯一", "最佳", "顶级", "国家级", "100%不", "永不卡顿", "永久免费"):
                diag_lesson = diag_lesson.replace(bad, "夸大")
            replay_entries.append(
                ExperienceEntry(
                    entry_id=f"EXP-CW-R{round_number}-{idx}",
                    task_type="copywriting",
                    cue=f"规避 Flop 笔记写法：{str(flop_notes[0].get('title', '低互动笔记'))[:80]}",
                    lesson=diag_lesson,
                    evidence_trace_id=f"product:{product_id}:replay",
                    adopted_from_version=parent_rec.version,
                )
            )
            idx += 1
        if backfire:
            replay_entries.append(
                ExperienceEntry(
                    entry_id=f"EXP-CW-R{round_number}-{idx}",
                    task_type="copywriting",
                    cue=str(backfire[0].get("text") or "评论区打脸避坑")[:160],
                    lesson=str(backfire[0].get("lesson_cue") or "坦诚写清适用条件与产品取舍").strip()[:280],
                    evidence_trace_id=f"product:{product_id}:replay",
                    adopted_from_version=parent_rec.version,
                )
            )
        if not replay_entries:
            replay_entries.append(
                ExperienceEntry(
                    entry_id=f"EXP-CW-R{round_number}-1",
                    task_type="copywriting",
                    cue=f"{product_id} 真实种草口吻与边界表达",
                    lesson="保持第一人称场景叙事，坦诚取舍与适用边界，避免硬广通稿感。",
                    evidence_trace_id=f"product:{product_id}:replay",
                    adopted_from_version=parent_rec.version,
                )
            )

        replay_patch = HarnessPatch(
            rationale=f"Distill product-scoped anti-flop & feedback lessons into experience_memory for {product_id}",
            inspected_traces=[str(b.get("item_id")) for b in backfire[:2] if b.get("item_id")],
            manifesto=DecisionManifesto(
                failure_evidence=[e.cue[:100] for e in replay_entries[:2]],
                root_cause="历史 Flop 诊断、反噬教训与人工偏好尚未按产品隔离沉淀到经验库。",
                target_components=["experience_memory"],
                expected_fixes=["copywriting_style_fidelity", "voc_backfire_avoidance"],
                at_risk_regressions=[],
            ),
            append_experience=replay_entries,
        )
        proposals.append((parent_rec.candidate_id, parent.apply_patch(replay_patch), replay_patch))
        return proposals[: max(1, ctx.candidates_per_round)]
