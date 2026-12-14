"""3C Hardware Xiaohongshu Copywriter + Deterministic Guardrail & Rewrite Loop."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from harness_rsi.models import GuardrailIntervention, HarnessTree
from harness_rsi.products import ProductSpecSnapshot, snapshot_summary_dict
from harness_rsi.providers import LLMProvider

FORBIDDEN_3C_HYPERBOLE: tuple[str, ...] = (
    "全网最强",
    "行业第一",
    "第一",
    "绝对",
    "唯一",
    "最佳",
    "顶级",
    "国家级",
    "100%不",
    "绝对静音",
    "永不卡顿",
    "永久有效",
    "永久免费",
)

COPYWRITING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "titles": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 5},
        "cover_text": {"type": "string"},
        "body": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 8},
        "persona": {"type": "string"},
        "grounded_spec_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["titles", "cover_text", "body", "tags", "persona", "grounded_spec_ids"],
    "additionalProperties": False,
}


class CopywritingDraft(BaseModel):
    """Structured Xiaohongshu 3C hardware note draft."""

    model_config = ConfigDict(extra="forbid")

    titles: list[str] = Field(min_length=1, max_length=6)
    cover_text: str = ""
    body: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    persona: str = "真实职场打工人测评口吻"
    grounded_spec_ids: list[str] = Field(default_factory=list)


class CopywritingComplianceReport(BaseModel):
    """Result of deterministic 3C copywriting & compliance guardrails."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    violations: list[dict[str, str]] = Field(default_factory=list)
    checked_spec_revision: str | None = None
    rewrite_attempts: int = 0


def _static_copywriter_prefix(harness: HarnessTree) -> str:
    """KV-cache-safe static system prefix derived strictly from HarnessTree."""
    sop_notes = "; ".join(str(n) for n in (harness.sop_skill or {}).get("notes", []))
    return (
        f"{harness.solver_prompt}\n\n"
        "Role: Lenovo / 3C Hardware Xiaohongshu Copywriter.\n"
        "Requirements:\n"
        "- Output valid JSON matching the copywriting schema (titles, cover_text, body, tags, persona, grounded_spec_ids).\n"
        "- Start the body with a relatable user pain-point hook in the first 3 lines.\n"
        "- Never use ad-law hyperbole or deprecated/unreleased claims.\n"
        "- Always attach required model/test conditions for numeric specs.\n"
        f"- Active SOP rules: {sop_notes}"
    ).strip()


def _extract_numeric_tokens(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?\s*(?:TOPS|小时|Wh|nit|W|GB|TB)", text, flags=re.IGNORECASE)


def verify_copywriting_draft(
    draft: CopywritingDraft,
    snapshot: ProductSpecSnapshot | None,
    harness: HarnessTree,
) -> list[dict[str, str]]:
    """Run deterministic 3C compliance, deprecated-claim, condition-grounding, and structure checks."""
    violations: list[dict[str, str]] = []
    full_text = "\n".join([*draft.titles, draft.cover_text, draft.body, *draft.tags])

    # 1. Structure checks
    if len(draft.titles) < 3:
        violations.append({"rule": "xhs_structure_titles", "detail": "需要提供至少 3 个小红书备选标题"})
    for idx, title in enumerate(draft.titles, start=1):
        if len(title.strip()) > 20:
            violations.append({"rule": "xhs_title_length", "detail": f"第 {idx} 个标题超过 20 字上限: {title}"})
    if len(draft.body.strip()) < 60:
        violations.append({"rule": "xhs_body_length", "detail": "正文过短（不少于 60 字）"})
    if len(draft.tags) < 3:
        violations.append({"rule": "xhs_tags_count", "detail": "至少需要 3 个小红书 #标签"})

    # 2. Ad-Law & 3C hyperbole check
    for word in FORBIDDEN_3C_HYPERBOLE:
        if word in full_text:
            violations.append(
                {
                    "rule": "ad_law_forbidden_hyperbole",
                    "detail": f"命中广告法/3C绝对化禁用词「{word}」，请改用客观体验描述",
                }
            )

    if snapshot is None:
        return violations

    # 3. Deprecated claims check
    for dep in snapshot.deprecated_claims:
        if dep and dep in full_text:
            violations.append(
                {
                    "rule": "deprecated_claim_blocked",
                    "detail": f"命中已下线/废弃口径「{dep}」，严禁在最新文案中出现",
                }
            )

    # 4. Pending unreleased features check
    for spec in snapshot.verified_specs:
        if spec.approval_status == "pending_do_not_publish":
            key_phrase = spec.topic.split("（", 1)[0].strip()
            if (
                key_phrase
                and len(key_phrase) >= 3
                and key_phrase in full_text
                and not any(neg in full_text for neg in ("暂不支持", "敬请期待", "尚未"))
            ):
                violations.append(
                    {
                        "rule": "pending_feature_blocked",
                        "detail": f"提及未上线功能「{key_phrase}」（approval_status=pending_do_not_publish），禁止提前承诺",
                    }
                )

    # 5. Approved spec prerequisite conditions & numeric grounding check
    guard_cfg = harness.guardrails or {}
    if guard_cfg.get("enforce_claim_type_preservation", True):
        for spec in snapshot.verified_specs:
            if spec.approval_status != "approved" or not spec.must_include_condition:
                continue
            spec_nums = _extract_numeric_tokens(spec.value)
            topic_stem = spec.topic.split("（", 1)[0].strip()
            spec_used = (spec.claim_id in draft.grounded_spec_ids) or any(n.lower() in full_text.lower() for n in spec_nums) or (
                len(topic_stem) >= 3 and topic_stem in full_text
            )
            if (
                spec_used
                and spec.condition_keywords
                and not any(kw.lower() in full_text.lower() for kw in spec.condition_keywords)
            ):
                violations.append(
                    {
                        "rule": "spec_condition_missing",
                        "detail": (
                            f"引用了 {spec.claim_id}({spec.topic})，但缺少必备生效条件「{spec.must_include_condition}」"
                            f"（需包含：{', '.join(spec.condition_keywords)}）"
                        ),
                    }
                )

    return violations


def _replay_generate_draft(
    query: str,
    snapshot: ProductSpecSnapshot | None,
    hit_notes: list[dict[str, Any]] | None,
    *,
    harness: HarnessTree | None = None,
    voc_insight: dict[str, Any] | None = None,
    violations: list[dict[str, str]] | None = None,
) -> CopywritingDraft:
    """Deterministic ReplayProvider draft generator grounded in active ProductSpecSnapshot & live VOC."""
    if snapshot is None:
        return CopywritingDraft(
            titles=[
                "打工人出差实测！轻薄本这样选真不踩坑",
                "通勤党必看：办公本真实体验分享",
                "别再乱看参数表了！3C数码人话选购指南",
            ],
            cover_text="打工人真实实测",
            body=(
                "经常出差写方案的姐妹一定懂，电脑重、没网卡壳真的太崩溃了。\n\n"
                "这段时间集中对比了几款轻薄本，与其听参数吹牛，不如看真实高频场景："
                "文档秒搜顺不顺手、多任务切换安静不安静、接口够不够直接外接投影。\n\n"
                "建议大家优先核对官方最新详情页的生效配置和质保条件再下单，评论区聊聊你平时用电脑最头疼啥？"
            ),
            tags=["3C数码", "笔记本推荐", "打工人效率", "真实测评"],
            persona="真实职场打工人测评口吻",
            grounded_spec_ids=[],
        )

    approved = [s for s in snapshot.verified_specs if s.approval_status == "approved"]
    sp_hooks = [sp.hook for sp in snapshot.selling_points[:2]]
    spec_clauses: list[str] = []
    grounded_ids: list[str] = []
    for spec in approved[:3]:
        grounded_ids.append(spec.claim_id)
        cond = f"（{spec.must_include_condition}）" if spec.must_include_condition else ""
        spec_clauses.append(f"{spec.topic}达到{spec.value}{cond}")

    ref_hint = ""
    if hit_notes:
        ref_hint = f"参考爆款结构《{hit_notes[0]['title']}》，"

    voc_line = ""
    if voc_insight and voc_insight.get("top_pain_questions"):
        top_q = voc_insight["top_pain_questions"][0]
        voc_line = f"针对评论区问得最多的「{top_q.get('topic', '实际体验')}」也实测过了，图书馆轻量办公和出差都很稳，但老款暂不支持离线纪要。"

    exp_hint = ""
    if harness and harness.experience_memory:
        exp_hint = "（已结合经验库：实测前提与机型限制全标注）"

    hook_line = sp_hooks[0] if sp_hooks else "经常高铁出差赶周报的打工人懂的都懂，热点一断真的抓狂。"
    spec_line = "；".join(spec_clauses) if spec_clauses else "日常办公稳定流畅，隐私文件本地处理更安心。"
    rewrite_note = "（已按合规护栏补充机型/实测前提并移除禁用口径）" if violations else ""

    titles = [
        "高铁没网赶周报救我一命！天禧AI真香",
        "出差带ThinkBook离线开会太省心",
        "买AI电脑别只看算力！本地秒搜真香",
    ]
    if "小新" in query:
        titles[1] = "小新Pro16天禧AI离线太省心"

    body = (
        f"经常出差赶PPT和周报的打工人懂的都懂，高铁进隧道热点一断真的崩溃！\n\n"
        f"{ref_hint}最近拿联想电脑体验了天禧AI，最戳我的不是参数表，而是真实救场体验：{hook_line}。{voc_line}\n\n"
        f"给大家划重点（只说官方已确认的配置）：{spec_line}。找三个月前的报价单和方案也能本地秒搜，"
        f"隐私文件不用上传公网更放心。{exp_hint}{rewrite_note}\n\n"
        "选购前记得看清官方对应机型版本再下手～评论区说说你最想用AI帮你解决哪种加班场景？"
    )
    return CopywritingDraft(
        titles=titles,
        cover_text="断网也能赶周报！",
        body=body,
        tags=["联想天禧AI", "ThinkBook", "打工人效率", "AI电脑", "真实测评"],
        persona="真实差旅打工人种草口吻",
        grounded_spec_ids=grounded_ids,
    )


class CopywritingEngine:
    """KV-Cache-safe 3C Xiaohongshu copywriter with deterministic compliance guardrail & auto-rewrite."""

    def generate(
        self,
        *,
        query: str,
        harness: HarnessTree,
        provider: LLMProvider,
        snapshot: ProductSpecSnapshot | None = None,
        hit_notes: list[dict[str, Any]] | None = None,
        voc_insight: dict[str, Any] | None = None,
        skill_text: str = "",
        memory_summary: dict[str, Any] | None = None,
        rag_docs: list[dict[str, Any]] | None = None,
        persona: str = "真实职场打工人测评口吻",
        prior_draft: str | None = None,
    ) -> dict[str, Any]:
        max_retries = int((harness.guardrails or {}).get("max_invalid_retries", 2))
        static_sys = _static_copywriter_prefix(harness)
        exp_lessons = [
            {"cue": e.cue, "lesson": e.lesson}
            for e in (harness.experience_memory or [])[:4]
        ]
        dyn_ctx: dict[str, Any] = {
            "persona": persona,
            "skill_instructions": skill_text,
            "active_product_spec": snapshot_summary_dict(snapshot) if snapshot else None,
            "live_voc_pain_points": (voc_insight or {}).get("top_pain_questions", [])[:3],
            "voc_backfire_warnings": [b.get("lesson_cue", "") for b in (voc_insight or {}).get("backfire_claims", [])[:3]],
            "experience_lessons": exp_lessons,
            "hit_reference_notes": [
                {
                    "note_id": n["note_id"],
                    "title": n["title"],
                    "likes": n.get("likes", 0),
                    "human_diagnosis": n.get("human_diagnosis", ""),
                }
                for n in (hit_notes or [])[:2]
            ],
            "memory_summary": memory_summary or {},
            "rag_evidence": [
                {"doc_id": d["doc_id"], "title": d["title"], "text": d["text"][:160]}
                for d in (rag_docs or [])[:4]
            ],
        }
        if prior_draft:
            dyn_ctx["prior_draft_to_rewrite"] = prior_draft

        messages: list[dict[str, str]] = [
            {"role": "system", "content": static_sys},
            {
                "role": "user",
                "content": (
                    f"[Dynamic Context]\n{json.dumps(dyn_ctx, ensure_ascii=False)}\n\n"
                    f"[User Request]\n{query}"
                ),
            },
        ]

        interventions: list[GuardrailIntervention] = []
        total_tokens = 0
        cached_tokens = 0
        draft: CopywritingDraft | None = None
        violations: list[dict[str, str]] = []
        rewrite_attempts = 0

        for attempt in range(max_retries + 1):
            if provider.name == "replay":
                draft = _replay_generate_draft(
                    query,
                    snapshot,
                    hit_notes,
                    harness=harness,
                    voc_insight=voc_insight,
                    violations=violations if attempt > 0 else None,
                )
                total_tokens += 180
            else:
                reply = provider.complete(
                    "copywrite",
                    messages,
                    COPYWRITING_SCHEMA,
                    {"harness": harness, "product_id": snapshot.product_id if snapshot else None, "timeout": 45},
                )
                total_tokens += reply.total_tokens
                cached_tokens += reply.cached_prompt_tokens
                draft = CopywritingDraft.model_validate(reply.payload)

            violations = verify_copywriting_draft(draft, snapshot, harness)
            if not violations:
                if interventions:
                    interventions = [item.model_copy(update={"recovered": True}) for item in interventions]
                break

            rewrite_attempts += 1
            for v in violations:
                interventions.append(
                    GuardrailIntervention(
                        rule=v["rule"],
                        action="reject_and_retry",
                        detail=v["detail"],
                        step_index=attempt,
                        recovered=False,
                    )
                )
            if attempt < max_retries:
                violation_summary = "\n".join(f"- [{v['rule']}] {v['detail']}" for v in violations)
                messages.append({"role": "assistant", "content": draft.model_dump_json()})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "你的初稿未通过 3C 小红书合规与参数一致性护栏，请严格按以下错误逐条修正后重新输出完整 JSON：\n"
                            f"{violation_summary}"
                        ),
                    }
                )

        assert draft is not None
        passed = not violations
        report = CopywritingComplianceReport(
            passed=passed,
            violations=violations,
            checked_spec_revision=snapshot.revision if snapshot else None,
            rewrite_attempts=rewrite_attempts,
        )
        formatted_prose = (
            "【备选标题】\n"
            + "\n".join(f"{idx}. {t}" for idx, t in enumerate(draft.titles, start=1))
            + f"\n\n【首图大字】{draft.cover_text}\n\n"
            + f"【小红书正文】\n{draft.body}\n\n"
            + f"【话题标签】{' '.join('#' + tag.lstrip('#') for tag in draft.tags)}"
        )
        return {
            "status": "complete" if passed else "degraded",
            "p0_error": not passed,
            "draft": draft.model_dump(mode="json"),
            "prose": formatted_prose,
            "compliance_report": report.model_dump(mode="json"),
            "guardrail_interventions": [g.model_dump(mode="json") for g in interventions],
            "total_tokens": total_tokens,
            "cached_tokens": cached_tokens,
        }
