"""3-Way Fine-Grained Intent Recognition (LLM Few-shot + Dense Embedding + Pattern Matching)."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from harness_rsi.models import HarnessTree
from harness_rsi.providers import LLMProvider

IntentLabel = Literal[
    "xhs_copywriting",
    "xhs_rewrite",
    "voc_trend",
    "voc_version",
    "compliance_audit",
    "complaint_escalation",
    "general_qa",
    "handoff_human",
]

ALL_INTENTS: tuple[IntentLabel, ...] = (
    "xhs_copywriting",
    "xhs_rewrite",
    "voc_trend",
    "voc_version",
    "compliance_audit",
    "complaint_escalation",
    "general_qa",
    "handoff_human",
)


def deterministic_embed(text: str, dim: int = 128) -> list[float]:
    """Fast character n-gram & token hash embedding (zero-GPU, deterministic)."""
    vec = [0.0] * dim
    normed = re.sub(r"\s+", " ", text.lower()).strip()
    if not normed:
        return vec
    grams: list[str] = re.findall(r"[a-z0-9_]+", normed)
    for chunk in re.findall(r"[\u4e00-\u9fff]+", normed):
        grams.extend(chunk[i : i + 2] for i in range(max(1, len(chunk) - 1)))
        grams.extend(list(chunk))
    for tok in grams:
        h = 2166136261
        for ch in tok:
            h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
    mag = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / mag, 6) for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


INTENT_PATTERNS: dict[IntentLabel, tuple[str, ...]] = {
    "xhs_copywriting": ("写一篇", "写个", "生成文案", "种草文案", "小红书笔记", "写小红书", "天禧", "小新", "thinkbook", "爆点文案"),
    "xhs_rewrite": ("改写", "重写", "润色", "太像ai", "太硬广", "开头太官方", "修改文案"),
    "voc_trend": ("趋势", "占比", "上升", "下降", "变化", "环比", "变多", "变少", "trend"),
    "voc_version": ("版本", "v1", "v2", "1.0", "2.0", "更新后", "哪个版本", "崩溃", "version"),
    "compliance_audit": ("合规", "违禁词", "广告法", "条款", "承诺", "一致", "质保", "绝对化", "第一", "唯一", "claim"),
    "complaint_escalation": ("投诉", "虚假宣传", "行政处罚", "市监局", "起诉", "曝光", "严重", "大规模"),
    "handoff_human": ("转人工", "人工客服", "法务接管", "人工审核", "escalate"),
    "general_qa": ("什么", "如何", "总结", "摘要", "笔记", "反馈", "局限"),
}

INTENT_PROTOTYPES: dict[IntentLabel, str] = {
    "xhs_copywriting": "帮我写一篇联想天禧AI ThinkBook小新小红书种草推广文案 标题和正文",
    "xhs_rewrite": "把刚才生成的小红书文案改写润色得更口语化 不要太硬广",
    "voc_trend": "最近使用问题占比趋势上升还是下降 环比变化统计",
    "voc_version": "哪个版本问题最多 v1 v2 更新后电池故障归因",
    "compliance_audit": "小红书宣传文案绝对化用语广告法合规审查 质保条款一致性",
    "complaint_escalation": "用户严重投诉虚假宣传面临市监局行政处罚风险紧急处理",
    "handoff_human": "请转人工客服或法务团队直接接管处理",
    "general_qa": "总结最近几条社媒笔记的用户反馈内容和局限性",
}

INTENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent": {"enum": list(ALL_INTENTS)},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
    "required": ["intent", "confidence"],
    "additionalProperties": False,
}


class IntentResult(BaseModel):
    """Output of 3-way fused intent classification with entities and compound flags."""

    model_config = ConfigDict(extra="forbid")

    intent: IntentLabel
    secondary_intent: IntentLabel | None = None
    is_compound: bool = False
    confidence: float
    requires_escalation: bool = False
    entities: dict[str, list[str]] = Field(default_factory=dict)
    vote_breakdown: dict[str, dict[str, float]] = Field(default_factory=dict)


class IntentRouter:
    """3-way intent recognizer: LLM Few-shot + Dense Embedding + Pattern Matching."""

    def __init__(self) -> None:
        self._proto_vecs = {k: deterministic_embed(v) for k, v in INTENT_PROTOTYPES.items()}

    @staticmethod
    def extract_entities(text: str) -> dict[str, list[str]]:
        platforms = [p for p in ("小红书", "抖音", "B站", "微博", "forum") if p.lower() in text.lower()]
        versions = sorted(set(re.findall(r"\b(?:v[12]|1\.0|2\.0)\b", text.lower())))
        topics = [t for t in ("电池", "续航", "发热", "质保", "崩溃", "battery", "warranty") if t.lower() in text.lower()]
        return {
            "platforms": platforms,
            "versions": versions,
            "topics": topics,
        }

    def _pattern_scores(self, text: str) -> dict[IntentLabel, float]:
        low = text.lower()
        scores: dict[IntentLabel, float] = {}
        for intent, kws in INTENT_PATTERNS.items():
            hits = sum(1 for kw in kws if kw.lower() in low)
            scores[intent] = min(1.0, hits / 2.0) if hits else 0.0
        return scores

    def _embedding_scores(self, text: str) -> dict[IntentLabel, float]:
        q_vec = deterministic_embed(text)
        raw = {intent: max(0.0, cosine_similarity(q_vec, p_vec)) for intent, p_vec in self._proto_vecs.items()}
        mx = max(raw.values()) or 1.0
        return {k: round(v / mx, 4) for k, v in raw.items()}

    def _llm_scores(
        self,
        text: str,
        provider: LLMProvider | None,
        pattern_scores: dict[IntentLabel, float],
        embed_scores: dict[IntentLabel, float],
    ) -> dict[IntentLabel, float]:
        # Use live provider only for non-replay backends; deterministic replay uses fused few-shot prior
        if provider is not None and provider.name != "replay":
            try:
                few_shot = (
                    "Classify the user message into one intent:\n"
                    "- '帮我写一篇联想天禧AI小红书种草文案' -> xhs_copywriting\n"
                    "- '把刚才的文案改写润色得更口语化' -> xhs_rewrite\n"
                    "- '使用问题占比变化了吗？' -> voc_trend\n"
                    "- '哪个版本电池问题最多？' -> voc_version\n"
                    "- '小红书文案写绝对第一和质保一致吗？' -> compliance_audit\n"
                    "- '用户投诉虚假宣传要起诉' -> complaint_escalation\n"
                    "- '请转人工' -> handoff_human\n"
                    "- '总结最近笔记' -> general_qa\n"
                )
                reply = provider.complete(
                    "chat",
                    [{"role": "system", "content": few_shot}, {"role": "user", "content": text}],
                    INTENT_SCHEMA,
                    {"timeout": 15, "seed": 7},
                )
                pred = reply.payload.get("intent")
                conf = float(reply.payload.get("confidence", 0.8))
                if pred in ALL_INTENTS:
                    return {k: (conf if k == pred else 0.05) for k in ALL_INTENTS}
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                import logging

                logging.getLogger(__name__).warning("LLM intent fallback triggered: %s", exc)
        # Deterministic few-shot prior blending pattern + embedding evidence
        combined = {k: 0.65 * pattern_scores[k] + 0.35 * embed_scores[k] for k in ALL_INTENTS}
        best = max(combined, key=lambda k: combined[k])
        return {k: (0.9 if k == best else round(combined[k] * 0.4, 4)) for k in ALL_INTENTS}

    def classify(
        self,
        text: str,
        harness: HarnessTree,
        *,
        provider: LLMProvider | None = None,
    ) -> IntentResult:
        policy = harness.intent_policy or {}
        w_llm = float(policy.get("llm_weight", 0.45))
        w_emb = float(policy.get("embedding_weight", 0.30))
        w_pat = float(policy.get("pattern_weight", 0.25))
        w_sum = (w_llm + w_emb + w_pat) or 1.0
        w_llm, w_emb, w_pat = w_llm / w_sum, w_emb / w_sum, w_pat / w_sum

        pat = self._pattern_scores(text)
        emb = self._embedding_scores(text)
        llm = self._llm_scores(text, provider, pat, emb)

        fused: dict[IntentLabel, float] = {}
        for intent in ALL_INTENTS:
            fused[intent] = round(w_llm * llm[intent] + w_emb * emb[intent] + w_pat * pat[intent], 4)

        ranked = sorted(fused.items(), key=lambda item: -item[1])
        top_intent, top_score = ranked[0]
        sec_intent, sec_score = ranked[1]

        min_conf = float(policy.get("min_confidence", 0.35))
        if top_score < min_conf and pat[top_intent] == 0.0:
            top_intent = "general_qa"

        compound_thresh = float(policy.get("compound_threshold", 0.22))
        is_compound = (
            sec_score >= compound_thresh
            and sec_intent != top_intent
            and {top_intent, sec_intent}.issubset({"voc_trend", "voc_version", "compliance_audit", "complaint_escalation"})
        )

        esc_kws = policy.get("escalation_keywords") or ["虚假宣传", "行政处罚", "市监局", "起诉", "转人工"]
        requires_escalation = (
            top_intent in {"complaint_escalation", "handoff_human"}
            or any(str(kw).lower() in text.lower() for kw in esc_kws)
        )

        return IntentResult(
            intent=top_intent,
            secondary_intent=sec_intent if is_compound else None,
            is_compound=is_compound,
            confidence=min(1.0, round(top_score, 4)),
            requires_escalation=requires_escalation,
            entities=self.extract_entities(text),
            vote_breakdown={
                "pattern": {k: round(v, 4) for k, v in pat.items()},
                "embedding": {k: round(v, 4) for k, v in emb.items()},
                "llm": {k: round(v, 4) for k, v in llm.items()},
                "fused": fused,
            },
        )
