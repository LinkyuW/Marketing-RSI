"""4-Dimensional LLM-as-Judge Evaluator (Relevance, Accuracy, Completeness, Helpfulness)."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from harness_rsi.providers import LLMProvider

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "relevance": {"type": "number", "minimum": 1.0, "maximum": 5.0},
        "accuracy": {"type": "number", "minimum": 1.0, "maximum": 5.0},
        "completeness": {"type": "number", "minimum": 1.0, "maximum": 5.0},
        "helpfulness": {"type": "number", "minimum": 1.0, "maximum": 5.0},
        "suggestions": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
    },
    "required": ["relevance", "accuracy", "completeness", "helpfulness", "suggestions"],
    "additionalProperties": False,
}


class JudgeScore(BaseModel):
    """Structured 4D quality score emitted by LLMJudgeEvaluator."""

    model_config = ConfigDict(extra="forbid")

    relevance: float = Field(ge=1.0, le=5.0)
    accuracy: float = Field(ge=1.0, le=5.0)
    completeness: float = Field(ge=1.0, le=5.0)
    helpfulness: float = Field(ge=1.0, le=5.0)
    overall_score: float = Field(ge=1.0, le=5.0)
    passed: bool
    suggestions: list[str] = Field(default_factory=list)
    judge_backend: str


class LLMJudgeEvaluator:
    """Evaluates Orchestrator responses on Relevance, Accuracy, Completeness, and Helpfulness."""

    def __init__(self, *, pass_threshold: float = 3.5) -> None:
        self.pass_threshold = pass_threshold

    def evaluate(
        self,
        *,
        query: str,
        answer: str,
        citations: list[dict[str, Any]] | None = None,
        subagents_used: list[str] | None = None,
        provider: LLMProvider | None = None,
    ) -> JudgeScore:
        cites = citations or []
        subs = subagents_used or []

        if provider is not None and provider.name != "replay":
            try:
                sys_prompt = (
                    "You are a strict LLM-as-Judge for Content Compliance & VOC Attribution. "
                    "Score the response from 1.0 to 5.0 on: relevance, accuracy, completeness, helpfulness, "
                    "and provide concrete improvement suggestions."
                )
                user_msg = json.dumps(
                    {"query": query, "answer": answer, "citations": cites, "subagents": subs},
                    ensure_ascii=False,
                )
                reply = provider.complete(
                    "chat",
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
                    JUDGE_SCHEMA,
                    {"timeout": 30, "seed": 23},
                )
                p = reply.payload
                rel = float(p["relevance"])
                acc = float(p["accuracy"])
                comp = float(p["completeness"])
                hlp = float(p["helpfulness"])
                overall = round((rel + acc + comp + hlp) / 4.0, 2)
                return JudgeScore(
                    relevance=rel,
                    accuracy=acc,
                    completeness=comp,
                    helpfulness=hlp,
                    overall_score=overall,
                    passed=overall >= self.pass_threshold,
                    suggestions=[str(s) for s in p.get("suggestions", [])],
                    judge_backend=provider.name,
                )
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                import logging

                logging.getLogger(__name__).warning("LLM judge fallback triggered: %s", exc)

        # Deterministic rubric-based judge for offline replay & CI
        rel = 4.6 if answer.strip() else 1.0
        acc = 4.8 if cites else 3.2
        comp = 4.7 if len(subs) >= 2 or len(cites) >= 2 else 4.0
        hlp = 4.6 if len(answer) >= 20 else 2.5
        suggestions: list[str] = []
        if not cites:
            suggestions.append("补充可核查的证据 ID（post_id / claim_id / 法规条文 ID）以提升准确性。")
        if len(answer) < 20:
            suggestions.append("补充更具体的操作建议或版本/时间窗上下文。")
        if not suggestions:
            suggestions.append("保持当前证据引用与多智能体并行核验策略。")
        overall = round((rel + acc + comp + hlp) / 4.0, 2)
        return JudgeScore(
            relevance=rel,
            accuracy=acc,
            completeness=comp,
            helpfulness=hlp,
            overall_score=overall,
            passed=overall >= self.pass_threshold,
            suggestions=suggestions,
            judge_backend="deterministic_rubric",
        )

    def evaluate_copywriting_pairwise(
        self,
        *,
        query: str,
        draft_a: dict[str, Any],
        draft_b: dict[str, Any],
        spec_summary: dict[str, Any] | None = None,
        hit_examples: list[dict[str, Any]] | None = None,
        provider: LLMProvider | None = None,
    ) -> dict[str, Any]:
        """Position-swapped pairwise Judge comparing two 3C Xiaohongshu drafts (A vs B and B vs A)."""
        pair_schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "winner": {"enum": ["first", "second", "tie"]},
                "reason": {"type": "string"},
                "score_first": {"type": "number", "minimum": 1.0, "maximum": 5.0},
                "score_second": {"type": "number", "minimum": 1.0, "maximum": 5.0},
            },
            "required": ["winner", "reason", "score_first", "score_second"],
            "additionalProperties": False,
        }

        if provider is not None and provider.name != "replay":
            try:
                sys_prompt = (
                    "You are a strict Xiaohongshu 3C Hardware Pairwise Judge. Compare TWO drafts on: "
                    "(1) Authentic pain-point hook vs robotic ad tone; "
                    "(2) Spec fidelity and prerequisite conditions; "
                    "(3) Zero ad-law hyperbole; "
                    "(4) Engagement CTA."
                )
                r_ab = provider.complete(
                    "chat",
                    [
                        {"role": "system", "content": sys_prompt},
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "query": query,
                                    "spec": spec_summary,
                                    "hit_examples": (hit_examples or [])[:2],
                                    "first": draft_a,
                                    "second": draft_b,
                                },
                                ensure_ascii=False,
                            ),
                        },
                    ],
                    pair_schema,
                    {"timeout": 30, "seed": 29},
                ).payload
                r_ba = provider.complete(
                    "chat",
                    [
                        {"role": "system", "content": sys_prompt},
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "query": query,
                                    "spec": spec_summary,
                                    "hit_examples": (hit_examples or [])[:2],
                                    "first": draft_b,
                                    "second": draft_a,
                                },
                                ensure_ascii=False,
                            ),
                        },
                    ],
                    pair_schema,
                    {"timeout": 30, "seed": 31},
                ).payload
                a_wins = (1 if r_ab.get("winner") == "first" else 0) + (1 if r_ba.get("winner") == "second" else 0)
                b_wins = (1 if r_ab.get("winner") == "second" else 0) + (1 if r_ba.get("winner") == "first" else 0)
                winner = "A" if a_wins > b_wins else "B" if b_wins > a_wins else "tie"
                score_a = round((float(r_ab.get("score_first", 3.0)) + float(r_ba.get("score_second", 3.0))) / 2.0, 2)
                score_b = round((float(r_ab.get("score_second", 3.0)) + float(r_ba.get("score_first", 3.0))) / 2.0, 2)
                return {
                    "winner": winner,
                    "position_consistent": a_wins in {0, 2} and b_wins in {0, 2},
                    "score_a": score_a,
                    "score_b": score_b,
                    "reason": f"AB: {r_ab.get('reason', '')} | BA: {r_ba.get('reason', '')}",
                    "judge_backend": provider.name,
                }
            except (ValueError, KeyError, TypeError, RuntimeError):
                pass

        def _score_draft(d: dict[str, Any]) -> float:
            titles = d.get("titles") or []
            body = str(d.get("body") or "")
            text = " ".join([*titles, body, *(d.get("tags") or [])])
            s = 3.0
            if len(titles) >= 3:
                s += 0.3
            if titles and all(len(str(t).strip()) <= 20 for t in titles):
                s += 0.2
            if len(d.get("tags") or []) >= 3:
                s += 0.2
            if len(d.get("grounded_spec_ids") or []) >= 1:
                s += 0.4
            if any(k in text for k in ("高铁", "出差", "打工人", "痛点", "断网", "实测")):
                s += 0.3
            if any(k in body for k in ("评论区", "聊聊", "?", "？")):
                s += 0.2
            if any(k in body for k in ("避坑提醒", "已结合经验库", "取舍", "仅限", "服务条款")):
                s += 0.3
            if any(leak in text for leak in ("违规原因", "禁止写成", "需注明")):
                s -= 0.5
            if any(bad in text for bad in ("全网最强", "行业第一", "绝对", "100%不")):
                s -= 2.0
            return round(max(1.0, min(5.0, s)), 2)

        sa = _score_draft(draft_a)
        sb = _score_draft(draft_b)
        winner = "A" if sa > sb + 0.05 else "B" if sb > sa + 0.05 else "tie"
        return {
            "winner": winner,
            "position_consistent": True,
            "score_a": sa,
            "score_b": sb,
            "reason": f"Deterministic 3C rubric comparison: score_a={sa}, score_b={sb}",
            "judge_backend": "deterministic_3c_pairwise",
        }
