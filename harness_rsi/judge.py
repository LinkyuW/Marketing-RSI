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
