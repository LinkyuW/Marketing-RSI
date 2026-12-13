"""Structured Multi-Agent Orchestrator: Primary/Auxiliary parallel routing, RAG, Skills, Memory & Escalation."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

from harness_rsi.intent import IntentResult, IntentRouter
from harness_rsi.memory import ThreeTierMemory
from harness_rsi.models import HarnessTree
from harness_rsi.providers import LLMProvider
from harness_rsi.rag import HybridRAGEngine
from harness_rsi.runtime import HarnessAgentRuntime
from harness_rsi.skills import DynamicSkillLoader
from medicalrsi.marketing.dataset import Dataset
from medicalrsi.marketing.tools import ToolRunner


class MultiAgentOrchestrator:
    """Coordinates 3-way intent routing, 3-tier memory, dynamic skills, hybrid RAG, and parallel subagents."""

    def __init__(
        self,
        *,
        dataset: Dataset,
        provider: LLMProvider,
        runtime: HarnessAgentRuntime,
        rag: HybridRAGEngine,
        memory: ThreeTierMemory,
        skills: DynamicSkillLoader,
        intent_router: IntentRouter | None = None,
    ) -> None:
        self.dataset = dataset
        self.provider = provider
        self.runtime = runtime
        self.rag = rag
        self.memory = memory
        self.skills = skills
        self.intent_router = intent_router or IntentRouter()

    def _pick_non_holdout_case(self, task_type: str) -> dict[str, Any]:
        non_holdout = set(self.dataset.split.get("feedback", [])) | set(self.dataset.split.get("validation", []))
        for case in self.dataset.cases:
            if case["group_id"] in non_holdout and case["task_type"] == task_type:
                return case
        return next((c for c in self.dataset.cases if c["task_type"] == task_type), self.dataset.cases[0])

    def _run_voc_subagent(
        self,
        *,
        task_type: str,
        harness: HarnessTree,
        intent: str,
        query: str,
    ) -> dict[str, Any]:
        skill_text, skill_ids = self.skills.render_injection(
            agent_role="voc_analyst", intent=intent, message=query
        )
        injected = harness
        if skill_text:
            injected = harness.model_copy(
                update={"solver_prompt": f"{harness.solver_prompt}\n\n## Dynamic Skills\n{skill_text}"}
            )
        case = self._pick_non_holdout_case(task_type)
        trace = self.runtime.solve_case(
            case,
            injected,
            self.provider,
            ToolRunner(self.dataset, case),
            seed=11,
            gold=None,
        )
        ans = trace.answer or {}
        findings = ans.get("findings", {})
        if task_type == "trend" and ans.get("status") == "ok":
            ref, cur = findings["reference"], findings["current"]
            summary = (
                f"VOC 趋势归因：对照期 {ref['issue_posts']}/{ref['total_posts']} ({ref['share_bp'] / 100:.1f}%)，"
                f"当期 {cur['issue_posts']}/{cur['total_posts']} ({cur['share_bp'] / 100:.1f}%)，"
                f"变化 {findings['delta_bp'] / 100:+.2f} 个百分点。"
            )
        elif task_type == "version" and ans.get("status") == "ok":
            buckets = "、".join(f"{b['version_id']}={b['count']}" for b in findings.get("by_version", []))
            summary = (
                f"VOC 版本归因：当期共 {findings.get('issue_posts')} 条问题"
                f"（{buckets or '无已知版本'}，未知版本 {findings.get('unknown_count')} 条）。"
            )
        else:
            summary = f"VOC 诊断状态：{ans.get('status', trace.status)}。"

        citations = [
            {"id": ev["id"], "kind": ev["kind"], "source": "voc_tool"}
            for ev in ans.get("evidence", [])
        ]
        return {
            "subagent": "voc_analyst",
            "case_id": case["case_id"],
            "status": trace.status,
            "summary": summary,
            "structured": ans,
            "citations": citations,
            "skills_injected": skill_ids,
            "guardrail_interventions": [g.model_dump(mode="json") for g in trace.guardrail_interventions],
            "tokens": trace.total_tokens,
        }

    def _run_compliance_subagent(
        self,
        *,
        harness: HarnessTree,
        intent: str,
        query: str,
    ) -> dict[str, Any]:
        skill_text, skill_ids = self.skills.render_injection(
            agent_role="compliance_auditor", intent=intent, message=query
        )
        rag_res = self.rag.retrieve(query, harness)
        injected = harness
        if skill_text:
            injected = harness.model_copy(
                update={"solver_prompt": f"{harness.solver_prompt}\n\n## Dynamic Skills\n{skill_text}"}
            )
        case = self._pick_non_holdout_case("claim")
        trace = self.runtime.solve_case(
            case,
            injected,
            self.provider,
            ToolRunner(self.dataset, case),
            seed=11,
            gold=None,
        )
        ans = trace.answer or {}
        findings = ans.get("findings", {})
        verdict = findings.get("consistency", "unknown")

        # Check advertising law absolute terms in query
        abs_hits = [w for w in ("绝对", "第一", "唯一", "最佳", "顶级", "国家级", "100%") if w in query]
        law_note = (
            f"命中广告法高危绝对化用语 {abs_hits}（参见《广告法》第九条）。"
            if abs_hits
            else "未检出典型绝对化违禁词，仍需保持宣发与生效条款一致。"
        )
        summary = (
            f"合规审校结论：{law_note} 条款核对状态={verdict}"
            f"（creative={findings.get('creative_value')}, terms={findings.get('terms_value')}）。"
        )
        citations = [
            {"id": d["doc_id"], "kind": d["source"], "source": "hybrid_rag", "title": d["title"]}
            for d in rag_res["documents"][:3]
        ] + [
            {"id": ev["id"], "kind": ev["kind"], "source": "claim_tool"}
            for ev in ans.get("evidence", [])
        ]
        return {
            "subagent": "compliance_auditor",
            "case_id": case["case_id"],
            "status": trace.status,
            "summary": summary,
            "rag_subqueries": rag_res["subqueries"],
            "rag_documents": rag_res["documents"],
            "structured": ans,
            "citations": citations,
            "skills_injected": skill_ids,
            "guardrail_interventions": [g.model_dump(mode="json") for g in trace.guardrail_interventions],
            "tokens": trace.total_tokens,
        }

    def _run_risk_escalator(
        self,
        *,
        intent_res: IntentResult,
        query: str,
    ) -> dict[str, Any]:
        _, skill_ids = self.skills.render_injection(
            agent_role="risk_escalator", intent=intent_res.intent, message=query
        )
        return {
            "subagent": "risk_escalator",
            "escalated": True,
            "severity": "P0_HIGH_RISK",
            "summary": "触发高危合规/客诉应急升级：已生成法务与人工客服协同接管工单，请停止对外投放并核查引用证据。",
            "handoff_team": "法务合规组 + VOC 应急响应组",
            "skills_injected": skill_ids,
            "tokens": 0,
        }

    async def handle_query(
        self,
        *,
        query: str,
        harness: HarnessTree,
        session_id: str = "default-session",
        user_id: str = "default-operator",
        version_id: str = "v0",
        route_bucket: str = "stable",
    ) -> dict[str, Any]:
        started = time.monotonic()
        intent_res = self.intent_router.classify(query, harness, provider=self.provider)
        memory_ctx = await self.memory.load_context(
            session_id=session_id,
            user_id=user_id,
            query=query,
            max_turns=int(harness.context_policy.get("compact_history_after_turns", 6)),
        )

        tasks: list[Any] = []
        if intent_res.intent == "handoff_human":
            tasks.append(asyncio.to_thread(self._run_risk_escalator, intent_res=intent_res, query=query))
        elif intent_res.is_compound:
            # Primary + Auxiliary parallel execution
            tasks.append(
                asyncio.to_thread(
                    self._run_compliance_subagent, harness=harness, intent=intent_res.intent, query=query
                )
            )
            voc_task = "version" if intent_res.secondary_intent == "voc_version" or "版本" in query else "trend"
            tasks.append(
                asyncio.to_thread(
                    self._run_voc_subagent, task_type=voc_task, harness=harness, intent=intent_res.intent, query=query
                )
            )
        elif intent_res.intent in {"compliance_audit", "complaint_escalation"}:
            tasks.append(
                asyncio.to_thread(
                    self._run_compliance_subagent, harness=harness, intent=intent_res.intent, query=query
                )
            )
            if intent_res.requires_escalation:
                tasks.append(asyncio.to_thread(self._run_risk_escalator, intent_res=intent_res, query=query))
        elif intent_res.intent == "voc_trend":
            tasks.append(
                asyncio.to_thread(
                    self._run_voc_subagent, task_type="trend", harness=harness, intent=intent_res.intent, query=query
                )
            )
        elif intent_res.intent == "voc_version":
            tasks.append(
                asyncio.to_thread(
                    self._run_voc_subagent, task_type="version", harness=harness, intent=intent_res.intent, query=query
                )
            )
        else:
            # General fallback via Hybrid RAG
            rag_res = await asyncio.to_thread(self.rag.retrieve, query, harness)
            _, skill_ids = self.skills.render_injection(
                agent_role="orchestrator", intent="general_qa", message=query
            )
            fallback_summary = "已通过混合 RAG 检索相关规范与社媒记录：" + "；".join(
                f"[{d['doc_id']}] {d['title']}" for d in rag_res["documents"][:3]
            )
            sub_results = [
                {
                    "subagent": "general_rag_fallback",
                    "status": "complete",
                    "summary": fallback_summary,
                    "rag_subqueries": rag_res["subqueries"],
                    "rag_documents": rag_res["documents"],
                    "citations": [
                        {"id": d["doc_id"], "kind": d["source"], "source": "hybrid_rag", "title": d["title"]}
                        for d in rag_res["documents"][:3]
                    ],
                    "skills_injected": skill_ids,
                    "guardrail_interventions": [],
                    "tokens": 0,
                }
            ]
            tasks = []

        if tasks:
            sub_results = list(await asyncio.gather(*tasks))

        if intent_res.requires_escalation and not any(r["subagent"] == "risk_escalator" for r in sub_results):
            sub_results.append(self._run_risk_escalator(intent_res=intent_res, query=query))

        merged_answer = "\n".join(r["summary"] for r in sub_results)
        all_citations: list[dict[str, Any]] = []
        seen_cid: set[str] = set()
        for r in sub_results:
            for c in r.get("citations", []):
                if c["id"] not in seen_cid:
                    seen_cid.add(c["id"])
                    all_citations.append(c)

        skills_injected = list(dict.fromkeys(sid for r in sub_results for sid in r.get("skills_injected", [])))
        guardrails = [g for r in sub_results for g in r.get("guardrail_interventions", [])]
        total_tokens = sum(int(r.get("tokens", 0)) for r in sub_results)
        escalated = bool(intent_res.requires_escalation or any(r.get("escalated") for r in sub_results))

        await self.memory.record_interaction(
            session_id=session_id,
            user_id=user_id,
            user_message=query,
            assistant_summary=merged_answer,
            intent=intent_res.intent,
            entities=intent_res.entities,
        )

        return {
            "request_id": uuid.uuid4().hex,
            "session_id": session_id,
            "user_id": user_id,
            "version_id": version_id,
            "harness_hash": harness.content_hash(),
            "route_bucket": route_bucket,
            "intent": intent_res.model_dump(mode="json"),
            "subagents_used": [r["subagent"] for r in sub_results],
            "skills_injected": skills_injected,
            "memory_context": memory_ctx,
            "escalated": escalated,
            "answer": merged_answer,
            "citations": all_citations,
            "guardrail_interventions": guardrails,
            "subagent_details": sub_results,
            "total_tokens": total_tokens,
            "elapsed_ms": int((time.monotonic() - started) * 1000),
        }
