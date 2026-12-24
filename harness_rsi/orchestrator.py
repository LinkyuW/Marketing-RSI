"""Structured Multi-Agent Orchestrator: Primary/Auxiliary parallel routing, RAG, Skills, Memory & Escalation."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from typing import Any

from harness_rsi.copywriting import CopywritingEngine
from harness_rsi.intent import IntentResult, IntentRouter
from harness_rsi.memory import ThreeTierMemory
from harness_rsi.models import HarnessTree
from harness_rsi.products import ProductSpecSnapshot
from harness_rsi.providers import LLMProvider
from harness_rsi.rag import HybridRAGEngine
from harness_rsi.runtime import HarnessAgentRuntime
from harness_rsi.skills import DynamicSkillLoader
from medicalrsi.marketing.dataset import Dataset, build_index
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
        db: Any = None,
        copywriter: CopywritingEngine | None = None,
    ) -> None:
        self.dataset = dataset
        self.provider = provider
        self.runtime = runtime
        self.rag = rag
        self.memory = memory
        self.skills = skills
        self.intent_router = intent_router or IntentRouter()
        self.db = db
        self.copywriter = copywriter or CopywritingEngine()
        self._index_lock = threading.Lock()
        build_index(self.dataset)

    def _make_tool_runner(self, case: dict[str, Any]) -> ToolRunner:
        with self._index_lock:
            return ToolRunner(self.dataset, case)

    def _pick_non_holdout_case(self, task_type: str) -> dict[str, Any]:
        non_holdout = set(self.dataset.split.get("feedback", [])) | set(self.dataset.split.get("validation", []))
        for case in self.dataset.cases:
            if case["group_id"] in non_holdout and case["task_type"] == task_type:
                return case
        return next((c for c in self.dataset.cases if c["task_type"] == task_type), self.dataset.cases[0])

    def _build_dynamic_context(
        self,
        *,
        skill_text: str,
        memory_context: dict[str, Any] | None,
        rag_docs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        ctx: dict[str, Any] = {
            "skill_catalog": self.skills.render_catalog(),
            "active_skills": skill_text,
        }
        if memory_context:
            ctx["memory_summary"] = {
                "working": [
                    {"role": row.get("role"), "intent": row.get("intent"), "content": str(row.get("content", ""))[:120]}
                    for row in (memory_context.get("working_memory") or [])[-3:]
                ],
                "episodic": [str(row.get("summary", ""))[:160] for row in (memory_context.get("episodic_memory") or [])[:2]],
                "profile": [str(row.get("note", ""))[:120] for row in (memory_context.get("user_profile") or [])[:2]],
            }
        if rag_docs:
            ctx["rag_evidence"] = [
                {"doc_id": d["doc_id"], "title": d["title"], "source": d["source"]}
                for d in rag_docs[:3]
            ]
        return ctx

    def _run_voc_subagent(
        self,
        *,
        task_type: str,
        harness: HarnessTree,
        intent: str,
        query: str,
        memory_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        skill_text, skill_ids = self.skills.render_injection(
            agent_role="voc_analyst", intent=intent, message=query
        )
        dynamic_ctx = self._build_dynamic_context(skill_text=skill_text, memory_context=memory_context)
        case = self._pick_non_holdout_case(task_type)
        trace = self.runtime.solve_case(
            case,
            harness,
            self.provider,
            self._make_tool_runner(case),
            seed=11,
            gold=None,
            dynamic_context=dynamic_ctx,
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
        p0_error = trace.status in {"forbidden_tool", "invalid_output"}
        return {
            "subagent": "voc_analyst",
            "case_id": case["case_id"],
            "status": trace.status,
            "p0_error": p0_error,
            "summary": summary,
            "structured": ans,
            "citations": citations,
            "skills_injected": skill_ids,
            "guardrail_interventions": [g.model_dump(mode="json") for g in trace.guardrail_interventions],
            "tokens": trace.total_tokens,
            "cached_tokens": trace.cached_prompt_tokens,
            "otel_attributes": trace.otel_attributes,
        }

    def _run_compliance_subagent(
        self,
        *,
        harness: HarnessTree,
        intent: str,
        query: str,
        memory_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        skill_text, skill_ids = self.skills.render_injection(
            agent_role="compliance_auditor", intent=intent, message=query
        )
        rag_res = self.rag.retrieve(query, harness)
        dynamic_ctx = self._build_dynamic_context(
            skill_text=skill_text, memory_context=memory_context, rag_docs=rag_res["documents"]
        )
        case = self._pick_non_holdout_case("claim")
        trace = self.runtime.solve_case(
            case,
            harness,
            self.provider,
            self._make_tool_runner(case),
            seed=11,
            gold=None,
            dynamic_context=dynamic_ctx,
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
        p0_error = trace.status in {"forbidden_tool", "invalid_output"}
        return {
            "subagent": "compliance_auditor",
            "case_id": case["case_id"],
            "status": trace.status,
            "p0_error": p0_error,
            "summary": summary,
            "rag_subqueries": rag_res["subqueries"],
            "rag_documents": rag_res["documents"],
            "structured": ans,
            "citations": citations,
            "skills_injected": skill_ids,
            "guardrail_interventions": [g.model_dump(mode="json") for g in trace.guardrail_interventions],
            "tokens": trace.total_tokens,
            "cached_tokens": trace.cached_prompt_tokens,
            "otel_attributes": trace.otel_attributes,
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
            "status": "complete",
            "p0_error": False,
            "escalated": True,
            "severity": "P0_HIGH_RISK",
            "summary": "触发高危合规/客诉应急升级：已生成法务与人工客服协同接管工单，请停止对外投放并核查引用证据。",
            "handoff_team": "法务合规组 + VOC 应急响应组",
            "skills_injected": skill_ids,
            "tokens": 0,
            "cached_tokens": 0,
        }

    def _resolve_product_context(
        self,
        *,
        product_id: str | None,
        query: str,
    ) -> tuple[ProductSpecSnapshot | None, list[dict[str, Any]], dict[str, Any] | None]:
        if self.db is None:
            return None, [], None
        target_pid = product_id
        if not target_pid:
            products = self.db.list_products()
            low_q = query.lower()
            specific_toks = ("拯救者", "y9000p", "legion", "天禧", "thinkbook", "小新")
            for prod in products:
                pname = prod["name"].lower()
                if prod["product_id"].lower() in low_q or any(tok in low_q and tok in pname for tok in specific_toks):
                    target_pid = prod["product_id"]
                    break
            if not target_pid and products and any(tok in low_q for tok in (*specific_toks, "联想", "lenovo")):
                target_pid = products[0]["product_id"]
        if not target_pid:
            return None, [], None
        snap_row = self.db.get_latest_spec_snapshot(target_pid)
        snapshot = ProductSpecSnapshot.model_validate(snap_row["snapshot"]) if snap_row else None
        hit_notes = self.db.list_reference_notes(target_pid, label="hit", limit=5)
        voc_insight = self.db.get_latest_voc_insight(target_pid)
        return snapshot, hit_notes, voc_insight

    def _run_copywriter_subagent(
        self,
        *,
        harness: HarnessTree,
        intent: str,
        query: str,
        memory_context: dict[str, Any] | None = None,
        product_id: str | None = None,
        persona: str = "真实职场打工人测评口吻",
        prior_draft: str | None = None,
    ) -> dict[str, Any]:
        skill_text, skill_ids = self.skills.render_injection(
            agent_role="copywriter", intent=intent, message=query
        )
        rag_res = self.rag.retrieve(query, harness)
        snapshot, hit_notes, voc_insight = self._resolve_product_context(product_id=product_id, query=query)
        mem_summary = self._build_dynamic_context(
            skill_text=skill_text, memory_context=memory_context, rag_docs=rag_res["documents"]
        ).get("memory_summary")
        res = self.copywriter.generate(
            query=query,
            harness=harness,
            provider=self.provider,
            snapshot=snapshot,
            hit_notes=hit_notes,
            voc_insight=voc_insight,
            skill_text=skill_text,
            memory_summary=mem_summary,
            rag_docs=rag_res["documents"],
            persona=persona,
            prior_draft=prior_draft,
        )
        citations: list[dict[str, Any]] = []
        if snapshot:
            for spec_id in res["draft"].get("grounded_spec_ids", []):
                citations.append(
                    {"id": f"{snapshot.product_id}:{spec_id}", "kind": f"spec@{snapshot.revision}", "source": "product_spec"}
                )
        for note in hit_notes[:2]:
            citations.append({"id": note["note_id"], "kind": "xhs_hit", "source": "reference_note", "title": note["title"]})
        for doc in rag_res["documents"][:3]:
            citations.append({"id": doc["doc_id"], "kind": doc["source"], "source": "hybrid_rag", "title": doc["title"]})
        return {
            "subagent": "xhs_copywriter",
            "status": res["status"],
            "p0_error": res["p0_error"],
            "summary": res["prose"],
            "draft": res["draft"],
            "compliance_report": res["compliance_report"],
            "spec_revision": snapshot.revision if snapshot else None,
            "product_id": snapshot.product_id if snapshot else product_id,
            "rag_subqueries": rag_res["subqueries"],
            "citations": citations,
            "skills_injected": skill_ids,
            "guardrail_interventions": res["guardrail_interventions"],
            "tokens": res["total_tokens"],
            "cached_tokens": res["cached_tokens"],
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
        product_id: str | None = None,
        persona: str = "真实职场打工人测评口吻",
        prior_draft: str | None = None,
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
        sub_results: list[dict[str, Any]] = []
        if intent_res.intent == "handoff_human":
            tasks.append(asyncio.to_thread(self._run_risk_escalator, intent_res=intent_res, query=query))
        elif intent_res.intent in {"xhs_copywriting", "xhs_rewrite"} or (product_id and intent_res.intent == "general_qa"):
            tasks.append(
                asyncio.to_thread(
                    self._run_copywriter_subagent,
                    harness=harness,
                    intent=intent_res.intent,
                    query=query,
                    memory_context=memory_ctx,
                    product_id=product_id,
                    persona=persona,
                    prior_draft=prior_draft,
                )
            )
        elif intent_res.is_compound:
            # Primary + Auxiliary parallel execution
            tasks.append(
                asyncio.to_thread(
                    self._run_compliance_subagent,
                    harness=harness,
                    intent=intent_res.intent,
                    query=query,
                    memory_context=memory_ctx,
                )
            )
            voc_task = "version" if intent_res.secondary_intent == "voc_version" or "版本" in query else "trend"
            tasks.append(
                asyncio.to_thread(
                    self._run_voc_subagent,
                    task_type=voc_task,
                    harness=harness,
                    intent=intent_res.intent,
                    query=query,
                    memory_context=memory_ctx,
                )
            )
        elif intent_res.intent in {"compliance_audit", "complaint_escalation"}:
            tasks.append(
                asyncio.to_thread(
                    self._run_compliance_subagent,
                    harness=harness,
                    intent=intent_res.intent,
                    query=query,
                    memory_context=memory_ctx,
                )
            )
            if intent_res.requires_escalation:
                tasks.append(asyncio.to_thread(self._run_risk_escalator, intent_res=intent_res, query=query))
        elif intent_res.intent == "voc_trend":
            tasks.append(
                asyncio.to_thread(
                    self._run_voc_subagent,
                    task_type="trend",
                    harness=harness,
                    intent=intent_res.intent,
                    query=query,
                    memory_context=memory_ctx,
                )
            )
        elif intent_res.intent == "voc_version":
            tasks.append(
                asyncio.to_thread(
                    self._run_voc_subagent,
                    task_type="version",
                    harness=harness,
                    intent=intent_res.intent,
                    query=query,
                    memory_context=memory_ctx,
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
                    "p0_error": False,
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
                    "cached_tokens": 0,
                }
            ]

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
        cached_tokens = sum(int(r.get("cached_tokens", 0)) for r in sub_results)
        escalated = bool(intent_res.requires_escalation or any(r.get("escalated") for r in sub_results))
        p0_error = any(bool(r.get("p0_error")) for r in sub_results)
        overall_status = "degraded" if any(r.get("status", "complete") != "complete" for r in sub_results) else "complete"

        await self.memory.record_interaction(
            session_id=session_id,
            user_id=user_id,
            user_message=query,
            assistant_summary=merged_answer,
            intent=intent_res.intent,
            entities=intent_res.entities,
        )

        copy_detail = next((r for r in sub_results if r["subagent"] == "xhs_copywriter"), None)
        out: dict[str, Any] = {
            "request_id": uuid.uuid4().hex,
            "session_id": session_id,
            "user_id": user_id,
            "version_id": version_id,
            "harness_hash": harness.content_hash(),
            "route_bucket": route_bucket,
            "status": overall_status,
            "p0_error": p0_error,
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
            "cached_tokens": cached_tokens,
            "elapsed_ms": int((time.monotonic() - started) * 1000),
        }
        if copy_detail is not None:
            out["copywriting_draft"] = copy_detail["draft"]
            out["compliance_report"] = copy_detail["compliance_report"]
            out["spec_revision"] = copy_detail.get("spec_revision")
            out["product_id"] = copy_detail.get("product_id")
        return out
