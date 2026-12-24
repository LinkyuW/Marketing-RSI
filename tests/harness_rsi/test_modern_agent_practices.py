"""Tests for 2026 agent practices: AAIF SKILL.md, Structured Outputs, KV-cache compaction, Qdrant filtering, AHE Manifesto, MCP, Responses API, and orchestrate breaker."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from harness_rsi.backend.app import AppSettings, create_app
from harness_rsi.evolution import (
    CandidateRecord,
    EvolutionContext,
    EvolutionEngine,
    build_strategy,
)
from harness_rsi.gating import HarnessGate, check_boundary_guard
from harness_rsi.judge import JUDGE_SCHEMA
from harness_rsi.memory import ThreeTierMemory
from harness_rsi.models import HarnessPatch, ObjectiveMetrics
from harness_rsi.providers import OpenAICompatibleProvider, ProviderReply
from harness_rsi.runtime import HarnessAgentRuntime
from harness_rsi.seed import build_baseline_harness
from harness_rsi.skills import DynamicSkillLoader
from harness_rsi.traces import TraceFilesystem
from medicalrsi.marketing.dataset import load_dataset
from medicalrsi.marketing.fixtures import generate
from medicalrsi.marketing.tools import ToolRunner


def test_aaif_skill_md_progressive_disclosure_and_path_guard(tmp_path: Path) -> None:
    skills = DynamicSkillLoader()
    listed = skills.list_skills()
    assert len(listed) == 4
    assert all(row["format_standard"] == "agent_skills_v1" for row in listed)

    # Level 1: catalog
    catalog = skills.render_catalog()
    assert "xhs-compliance" in catalog
    assert "xhs-3c-copywriting" in catalog
    assert "voc-attribution" in catalog
    assert "emergency-escalation" in catalog

    # Level 2: full instructions
    detail = skills.get_skill("xhs_compliance_v1")
    assert detail is not None
    assert detail["name"] == "xhs-compliance"
    assert "ad-law-checklist.md" in detail["references"]
    assert "广告法" in detail["content"]

    # Level 3: reference loading + path traversal rejection
    ref_text = skills.read_reference("xhs-compliance", "ad-law-checklist.md")
    assert "第九条" in ref_text
    with pytest.raises(ValueError, match="path traversal|invalid"):
        skills.read_reference("xhs-compliance", "../SKILL.md")
    with pytest.raises(ValueError, match="invalid"):
        skills.read_reference("xhs-compliance", "/etc/passwd")

    # HTTP endpoints for Level 2 & Level 3
    app = create_app(
        AppSettings(
            dataset_root=tmp_path / "data" / "synthetic-v1",
            db_path=tmp_path / "runs" / "cp.sqlite",
            runs_root=tmp_path / "runs" / "harness",
            provider_name="replay",
        )
    )
    with TestClient(app) as client:
        r2 = client.get("/api/v1/skills/xhs_compliance_v1")
        assert r2.status_code == 200
        assert r2.json()["format_standard"] == "agent_skills_v1"

        r3 = client.get("/api/v1/skills/xhs_compliance_v1/references/ad-law-checklist.md")
        assert r3.status_code == 200
        assert "第二十八条" in r3.json()["content"]


def test_openai_structured_outputs_static_prefix_fallback_and_cached_tokens(monkeypatch: Any) -> None:
    seen_bodies: list[dict[str, Any]] = []

    def handler_strict_then_fallback(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if len(seen_bodies) == 1:
            # First call must send strict json_schema without mutating system prompt
            assert body["response_format"]["type"] == "json_schema"
            assert body["response_format"]["json_schema"]["strict"] is True
            assert body["messages"][0]["content"] == "STATIC_SYSTEM_PREFIX"
            return httpx.Response(400, json={"error": "json_schema unsupported by mock proxy"})
        # Fallback call uses json_object and keeps messages[0] static while hinting user message
        assert body["response_format"]["type"] == "json_object"
        assert body["messages"][0]["content"] == "STATIC_SYSTEM_PREFIX"
        assert "matching this schema" in body["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "relevance": 5.0,
                                    "accuracy": 4.5,
                                    "completeness": 4.5,
                                    "helpfulness": 5.0,
                                    "suggestions": ["ok"],
                                }
                            )
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 200,
                    "completion_tokens": 40,
                    "total_tokens": 240,
                    "prompt_tokens_details": {"cached_tokens": 128},
                },
            },
        )

    orig_client = httpx.Client

    def make_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(handler_strict_then_fallback)
        return orig_client(**kwargs)

    monkeypatch.setattr(httpx, "Client", make_client)
    oai = OpenAICompatibleProvider({"base_url": "https://mock.local/v1", "api_key": "sk-test"})
    assert oai.model_name == "gpt-4.1-mini"
    reply = oai.complete(
        "judge",
        [{"role": "system", "content": "STATIC_SYSTEM_PREFIX"}, {"role": "user", "content": "evaluate"}],
        JUDGE_SCHEMA,
        {},
    )
    assert len(seen_bodies) == 2
    assert reply.cached_prompt_tokens == 128
    assert reply.payload["relevance"] == 5.0


def test_runtime_context_compaction_dynamic_context_and_otel(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    generate(ds_dir, 20261208)
    ds = load_dataset(ds_dir)
    trend_case = next(c for c in ds.cases_for("feedback") if c["task_type"] == "trend")

    v0 = build_baseline_harness()
    cp = copy.deepcopy(v0.context_policy)
    cp["compact_history_after_turns"] = 2
    compacting_harness = v0.apply_patch(HarnessPatch(rationale="tighten compaction threshold", context_policy=cp))

    observed_messages_per_turn: list[list[dict[str, str]]] = []

    class MultiToolMockProvider:
        name = "mock"
        model_name = "mock-compact-v1"

        def identity(self) -> dict[str, Any]:
            return {"provider": self.name, "model": self.model_name}

        def complete(
            self,
            role: str,
            messages: list[dict[str, str]],
            schema: dict[str, Any],
            context: dict[str, Any],
        ) -> ProviderReply:
            observed_messages_per_turn.append(copy.deepcopy(messages))
            n_obs = len(context["observations"])
            plan = [
                ("count_posts", {"window": "reference", "dedupe": "canonical", "group_by": "none"}),
                ("count_posts", {"window": "current", "dedupe": "canonical", "group_by": "none"}),
                ("find_evidence", {"window": "reference", "group_by": "none", "limit": 5}),
                ("find_evidence", {"window": "current", "group_by": "none", "limit": 5}),
            ]
            if n_obs < len(plan):
                name, args = plan[n_obs]
                return ProviderReply(
                    payload={"type": "tool", "name": name, "arguments": args},
                    prompt_tokens=100,
                    completion_tokens=20,
                    total_tokens=120,
                    cached_prompt_tokens=50,
                )
            ref = context["observations"][0]["result"]
            cur = context["observations"][1]["result"]
            ev_ref = context["observations"][2]["result"]["items"][0]["post_id"]
            ev_cur = context["observations"][3]["result"]["items"][0]["post_id"]
            return ProviderReply(
                payload={
                    "type": "final",
                    "answer": {
                        "case_id": trend_case["case_id"],
                        "product_id": trend_case["product_id"],
                        "task_type": "trend",
                        "status": "insufficient_data"
                        if ref["coverage"] != "complete" or cur["coverage"] != "complete"
                        else "ok",
                        "findings": {
                            "reference": {"issue_posts": ref["issue_posts"], "total_posts": ref["total_posts"], "share_bp": 100},
                            "current": {"issue_posts": cur["issue_posts"], "total_posts": cur["total_posts"], "share_bp": 100},
                            "delta_bp": 0,
                            "direction": "flat",
                        },
                        "evidence": [
                            {"fact": "trend.reference", "kind": "post", "id": ev_ref},
                            {"fact": "trend.current", "kind": "post", "id": ev_cur},
                        ],
                        "action": {"type": "monitor", "rationale": "ok"},
                    },
                },
                prompt_tokens=120,
                completion_tokens=40,
                total_tokens=160,
                cached_prompt_tokens=80,
            )

    runtime = HarnessAgentRuntime()
    trace = runtime.solve_case(
        trend_case,
        compacting_harness,
        MultiToolMockProvider(),
        ToolRunner(ds, trend_case),
        dynamic_context={"skill_catalog": "- xhs-compliance", "memory_summary": {"working": []}},
    )
    assert trace.compacted_turns >= 1
    assert trace.cached_prompt_tokens == 280
    assert any(i.rule == "context_compaction" for i in trace.guardrail_interventions)
    assert trace.otel_attributes["gen_ai.system"] == "mock"
    assert trace.otel_attributes["gen_ai.usage.cached_input_tokens"] == 280
    assert trace.otel_attributes["harness.compacted_turns"] == trace.compacted_turns
    # Static prefix messages[0] must remain identical across every model turn
    sys_prompts = {turn[0]["content"] for turn in observed_messages_per_turn}
    assert len(sys_prompts) == 1
    assert "skill_catalog" in observed_messages_per_turn[0][1]["content"]
    assert any(
        m["content"].startswith("[Compacted Tool Observation]")
        for m in observed_messages_per_turn[-1]
    )


def test_memory_native_qdrant_user_isolation_and_profile_consolidation() -> None:
    async def _run() -> None:
        mem = ThreeTierMemory()
        try:
            # Flood Qdrant with 10 records from user-B so naive top-k post-filtering would crowd out user-A
            await mem.record_interaction(
                session_id="s-a",
                user_id="user-A",
                user_message="小红书文案写了第一合规吗？",
                assistant_summary="命中广告法第九条禁令。",
                intent="compliance_audit",
                entities={"platforms": ["小红书"], "topics": ["质保"]},
            )
            for idx in range(10):
                await mem.record_interaction(
                    session_id=f"s-b-{idx}",
                    user_id="user-B",
                    user_message="小红书文案写了绝对合规吗？",
                    assistant_summary=f"user-B 记录 {idx}",
                    intent="compliance_audit",
                    entities={"platforms": ["小红书"], "topics": ["电池"]},
                )

            ctx_a = await mem.load_context(session_id="s-a", user_id="user-A", query="小红书文案写了第一")
            assert len(ctx_a["episodic_memory"]) == 1
            assert "广告法" in ctx_a["episodic_memory"][0]["summary"]
            assert len(ctx_a["user_profile"]) == 1

            # Consolidate repeated interactions for user-A on the same primary intent
            await mem.record_interaction(
                session_id="s-a",
                user_id="user-A",
                user_message="再查一次小红书续航宣发",
                assistant_summary="请核对条款。",
                intent="compliance_audit",
                entities={"platforms": ["小红书"], "topics": ["续航"]},
            )
            ctx_a2 = await mem.load_context(session_id="s-a", user_id="user-A", query="续航")
            assert len(ctx_a2["user_profile"]) == 1
            assert ctx_a2["user_profile"][0]["mention_count"] == 2
            assert "续航" in ctx_a2["user_profile"][0]["tags"]
        finally:
            await mem.close()

    asyncio.run(_run())


def test_gating_policy_bounds_ahe_manifesto_dedupe_and_harness2_index(tmp_path: Path) -> None:
    v0 = build_baseline_harness()

    # Step 0 policy validation checks
    bad_ip = copy.deepcopy(v0.intent_policy)
    bad_ip["llm_weight"] = 1.8
    assert not check_boundary_guard(v0.apply_patch(HarnessPatch(rationale="bad weight", intent_policy=bad_ip)), v0).passed

    bad_rp = copy.deepcopy(v0.rag_policy)
    bad_rp["subquery_count"] = 99
    assert not check_boundary_guard(v0.apply_patch(HarnessPatch(rationale="bad subq", rag_policy=bad_rp)), v0).passed

    leaked_ip = copy.deepcopy(v0.intent_policy)
    leaked_ip["escalation_keywords"] = ["SYN-20261208-G01-trend"]
    assert not check_boundary_guard(v0.apply_patch(HarnessPatch(rationale="leak", intent_policy=leaked_ip)), v0).passed

    # Run harness2_ppc: checks manifesto verification and analysis_overview.md
    ds_dir = tmp_path / "ds"
    generate(ds_dir, 20261208)
    ds = load_dataset(ds_dir, include_holdout_gold=False)
    holdout_ids = {c["case_id"] for c in ds.cases_for("holdout")}
    ws = tmp_path / "ws_h2_manifesto"
    tfs = TraceFilesystem(ws / "trace_fs", holdout_case_ids=holdout_ids)
    from harness_rsi.evolution.base import EvolutionStrategy
    from harness_rsi.providers import ReplayProvider

    ctx = EvolutionContext(
        dataset=ds,
        provider=ReplayProvider(ds),
        runtime=HarnessAgentRuntime(),
        gate=HarnessGate(),
        trace_fs=tfs,
        workspace_dir=ws,
        rounds=1,
        candidates_per_round=3,
    )
    _, result = EvolutionEngine(build_strategy("harness2_ppc")).run(ctx)
    assert (ws / "trace_fs" / "analysis_overview.md").is_file()
    accepted = [c for c in result.candidates if c.accepted and c.round_number > 0]
    assert accepted
    assert accepted[0].manifesto is not None
    assert accepted[0].manifesto_verification is not None
    assert accepted[0].manifesto_verification["prediction_matched"] is True

    # Verify duplicate_candidate hash dedupe directly in EvolutionEngine
    class _NoOpDuplicateStrategy(EvolutionStrategy):
        name = "noop_dup"

        def propose_candidates(self, round_number, archive, harnesses, feedback_traces, ctx):
            del round_number, feedback_traces, ctx
            parent = archive[0]
            h = harnesses[parent.candidate_id]
            return [(parent.candidate_id, h.apply_patch(HarnessPatch(rationale="dup")), HarnessPatch(rationale="dup"))]

    dup_ws = tmp_path / "ws_dup"
    dup_ctx = EvolutionContext(
        dataset=ds,
        provider=ReplayProvider(ds),
        runtime=HarnessAgentRuntime(),
        gate=HarnessGate(),
        trace_fs=TraceFilesystem(dup_ws / "trace_fs", holdout_case_ids=holdout_ids),
        workspace_dir=dup_ws,
        rounds=1,
        candidates_per_round=1,
    )
    _, dup_res = EvolutionEngine(_NoOpDuplicateStrategy()).run(dup_ctx)
    dup_rejects = [
        c for c in dup_res.candidates if c.gate_report and c.gate_report.rejection_reason and "duplicate_candidate" in c.gate_report.rejection_reason
    ]
    assert dup_rejects

    # Harness2 INDEX.md preserves distinct historical candidate metrics
    h2_ws = tmp_path / "ws_h2"
    h2_strat = build_strategy("harness2_ppc")
    h2_ctx = EvolutionContext(
        dataset=ds,
        provider=ReplayProvider(ds),
        runtime=HarnessAgentRuntime(),
        gate=HarnessGate(),
        trace_fs=TraceFilesystem(h2_ws / "trace_fs", holdout_case_ids=holdout_ids),
        workspace_dir=h2_ws,
        rounds=1,
        candidates_per_round=1,
    )
    m1 = ObjectiveMetrics(
        total_cases=10,
        passed_cases=8,
        pass_rate=0.8,
        p0_errors=0,
        p0_error_rate=0.0,
        runtime_failures=0,
        avg_tokens=100.0,
        avg_tool_calls=2.0,
        p50_latency_ms=5,
        p95_latency_ms=10,
    )
    m2 = m1.model_copy(update={"passed_cases": 10, "pass_rate": 1.0})
    rec1 = CandidateRecord(
        candidate_id="cand-r1-00",
        parent_id="cand-r0-seed",
        version="v1",
        round_number=1,
        harness_hash=v0.content_hash(),
        metrics=m1,
        accepted=True,
        rationale="r1",
    )
    rec2 = CandidateRecord(
        candidate_id="cand-r2-00",
        parent_id="cand-r1-00",
        version="v2",
        round_number=2,
        harness_hash=v0.content_hash(),
        metrics=m2,
        accepted=True,
        rationale="r2",
    )
    h2_strat.on_candidate_accepted(rec1, v0, h2_ctx)
    h2_strat.on_candidate_accepted(rec2, v0, h2_ctx)
    idx_text = (h2_ws / "experience_library" / "marketing_voc" / "INDEX.md").read_text(encoding="utf-8")
    assert "`v1` | `cand-r1-00` | 80.0%" in idx_text
    assert "`v2` | `cand-r2-00` | 100.0%" in idx_text


def test_mcp_responses_api_files_and_orchestrate_canary_breaker(tmp_path: Path) -> None:
    app = create_app(
        AppSettings(
            dataset_root=tmp_path / "data" / "synthetic-v1",
            db_path=tmp_path / "runs" / "cp.sqlite",
            runs_root=tmp_path / "runs" / "harness",
            provider_name="replay",
            auto_init_demo=True,
        )
    )
    with TestClient(app) as client:
        ready = client.get("/readyz").json()
        assert ready["harness_components"] == 8
        assert ready["skills_count"] == 4
        assert ready["mcp_endpoint"] == "/mcp"

        # 8-component files export
        files_res = client.get("/api/v1/harnesses/v0/files")
        assert files_res.status_code == 200
        assert files_res.json()["components"] == 8
        assert "routing/intent_policy.yaml" in files_res.json()["files"]

        # OpenAI Responses API (/v1/responses)
        resp_api = client.post(
            "/v1/responses",
            json={"model": "active", "user": "resp-u1", "input": "哪个版本问题最多？"},
        )
        assert resp_api.status_code == 200
        assert resp_api.json()["object"] == "response"
        assert resp_api.json()["output_text"]
        assert "X-Harness-Receipt-Id" in resp_api.headers

        # MCP JSON-RPC 2.0 endpoint
        init_res = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_res.status_code == 200
        assert init_res.json()["result"]["protocolVersion"] == "2025-11-25"

        tools_res = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = {t["name"] for t in tools_res.json()["result"]["tools"]}
        assert {"orchestrate_compliance_voc", "hybrid_rag_search", "list_agent_skills", "get_agent_skill", "get_harness_version"} <= tool_names

        call_skill = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "get_agent_skill", "arguments": {"skill_id": "voc_attribution_v1", "reference": "denominator-and-bucketing.md"}},
            },
        )
        assert call_skill.json()["result"]["isError"] is False
        assert "unknown_count" in call_skill.json()["result"]["structuredContent"]["content"]

        call_orch = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "orchestrate_compliance_voc", "arguments": {"query": "小红书文案写绝对第一合规吗？"}},
            },
        )
        assert call_orch.json()["result"]["isError"] is False
        assert "compliance_auditor" in call_orch.json()["result"]["structuredContent"]["subagents_used"]

        res_list = client.post("/mcp", json={"jsonrpc": "2.0", "id": 5, "method": "resources/list"})
        uris = {r["uri"] for r in res_list.json()["result"]["resources"]}
        assert "harness://active/manifest" in uris
        assert "skill://xhs-compliance/SKILL.md" in uris

        res_read = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 6, "method": "resources/read", "params": {"uri": "skill://xhs-compliance/SKILL.md"}},
        )
        assert "广告法" in res_read.json()["result"]["contents"][0]["text"]

        bad_method = client.post("/mcp", json={"jsonrpc": "2.0", "id": 7, "method": "unknown/method"})
        assert bad_method.json()["error"]["code"] == -32601

        # Canary circuit breaker triggered via /api/v1/orchestrate
        v0_tree = app.state.registry.get_tree("v0")
        bad_cp = copy.deepcopy(v0_tree.context_policy)
        bad_cp["max_observation_chars"] = 512
        bad_tree = v0_tree.apply_patch(HarnessPatch(rationale="orchestrate canary", context_policy=bad_cp))
        app.state.registry.register_candidate(
            harness=bad_tree,
            parent_version_id="v0",
            strategy="canary_orch",
            metrics={},
            status="canary",
            version_id="v_orch_bad",
        )
        client.put(
            "/api/v1/routing",
            json={
                "stable_version_id": "v0",
                "canary_version_id": "v_orch_bad",
                "canary_weight": 100,
                "breaker_enabled": True,
                "breaker_min_samples": 2,
                "breaker_p0_threshold": 0.1,
                "breaker_failure_threshold": 0.2,
            },
        )

        orig_provider = app.state.orchestrator.provider

        class BrokenCanaryProvider:
            name = orig_provider.name
            model_name = orig_provider.model_name

            def identity(self) -> dict[str, Any]:
                return orig_provider.identity()

            def complete(self, role: str, messages: list[dict[str, str]], schema: dict[str, Any], context: dict[str, Any]) -> ProviderReply:
                if role == "solver" and context.get("harness") and context["harness"].content_hash() == bad_tree.content_hash():
                    return ProviderReply(payload={"broken": True}, prompt_tokens=10, completion_tokens=5, total_tokens=15, duration_ms=1)
                return orig_provider.complete(role, messages, schema, context)

        app.state.orchestrator.provider = BrokenCanaryProvider()
        tripped = None
        for idx in range(2):
            r = client.post("/api/v1/orchestrate", json={"query": "使用问题占比有变化吗？", "sticky_key": f"orch-{idx}"})
            assert r.status_code == 200
            body = r.json()
            assert body["p0_error"] is True
            assert body["status"] == "degraded"
            if "circuit_breaker_triggered" in body:
                tripped = body["circuit_breaker_triggered"]
        assert tripped is not None
        assert tripped["canary_version_id"] == "v_orch_bad"
        assert client.get("/api/v1/routing").json()["canary_weight"] == 0
        assert "harness_cached_tokens_total" in client.get("/metrics").text
