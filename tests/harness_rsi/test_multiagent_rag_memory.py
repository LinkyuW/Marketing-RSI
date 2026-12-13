"""Tests for 3-way intent routing, Qdrant+BM25 Hybrid RAG, 3-tier Memory, Dynamic Skills, Multi-Agent & 4D Judge."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from harness_rsi.backend.app import AppSettings, create_app
from harness_rsi.intent import IntentRouter
from harness_rsi.judge import LLMJudgeEvaluator
from harness_rsi.rag import HybridRAGEngine
from harness_rsi.seed import build_baseline_harness
from harness_rsi.skills import DynamicSkillLoader
from medicalrsi.marketing.dataset import load_dataset
from medicalrsi.marketing.fixtures import generate


def test_intent_rag_skills_and_judge_unit(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    generate(ds_dir, 20261208)
    ds = load_dataset(ds_dir)
    v0 = build_baseline_harness()

    # 1. 3-way Intent Router: compound + escalation + entity extraction
    router = IntentRouter()
    compound = router.classify("小红书文案写绝对第一合规吗？最近哪个版本电池投诉最多？", v0)
    assert compound.is_compound is True
    assert compound.intent in {"compliance_audit", "voc_version"}
    assert compound.secondary_intent is not None
    assert "小红书" in compound.entities["platforms"]
    assert "电池" in compound.entities["topics"]

    esc = router.classify("用户投诉虚假宣传，市监局要行政处罚，请转人工", v0)
    assert esc.requires_escalation is True

    # 2. Qdrant + BM25 Hybrid Multi-Query RAG with hash dedupe & rerank
    rag = HybridRAGEngine(ds)
    rag_res = rag.retrieve("小红书宣传文案写绝对第一和质保条款一致吗？", v0)
    assert len(rag_res["subqueries"]) >= 2
    assert rag_res["documents"]
    doc_ids = [d["doc_id"] for d in rag_res["documents"]]
    assert any(did.startswith(("LAW-", "XHS-", "CASE-")) for did in doc_ids)

    # 3. Dynamic Markdown/JSON Skills Loader
    skills = DynamicSkillLoader()
    listed = skills.list_skills()
    assert len(listed) >= 3
    injected_text, skill_ids = skills.render_injection(
        agent_role="compliance_auditor",
        intent="compliance_audit",
        message="小红书种草文案写了第一合规吗",
    )
    assert "xhs_compliance_v1" in skill_ids
    assert "广告法" in injected_text

    # 4. 4D LLM-as-Judge Evaluator
    judge = LLMJudgeEvaluator()
    score = judge.evaluate(
        query="小红书文案合规吗？",
        answer="命中广告法第九条绝对化用语禁令，且与条款存在冲突，建议修改。",
        citations=[{"id": "LAW-AD-009"}, {"id": "C-1"}],
        subagents_used=["compliance_auditor", "voc_analyst"],
    )
    assert score.passed is True
    assert score.overall_score >= 4.0


def test_orchestrate_memory_skills_and_judge_endpoints(tmp_path: Path) -> None:
    settings = AppSettings(
        dataset_root=tmp_path / "data" / "synthetic-v1",
        db_path=tmp_path / "runs" / "cp.sqlite",
        runs_root=tmp_path / "runs" / "harness",
        provider_name="replay",
        auto_init_demo=True,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        # Skills listing
        sk = client.get("/api/v1/skills")
        assert sk.status_code == 200
        assert sk.json()["count"] >= 3

        # Compound query -> parallel Primary + Auxiliary subagents + Dynamic Skills + 3-tier Memory
        r1 = client.post(
            "/api/v1/orchestrate",
            json={
                "query": "小红书文案写绝对第一合规吗？最近哪个版本电池投诉最多？",
                "session_id": "sess-e2e-1",
                "user_id": "op-alice",
            },
        )
        assert r1.status_code == 200
        assert "X-Harness-Receipt-Id" in r1.headers
        body1 = r1.json()
        assert body1["intent"]["is_compound"] is True
        assert "compliance_auditor" in body1["subagents_used"]
        assert "voc_analyst" in body1["subagents_used"]
        assert body1["skills_injected"]
        assert body1["citations"]

        # Second turn in same session verifies Redis Working Memory + Qdrant Episodic & Profile Memory
        r2 = client.post(
            "/api/v1/orchestrate",
            json={
                "query": "用户投诉虚假宣传要行政处罚，请转人工",
                "session_id": "sess-e2e-1",
                "user_id": "op-alice",
            },
        )
        assert r2.status_code == 200
        body2 = r2.json()
        assert body2["escalated"] is True
        assert "risk_escalator" in body2["subagents_used"]
        assert len(body2["memory_context"]["working_memory"]) >= 2
        assert len(body2["memory_context"]["episodic_memory"]) >= 1
        assert len(body2["memory_context"]["user_profile"]) >= 1

        # Memory inspection endpoint
        mem_res = client.get("/api/v1/memory/sess-e2e-1", params={"user_id": "op-alice", "query": "小红书"})
        assert mem_res.status_code == 200
        assert len(mem_res.json()["working_memory"]) >= 4

        # 4D LLM-as-Judge on persisted receipt
        j_res = client.post("/api/v1/judge/evaluate", json={"receipt_id": body1["receipt_id"]})
        assert j_res.status_code == 200
        assert j_res.json()["passed"] is True
        assert j_res.json()["overall_score"] >= 3.5
