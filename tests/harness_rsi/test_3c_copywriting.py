"""Tests for 3C Hardware (Lenovo Tianxi AI) ProductSpecSnapshot, Feishu parser, Copywriter, Guardrails, Pairwise Judge, and DeepSeek preset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from fastapi.testclient import TestClient

from harness_rsi.backend.app import AppSettings, create_app
from harness_rsi.copywriting import CopywritingEngine
from harness_rsi.judge import LLMJudgeEvaluator
from harness_rsi.products import (
    build_tianxi_demo_data,
    compute_spec_diff,
    parse_feishu_doc_to_snapshot,
)
from harness_rsi.providers import OpenAICompatibleProvider, ProviderReply
from harness_rsi.seed import build_baseline_harness


def test_deepseek_preset_and_env_fallback(monkeypatch: Any) -> None:
    cfg = yaml.safe_load(Path("configs/deepseek.yaml").read_text(encoding="utf-8"))
    assert cfg["openai"]["base_url"] == "https://api.deepseek.com/v1"
    assert cfg["openai"]["model"] == "deepseek-chat"

    monkeypatch.delenv("HARNESS_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-test-123")
    prov = OpenAICompatibleProvider(cfg)
    assert prov.base_url == "https://api.deepseek.com/v1"
    assert prov.model_name == "deepseek-chat"
    assert prov.api_key == "sk-ds-test-123"


def test_feishu_doc_snapshot_parser_and_spec_diff() -> None:
    profile, feishu_rev1, feishu_rev2, _ = build_tianxi_demo_data()
    s1 = parse_feishu_doc_to_snapshot(profile.product_id, feishu_rev1, revision="rev_1")
    s2 = parse_feishu_doc_to_snapshot(profile.product_id, feishu_rev2, revision="rev_2")

    assert any(sp.approval_status == "pending_do_not_publish" for sp in s2.verified_specs)
    assert any(sp.approval_status == "approved" and "45 TOPS" in sp.value for sp in s2.verified_specs)
    assert any("免费送1年大会员" in c for c in s2.deprecated_claims)

    diff = compute_spec_diff(s1, s2)
    assert diff.from_revision == "rev_1"
    assert diff.to_revision == "rev_2"
    assert diff.newly_deprecated_claims
    assert any(dc.trigger == "deprecated_claim" for dc in diff.spec_drift_cases)
    assert any(dc.trigger == "condition_required" for dc in diff.spec_drift_cases)


def test_copywriting_guardrail_intercepts_and_rewrites_with_static_prefix() -> None:
    profile, _, feishu_rev2, notes = build_tianxi_demo_data()
    snap2 = parse_feishu_doc_to_snapshot(profile.product_id, feishu_rev2, revision="rev_2")
    v0 = build_baseline_harness()

    seen_sys_prompts: list[str] = []

    class BadThenGoodCopyProvider:
        name = "openai"
        model_name = "deepseek-chat"

        def __init__(self) -> None:
            self.calls = 0

        def identity(self) -> dict[str, Any]:
            return {"provider": self.name, "model": self.model_name}

        def complete(
            self,
            role: str,
            messages: list[dict[str, str]],
            schema: dict[str, Any],
            context: dict[str, Any],
        ) -> ProviderReply:
            self.calls += 1
            seen_sys_prompts.append(messages[0]["content"])
            if self.calls == 1:
                # Violates ad-law hyperbole, deprecated claim, missing condition, and title length
                return ProviderReply(
                    payload={
                        "titles": ["全网最强！天禧AI免费送1年大会员超值推荐必看清单", "标题二", "标题三"],
                        "cover_text": "全网最强",
                        "body": "联想天禧AI搭载45 TOPS算力，全网最强体验，免费送1年大会员，老款机型OTA全支持，闭眼冲就完事了。",
                        "tags": ["天禧AI", "联想", "电脑"],
                        "persona": "硬广口吻",
                        "grounded_spec_ids": ["SPEC-01"],
                    },
                    prompt_tokens=200,
                    completion_tokens=80,
                    total_tokens=280,
                    cached_prompt_tokens=100,
                )
            return ProviderReply(
                payload={
                    "titles": [
                        "高铁没网赶周报救我一命！天禧AI真香",
                        "出差带ThinkBook离线开会太省心",
                        "AI电脑别只看算力！本地文档秒搜实用",
                    ],
                    "cover_text": "断网也能写周报",
                    "body": (
                        "经常出差写周报的打工人一定懂，高铁进隧道没网真的崩溃。\n\n"
                        "最近用ThinkBook 16+酷睿Ultra指定机型体验天禧AI，45 TOPS NPU算力支持离线会议纪要，"
                        "断网也能本地语音转写。注意老款机型暂不支持该功能哦～评论区聊聊你的加班痛点？"
                    ),
                    "tags": ["联想天禧AI", "ThinkBook", "打工人效率", "AI电脑"],
                    "persona": "真实差旅打工人测评口吻",
                    "grounded_spec_ids": ["SPEC-01"],
                },
                prompt_tokens=240,
                completion_tokens=110,
                total_tokens=350,
                cached_prompt_tokens=180,
            )

    engine = CopywritingEngine()
    prov = BadThenGoodCopyProvider()
    res = engine.generate(
        query="帮我写一篇联想天禧AI高铁差旅小红书种草文案",
        harness=v0,
        provider=prov,
        snapshot=snap2,
        hit_notes=[n.model_dump(mode="json") for n in notes if n.label == "hit"],
        skill_text="前3行必须场景痛点切入",
    )
    assert prov.calls == 2
    assert len(set(seen_sys_prompts)) == 1
    assert res["status"] == "complete"
    assert res["p0_error"] is False
    assert res["compliance_report"]["passed"] is True
    assert res["compliance_report"]["rewrite_attempts"] == 1
    assert res["cached_tokens"] == 280
    assert any(g["recovered"] is True for g in res["guardrail_interventions"])


def test_pairwise_judge_and_end_to_end_3c_copywrite_api(tmp_path: Path) -> None:
    _, _, feishu_rev2, _ = build_tianxi_demo_data()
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
        # 1. Auto-seeded Lenovo Tianxi AI product & rev_1 spec
        prods = client.get("/api/v1/products").json()
        assert prods["count"] >= 1
        assert any(p["product_id"] == "lenovo_tianxi_ai_2026" and p["latest_revision"] == "rev_1" for p in prods["items"])

        # 2. Upload updated Feishu rev_2 doc -> creates rev_2, SpecDiff & regression cases, hot-updates RAG
        up = client.post(
            "/api/v1/products/lenovo_tianxi_ai_2026/spec",
            json={"raw_doc": feishu_rev2, "mine_drift_cases": True},
        )
        assert up.status_code == 200
        up_body = up.json()
        assert up_body["snapshot"]["revision"] == "rev_2"
        assert up_body["rag_docs_indexed"] >= 3
        suite = client.get("/api/v1/regression-suite").json()
        assert any(c["origin"] == "spec_drift" for c in suite["items"])

        # 3. Import historical Hit/Flop Xiaohongshu notes via CSV
        csv_payload = (
            "note_id,label,title,content,tags,likes,collects,comments,human_diagnosis\n"
            "XHS-HIT-CSV-1,hit,差旅党闭眼入！ThinkBook离线写纪要绝了,高铁进隧道断网也不慌，天禧AI本地语音转写直接出待办，ThinkBook 16+酷睿版实测稳。,天禧AI;ThinkBook;出差效率,1800,1200,95,痛点开篇真实口吻\n"
        )
        imp = client.post("/api/v1/products/lenovo_tianxi_ai_2026/notes/import", json={"csv_text": csv_payload})
        assert imp.status_code == 200
        assert imp.json()["imported"] == 1
        assert imp.json()["hit_count"] >= 2

        # 4. Dedicated /api/v1/copywrite and unified /api/v1/orchestrate both generate compliant Tianxi AI copy
        cw = client.post(
            "/api/v1/copywrite",
            json={"query": "写一篇天禧AI高铁差旅小红书种草文案", "product_id": "lenovo_tianxi_ai_2026"},
        )
        assert cw.status_code == 200
        cw_body = cw.json()
        assert cw_body["status"] == "complete"
        assert cw_body["spec_revision"] == "rev_2"
        assert "xhs_3c_copywriting_v1" in cw_body["skills_injected"]
        assert cw_body["compliance_report"]["passed"] is True
        assert len(cw_body["copywriting_draft"]["titles"]) == 3

        orch = client.post(
            "/api/v1/orchestrate",
            json={"query": "帮我写一篇联想天禧AI小新Pro16小红书笔记", "session_id": "s-3c", "user_id": "u-lenovo"},
        )
        assert orch.status_code == 200
        orch_body = orch.json()
        assert orch_body["intent"]["intent"] == "xhs_copywriting"
        assert "xhs_copywriter" in orch_body["subagents_used"]
        assert orch_body["compliance_report"]["passed"] is True

        # 5. Pairwise Judge endpoint compares good vs bad draft
        bad_draft = {
            "titles": ["全网最强产品"],
            "cover_text": "第一",
            "body": "全网最强100%不卡顿。",
            "tags": ["数码"],
        }
        pw = client.post(
            "/api/v1/judge/pairwise",
            json={
                "query": "写天禧AI小红书文案",
                "draft_a": cw_body["copywriting_draft"],
                "draft_b": bad_draft,
                "product_id": "lenovo_tianxi_ai_2026",
            },
        )
        assert pw.status_code == 200
        assert pw.json()["winner"] == "A"
        assert pw.json()["position_consistent"] is True

        # 6. Unit check for position-swapped live provider mode in LLMJudgeEvaluator
        class MockSwapJudge:
            name = "openai"
            model_name = "deepseek-chat"

            def identity(self) -> dict[str, Any]:
                return {"provider": self.name, "model": self.model_name}

            def complete(self, role: str, messages: list[dict[str, str]], schema: dict[str, Any], context: dict[str, Any]) -> ProviderReply:
                payload_in = json.loads(messages[1]["content"])
                # Always prefers whichever position contains "高铁"
                first_has_hit = "高铁" in json.dumps(payload_in["first"], ensure_ascii=False)
                return ProviderReply(
                    payload={
                        "winner": "first" if first_has_hit else "second",
                        "reason": "authentic pain-point hook",
                        "score_first": 4.8 if first_has_hit else 2.2,
                        "score_second": 2.2 if first_has_hit else 4.8,
                    }
                )

        pw_live = LLMJudgeEvaluator().evaluate_copywriting_pairwise(
            query="写天禧AI文案",
            draft_a=cw_body["copywriting_draft"],
            draft_b=bad_draft,
            provider=MockSwapJudge(),
        )
        assert pw_live["winner"] == "A"
        assert pw_live["position_consistent"] is True
        assert pw_live["score_a"] == 4.8


def test_phase2_watchlist_voc_mining_and_copywriting_evo(tmp_path: Path) -> None:
    import time

    from harness_rsi.voc_crawler import sanitize_xhs_url

    assert sanitize_xhs_url("https://www.xiaohongshu.com/explore/abc123?xsec_token=SECRET") == "https://www.xiaohongshu.com/explore/abc123"
    assert sanitize_xhs_url("https://evil.example.com/phish") is None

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
        # 1. Inspect default Tianxi AI watchlist & trigger demo_simulator crawl + VOC mining
        wl = client.get("/api/v1/products/lenovo_tianxi_ai_2026/watchlist")
        assert wl.status_code == 200
        assert wl.json()["watchlist"]["connector_type"] == "demo_simulator"

        run_res = client.post("/api/v1/products/lenovo_tianxi_ai_2026/watchlist/run")
        assert run_res.status_code == 200
        run_body = run_res.json()
        assert run_body["ingested_new"] == 5
        assert run_body["filtered_noise"] == 2
        assert run_body["mined_backfire_cases"] >= 2
        assert run_body["insight"]["top_pain_questions"]
        assert run_body["watchlist"]["last_run_at_utc"] is not None

        # Verify xsec_token stripped from stored VOC items and backfire regression cases mined
        voc_view = client.get("/api/v1/products/lenovo_tianxi_ai_2026/voc-insights").json()
        assert all("xsec_token" not in (item.get("source_url") or "") for item in voc_view["items"])
        suite = client.get("/api/v1/regression-suite").json()
        assert any(c["origin"] == "voc_backfire" for c in suite["items"])

        # 2. LocalExportFileConnector + /watchlist PUT
        export_file = tmp_path / "mediacrawler_export.jsonl"
        export_file.write_text(
            json.dumps(
                {
                    "item_id": "mc-local-1",
                    "channel": "search_note",
                    "note_id": "XHS-MC-901",
                    "text": "小新Pro16用户实测：接口够用，就是关心高负载风扇噪音控制如何？",
                    "likes": 88,
                    "source_url": "https://www.xiaohongshu.com/explore/999?xsec_token=SHOULD_STRIP",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        put_wl = client.put(
            "/api/v1/products/lenovo_tianxi_ai_2026/watchlist",
            json={
                "official_account_id": "lenovo_official_xhs",
                "watched_note_ids": ["XHS-OFFICIAL-101"],
                "search_keywords": ["联想天禧AI", "小新Pro16"],
                "cron_expr": "0 */6 * * *",
                "connector_type": "mediacrawler_export",
                "export_path": str(export_file),
                "enabled": True,
            },
        )
        assert put_wl.status_code == 200
        run_local = client.post("/api/v1/products/lenovo_tianxi_ai_2026/watchlist/run")
        assert run_local.status_code == 200
        assert run_local.json()["ingested_new"] == 1

        # 3. Copywriting automatically weaves mined live VOC pain question into draft
        cw = client.post(
            "/api/v1/copywrite",
            json={"query": "写一篇天禧AI小红书种草文案", "product_id": "lenovo_tianxi_ai_2026"},
        )
        assert cw.status_code == 200
        assert "评论区问得最多" in cw.json()["copywriting_draft"]["body"]

        # 4. Run copywriting_evo async job -> Two-layer Gate (Hard 3C + Pairwise Judge) -> Produces v1
        job_res = client.post(
            "/api/v1/evolution/jobs",
            json={
                "strategy": "copywriting_evo",
                "product_id": "lenovo_tianxi_ai_2026",
                "rounds": 1,
                "candidates_per_round": 2,
                "auto_promote": True,
            },
        )
        assert job_res.status_code == 202
        job_id = job_res.json()["job_id"]
        deadline = time.monotonic() + 15.0
        final_job = None
        while time.monotonic() < deadline:
            poll = client.get(f"/api/v1/evolution/jobs/{job_id}").json()
            if poll["status"] in {"succeeded", "failed", "cancelled"}:
                final_job = poll
                break
            time.sleep(0.05)
        assert final_job is not None
        assert final_job["status"] == "succeeded"
        assert final_job["produced_version_id"] is not None
        produced_vid = final_job["produced_version_id"]

        # Verify evolved harness contains copywriting ExperienceEntry & SOP notes and was promoted
        files_res = client.get(f"/api/v1/harnesses/{produced_vid}/files").json()
        assert "经验库" in files_res["files"]["skills/sop.json"] or "痛点" in files_res["files"]["skills/sop.json"]
        assert "EXP-CW-" in files_res["files"]["memory/experience_library.jsonl"]
        assert client.get("/api/v1/routing").json()["stable_version_id"] == produced_vid

