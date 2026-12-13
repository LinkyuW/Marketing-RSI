"""FastAPI Control Plane & Data Plane tests: gateway, receipts, SSE, idempotency, canary circuit breaker."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from harness_rsi.backend.app import AppSettings, create_app
from harness_rsi.models import HarnessPatch
from harness_rsi.providers import ProviderReply


def test_backend_gateway_evolution_sse_mining_and_circuit_breaker(tmp_path: Path) -> None:
    settings = AppSettings(
        dataset_root=tmp_path / "data" / "synthetic-v1",
        db_path=tmp_path / "runs" / "cp.sqlite",
        runs_root=tmp_path / "runs" / "harness",
        provider_name="replay",
        auto_init_demo=True,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        # 1. Health, Ready, Console UI, and Prometheus Metrics
        assert client.get("/healthz").json() == {"status": "ok"}
        ready = client.get("/readyz").json()
        assert ready["status"] == "ready"
        assert ready["stable_version_id"] == "v0"
        assert "Marketing-RSI v2" in client.get("/").text
        assert client.get("/static/app.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200

        # 2. Data Plane Diagnose + Chat + OpenAI /v1/chat/completions + Receipt headers
        diag = client.post("/api/v1/diagnose", json={"task_type": "trend", "sticky_key": "user-1"})
        assert diag.status_code == 200
        assert "X-Harness-Receipt-Id" in diag.headers
        assert diag.headers["X-Harness-Version"] == "v0"
        receipt_id = diag.headers["X-Harness-Receipt-Id"]
        assert client.get(f"/api/v1/receipts/{receipt_id}").status_code == 200

        chat = client.post("/api/v1/chat", json={"message": "最近电池讨论有哪些？", "history": []})
        assert chat.status_code == 200
        assert chat.json()["route"] == "search"

        oai = client.post(
            "/v1/chat/completions",
            json={"model": "active", "user": "user-oai", "messages": [{"role": "user", "content": "哪个版本问题最多？"}]},
        )
        assert oai.status_code == 200
        assert "X-Harness-Receipt-Id" in oai.headers
        oai_body = oai.json()
        assert oai_body["object"] == "chat.completion"
        assert oai_body["choices"][0]["message"]["content"]

        # 3. Feedback Submission, Review, and Failure Mining into Regression Suite
        fb = client.post(
            "/api/v1/feedback",
            json={
                "receipt_id": receipt_id,
                "category": "count",
                "issue": "分母计算未锁死原始计数",
                "correction": "必须原样复制 canonical count_posts 的 total_posts。",
            },
        )
        assert fb.status_code == 200
        fb_id = fb.json()["feedback_id"]
        rev = client.post(f"/api/v1/feedback/{fb_id}/review", json={"decision": "approve", "target": "harness"})
        assert rev.status_code == 200
        assert rev.json()["status"] == "approved"

        mined = client.post("/api/v1/regression-suite/mine", json={"limit": 20})
        assert mined.status_code == 200
        assert mined.json()["suite_size"] >= 1

        # 4. Async Evolution Job + Idempotency-Key + SSE Stream + Holdout Eval + Registry Diff & Promote
        job_req = {"strategy": "gepa_pareto", "rounds": 1, "candidates_per_round": 3}
        j1 = client.post("/api/v1/evolution/jobs", json=job_req, headers={"Idempotency-Key": "idem-gepa-001"})
        j2 = client.post("/api/v1/evolution/jobs", json=job_req, headers={"Idempotency-Key": "idem-gepa-001"})
        assert j1.status_code == 202
        assert j2.status_code == 200
        assert j1.json()["job_id"] == j2.json()["job_id"]
        assert j2.json()["deduplicated"] is True
        job_id = j1.json()["job_id"]

        deadline = time.monotonic() + 25.0
        job_state: dict[str, Any] = {}
        while time.monotonic() < deadline:
            job_state = client.get(f"/api/v1/evolution/jobs/{job_id}").json()
            if job_state["status"] in {"succeeded", "failed", "cancelled"}:
                break
            time.sleep(0.15)
        assert job_state["status"] == "succeeded"
        produced_vid = job_state["produced_version_id"]
        assert produced_vid == "v1"

        sse = client.get(f"/api/v1/evolution/jobs/{job_id}/events")
        assert sse.status_code == 200
        assert "event: completed" in sse.text

        diff_res = client.get(f"/api/v1/harnesses/v0/diff/{produced_vid}").json()
        assert "skills/sop.json" in diff_res["diffs"]

        holdout_res = client.post(f"/api/v1/evolution/jobs/{job_id}/evaluate-holdout")
        assert holdout_res.status_code == 200
        assert holdout_res.json()["metrics"]["arms"]["B"]["passed"] == 30

        prom = client.post("/api/v1/harnesses/promote", json={"version_id": produced_vid})
        assert prom.status_code == 200
        assert prom.json()["routing"]["stable_version_id"] == produced_vid

        # 5. Canary Routing + Auto-Rollback Circuit Breaker
        # Register a deliberately defective canary version v_bad
        v1_tree = app.state.registry.get_tree(produced_vid)
        bad_context = copy.deepcopy(v1_tree.context_policy)
        bad_context["max_observation_chars"] = 512
        bad_tree = v1_tree.apply_patch(HarnessPatch(rationale="canary test variant", context_policy=bad_context))
        bad_ver = app.state.registry.register_candidate(
            harness=bad_tree,
            parent_version_id=produced_vid,
            strategy="canary_test",
            metrics={},
            status="canary",
            version_id="v_bad",
        )
        assert bad_ver["version_id"] == "v_bad"

        put_route = client.put(
            "/api/v1/routing",
            json={
                "stable_version_id": produced_vid,
                "canary_version_id": "v_bad",
                "canary_weight": 100,
                "breaker_enabled": True,
                "breaker_min_samples": 3,
                "breaker_p0_threshold": 0.1,
                "breaker_failure_threshold": 0.2,
            },
        )
        assert put_route.status_code == 200
        assert put_route.json()["canary_weight"] == 100

        # Wrap provider so canary requests return invalid JSON payload causing P0 invalid_output
        orig_provider = app.state.provider

        class FailingCanaryProvider:
            name = orig_provider.name
            model_name = orig_provider.model_name

            def identity(self) -> dict[str, Any]:
                return orig_provider.identity()

            def complete(self, role: str, messages: list[dict[str, str]], schema: dict[str, Any], context: dict[str, Any]) -> ProviderReply:
                if role == "solver" and context.get("harness") and context["harness"].content_hash() == bad_tree.content_hash():
                    return ProviderReply(payload={"broken": True}, prompt_tokens=10, completion_tokens=5, total_tokens=15, duration_ms=1)
                return orig_provider.complete(role, messages, schema, context)

        app.state.provider = FailingCanaryProvider()

        breaker_triggered = None
        for idx in range(3):
            resp = client.post("/api/v1/diagnose", json={"task_type": "trend", "sticky_key": f"canary-{idx}"})
            assert resp.status_code == 200
            assert resp.headers["X-Harness-Version"] == "v_bad"
            if "circuit_breaker_triggered" in resp.json():
                breaker_triggered = resp.json()["circuit_breaker_triggered"]

        assert breaker_triggered is not None
        assert breaker_triggered["canary_version_id"] == "v_bad"
        assert breaker_triggered["fallback_version_id"] == produced_vid

        routing_after = client.get("/api/v1/routing").json()
        assert routing_after["canary_weight"] == 0
        assert routing_after["canary_version_id"] is None
        assert client.get("/api/v1/harnesses/v_bad").json()["status"] == "rolled_back"
        assert len(client.get("/api/v1/circuit-breaker/events").json()["items"]) == 1

        # Next request automatically routes cleanly back to stable!
        app.state.provider = orig_provider
        recovered = client.post("/api/v1/diagnose", json={"task_type": "trend"})
        assert recovered.headers["X-Harness-Version"] == produced_vid
        assert recovered.headers["X-Harness-Route-Bucket"] == "stable"

        # Rollback back to v0 check
        rb = client.post("/api/v1/harnesses/rollback", json={"target_version_id": "v0"})
        assert rb.status_code == 200
        assert rb.json()["routing"]["stable_version_id"] == "v0"

        prom_text = client.get("/metrics").text
        assert "harness_circuit_breaker_trips_total 1" in prom_text
        assert "harness_requests_total" in prom_text
