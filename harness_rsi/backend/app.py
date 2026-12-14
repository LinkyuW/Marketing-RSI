"""FastAPI Control Plane & Data Plane gateway for Marketing-RSI v2."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import uvicorn
import yaml
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field
from sse_starlette.sse import EventSourceResponse

from harness_rsi.backend.db import ControlPlaneDB
from harness_rsi.backend.mcp import handle_mcp_request
from harness_rsi.backend.metrics import MetricsRegistry
from harness_rsi.backend.registry import HarnessRegistry
from harness_rsi.backend.router import TrafficRouter
from harness_rsi.backend.worker import EvolutionWorker
from harness_rsi.holdout import evaluate_holdout, verify_holdout_run
from harness_rsi.judge import LLMJudgeEvaluator
from harness_rsi.memory import ThreeTierMemory
from harness_rsi.models import utc_now_iso
from harness_rsi.orchestrator import MultiAgentOrchestrator
from harness_rsi.products import (
    ImportedNoteItem,
    ProductSpecSnapshot,
    build_tianxi_demo_data,
    compute_spec_diff,
    parse_feishu_doc_to_snapshot,
    parse_notes_csv,
)
from harness_rsi.providers import LLMProvider, ProviderError, build_provider
from harness_rsi.rag import HybridRAGEngine
from harness_rsi.runtime import HarnessAgentRuntime
from harness_rsi.skills import DynamicSkillLoader
from harness_rsi.traces import FailureMiner
from harness_rsi.voc_crawler import (
    ConnectorType,
    ProductWatchlist,
    build_connector,
    ingest_and_mine_voc,
)
from medicalrsi.marketing.contracts import ContractError
from medicalrsi.marketing.dataset import Dataset, load_dataset, normalize
from medicalrsi.marketing.fixtures import generate

STATIC_DIR = Path(__file__).parent / "static"

TREND_KW = ("趋势", "上升", "下降", "变化", "占比", "环比", "trend")
VERSION_KW = ("版本", "哪个版本", "version")
CLAIM_KW = ("宣传", "文案", "条款", "承诺", "一致", "claim", "warranty")

CHAT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "follow_up": {"type": "string"},
    },
    "required": ["answer", "citations", "follow_up"],
    "additionalProperties": False,
}


def default_provider_config() -> dict[str, Any]:
    return {
        "model": {
            "name": os.environ.get("HARNESS_OLLAMA_MODEL", "gemma4:26b"),
            "base_url": os.environ.get("HARNESS_OLLAMA_URL", "http://127.0.0.1:11434"),
            "temperature": 0.0,
            "num_ctx": 16384,
            "num_predict": 2048,
        },
        "openai": {
            "base_url": os.environ.get("HARNESS_LLM_BASE_URL", "https://api.openai.com/v1"),
            "api_key": os.environ.get("HARNESS_LLM_API_KEY", ""),
            "model": os.environ.get("HARNESS_LLM_MODEL", "gpt-4.1-mini"),
            "temperature": 0.0,
            "max_retries": 2,
            "cost_per_1k_prompt_usd": 0.0004,
            "cost_per_1k_completion_usd": 0.0016,
        },
        "limits": {
            "max_model_calls": 10,
            "max_tool_calls": 6,
            "episode_seconds": 30,
        },
        "gate": {
            "min_pass_gain": 1,
            "max_p95_latency_ms": 15000,
            "max_avg_tokens": 16000,
        },
    }


@dataclass
class AppSettings:
    dataset_root: Path = Path("data/harness_demo/synthetic-v1")
    db_path: Path = Path("runs/harness_control_plane.sqlite")
    runs_root: Path = Path("runs/harness_rsi")
    provider_name: str = "replay"
    provider_config: dict[str, Any] = field(default_factory=default_provider_config)
    auto_init_demo: bool = True


# ---------- Request Schemas ----------


class DiagnoseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str | None = None
    task_type: Literal["trend", "version", "claim"] | None = None
    sticky_key: str | None = None
    version_id: str | None = None
    seed: int = 11


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=2000)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=12)
    sticky_key: str | None = None
    version_id: str | None = None


class OpenAIChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "active"
    messages: list[dict[str, Any]] = Field(min_length=1)
    user: str | None = None


class OpenAIResponseCreateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "active"
    input: str | list[dict[str, Any]]
    user: str | None = None
    previous_response_id: str | None = None


def _parse_responses_input(raw_input: str | list[dict[str, Any]]) -> tuple[str, list[dict[str, str]]]:
    if isinstance(raw_input, str):
        return raw_input, []
    msgs: list[dict[str, str]] = []
    for item in raw_input:
        role = str(item.get("role", "user"))
        content = item.get("content", "")
        if isinstance(content, list):
            parts = [str(block.get("text", "")) for block in content if isinstance(block, dict) and block.get("text")]
            text = "\n".join(parts)
        else:
            text = str(content)
        if text:
            msgs.append({"role": role, "content": text})
    user_msgs = [m["content"] for m in msgs if m["role"] == "user"]
    last_msg = user_msgs[-1] if user_msgs else (msgs[-1]["content"] if msgs else "")
    history = [m for m in msgs[:-1] if m["role"] in {"user", "assistant"}]
    return last_msg, history


class PromoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_id: str
    clear_canary: bool = True


class RollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_version_id: str | None = None


class RoutingUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stable_version_id: str | None = None
    canary_version_id: str | None = None
    canary_weight: int | None = Field(default=None, ge=0, le=100)
    shadow_version_id: str | None = None
    breaker_enabled: bool | None = None
    breaker_window: int | None = Field(default=None, ge=1, le=200)
    breaker_min_samples: int | None = Field(default=None, ge=1, le=100)
    breaker_p0_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    breaker_failure_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class FeedbackCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    receipt_id: str
    category: Literal["count", "evidence", "scope", "action", "other"]
    issue: str = Field(min_length=3, max_length=600)
    correction: str = Field(min_length=1, max_length=1500)


class FeedbackReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject"]
    target: Literal["harness", "skill", "data", "tool"] | None = None


class EvolutionJobCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: Literal["meta_harness", "gepa_pareto", "harness2_ppc", "copywriting_evo"] = "meta_harness"
    provider_name: Literal["replay", "ollama", "openai"] | None = None
    base_version_id: str | None = None
    rounds: int = Field(default=1, ge=1, le=5)
    candidates_per_round: int = Field(default=3, ge=1, le=6)
    auto_promote: bool = False
    canary_weight_on_accept: int = Field(default=0, ge=0, le=100)
    product_id: str | None = None


class WatchlistUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    official_account_id: str = "lenovo_official_xhs"
    watched_note_ids: list[str] = Field(default_factory=list)
    search_keywords: list[str] = Field(default_factory=list)
    cron_expr: str = "0 2 * * *"
    connector_type: ConnectorType = "demo_simulator"
    export_path: str | None = None
    enabled: bool = True


class VOCSnapshotIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[dict[str, Any]]
    mine_backfire_cases: bool = True


class MineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=50, ge=1, le=200)


class OrchestrateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    session_id: str = "default-session"
    user_id: str = "default-operator"
    sticky_key: str | None = None
    version_id: str | None = None
    product_id: str | None = None
    persona: str = "真实职场打工人测评口吻"
    prior_draft: str | None = None


class JudgeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    receipt_id: str | None = None
    query: str | None = None
    answer: str | None = None


class ProductCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product_id: str = Field(min_length=2, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    brand: str = "联想 Lenovo"
    category: str = "3c_hardware"
    description: str = ""


class ProductSpecUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_doc: str | None = None
    snapshot: dict[str, Any] | None = None
    revision: str | None = None
    mine_drift_cases: bool = True


class NotesImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    csv_text: str | None = None
    notes: list[dict[str, Any]] | None = None


class CopywriteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    product_id: str | None = "lenovo_tianxi_ai_2026"
    persona: str = "真实职场打工人测评口吻"
    prior_draft: str | None = None
    session_id: str = "copywrite-session"
    user_id: str = "default-operator"
    sticky_key: str | None = None
    version_id: str | None = None


class PairwiseJudgeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    draft_a: dict[str, Any]
    draft_b: dict[str, Any]
    product_id: str | None = None


def _detect_intent(text: str) -> str | None:
    low = text.lower()
    if any(k in low for k in TREND_KW):
        return "trend"
    if any(k in low for k in VERSION_KW):
        return "version"
    if any(k in low for k in CLAIM_KW):
        return "claim"
    return None


def _pick_case(dataset: Dataset, case_id: str | None, task_type: str | None) -> dict[str, Any]:
    # Never serve holdout truth; default serving routes across non-holdout cases
    non_holdout_groups = set(dataset.split.get("feedback", [])) | set(dataset.split.get("validation", []))
    pool = [c for c in dataset.cases if c["group_id"] in non_holdout_groups] or list(dataset.cases)
    if case_id:
        for case in dataset.cases:
            if case["case_id"] == case_id:
                return case
        raise ContractError(f"unknown case_id: {case_id}")
    if task_type:
        for case in pool:
            if case["task_type"] == task_type:
                return case
        raise ContractError(f"no case found for task_type={task_type}")
    return pool[0]


def _retrieve_posts(dataset: Dataset, query: str, top_k: int) -> list[dict[str, Any]]:
    terms = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{2}", normalize(query)))
    ranked = []
    for post in dataset.posts:
        post_terms = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{2}", normalize(post["text"])))
        overlap = len(terms & post_terms)
        ranked.append((overlap, post["posted_at_utc"], post["post_id"], post))
    ranked.sort(key=lambda r: (-r[0], r[1], r[2]))
    hits = [r[3] for r in ranked if r[0] > 0]
    return (hits or [r[3] for r in ranked])[: max(1, top_k)]


def _format_case_answer_prose(task_type: str, result: dict[str, Any]) -> str:
    ans = result.get("answer")
    if not ans:
        return f"任务执行未完成（status={result['status']}），已记录回执 {result['receipt_id']}。"
    f = ans["findings"]
    if task_type == "trend":
        ref, cur = f["reference"], f["current"]
        if ans["status"] != "ok" or f.get("delta_bp") is None:
            return "当前窗口采集覆盖不足，无法可靠判断趋势变化（insufficient_data）。"
        delta_pp = f["delta_bp"] / 100.0
        direction = {"up": "上升", "down": "下降", "flat": "持平"}.get(f["direction"], "未知")
        return (
            f"对照期 {ref['issue_posts']}/{ref['total_posts']}（{ref['share_bp'] / 100:.1f}%），"
            f"当期 {cur['issue_posts']}/{cur['total_posts']}（{cur['share_bp'] / 100:.1f}%），"
            f"趋势{direction} {abs(delta_pp):.2f} 个百分点。"
        )
    if task_type == "version":
        buckets = "、".join(f"{b['version_id']}={b['count']}" for b in f["by_version"]) or "无已知版本"
        return f"当期问题总计 {f['issue_posts']} 条（{buckets}；未知版本 {f['unknown_count']} 条）。"
    verdict = {"consistent": "一致", "conflict": "存在冲突", "unknown": "资料不足"}.get(f["consistency"], f["consistency"])
    return f"宣传文案与条款核对结果：{verdict}（creative={f['creative_value']}, terms={f['terms_value']}）。"


def create_app(settings: AppSettings | None = None) -> FastAPI:
    cfg = settings or AppSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if cfg.auto_init_demo and not (cfg.dataset_root / "dataset.json").is_file():
            generate(cfg.dataset_root, 20261208)
        dataset = load_dataset(cfg.dataset_root, include_holdout_gold=False)
        db = ControlPlaneDB(cfg.db_path)
        metrics = MetricsRegistry()
        registry = HarnessRegistry(db, metrics)
        runtime = HarnessAgentRuntime(cfg.provider_config.get("limits"))
        provider: LLMProvider = build_provider(cfg.provider_name, cfg.provider_config, dataset)
        router = TrafficRouter(db, registry, metrics, runtime)
        rag = HybridRAGEngine(dataset)
        memory = ThreeTierMemory()
        skills = DynamicSkillLoader()
        orchestrator = MultiAgentOrchestrator(
            dataset=dataset,
            provider=provider,
            runtime=runtime,
            rag=rag,
            memory=memory,
            skills=skills,
            db=db,
        )
        if cfg.auto_init_demo and not db.list_products():
            demo_prod, feishu_rev1, _, demo_notes = build_tianxi_demo_data()
            db.upsert_product(
                product_id=demo_prod.product_id,
                name=demo_prod.name,
                brand=demo_prod.brand,
                category=demo_prod.category,
                description=demo_prod.description,
            )
            snap1 = parse_feishu_doc_to_snapshot(demo_prod.product_id, feishu_rev1, revision="rev_1", provider=None)
            db.save_spec_snapshot(
                product_id=demo_prod.product_id,
                revision=snap1.revision,
                effective_from=snap1.effective_from,
                source_format=snap1.source_format,
                content_hash=snap1.content_hash,
                snapshot=snap1.model_dump(mode="json"),
                diff=None,
            )
            db.import_reference_notes([n.model_dump(mode="json") for n in demo_notes])
            db.upsert_watchlist(
                product_id=demo_prod.product_id,
                official_account_id="lenovo_official_xhs",
                watched_note_ids=["XHS-OFFICIAL-101", "XHS-OFFICIAL-102"],
                search_keywords=["联想天禧AI", "ThinkBook AI", "小新 离线"],
                cron_expr="0 2 * * *",
                connector_type="demo_simulator",
                enabled=True,
            )
            rag.upsert_product_context(
                product_id=demo_prod.product_id,
                snapshot=snap1.model_dump(mode="json"),
                hit_notes=[n.model_dump(mode="json") for n in demo_notes if n.label == "hit"],
                voc_insight=db.get_latest_voc_insight(demo_prod.product_id),
            )
        else:
            for prod in db.list_products():
                latest_snap = db.get_latest_spec_snapshot(prod["product_id"])
                hit_notes = db.list_reference_notes(prod["product_id"], label="hit", limit=20)
                voc_ins = db.get_latest_voc_insight(prod["product_id"])
                if latest_snap or hit_notes or voc_ins:
                    rag.upsert_product_context(
                        product_id=prod["product_id"],
                        snapshot=latest_snap["snapshot"] if latest_snap else None,
                        hit_notes=hit_notes,
                        voc_insight=voc_ins,
                    )
        judge = LLMJudgeEvaluator()
        worker = EvolutionWorker(
            db=db,
            registry=registry,
            metrics=metrics,
            dataset_root=cfg.dataset_root,
            runs_root=cfg.runs_root,
            provider_config=cfg.provider_config,
        )
        metrics.set_gauge("harness_active_regression_cases", float(len(db.list_regression_cases())))
        await worker.start()

        app.state.settings = cfg
        app.state.dataset = dataset
        app.state.db = db
        app.state.metrics = metrics
        app.state.registry = registry
        app.state.runtime = runtime
        app.state.provider = provider
        app.state.router = router
        app.state.rag = rag
        app.state.memory = memory
        app.state.skills = skills
        app.state.orchestrator = orchestrator
        app.state.judge = judge
        app.state.worker = worker
        try:
            yield
        finally:
            await worker.stop()
            await memory.close()
            db.close()

    app = FastAPI(
        title="Marketing-RSI v2 Control Plane & Agent Gateway",
        version="2.0.0",
        description="Harness Recursive Self-Improvement Backend (Zero-LoRA)",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex
        request.state.request_id = req_id
        started = time.monotonic()
        response = await call_next(request)
        elapsed_ms = int((time.monotonic() - started) * 1000)
        response.headers["X-Request-Id"] = req_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    # ---------- Health & Metrics ----------

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(request: Request) -> dict[str, Any]:
        st = request.app.state
        routing = st.router.get_routing()
        return {
            "status": "ready",
            "dataset_id": st.dataset.manifest["dataset_id"],
            "provider": st.provider.name,
            "harness_components": 8,
            "skills_count": len(st.skills.list_skills()),
            "mcp_endpoint": "/mcp",
            "stable_version_id": routing["stable_version_id"],
            "canary_version_id": routing["canary_version_id"],
            "canary_weight": routing["canary_weight"],
        }

    @app.get("/metrics")
    def prometheus_metrics(request: Request) -> PlainTextResponse:
        text = request.app.state.metrics.render_prometheus()
        return PlainTextResponse(text, media_type="text/plain; version=0.0.4; charset=utf-8")

    # ---------- Static Control Console ----------

    @app.get("/")
    def console_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/static/app.css")
    def console_css() -> FileResponse:
        return FileResponse(STATIC_DIR / "app.css", media_type="text/css; charset=utf-8")

    @app.get("/static/app.js")
    def console_js() -> FileResponse:
        return FileResponse(STATIC_DIR / "app.js", media_type="text/javascript; charset=utf-8")

    # ---------- Data Plane: Diagnose, Chat, OpenAI Gateway ----------

    @app.post("/api/v1/diagnose")
    def api_diagnose(body: DiagnoseRequest, request: Request) -> JSONResponse:
        st = request.app.state
        try:
            case = _pick_case(st.dataset, body.case_id, body.task_type)
            result = st.router.execute_case(
                dataset=st.dataset,
                case=case,
                provider=st.provider,
                request_id=request.state.request_id,
                endpoint="/api/v1/diagnose",
                request_payload=body.model_dump(mode="json"),
                sticky_key=body.sticky_key,
                pinned_version_id=body.version_id,
                seed=body.seed,
                limits=cfg.provider_config.get("limits"),
            )
        except ContractError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        headers = {
            "X-Harness-Receipt-Id": result["receipt_id"],
            "X-Harness-Version": result["version_id"],
            "X-Harness-Route-Bucket": result["route_bucket"],
        }
        return JSONResponse(content=result, headers=headers)

    def _run_chat_turn(
        st: Any,
        *,
        message: str,
        history: list[dict[str, str]],
        sticky_key: str | None,
        pinned_version_id: str | None,
        request_id: str,
        endpoint: str,
        raw_payload: dict[str, Any],
    ) -> dict[str, Any]:
        intent = _detect_intent(message)
        if intent in {"trend", "version", "claim"}:
            case = _pick_case(st.dataset, None, intent)
            diag = st.router.execute_case(
                dataset=st.dataset,
                case=case,
                provider=st.provider,
                request_id=request_id,
                endpoint=endpoint,
                request_payload=raw_payload,
                sticky_key=sticky_key,
                pinned_version_id=pinned_version_id,
                limits=cfg.provider_config.get("limits"),
            )
            prose = _format_case_answer_prose(intent, diag)
            citations = []
            if diag.get("answer"):
                posts_map = {p["post_id"]: p for p in st.dataset.posts}
                claims_map = {c["claim_id"]: c for c in st.dataset.claims}
                for ev in diag["answer"].get("evidence", []):
                    eid = ev["id"]
                    if eid in posts_map:
                        citations.append({"id": eid, "kind": "post", "excerpt": posts_map[eid]["text"][:180]})
                    elif eid in claims_map:
                        citations.append({"id": eid, "kind": "claim", "excerpt": claims_map[eid]["excerpt"][:180]})
            return {
                **diag,
                "route": "agent",
                "task_type": intent,
                "case_id": case["case_id"],
                "prose": prose,
                "citations": citations,
                "follow_up": "如需纠错或查看完整证据链，可使用右侧回执 ID 提交反馈。",
            }

        decision = st.router.choose_route(sticky_key=sticky_key, pinned_version_id=pinned_version_id)
        harness = st.registry.get_tree(decision.version_id)
        top_k = int(harness.context_policy.get("retrieval_top_k", 6))
        posts = _retrieve_posts(st.dataset, message, top_k)
        notes = [{"id": p["post_id"], "date": p["posted_at_utc"][:10], "text": p["text"][:300]} for p in posts]
        sys_msg = (
            harness.solver_prompt.splitlines()[0]
            + "\n仅依据给出的本地快照笔记简洁回答用户问题，citations 只填提供过的笔记 ID。"
        )
        reply = st.provider.complete(
            "chat",
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": json.dumps({"question": message, "history": history[-6:], "notes": notes}, ensure_ascii=False)},
            ],
            CHAT_SCHEMA,
            {"timeout": 60, "seed": 17},
        )
        receipt_id = uuid.uuid4().hex
        posts_by_id = {p["post_id"]: p for p in posts}
        citations = [
            {"id": cid, "kind": "post", "excerpt": posts_by_id[cid]["text"][:180]}
            for cid in reply.payload.get("citations", [])
            if cid in posts_by_id
        ]
        response_payload = {
            "receipt_id": receipt_id,
            "version_id": decision.version_id,
            "harness_hash": harness.content_hash(),
            "route_bucket": decision.route_bucket,
            "route": "search",
            "status": "complete",
            "task_type": None,
            "prose": reply.payload.get("answer", ""),
            "citations": citations,
            "follow_up": reply.payload.get("follow_up", "还想继续查看哪些方面？"),
            "guardrail_interventions": [],
            "usage": {
                "model_calls": 1,
                "tool_calls": 0,
                "prompt_tokens": reply.prompt_tokens,
                "completion_tokens": reply.completion_tokens,
                "total_tokens": reply.total_tokens,
                "estimated_cost_usd": reply.estimated_cost_usd,
                "elapsed_ms": reply.duration_ms,
            },
        }
        st.db.record_receipt(
            receipt_id=receipt_id,
            request_id=request_id,
            endpoint=endpoint,
            version_id=decision.version_id,
            harness_hash=harness.content_hash(),
            route_bucket=decision.route_bucket,
            task_type=None,
            case_id=None,
            status="complete",
            p0_error=False,
            guardrail_interventions=0,
            total_tokens=reply.total_tokens,
            latency_ms=reply.duration_ms,
            request_payload=raw_payload,
            response_payload=response_payload,
            trace=[{"type": "retrieval", "ids": [p["post_id"] for p in posts]}],
        )
        st.metrics.inc(
            "harness_requests_total",
            1.0,
            endpoint=endpoint,
            version=decision.version_id,
            bucket=decision.route_bucket,
            status="complete",
        )
        st.metrics.inc("harness_tokens_total", float(reply.total_tokens), version=decision.version_id, kind="total")
        return response_payload

    @app.post("/api/v1/chat")
    def api_chat(body: ChatRequest, request: Request) -> JSONResponse:
        st = request.app.state
        try:
            res = _run_chat_turn(
                st,
                message=body.message,
                history=body.history,
                sticky_key=body.sticky_key,
                pinned_version_id=body.version_id,
                request_id=request.state.request_id,
                endpoint="/api/v1/chat",
                raw_payload=body.model_dump(mode="json"),
            )
        except ContractError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return JSONResponse(
            content=res,
            headers={
                "X-Harness-Receipt-Id": res["receipt_id"],
                "X-Harness-Version": res["version_id"],
                "X-Harness-Route-Bucket": res["route_bucket"],
            },
        )

    @app.post("/v1/chat/completions")
    def openai_gateway(
        body: OpenAIChatCompletionRequest,
        request: Request,
        x_harness_version: str | None = Header(default=None, alias="X-Harness-Version"),
    ) -> JSONResponse:
        st = request.app.state
        user_msgs = [str(m.get("content", "")) for m in body.messages if m.get("role") == "user"]
        last_msg = user_msgs[-1] if user_msgs else str(body.messages[-1].get("content", ""))
        history = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in body.messages[:-1]
            if m.get("role") in {"user", "assistant"}
        ]
        try:
            res = _run_chat_turn(
                st,
                message=last_msg,
                history=history,
                sticky_key=body.user,
                pinned_version_id=x_harness_version,
                request_id=request.state.request_id,
                endpoint="/v1/chat/completions",
                raw_payload=body.model_dump(mode="json"),
            )
        except ContractError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        usage = res.get("usage", {})
        openai_body = {
            "id": f"chatcmpl-{res['receipt_id'][:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": f"harness:{res['version_id']}",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": res["prose"],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
            },
            "harness_metadata": {
                "receipt_id": res["receipt_id"],
                "version_id": res["version_id"],
                "harness_hash": res["harness_hash"],
                "route_bucket": res["route_bucket"],
                "citations": res.get("citations", []),
                "guardrail_interventions": res.get("guardrail_interventions", []),
            },
        }
        return JSONResponse(
            content=openai_body,
            headers={
                "X-Harness-Receipt-Id": res["receipt_id"],
                "X-Harness-Version": res["version_id"],
                "X-Harness-Route-Bucket": res["route_bucket"],
            },
        )

    @app.post("/v1/responses")
    def openai_responses_gateway(
        body: OpenAIResponseCreateRequest,
        request: Request,
        x_harness_version: str | None = Header(default=None, alias="X-Harness-Version"),
    ) -> JSONResponse:
        st = request.app.state
        last_msg, history = _parse_responses_input(body.input)
        if not last_msg.strip():
            raise HTTPException(status_code=400, detail="input must contain non-empty text")
        try:
            res = _run_chat_turn(
                st,
                message=last_msg,
                history=history,
                sticky_key=body.user,
                pinned_version_id=x_harness_version,
                request_id=request.state.request_id,
                endpoint="/v1/responses",
                raw_payload=body.model_dump(mode="json"),
            )
        except ContractError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        usage = res.get("usage", {})
        resp_body = {
            "id": f"resp_{res['receipt_id'][:16]}",
            "object": "response",
            "created_at": int(time.time()),
            "status": "completed",
            "model": f"harness:{res['version_id']}",
            "output_text": res["prose"],
            "output": [
                {
                    "id": f"msg_{res['receipt_id'][:16]}",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": res["prose"],
                            "annotations": [],
                        }
                    ],
                }
            ],
            "usage": {
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
            },
            "harness_metadata": {
                "receipt_id": res["receipt_id"],
                "version_id": res["version_id"],
                "harness_hash": res["harness_hash"],
                "route_bucket": res["route_bucket"],
                "citations": res.get("citations", []),
                "guardrail_interventions": res.get("guardrail_interventions", []),
            },
        }
        return JSONResponse(
            content=resp_body,
            headers={
                "X-Harness-Receipt-Id": res["receipt_id"],
                "X-Harness-Version": res["version_id"],
                "X-Harness-Route-Bucket": res["route_bucket"],
            },
        )

    # ---------- Receipts ----------

    @app.get("/api/v1/receipts")
    def list_receipts(request: Request, limit: int = 50, route_bucket: str | None = None) -> dict[str, Any]:
        items = request.app.state.db.list_receipts(limit=limit, route_bucket=route_bucket)
        return {"items": items, "count": len(items)}

    @app.get("/api/v1/receipts/{receipt_id}")
    def get_receipt(receipt_id: str, request: Request) -> dict[str, Any]:
        item = request.app.state.db.get_receipt(receipt_id)
        if item is None:
            raise HTTPException(status_code=404, detail="receipt not found")
        return item

    # ---------- Control Plane: Harness Registry ----------

    @app.get("/api/v1/harnesses")
    def list_harnesses(request: Request) -> dict[str, Any]:
        items = request.app.state.registry.list_versions()
        return {"items": items, "count": len(items)}

    @app.get("/api/v1/harnesses/{version_id}")
    def get_harness(version_id: str, request: Request) -> dict[str, Any]:
        try:
            return request.app.state.registry.get_version(version_id)
        except ContractError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/harnesses/{version_id}/files")
    def get_harness_files(version_id: str, request: Request) -> dict[str, Any]:
        try:
            tree = request.app.state.registry.get_tree(version_id)
        except ContractError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "version_id": version_id,
            "harness_hash": tree.content_hash(),
            "components": 8,
            "files": tree.to_files(),
        }

    @app.get("/api/v1/harnesses/{v1}/diff/{v2}")
    def diff_harnesses(v1: str, v2: str, request: Request) -> dict[str, Any]:
        try:
            return request.app.state.registry.diff_versions(v1, v2)
        except ContractError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/harnesses/promote")
    def promote_harness(body: PromoteRequest, request: Request) -> dict[str, Any]:
        try:
            return request.app.state.registry.promote(body.version_id, clear_canary=body.clear_canary)
        except ContractError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/harnesses/rollback")
    def rollback_harness(body: RollbackRequest, request: Request) -> dict[str, Any]:
        try:
            return request.app.state.registry.rollback(body.target_version_id)
        except ContractError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ---------- Control Plane: Routing & Circuit Breaker ----------

    @app.get("/api/v1/routing")
    def get_routing(request: Request) -> dict[str, Any]:
        return request.app.state.router.get_routing()

    @app.put("/api/v1/routing")
    def put_routing(body: RoutingUpdateRequest, request: Request) -> dict[str, Any]:
        updates = body.model_dump(exclude_unset=True)
        try:
            return request.app.state.router.update_routing(updates)
        except ContractError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/circuit-breaker/events")
    def list_breaker_events(request: Request, limit: int = 50) -> dict[str, Any]:
        items = request.app.state.db.list_circuit_breaker_events(limit=limit)
        return {"items": items, "count": len(items)}

    # ---------- Feedback & Failure Mining ----------

    @app.post("/api/v1/feedback")
    def submit_feedback(body: FeedbackCreateRequest, request: Request) -> dict[str, Any]:
        try:
            return request.app.state.db.submit_feedback(
                receipt_id=body.receipt_id,
                category=body.category,
                issue=body.issue,
                correction=body.correction,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/feedback")
    def list_feedback(request: Request, limit: int = 100) -> dict[str, Any]:
        items = request.app.state.db.list_feedback(limit=limit)
        return {"items": items, "count": len(items)}

    @app.post("/api/v1/feedback/{feedback_id}/review")
    def review_feedback(feedback_id: str, body: FeedbackReviewRequest, request: Request) -> dict[str, Any]:
        try:
            return request.app.state.db.review_feedback(
                feedback_id=feedback_id,
                decision=body.decision,
                target=body.target,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/regression-suite")
    def list_regression_suite(request: Request) -> dict[str, Any]:
        items = request.app.state.db.list_regression_cases()
        return {"items": items, "count": len(items)}

    @app.post("/api/v1/regression-suite/mine")
    def mine_regression_suite(body: MineRequest, request: Request) -> dict[str, Any]:
        st = request.app.state
        holdout_ids = {c["case_id"] for c in st.dataset.cases_for("holdout")}
        added: list[dict[str, Any]] = []

        for receipt in st.db.failed_receipts(limit=body.limit):
            cid = receipt.get("case_id")
            if not cid or cid in holdout_ids:
                continue
            codes = [receipt["status"]] if receipt["status"] != "complete" else []
            if receipt["p0_error"]:
                codes.append("p0_error")
            entry = {
                "case_id": cid,
                "task_type": receipt.get("task_type") or "trend",
                "failure_codes": codes or ["runtime_failure"],
                "origin": "execution_failure",
                "source_ref": receipt["receipt_id"],
            }
            st.db.upsert_regression_case(**entry)
            added.append(entry)

        approved_fb = st.db.approved_harness_feedback(limit=body.limit)
        for fb_entry in FailureMiner.mine_from_feedback(approved_fb):
            st.db.upsert_regression_case(
                case_id=fb_entry["case_id"],
                task_type=fb_entry["task_type"],
                failure_codes=fb_entry["failure_codes"],
                origin=fb_entry["origin"],
                source_ref=fb_entry["source_ref"],
                details={"question": fb_entry.get("question", ""), "correction": fb_entry.get("correction", "")},
            )
            added.append(fb_entry)

        suite = st.db.list_regression_cases()
        st.metrics.set_gauge("harness_active_regression_cases", float(len(suite)))
        return {"mined_count": len(added), "suite_size": len(suite), "mined": added, "suite": suite}

    # ---------- Async Evolution Jobs + SSE ----------

    @app.post("/api/v1/evolution/jobs")
    def create_evolution_job(
        body: EvolutionJobCreateRequest,
        request: Request,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> JSONResponse:
        st = request.app.state
        try:
            job, created = st.worker.submit_job(
                strategy=body.strategy,
                provider_name=body.provider_name or cfg.provider_name,
                base_version_id=body.base_version_id,
                rounds=body.rounds,
                candidates_per_round=body.candidates_per_round,
                auto_promote=body.auto_promote,
                canary_weight_on_accept=body.canary_weight_on_accept,
                idempotency_key=idempotency_key,
                product_id=body.product_id,
            )
        except (ContractError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(content={**job, "deduplicated": not created}, status_code=202 if created else 200)

    @app.get("/api/v1/evolution/jobs")
    def list_evolution_jobs(request: Request, limit: int = 50) -> dict[str, Any]:
        items = request.app.state.db.list_jobs(limit=limit)
        return {"items": items, "count": len(items)}

    @app.get("/api/v1/evolution/jobs/{job_id}")
    def get_evolution_job(job_id: str, request: Request) -> dict[str, Any]:
        job = request.app.state.db.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        events = request.app.state.db.list_job_events(job_id)
        return {**job, "events": events}

    @app.post("/api/v1/evolution/jobs/{job_id}/cancel")
    def cancel_evolution_job(job_id: str, request: Request) -> dict[str, Any]:
        try:
            return request.app.state.worker.request_cancel(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc

    @app.get("/api/v1/evolution/jobs/{job_id}/events")
    async def stream_evolution_events(job_id: str, request: Request) -> EventSourceResponse:
        st = request.app.state
        if st.db.get_job(job_id) is None:
            raise HTTPException(status_code=404, detail="job not found")

        async def event_stream():
            queue = st.worker.subscribe(job_id)
            try:
                last_id = 0
                for row in st.db.list_job_events(job_id):
                    last_id = row["id"]
                    yield {"id": str(row["id"]), "event": row["event_type"], "data": json.dumps(row, ensure_ascii=False)}
                    if row["event_type"] in {"completed", "failed", "cancelled"}:
                        return
                job_now = st.db.get_job(job_id)
                if job_now and job_now["status"] in {"succeeded", "failed", "cancelled"}:
                    return
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        evt = await asyncio.wait_for(queue.get(), timeout=1.0)
                    except TimeoutError:
                        job_now = st.db.get_job(job_id)
                        if job_now and job_now["status"] in {"succeeded", "failed", "cancelled"}:
                            for row in st.db.list_job_events(job_id, after_id=last_id):
                                yield {"id": str(row["id"]), "event": row["event_type"], "data": json.dumps(row, ensure_ascii=False)}
                            break
                        continue
                    if evt["id"] <= last_id:
                        continue
                    last_id = evt["id"]
                    yield {"id": str(evt["id"]), "event": evt["event_type"], "data": json.dumps(evt, ensure_ascii=False)}
                    if evt["event_type"] in {"completed", "failed", "cancelled"}:
                        break
            finally:
                st.worker.unsubscribe(job_id, queue)

        return EventSourceResponse(event_stream())

    @app.post("/api/v1/evolution/jobs/{job_id}/evaluate-holdout")
    def evaluate_job_holdout(job_id: str, request: Request) -> dict[str, Any]:
        st = request.app.state
        job = st.db.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        if job["status"] != "succeeded":
            raise HTTPException(status_code=400, detail="evolution job must succeed before holdout evaluation")
        cand_vid = job.get("produced_version_id") or job["base_version_id"]
        base_tree = st.registry.get_tree(job["base_version_id"])
        cand_tree = st.registry.get_tree(cand_vid)
        holdout_dir = cfg.runs_root / "jobs" / job_id / "holdout"
        evaluate_holdout(
            baseline_harness=base_tree,
            candidate_harness=cand_tree,
            dataset_root=cfg.dataset_root,
            provider=st.provider,
            runtime=st.runtime,
            out_dir=holdout_dir,
            bootstrap_samples=100,
        )
        verified = verify_holdout_run(holdout_dir, cfg.dataset_root)
        return {"job_id": job_id, "baseline_version": job["base_version_id"], "candidate_version": cand_vid, "metrics": verified}

    # ---------- Multi-Agent Orchestrator, Hybrid RAG, 3-Tier Memory, Dynamic Skills & 4D Judge ----------

    @app.post("/api/v1/orchestrate")
    async def api_orchestrate(body: OrchestrateRequest, request: Request) -> JSONResponse:
        st = request.app.state
        try:
            decision = st.router.choose_route(sticky_key=body.sticky_key, pinned_version_id=body.version_id)
            harness = st.registry.get_tree(decision.version_id)
            result = await st.orchestrator.handle_query(
                query=body.query,
                harness=harness,
                session_id=body.session_id,
                user_id=body.user_id,
                version_id=decision.version_id,
                route_bucket=decision.route_bucket,
                product_id=body.product_id,
                persona=body.persona,
                prior_draft=body.prior_draft,
            )
        except ContractError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        receipt_id = uuid.uuid4().hex
        result["receipt_id"] = receipt_id
        orch_status = str(result.get("status", "complete"))
        p0_error = bool(result.get("p0_error", False))
        st.db.record_receipt(
            receipt_id=receipt_id,
            request_id=request.state.request_id,
            endpoint="/api/v1/orchestrate",
            version_id=decision.version_id,
            harness_hash=harness.content_hash(),
            route_bucket=decision.route_bucket,
            task_type=result["intent"]["intent"],
            case_id=None,
            status=orch_status,
            p0_error=p0_error,
            guardrail_interventions=len(result["guardrail_interventions"]),
            total_tokens=result["total_tokens"],
            latency_ms=result["elapsed_ms"],
            request_payload=body.model_dump(mode="json"),
            response_payload=result,
            trace=result["subagent_details"],
        )
        st.metrics.inc(
            "harness_requests_total",
            1.0,
            endpoint="/api/v1/orchestrate",
            version=decision.version_id,
            bucket=decision.route_bucket,
            status=orch_status,
        )
        if p0_error:
            st.metrics.inc("harness_p0_errors_total", 1.0, version=decision.version_id, bucket=decision.route_bucket)
        st.metrics.inc("harness_tokens_total", float(result["total_tokens"]), version=decision.version_id, kind="total")
        if int(result.get("cached_tokens", 0)) > 0:
            st.metrics.inc("harness_cached_tokens_total", float(result["cached_tokens"]), version=decision.version_id)

        if decision.route_bucket == "canary":
            breaker_event = st.router.evaluate_circuit_breaker(decision.version_id)
            if breaker_event is not None:
                result["circuit_breaker_triggered"] = breaker_event

        return JSONResponse(
            content=result,
            headers={
                "X-Harness-Receipt-Id": receipt_id,
                "X-Harness-Version": decision.version_id,
                "X-Harness-Route-Bucket": decision.route_bucket,
            },
        )

    @app.post("/api/v1/copywrite")
    async def api_copywrite(body: CopywriteRequest, request: Request) -> JSONResponse:
        st = request.app.state
        try:
            decision = st.router.choose_route(sticky_key=body.sticky_key, pinned_version_id=body.version_id)
            harness = st.registry.get_tree(decision.version_id)
            forced_query = body.query if any(k in body.query for k in ("写", "生成", "改写", "润色", "文案")) else f"写一篇小红书种草文案：{body.query}"
            result = await st.orchestrator.handle_query(
                query=forced_query,
                harness=harness,
                session_id=body.session_id,
                user_id=body.user_id,
                version_id=decision.version_id,
                route_bucket=decision.route_bucket,
                product_id=body.product_id,
                persona=body.persona,
                prior_draft=body.prior_draft,
            )
        except ContractError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        receipt_id = uuid.uuid4().hex
        result["receipt_id"] = receipt_id
        orch_status = str(result.get("status", "complete"))
        p0_error = bool(result.get("p0_error", False))
        st.db.record_receipt(
            receipt_id=receipt_id,
            request_id=request.state.request_id,
            endpoint="/api/v1/copywrite",
            version_id=decision.version_id,
            harness_hash=harness.content_hash(),
            route_bucket=decision.route_bucket,
            task_type=result["intent"]["intent"],
            case_id=body.product_id,
            status=orch_status,
            p0_error=p0_error,
            guardrail_interventions=len(result["guardrail_interventions"]),
            total_tokens=result["total_tokens"],
            latency_ms=result["elapsed_ms"],
            request_payload=body.model_dump(mode="json"),
            response_payload=result,
            trace=result["subagent_details"],
        )
        st.metrics.inc(
            "harness_requests_total",
            1.0,
            endpoint="/api/v1/copywrite",
            version=decision.version_id,
            bucket=decision.route_bucket,
            status=orch_status,
        )
        if p0_error:
            st.metrics.inc("harness_p0_errors_total", 1.0, version=decision.version_id, bucket=decision.route_bucket)
        st.metrics.inc("harness_tokens_total", float(result["total_tokens"]), version=decision.version_id, kind="total")
        if int(result.get("cached_tokens", 0)) > 0:
            st.metrics.inc("harness_cached_tokens_total", float(result["cached_tokens"]), version=decision.version_id)
        if decision.route_bucket == "canary":
            breaker_event = st.router.evaluate_circuit_breaker(decision.version_id)
            if breaker_event is not None:
                result["circuit_breaker_triggered"] = breaker_event

        return JSONResponse(
            content=result,
            headers={
                "X-Harness-Receipt-Id": receipt_id,
                "X-Harness-Version": decision.version_id,
                "X-Harness-Route-Bucket": decision.route_bucket,
            },
        )

    @app.get("/api/v1/products")
    def api_list_products(request: Request) -> dict[str, Any]:
        items = request.app.state.db.list_products()
        return {"items": items, "count": len(items)}

    @app.post("/api/v1/products")
    def api_create_product(body: ProductCreateRequest, request: Request) -> dict[str, Any]:
        return request.app.state.db.upsert_product(
            product_id=body.product_id,
            name=body.name,
            brand=body.brand,
            category=body.category,
            description=body.description,
        )

    @app.get("/api/v1/products/{product_id}/spec")
    def api_get_product_spec(product_id: str, request: Request) -> dict[str, Any]:
        st = request.app.state
        prod = st.db.get_product(product_id)
        if prod is None:
            raise HTTPException(status_code=404, detail=f"unknown product: {product_id}")
        latest = st.db.get_latest_spec_snapshot(product_id)
        history = st.db.list_spec_snapshots(product_id)
        return {"product": prod, "latest": latest, "history": history}

    @app.post("/api/v1/products/{product_id}/spec")
    def api_upload_product_spec(product_id: str, body: ProductSpecUploadRequest, request: Request) -> dict[str, Any]:
        st = request.app.state
        if st.db.get_product(product_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown product: {product_id}")
        if not body.raw_doc and not body.snapshot:
            raise HTTPException(status_code=400, detail="either raw_doc or snapshot is required")

        prev_row = st.db.get_latest_spec_snapshot(product_id)
        prev_snap = ProductSpecSnapshot.model_validate(prev_row["snapshot"]) if prev_row else None
        revision = body.revision or st.db.next_spec_revision(product_id)
        if body.snapshot:
            snap_payload = dict(body.snapshot)
            snap_payload.setdefault("product_id", product_id)
            snap_payload.setdefault("revision", revision)
            new_snap = ProductSpecSnapshot.model_validate(snap_payload)
        else:
            new_snap = parse_feishu_doc_to_snapshot(
                product_id,
                body.raw_doc or "",
                revision=revision,
                provider=st.provider,
            )

        diff = compute_spec_diff(prev_snap, new_snap)
        saved = st.db.save_spec_snapshot(
            product_id=product_id,
            revision=new_snap.revision,
            effective_from=new_snap.effective_from,
            source_format=new_snap.source_format,
            content_hash=new_snap.content_hash,
            snapshot=new_snap.model_dump(mode="json"),
            diff=diff.model_dump(mode="json"),
        )
        hit_notes = st.db.list_reference_notes(product_id, label="hit", limit=20)
        voc_ins = st.db.get_latest_voc_insight(product_id)
        indexed = st.rag.upsert_product_context(
            product_id=product_id,
            snapshot=saved["snapshot"],
            hit_notes=hit_notes,
            voc_insight=voc_ins,
        )
        if body.mine_drift_cases:
            for dc in diff.spec_drift_cases:
                st.db.upsert_regression_case(
                    case_id=dc.case_id,
                    task_type="claim",
                    failure_codes=[dc.trigger],
                    origin="spec_drift",
                    source_ref=f"{product_id}@{new_snap.revision}",
                    details=dc.model_dump(mode="json"),
                )
        return {"snapshot": saved, "diff": diff.model_dump(mode="json"), "rag_docs_indexed": indexed}

    @app.get("/api/v1/products/{product_id}/notes")
    def api_list_product_notes(product_id: str, request: Request, label: str | None = None) -> dict[str, Any]:
        st = request.app.state
        if st.db.get_product(product_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown product: {product_id}")
        items = st.db.list_reference_notes(product_id, label=label)
        return {"items": items, "count": len(items)}

    @app.post("/api/v1/products/{product_id}/notes/import")
    def api_import_product_notes(product_id: str, body: NotesImportRequest, request: Request) -> dict[str, Any]:
        st = request.app.state
        if st.db.get_product(product_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown product: {product_id}")
        items: list[ImportedNoteItem] = []
        if body.csv_text:
            items.extend(parse_notes_csv(product_id, body.csv_text))
        if body.notes:
            for row in body.notes:
                payload = dict(row)
                payload.setdefault("product_id", product_id)
                items.append(ImportedNoteItem.model_validate(payload))
        if not items:
            raise HTTPException(status_code=400, detail="csv_text or notes list is required")
        imported = st.db.import_reference_notes([n.model_dump(mode="json") for n in items])
        latest_snap = st.db.get_latest_spec_snapshot(product_id)
        hit_notes = st.db.list_reference_notes(product_id, label="hit", limit=20)
        voc_ins = st.db.get_latest_voc_insight(product_id)
        indexed = st.rag.upsert_product_context(
            product_id=product_id,
            snapshot=latest_snap["snapshot"] if latest_snap else None,
            hit_notes=hit_notes,
            voc_insight=voc_ins,
        )
        return {"imported": imported, "hit_count": len(hit_notes), "rag_docs_indexed": indexed}

    def _apply_voc_ingest(st: Any, product_id: str, raw_items: list[dict[str, Any]], *, mine_backfire: bool) -> dict[str, Any]:
        existing_hashes = st.db.list_voc_hashes(product_id)
        accepted, insight = ingest_and_mine_voc(
            product_id=product_id,
            raw_items=raw_items,
            existing_hashes=existing_hashes,
        )
        if accepted:
            st.db.save_voc_items([item.model_dump(mode="json") for item in accepted])
        all_rows = st.db.list_voc_items(product_id, limit=200)
        _, full_insight = ingest_and_mine_voc(product_id=product_id, raw_items=all_rows, existing_hashes=None)
        full_dict = full_insight.model_dump(mode="json")
        full_dict["last_ingest_added"] = len(accepted)
        full_dict["last_ingest_filtered"] = insight.filtered_noise
        st.db.save_voc_insight(product_id, full_dict)

        mined_backfire = 0
        if mine_backfire:
            for bf in full_insight.backfire_claims:
                cid = f"VOC-BF-{product_id}-{bf['item_id']}"
                st.db.upsert_regression_case(
                    case_id=cid,
                    task_type="claim",
                    failure_codes=["voc_backfire"],
                    origin="voc_backfire",
                    source_ref=f"{product_id}:{bf['item_id']}",
                    details={
                        "prompt": f"针对 {product_id} 撰写小红书文案并规避打脸问题：{bf['lesson_cue']}",
                        "raw_comment": bf["text"],
                        "lesson_cue": bf["lesson_cue"],
                    },
                )
                mined_backfire += 1

        latest_snap = st.db.get_latest_spec_snapshot(product_id)
        hit_notes = st.db.list_reference_notes(product_id, label="hit", limit=20)
        indexed = st.rag.upsert_product_context(
            product_id=product_id,
            snapshot=latest_snap["snapshot"] if latest_snap else None,
            hit_notes=hit_notes,
            voc_insight=full_dict,
        )
        return {
            "ingested_new": len(accepted),
            "filtered_noise": insight.filtered_noise,
            "mined_backfire_cases": mined_backfire,
            "rag_docs_indexed": indexed,
            "insight": full_dict,
        }

    @app.get("/api/v1/products/{product_id}/watchlist")
    def api_get_watchlist(product_id: str, request: Request) -> dict[str, Any]:
        st = request.app.state
        if st.db.get_product(product_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown product: {product_id}")
        wl = st.db.get_watchlist(product_id)
        return {"watchlist": wl}

    @app.put("/api/v1/products/{product_id}/watchlist")
    def api_put_watchlist(product_id: str, body: WatchlistUpdateRequest, request: Request) -> dict[str, Any]:
        st = request.app.state
        if st.db.get_product(product_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown product: {product_id}")
        wl = st.db.upsert_watchlist(
            product_id=product_id,
            official_account_id=body.official_account_id,
            watched_note_ids=body.watched_note_ids,
            search_keywords=body.search_keywords,
            cron_expr=body.cron_expr,
            connector_type=body.connector_type,
            export_path=body.export_path,
            enabled=body.enabled,
        )
        return {"watchlist": wl}

    @app.post("/api/v1/products/{product_id}/snapshots/ingest")
    def api_ingest_voc_snapshots(product_id: str, body: VOCSnapshotIngestRequest, request: Request) -> dict[str, Any]:
        st = request.app.state
        if st.db.get_product(product_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown product: {product_id}")
        return _apply_voc_ingest(st, product_id, body.items, mine_backfire=body.mine_backfire_cases)

    @app.post("/api/v1/products/{product_id}/watchlist/run")
    async def api_run_watchlist(product_id: str, request: Request) -> dict[str, Any]:
        st = request.app.state
        if st.db.get_product(product_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown product: {product_id}")
        wl_row = st.db.get_watchlist(product_id)
        if wl_row is None:
            wl_row = st.db.upsert_watchlist(product_id=product_id)
        wl = ProductWatchlist.model_validate(wl_row)
        connector = build_connector(wl.connector_type)
        try:
            raw_items = await asyncio.to_thread(connector.fetch_raw_items, wl)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        res = _apply_voc_ingest(st, product_id, raw_items, mine_backfire=True)
        updated_wl = st.db.upsert_watchlist(
            product_id=product_id,
            official_account_id=wl.official_account_id,
            watched_note_ids=wl.watched_note_ids,
            search_keywords=wl.search_keywords,
            cron_expr=wl.cron_expr,
            connector_type=wl.connector_type,
            export_path=wl.export_path,
            enabled=wl.enabled,
            last_run_at_utc=utc_now_iso(),
        )
        return {"watchlist": updated_wl, **res}

    @app.get("/api/v1/products/{product_id}/voc-insights")
    def api_get_voc_insights(product_id: str, request: Request) -> dict[str, Any]:
        st = request.app.state
        if st.db.get_product(product_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown product: {product_id}")
        insight = st.db.get_latest_voc_insight(product_id)
        items = st.db.list_voc_items(product_id, limit=30)
        return {"product_id": product_id, "insight": insight, "items": items, "count": len(items)}

    @app.post("/api/v1/judge/evaluate")
    def api_judge_evaluate(body: JudgeRequest, request: Request) -> dict[str, Any]:
        st = request.app.state
        query = body.query or ""
        answer = body.answer or ""
        citations: list[dict[str, Any]] = []
        subagents: list[str] = []
        if body.receipt_id:
            rec = st.db.get_receipt(body.receipt_id)
            if rec is None:
                raise HTTPException(status_code=404, detail="receipt not found")
            req = rec["request"]
            resp = rec["response"]
            query = query or req.get("query") or req.get("message") or ""
            answer = answer or resp.get("answer") or resp.get("prose") or ""
            citations = resp.get("citations", [])
            subagents = resp.get("subagents_used", [])
        if not query or not answer:
            raise HTTPException(status_code=400, detail="query and answer (or valid receipt_id) are required")
        score = st.judge.evaluate(
            query=query,
            answer=answer,
            citations=citations,
            subagents_used=subagents,
            provider=st.provider,
        )
        return score.model_dump(mode="json")

    @app.post("/api/v1/judge/pairwise")
    def api_judge_pairwise(body: PairwiseJudgeRequest, request: Request) -> dict[str, Any]:
        st = request.app.state
        spec_summary = None
        hit_examples: list[dict[str, Any]] = []
        if body.product_id:
            latest = st.db.get_latest_spec_snapshot(body.product_id)
            if latest:
                spec_summary = latest["snapshot"]
            hit_examples = st.db.list_reference_notes(body.product_id, label="hit", limit=5)
        return st.judge.evaluate_copywriting_pairwise(
            query=body.query,
            draft_a=body.draft_a,
            draft_b=body.draft_b,
            spec_summary=spec_summary,
            hit_examples=hit_examples,
            provider=st.provider,
        )

    @app.get("/api/v1/skills")
    def api_list_skills(request: Request) -> dict[str, Any]:
        items = request.app.state.skills.list_skills()
        return {"items": items, "count": len(items)}

    @app.get("/api/v1/skills/{skill_id}")
    def api_get_skill(skill_id: str, request: Request) -> dict[str, Any]:
        skill = request.app.state.skills.get_skill(skill_id)
        if skill is None:
            raise HTTPException(status_code=404, detail=f"unknown skill: {skill_id}")
        return skill

    @app.get("/api/v1/skills/{skill_id}/references/{ref_name:path}")
    def api_get_skill_reference(skill_id: str, ref_name: str, request: Request) -> dict[str, Any]:
        try:
            content = request.app.state.skills.read_reference(skill_id, ref_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"skill_id": skill_id, "reference": ref_name, "content": content}

    @app.get("/api/v1/memory/{session_id}")
    async def api_get_memory(session_id: str, request: Request, user_id: str = "default-operator", query: str = "") -> dict[str, Any]:
        return await request.app.state.memory.load_context(session_id=session_id, user_id=user_id, query=query or session_id)

    @app.post("/mcp")
    async def mcp_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except ValueError:
            return JSONResponse(
                content={"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                status_code=400,
            )
        result = await handle_mcp_request(request.app.state, payload)
        return JSONResponse(content=result)

    return app


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="harness-server", description="Start the Marketing-RSI v2 Control Plane & Data Plane server")
    parser.add_argument("--config", default="configs/harness_rsi.yaml")
    parser.add_argument("--dataset", default="data/harness_demo/synthetic-v1")
    parser.add_argument("--db", default="runs/harness_control_plane.sqlite")
    parser.add_argument("--runs-root", default="runs/harness_rsi")
    parser.add_argument("--provider", choices=["replay", "ollama", "openai"], default="replay")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    provider_cfg = default_provider_config()
    if Path(args.config).is_file():
        loaded = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            provider_cfg.update(loaded)

    settings = AppSettings(
        dataset_root=Path(args.dataset),
        db_path=Path(args.db),
        runs_root=Path(args.runs_root),
        provider_name=args.provider,
        provider_config=provider_cfg,
    )
    app = create_app(settings)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
