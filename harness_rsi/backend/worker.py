"""Asyncio background EvolutionWorker with idempotency, cancellation, and SSE streaming."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from harness_rsi.backend.db import ControlPlaneDB
from harness_rsi.backend.metrics import MetricsRegistry
from harness_rsi.backend.registry import HarnessRegistry
from harness_rsi.evolution import (
    EvolutionContext,
    EvolutionEngine,
    EvolutionEvent,
    build_strategy,
)
from harness_rsi.evolution.base import EvolutionCancelledError
from harness_rsi.gating import HarnessGate
from harness_rsi.providers import build_provider
from harness_rsi.runtime import HarnessAgentRuntime
from harness_rsi.traces import TraceFilesystem
from medicalrsi.marketing.dataset import Dataset, load_dataset

logger = logging.getLogger(__name__)


class EvolutionWorker:
    """Executes asynchronous Harness RSI evolution jobs off the event loop and streams SSE events."""

    def __init__(
        self,
        *,
        db: ControlPlaneDB,
        registry: HarnessRegistry,
        metrics: MetricsRegistry,
        dataset_root: Path,
        runs_root: Path,
        provider_config: dict[str, Any],
    ) -> None:
        self.db = db
        self.registry = registry
        self.metrics = metrics
        self.dataset_root = Path(dataset_root).resolve()
        self.runs_root = Path(runs_root).resolve()
        self.provider_config = provider_config
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._cancel_flags: set[str] = set()
        self._cancel_lock = threading.Lock()
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = defaultdict(list)

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._worker_loop(), name="harness-evolution-worker")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    def submit_job(
        self,
        *,
        strategy: str,
        provider_name: str = "replay",
        base_version_id: str | None = None,
        rounds: int = 1,
        candidates_per_round: int = 3,
        auto_promote: bool = False,
        canary_weight_on_accept: int = 0,
        idempotency_key: str | None = None,
        product_id: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        build_strategy(strategy)
        routing = self.db.get_routing() or {}
        base_vid = base_version_id or routing.get("stable_version_id") or "v0"
        self.registry.get_version(base_vid)

        job_id = f"job-{uuid.uuid4().hex[:12]}"
        job, created = self.db.create_job(
            job_id=job_id,
            idempotency_key=idempotency_key,
            strategy=strategy,
            provider_name=provider_name,
            base_version_id=base_vid,
            config={
                "rounds": int(rounds),
                "candidates_per_round": int(candidates_per_round),
                "auto_promote": bool(auto_promote),
                "canary_weight_on_accept": int(canary_weight_on_accept),
                "product_id": product_id,
            },
        )
        if created:
            self._publish_event(
                job_id=job["job_id"],
                event_type="queued",
                round_number=0,
                candidate_id=None,
                message=f"Queued {strategy} job from {base_vid}",
                payload={"strategy": strategy, "base_version_id": base_vid},
            )
            if self._loop is not None and not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._queue.put_nowait, job["job_id"])
            else:
                self._queue.put_nowait(job["job_id"])
        return job, created

    def request_cancel(self, job_id: str) -> dict[str, Any]:
        job = self.db.get_job(job_id)
        if job is None:
            raise KeyError(f"unknown job_id: {job_id}")
        with self._cancel_lock:
            self._cancel_flags.add(job_id)
        if job["status"] == "queued":
            updated = self.db.update_job(job_id, status="cancelled", finished=True)
            self._publish_event(
                job_id=job_id,
                event_type="cancelled",
                round_number=0,
                candidate_id=None,
                message="Job cancelled before execution",
                payload={},
            )
            return updated
        return job

    def subscribe(self, job_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers[job_id].append(q)
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._subscribers.get(job_id)
        if subs and q in subs:
            subs.remove(q)

    def _publish_event(
        self,
        *,
        job_id: str,
        event_type: str,
        round_number: int,
        candidate_id: str | None,
        message: str,
        payload: dict[str, Any],
    ) -> None:
        event_row = self.db.append_job_event(
            job_id=job_id,
            event_type=event_type,
            round_number=round_number,
            candidate_id=candidate_id,
            message=message,
            payload=payload,
        )
        loop = self._loop
        if loop is not None and not loop.is_closed():
            for q in list(self._subscribers.get(job_id, [])):
                loop.call_soon_threadsafe(q.put_nowait, event_row)

    async def _worker_loop(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                job = self.db.get_job(job_id)
                if job is None or job["status"] == "cancelled":
                    continue
                self.db.update_job(job_id, status="running", started=True)
                await asyncio.to_thread(self._execute_job_sync, job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Evolution job %s failed", job_id)
                self.db.update_job(job_id, status="failed", error=str(exc), finished=True)
                self.metrics.inc("harness_evolution_jobs_total", 1.0, strategy="unknown", status="failed")
                self._publish_event(
                    job_id=job_id,
                    event_type="failed",
                    round_number=0,
                    candidate_id=None,
                    message=f"Job failed: {exc}",
                    payload={"error": str(exc)},
                )
            finally:
                self._queue.task_done()

    def _execute_job_sync(self, job: dict[str, Any]) -> None:
        job_id = job["job_id"]
        strategy_name = job["strategy"]
        cfg = job["config"]

        # Load dataset WITHOUT holdout gold during evolution
        dataset: Dataset = load_dataset(self.dataset_root, include_holdout_gold=False)
        holdout_ids = {case["case_id"] for case in dataset.cases_for("holdout")}
        provider = build_provider(job["provider_name"], self.provider_config, dataset)
        runtime = HarnessAgentRuntime(self.provider_config.get("limits"))
        gate = HarnessGate(self.provider_config.get("gate"))
        ws_dir = self.runs_root / "jobs" / job_id
        trace_fs = TraceFilesystem(ws_dir / "trace_fs", holdout_case_ids=holdout_ids)

        reg_rows = self.db.list_regression_cases()
        reg_case_ids = [r["case_id"] for r in reg_rows if not r["case_id"].startswith("FB-") and r["case_id"] not in holdout_ids]
        reviewed_fb = self.db.approved_harness_feedback(limit=20)
        base_tree = self.registry.get_tree(job["base_version_id"])

        def should_cancel() -> bool:
            with self._cancel_lock:
                return job_id in self._cancel_flags

        def on_event(evt: EvolutionEvent) -> None:
            self._publish_event(
                job_id=job_id,
                event_type=evt.event_type,
                round_number=evt.round_number,
                candidate_id=evt.candidate_id,
                message=evt.message,
                payload=evt.payload,
            )

        extra: dict[str, Any] = {}
        if strategy_name == "copywriting_evo":
            products = self.db.list_products()
            target_pid = cfg.get("product_id") or (products[0]["product_id"] if products else None)
            snap_row = self.db.get_latest_spec_snapshot(target_pid) if target_pid else None
            hit_notes = self.db.list_reference_notes(target_pid, label="hit", limit=10) if target_pid else []
            flop_notes = self.db.list_reference_notes(target_pid, label="flop", limit=10) if target_pid else []
            voc_insight = self.db.get_latest_voc_insight(target_pid) if target_pid else None
            pain_topics = [str(p.get("topic", "")).strip() for p in (voc_insight or {}).get("top_pain_questions", []) if p.get("topic")]
            if target_pid and "tianxi" not in target_pid and pain_topics:
                cw_cases = [
                    {
                        "case_id": f"CW-VOC-{idx}",
                        "prompt": f"围绕「{topic}」写一篇 {target_pid} 小红书真实测评避坑笔记，坦诚产品取舍并核对规格条件",
                    }
                    for idx, topic in enumerate(pain_topics[:2], start=1)
                ]
            else:
                cw_cases = [
                    {"case_id": "CW-BASE-1", "prompt": f"写一篇 {target_pid or '3C硬件'} 高铁差旅小红书种草文案"},
                    {"case_id": "CW-BASE-2", "prompt": f"写一篇 {target_pid or '3C硬件'} 离线会议纪要与续航体验小红书笔记"},
                ]
            for row in reg_rows:
                if row["origin"] in {"spec_drift", "voc_backfire"}:
                    det = row["details"]
                    prompt = det.get("prompt") or det.get("text") or f"围绕 {row['case_id']} 撰写合规小红书文案"
                    cw_cases.append({"case_id": row["case_id"], "prompt": str(prompt)})
            extra = {
                "product_id": target_pid,
                "spec_snapshot": snap_row["snapshot"] if snap_row else None,
                "hit_notes": hit_notes,
                "flop_notes": flop_notes,
                "voc_insight": voc_insight,
                "copywriting_cases": cw_cases[:5],
            }

        ctx = EvolutionContext(
            dataset=dataset,
            provider=provider,
            runtime=runtime,
            gate=gate,
            trace_fs=trace_fs,
            workspace_dir=ws_dir,
            regression_case_ids=reg_case_ids,
            reviewed_feedback=reviewed_fb,
            rounds=int(cfg.get("rounds", 1)),
            candidates_per_round=int(cfg.get("candidates_per_round", 3)),
            should_cancel=should_cancel,
            emit=on_event,
            extra=extra,
        )
        engine = EvolutionEngine(build_strategy(strategy_name))
        try:
            final_harness, result = engine.run(ctx, initial_harness=base_tree)
        except EvolutionCancelledError:
            self.db.update_job(job_id, status="cancelled", finished=True)
            self.metrics.inc("harness_evolution_jobs_total", 1.0, strategy=strategy_name, status="cancelled")
            self._publish_event(
                job_id=job_id,
                event_type="cancelled",
                round_number=0,
                candidate_id=None,
                message="Evolution cancelled cleanly",
                payload={},
            )
            return

        produced_vid: str | None = None
        if result.improved:
            accepted_recs = [r for r in result.candidates if r.accepted and r.round_number > 0]
            win_rec = accepted_recs[-1] if accepted_recs else result.candidates[-1]
            registered = self.registry.register_candidate(
                harness=final_harness,
                parent_version_id=job["base_version_id"],
                strategy=strategy_name,
                metrics=win_rec.metrics.model_dump(mode="json"),
                gate_report=win_rec.gate_report.model_dump(mode="json") if win_rec.gate_report else None,
                status="candidate",
            )
            produced_vid = registered["version_id"]
            if cfg.get("auto_promote"):
                self.registry.promote(produced_vid)
            elif int(cfg.get("canary_weight_on_accept", 0)) > 0:
                routing = self.db.get_routing() or {}
                if routing.get("stable_version_id") != produced_vid:
                    self.db.set_version_status(produced_vid, "canary")
                    self.db.save_routing(
                        stable_version_id=routing["stable_version_id"],
                        canary_version_id=produced_vid,
                        canary_weight=int(cfg["canary_weight_on_accept"]),
                        shadow_version_id=routing.get("shadow_version_id"),
                        breaker_enabled=bool(routing.get("breaker_enabled", True)),
                        breaker_window=int(routing.get("breaker_window", 20)),
                        breaker_min_samples=int(routing.get("breaker_min_samples", 5)),
                        breaker_p0_threshold=float(routing.get("breaker_p0_threshold", 0.1)),
                        breaker_failure_threshold=float(routing.get("breaker_failure_threshold", 0.2)),
                    )
                    self.metrics.set_gauge("harness_canary_weight", float(cfg["canary_weight_on_accept"]))

        all_cases = {c["case_id"]: c for c in dataset.cases}
        for cid in result.promoted_regression_cases:
            if cid in all_cases and cid not in holdout_ids:
                self.db.upsert_regression_case(
                    case_id=cid,
                    task_type=all_cases[cid]["task_type"],
                    failure_codes=["suite_promoted"],
                    origin="suite_promotion",
                    source_ref=job_id,
                )
        self.metrics.set_gauge("harness_active_regression_cases", float(len(self.db.list_regression_cases())))

        self.db.update_job(
            job_id,
            status="succeeded",
            result=result.model_dump(mode="json"),
            produced_version_id=produced_vid,
            finished=True,
        )
        self.metrics.inc("harness_evolution_jobs_total", 1.0, strategy=strategy_name, status="succeeded")
