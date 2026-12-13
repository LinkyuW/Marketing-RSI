"""Data-plane traffic router with canary splitting, shadow comparison, and auto-rollback circuit breaker."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from typing import Any

from harness_rsi.backend.db import ControlPlaneDB
from harness_rsi.backend.metrics import MetricsRegistry
from harness_rsi.backend.registry import HarnessRegistry
from harness_rsi.models import ExecutionTrace, HarnessTree
from harness_rsi.providers import LLMProvider
from harness_rsi.runtime import HarnessAgentRuntime
from medicalrsi.marketing.contracts import ContractError
from medicalrsi.marketing.dataset import Dataset
from medicalrsi.marketing.scoring import grade
from medicalrsi.marketing.tools import ToolRunner


@dataclass(frozen=True)
class RouteDecision:
    version_id: str
    route_bucket: str  # "stable" | "canary" | "pinned"
    shadow_version_id: str | None


class TrafficRouter:
    """Routes live requests across stable/canary/shadow harnesses and enforces the circuit breaker."""

    def __init__(
        self,
        db: ControlPlaneDB,
        registry: HarnessRegistry,
        metrics: MetricsRegistry,
        runtime: HarnessAgentRuntime,
    ) -> None:
        self.db = db
        self.registry = registry
        self.metrics = metrics
        self.runtime = runtime

    def get_routing(self) -> dict[str, Any]:
        routing = self.db.get_routing()
        assert routing is not None
        return routing

    def update_routing(self, updates: dict[str, Any]) -> dict[str, Any]:
        current = self.get_routing()
        stable_id = str(updates.get("stable_version_id") or current["stable_version_id"])
        self.registry.get_version(stable_id)
        canary_id = updates["canary_version_id"] if "canary_version_id" in updates else current["canary_version_id"]
        if canary_id is not None:
            self.registry.get_version(canary_id)
            if canary_id == stable_id:
                raise ContractError("canary_version_id cannot equal stable_version_id")
        weight = int(updates["canary_weight"] if "canary_weight" in updates else current["canary_weight"])
        if not 0 <= weight <= 100:
            raise ContractError("canary_weight must be between 0 and 100")
        if weight > 0 and canary_id is None:
            raise ContractError("canary_weight > 0 requires canary_version_id")
        shadow_id = updates["shadow_version_id"] if "shadow_version_id" in updates else current["shadow_version_id"]
        if shadow_id is not None:
            self.registry.get_version(shadow_id)

        if canary_id is not None and weight > 0:
            self.db.set_version_status(canary_id, "canary")

        saved = self.db.save_routing(
            stable_version_id=stable_id,
            canary_version_id=canary_id,
            canary_weight=weight,
            shadow_version_id=shadow_id,
            breaker_enabled=bool(updates.get("breaker_enabled", current["breaker_enabled"])),
            breaker_window=int(updates.get("breaker_window", current["breaker_window"])),
            breaker_min_samples=int(updates.get("breaker_min_samples", current["breaker_min_samples"])),
            breaker_p0_threshold=float(updates.get("breaker_p0_threshold", current["breaker_p0_threshold"])),
            breaker_failure_threshold=float(
                updates.get("breaker_failure_threshold", current["breaker_failure_threshold"])
            ),
        )
        self.metrics.set_gauge("harness_canary_weight", float(saved["canary_weight"]))
        return saved

    def choose_route(
        self,
        *,
        sticky_key: str | None = None,
        pinned_version_id: str | None = None,
    ) -> RouteDecision:
        routing = self.get_routing()
        if pinned_version_id is not None:
            self.registry.get_version(pinned_version_id)
            return RouteDecision(
                version_id=pinned_version_id,
                route_bucket="pinned",
                shadow_version_id=routing["shadow_version_id"],
            )
        canary_id = routing["canary_version_id"]
        weight = int(routing["canary_weight"])
        if canary_id and weight > 0:
            key = sticky_key or uuid.uuid4().hex
            bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 100
            if bucket < weight:
                return RouteDecision(
                    version_id=canary_id,
                    route_bucket="canary",
                    shadow_version_id=routing["shadow_version_id"],
                )
        return RouteDecision(
            version_id=routing["stable_version_id"],
            route_bucket="stable",
            shadow_version_id=routing["shadow_version_id"],
        )

    def evaluate_circuit_breaker(self, canary_version_id: str) -> dict[str, Any] | None:
        """Public wrapper evaluating trailing canary window and tripping circuit breaker if thresholds breach."""
        return self._evaluate_circuit_breaker(canary_version_id)

    def _evaluate_circuit_breaker(self, canary_version_id: str) -> dict[str, Any] | None:
        routing = self.get_routing()
        if not routing["breaker_enabled"] or routing["canary_version_id"] != canary_version_id or routing["canary_weight"] <= 0:
            return None
        samples = self.db.recent_canary_window(canary_version_id, int(routing["breaker_window"]))
        if len(samples) < int(routing["breaker_min_samples"]):
            return None
        n = len(samples)
        p0_rate = sum(1 for s in samples if s["p0_error"]) / n
        fail_rate = sum(1 for s in samples if s["status"] != "complete") / n
        reason_parts = []
        if p0_rate > float(routing["breaker_p0_threshold"]):
            reason_parts.append(f"p0_error_rate={p0_rate:.3f} > {routing['breaker_p0_threshold']}")
        if fail_rate > float(routing["breaker_failure_threshold"]):
            reason_parts.append(f"failure_rate={fail_rate:.3f} > {routing['breaker_failure_threshold']}")
        if not reason_parts:
            return None

        reason = "; ".join(reason_parts)
        self.db.set_version_status(canary_version_id, "rolled_back")
        self.db.save_routing(
            stable_version_id=routing["stable_version_id"],
            canary_version_id=None,
            canary_weight=0,
            shadow_version_id=routing["shadow_version_id"],
            breaker_enabled=routing["breaker_enabled"],
            breaker_window=routing["breaker_window"],
            breaker_min_samples=routing["breaker_min_samples"],
            breaker_p0_threshold=routing["breaker_p0_threshold"],
            breaker_failure_threshold=routing["breaker_failure_threshold"],
        )
        self.metrics.set_gauge("harness_canary_weight", 0.0)
        self.metrics.inc("harness_circuit_breaker_trips_total", 1.0)
        return self.db.record_circuit_breaker_event(
            canary_version_id=canary_version_id,
            fallback_version_id=routing["stable_version_id"],
            reason=reason,
            sample_count=n,
            p0_error_rate=round(p0_rate, 4),
            failure_rate=round(fail_rate, 4),
        )

    def execute_case(
        self,
        *,
        dataset: Dataset,
        case: dict[str, Any],
        provider: LLMProvider,
        request_id: str,
        endpoint: str,
        request_payload: dict[str, Any],
        sticky_key: str | None = None,
        pinned_version_id: str | None = None,
        seed: int = 11,
        limits: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        decision = self.choose_route(sticky_key=sticky_key, pinned_version_id=pinned_version_id)
        harness: HarnessTree = self.registry.get_tree(decision.version_id)
        trace: ExecutionTrace = self.runtime.solve_case(
            case,
            harness,
            provider,
            ToolRunner(dataset, case),
            limits=limits,
            seed=seed,
            gold=None,
        )

        # Evaluate deterministic P0 error flag (never reading holdout; checks runtime/grounding failures or replay error if known)
        p0_error = trace.status in {"forbidden_tool", "invalid_output"}
        if not p0_error and case["case_id"] in dataset.gold and trace.answer is not None:
            # If gold is available (non-holdout operational/feedback), check P0 hard_errors without exposing gold
            checked = grade(
                case,
                dataset.gold[case["case_id"]],
                {"status": trace.status, "answer": trace.answer, "trace": trace.steps},
            )
            p0_error = bool(checked["hard_errors"])

        shadow_info: dict[str, Any] | None = None
        if decision.shadow_version_id and decision.shadow_version_id != decision.version_id:
            shadow_tree = self.registry.get_tree(decision.shadow_version_id)
            shadow_trace = self.runtime.solve_case(
                case, shadow_tree, provider, ToolRunner(dataset, case), limits=limits, seed=seed
            )
            shadow_info = {
                "version_id": decision.shadow_version_id,
                "status": shadow_trace.status,
                "same_answer": shadow_trace.answer == trace.answer,
                "total_tokens": shadow_trace.total_tokens,
                "elapsed_ms": shadow_trace.elapsed_ms,
            }

        receipt_id = uuid.uuid4().hex
        response_payload = {
            "receipt_id": receipt_id,
            "version_id": decision.version_id,
            "harness_hash": harness.content_hash(),
            "route_bucket": decision.route_bucket,
            "status": trace.status,
            "answer": trace.answer,
            "guardrail_interventions": [g.model_dump(mode="json") for g in trace.guardrail_interventions],
            "usage": {
                "model_calls": trace.model_calls,
                "tool_calls": trace.tool_calls,
                "prompt_tokens": trace.prompt_tokens,
                "completion_tokens": trace.completion_tokens,
                "total_tokens": trace.total_tokens,
                "estimated_cost_usd": trace.estimated_cost_usd,
                "elapsed_ms": trace.elapsed_ms,
            },
            "shadow": shadow_info,
        }

        self.db.record_receipt(
            receipt_id=receipt_id,
            request_id=request_id,
            endpoint=endpoint,
            version_id=decision.version_id,
            harness_hash=harness.content_hash(),
            route_bucket=decision.route_bucket,
            task_type=case["task_type"],
            case_id=case["case_id"],
            status=trace.status,
            p0_error=p0_error,
            guardrail_interventions=len(trace.guardrail_interventions),
            total_tokens=trace.total_tokens,
            latency_ms=trace.elapsed_ms,
            request_payload=request_payload,
            response_payload=response_payload,
            trace=trace.steps,
            shadow=shadow_info,
        )

        # Record Prometheus telemetry
        self.metrics.inc(
            "harness_requests_total",
            1.0,
            endpoint=endpoint,
            version=decision.version_id,
            bucket=decision.route_bucket,
            status=trace.status,
        )
        if p0_error:
            self.metrics.inc("harness_p0_errors_total", 1.0, version=decision.version_id, bucket=decision.route_bucket)
        for item in trace.guardrail_interventions:
            self.metrics.inc("harness_guardrail_interventions_total", 1.0, rule=item.rule, recovered=str(item.recovered).lower())
        self.metrics.inc("harness_tokens_total", float(trace.prompt_tokens), version=decision.version_id, kind="prompt")
        self.metrics.inc("harness_tokens_total", float(trace.completion_tokens), version=decision.version_id, kind="completion")
        self.metrics.inc("harness_tokens_total", float(trace.total_tokens), version=decision.version_id, kind="total")
        self.metrics.inc("harness_request_duration_ms_sum", float(trace.elapsed_ms), endpoint=endpoint, version=decision.version_id)
        self.metrics.inc("harness_request_duration_ms_count", 1.0, endpoint=endpoint, version=decision.version_id)

        breaker_event = None
        if decision.route_bucket == "canary":
            breaker_event = self._evaluate_circuit_breaker(decision.version_id)
        if breaker_event is not None:
            response_payload["circuit_breaker_triggered"] = breaker_event
        return response_payload
