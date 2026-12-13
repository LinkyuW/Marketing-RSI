"""Immutable content-addressed Harness Registry with lineage, diffing, promotion, and rollback."""

from __future__ import annotations

from typing import Any

from harness_rsi.backend.db import ControlPlaneDB
from harness_rsi.backend.metrics import MetricsRegistry
from harness_rsi.models import HarnessTree
from harness_rsi.seed import build_baseline_harness
from medicalrsi.marketing.contracts import ContractError


class HarnessRegistry:
    """Manages immutable HarnessTree versions and active stable/canary pointers."""

    def __init__(self, db: ControlPlaneDB, metrics: MetricsRegistry) -> None:
        self.db = db
        self.metrics = metrics
        self.ensure_initialized()

    def ensure_initialized(self) -> None:
        versions = self.db.list_versions()
        if not versions:
            baseline = build_baseline_harness()
            self.db.upsert_version(
                version_id="v0",
                harness_hash=baseline.content_hash(),
                parent_version_id=None,
                strategy="baseline",
                status="active_stable",
                harness=baseline.canonical_dict(),
                metrics={"note": "initial baseline seed"},
                gate_report=None,
            )
        if self.db.get_routing() is None:
            stable = next((v["version_id"] for v in self.db.list_versions() if v["status"] == "active_stable"), "v0")
            self.db.save_routing(stable_version_id=stable, canary_version_id=None, canary_weight=0)
        routing = self.db.get_routing()
        if routing is not None:
            self.metrics.set_gauge("harness_canary_weight", float(routing["canary_weight"]))

    def list_versions(self) -> list[dict[str, Any]]:
        return self.db.list_versions()

    def get_version(self, version_id: str) -> dict[str, Any]:
        record = self.db.get_version(version_id)
        if record is None:
            raise ContractError(f"unknown harness version: {version_id}")
        return record

    def get_tree(self, version_id: str) -> HarnessTree:
        record = self.get_version(version_id)
        return HarnessTree.model_validate(record["harness"])

    def register_candidate(
        self,
        *,
        harness: HarnessTree,
        parent_version_id: str,
        strategy: str,
        metrics: dict[str, Any],
        gate_report: dict[str, Any] | None = None,
        status: str = "candidate",
        version_id: str | None = None,
    ) -> dict[str, Any]:
        h_hash = harness.content_hash()
        existing = self.db.get_version_by_hash(h_hash)
        if existing is not None:
            return existing
        vid = version_id or self.db.next_version_id()
        return self.db.upsert_version(
            version_id=vid,
            harness_hash=h_hash,
            parent_version_id=parent_version_id,
            strategy=strategy,
            status=status,
            harness=harness.canonical_dict(),
            metrics=metrics,
            gate_report=gate_report,
        )

    def diff_versions(self, left_version_id: str, right_version_id: str) -> dict[str, Any]:
        left = self.get_tree(left_version_id)
        right = self.get_tree(right_version_id)
        return {
            "left_version_id": left_version_id,
            "right_version_id": right_version_id,
            "left_hash": left.content_hash(),
            "right_hash": right.content_hash(),
            "changed_components": right.changed_components(left),
            "diffs": right.diff_from(left),
        }

    def promote(self, version_id: str, *, clear_canary: bool = True) -> dict[str, Any]:
        """Atomically promote version_id to active_stable and update routing."""
        target = self.get_version(version_id)
        for row in self.db.list_versions():
            if row["status"] == "active_stable" and row["version_id"] != version_id:
                self.db.set_version_status(row["version_id"], "archived")
        self.db.set_version_status(version_id, "active_stable")
        routing = self.db.get_routing() or {}
        new_canary = None if clear_canary else routing.get("canary_version_id")
        new_weight = 0 if clear_canary else int(routing.get("canary_weight", 0))
        updated_route = self.db.save_routing(
            stable_version_id=version_id,
            canary_version_id=new_canary,
            canary_weight=new_weight,
            shadow_version_id=routing.get("shadow_version_id"),
            breaker_enabled=bool(routing.get("breaker_enabled", True)),
            breaker_window=int(routing.get("breaker_window", 20)),
            breaker_min_samples=int(routing.get("breaker_min_samples", 5)),
            breaker_p0_threshold=float(routing.get("breaker_p0_threshold", 0.1)),
            breaker_failure_threshold=float(routing.get("breaker_failure_threshold", 0.2)),
        )
        self.metrics.set_gauge("harness_canary_weight", float(updated_route["canary_weight"]))
        return {"version": self.get_version(target["version_id"]), "routing": updated_route}

    def rollback(self, target_version_id: str | None = None) -> dict[str, Any]:
        """Rollback active_stable to target_version_id (or previous archived parent) and drop canary traffic."""
        routing = self.db.get_routing() or {}
        current_stable = routing.get("stable_version_id", "v0")
        if target_version_id is None:
            cur_rec = self.get_version(current_stable)
            target_version_id = cur_rec.get("parent_version_id") or "v0"
        self.get_version(target_version_id)
        for row in self.db.list_versions():
            if row["status"] == "active_stable" and row["version_id"] != target_version_id:
                self.db.set_version_status(row["version_id"], "rolled_back")
        self.db.set_version_status(target_version_id, "active_stable")
        updated_route = self.db.save_routing(
            stable_version_id=target_version_id,
            canary_version_id=None,
            canary_weight=0,
            shadow_version_id=routing.get("shadow_version_id"),
            breaker_enabled=bool(routing.get("breaker_enabled", True)),
            breaker_window=int(routing.get("breaker_window", 20)),
            breaker_min_samples=int(routing.get("breaker_min_samples", 5)),
            breaker_p0_threshold=float(routing.get("breaker_p0_threshold", 0.1)),
            breaker_failure_threshold=float(routing.get("breaker_failure_threshold", 0.2)),
        )
        self.metrics.set_gauge("harness_canary_weight", 0.0)
        return {"version": self.get_version(target_version_id), "routing": updated_route}
