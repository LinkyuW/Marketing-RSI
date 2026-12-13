"""SQLite WAL control plane store for versions, routing, receipts, feedback, regression suite, and jobs."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from harness_rsi.models import utc_now_iso


class ControlPlaneDB:
    """Thread-safe SQLite WAL persistence backing the FastAPI control & data planes."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, timeout=15.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=10000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS harness_versions (
                    version_id TEXT PRIMARY KEY,
                    harness_hash TEXT NOT NULL UNIQUE,
                    parent_version_id TEXT,
                    strategy TEXT NOT NULL,
                    status TEXT NOT NULL,
                    harness_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    gate_report_json TEXT,
                    created_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS traffic_routes (
                    route_id TEXT PRIMARY KEY,
                    stable_version_id TEXT NOT NULL,
                    canary_version_id TEXT,
                    canary_weight INTEGER NOT NULL DEFAULT 0,
                    shadow_version_id TEXT,
                    breaker_enabled INTEGER NOT NULL DEFAULT 1,
                    breaker_window INTEGER NOT NULL DEFAULT 20,
                    breaker_min_samples INTEGER NOT NULL DEFAULT 5,
                    breaker_p0_threshold REAL NOT NULL DEFAULT 0.1,
                    breaker_failure_threshold REAL NOT NULL DEFAULT 0.2,
                    updated_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS receipts (
                    receipt_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    version_id TEXT NOT NULL,
                    harness_hash TEXT NOT NULL,
                    route_bucket TEXT NOT NULL,
                    task_type TEXT,
                    case_id TEXT,
                    status TEXT NOT NULL,
                    p0_error INTEGER NOT NULL DEFAULT 0,
                    guardrail_interventions INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    latency_ms INTEGER NOT NULL DEFAULT 0,
                    request_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    trace_json TEXT NOT NULL,
                    shadow_json TEXT,
                    created_at_utc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_receipts_version_created ON receipts(version_id, route_bucket, created_at_utc DESC);
                CREATE TABLE IF NOT EXISTS feedback (
                    feedback_id TEXT PRIMARY KEY,
                    receipt_id TEXT NOT NULL UNIQUE REFERENCES receipts(receipt_id),
                    category TEXT NOT NULL,
                    issue TEXT NOT NULL,
                    correction TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected')),
                    review_target TEXT NOT NULL DEFAULT 'none',
                    created_at_utc TEXT NOT NULL,
                    reviewed_at_utc TEXT
                );
                CREATE TABLE IF NOT EXISTS regression_cases (
                    case_id TEXT PRIMARY KEY,
                    task_type TEXT NOT NULL,
                    failure_codes_json TEXT NOT NULL,
                    origin TEXT NOT NULL,
                    source_ref TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evolution_jobs (
                    job_id TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE,
                    strategy TEXT NOT NULL,
                    provider_name TEXT NOT NULL,
                    base_version_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT,
                    produced_version_id TEXT,
                    created_at_utc TEXT NOT NULL,
                    started_at_utc TEXT,
                    finished_at_utc TEXT
                );
                CREATE TABLE IF NOT EXISTS job_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL REFERENCES evolution_jobs(job_id),
                    event_type TEXT NOT NULL,
                    round_number INTEGER NOT NULL,
                    candidate_id TEXT,
                    message TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_job_events_job ON job_events(job_id, id);
                CREATE TABLE IF NOT EXISTS circuit_breaker_events (
                    event_id TEXT PRIMARY KEY,
                    canary_version_id TEXT NOT NULL,
                    fallback_version_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    sample_count INTEGER NOT NULL,
                    p0_error_rate REAL NOT NULL,
                    failure_rate REAL NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------- Harness Versions ----------

    def upsert_version(
        self,
        *,
        version_id: str,
        harness_hash: str,
        parent_version_id: str | None,
        strategy: str,
        status: str,
        harness: dict[str, Any],
        metrics: dict[str, Any],
        gate_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO harness_versions(
                    version_id, harness_hash, parent_version_id, strategy, status,
                    harness_json, metrics_json, gate_report_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(harness_hash) DO UPDATE SET
                    status = CASE WHEN harness_versions.status = 'active_stable' THEN 'active_stable' ELSE excluded.status END,
                    metrics_json = excluded.metrics_json,
                    gate_report_json = COALESCE(excluded.gate_report_json, harness_versions.gate_report_json)
                """,
                (
                    version_id,
                    harness_hash,
                    parent_version_id,
                    strategy,
                    status,
                    json.dumps(harness, ensure_ascii=False, sort_keys=True),
                    json.dumps(metrics, ensure_ascii=False, sort_keys=True),
                    json.dumps(gate_report, ensure_ascii=False, sort_keys=True) if gate_report is not None else None,
                    now,
                ),
            )
            self._conn.commit()
            return self.get_version_by_hash(harness_hash)  # type: ignore[return-value]

    @staticmethod
    def _row_to_version(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "version_id": row["version_id"],
            "harness_hash": row["harness_hash"],
            "parent_version_id": row["parent_version_id"],
            "strategy": row["strategy"],
            "status": row["status"],
            "harness": json.loads(row["harness_json"]),
            "metrics": json.loads(row["metrics_json"]),
            "gate_report": json.loads(row["gate_report_json"]) if row["gate_report_json"] else None,
            "created_at_utc": row["created_at_utc"],
        }

    def get_version(self, version_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM harness_versions WHERE version_id=?", (version_id,)).fetchone()
            return self._row_to_version(row) if row else None

    def get_version_by_hash(self, harness_hash: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM harness_versions WHERE harness_hash=?", (harness_hash,)).fetchone()
            return self._row_to_version(row) if row else None

    def list_versions(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM harness_versions ORDER BY created_at_utc ASC, version_id ASC").fetchall()
            return [self._row_to_version(row) for row in rows]

    def set_version_status(self, version_id: str, status: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE harness_versions SET status=? WHERE version_id=?", (status, version_id))
            self._conn.commit()

    def next_version_id(self) -> str:
        with self._lock:
            rows = self._conn.execute("SELECT version_id FROM harness_versions").fetchall()
            nums = []
            for row in rows:
                vid = row["version_id"]
                if vid.startswith("v") and vid[1:].isdigit():
                    nums.append(int(vid[1:]))
            return f"v{(max(nums) + 1) if nums else 1}"

    # ---------- Traffic Routing ----------

    def get_routing(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM traffic_routes WHERE route_id='default'").fetchone()
            if not row:
                return None
            return {
                "route_id": row["route_id"],
                "stable_version_id": row["stable_version_id"],
                "canary_version_id": row["canary_version_id"],
                "canary_weight": row["canary_weight"],
                "shadow_version_id": row["shadow_version_id"],
                "breaker_enabled": bool(row["breaker_enabled"]),
                "breaker_window": row["breaker_window"],
                "breaker_min_samples": row["breaker_min_samples"],
                "breaker_p0_threshold": row["breaker_p0_threshold"],
                "breaker_failure_threshold": row["breaker_failure_threshold"],
                "updated_at_utc": row["updated_at_utc"],
            }

    def save_routing(
        self,
        *,
        stable_version_id: str,
        canary_version_id: str | None = None,
        canary_weight: int = 0,
        shadow_version_id: str | None = None,
        breaker_enabled: bool = True,
        breaker_window: int = 20,
        breaker_min_samples: int = 5,
        breaker_p0_threshold: float = 0.1,
        breaker_failure_threshold: float = 0.2,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO traffic_routes(
                    route_id, stable_version_id, canary_version_id, canary_weight, shadow_version_id,
                    breaker_enabled, breaker_window, breaker_min_samples, breaker_p0_threshold,
                    breaker_failure_threshold, updated_at_utc
                ) VALUES ('default', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(route_id) DO UPDATE SET
                    stable_version_id = excluded.stable_version_id,
                    canary_version_id = excluded.canary_version_id,
                    canary_weight = excluded.canary_weight,
                    shadow_version_id = excluded.shadow_version_id,
                    breaker_enabled = excluded.breaker_enabled,
                    breaker_window = excluded.breaker_window,
                    breaker_min_samples = excluded.breaker_min_samples,
                    breaker_p0_threshold = excluded.breaker_p0_threshold,
                    breaker_failure_threshold = excluded.breaker_failure_threshold,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    stable_version_id,
                    canary_version_id,
                    int(canary_weight),
                    shadow_version_id,
                    int(bool(breaker_enabled)),
                    int(breaker_window),
                    int(breaker_min_samples),
                    float(breaker_p0_threshold),
                    float(breaker_failure_threshold),
                    now,
                ),
            )
            self._conn.commit()
            return self.get_routing()  # type: ignore[return-value]

    # ---------- Receipts ----------

    def record_receipt(
        self,
        *,
        receipt_id: str,
        request_id: str,
        endpoint: str,
        version_id: str,
        harness_hash: str,
        route_bucket: str,
        task_type: str | None,
        case_id: str | None,
        status: str,
        p0_error: bool,
        guardrail_interventions: int,
        total_tokens: int,
        latency_ms: int,
        request_payload: dict[str, Any],
        response_payload: dict[str, Any],
        trace: list[dict[str, Any]],
        shadow: dict[str, Any] | None = None,
    ) -> str:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO receipts(
                    receipt_id, request_id, endpoint, version_id, harness_hash, route_bucket,
                    task_type, case_id, status, p0_error, guardrail_interventions, total_tokens,
                    latency_ms, request_json, response_json, trace_json, shadow_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt_id,
                    request_id,
                    endpoint,
                    version_id,
                    harness_hash,
                    route_bucket,
                    task_type,
                    case_id,
                    status,
                    int(bool(p0_error)),
                    int(guardrail_interventions),
                    int(total_tokens),
                    int(latency_ms),
                    json.dumps(request_payload, ensure_ascii=False),
                    json.dumps(response_payload, ensure_ascii=False),
                    json.dumps(trace, ensure_ascii=False),
                    json.dumps(shadow, ensure_ascii=False) if shadow is not None else None,
                    now,
                ),
            )
            self._conn.commit()
        return receipt_id

    @staticmethod
    def _row_to_receipt(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "receipt_id": row["receipt_id"],
            "request_id": row["request_id"],
            "endpoint": row["endpoint"],
            "version_id": row["version_id"],
            "harness_hash": row["harness_hash"],
            "route_bucket": row["route_bucket"],
            "task_type": row["task_type"],
            "case_id": row["case_id"],
            "status": row["status"],
            "p0_error": bool(row["p0_error"]),
            "guardrail_interventions": row["guardrail_interventions"],
            "total_tokens": row["total_tokens"],
            "latency_ms": row["latency_ms"],
            "request": json.loads(row["request_json"]),
            "response": json.loads(row["response_json"]),
            "trace": json.loads(row["trace_json"]),
            "shadow": json.loads(row["shadow_json"]) if row["shadow_json"] else None,
            "created_at_utc": row["created_at_utc"],
        }

    def get_receipt(self, receipt_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM receipts WHERE receipt_id=?", (receipt_id,)).fetchone()
            return self._row_to_receipt(row) if row else None

    def list_receipts(self, *, limit: int = 50, route_bucket: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if route_bucket:
                rows = self._conn.execute(
                    "SELECT * FROM receipts WHERE route_bucket=? ORDER BY rowid DESC LIMIT ?",
                    (route_bucket, min(max(limit, 1), 200)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM receipts ORDER BY rowid DESC LIMIT ?",
                    (min(max(limit, 1), 200),),
                ).fetchall()
            return [self._row_to_receipt(row) for row in rows]

    def recent_canary_window(self, canary_version_id: str, window: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT status, p0_error FROM receipts
                WHERE version_id=? AND route_bucket='canary'
                ORDER BY rowid DESC LIMIT ?
                """,
                (canary_version_id, max(1, window)),
            ).fetchall()
            return [{"status": row["status"], "p0_error": bool(row["p0_error"])} for row in rows]

    def failed_receipts(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM receipts
                WHERE p0_error=1 OR status!='complete'
                ORDER BY rowid DESC LIMIT ?
                """,
                (min(max(limit, 1), 200),),
            ).fetchall()
            return [self._row_to_receipt(row) for row in rows]

    # ---------- Feedback ----------

    def submit_feedback(self, *, receipt_id: str, category: str, issue: str, correction: str) -> dict[str, Any]:
        if category not in {"count", "evidence", "scope", "action", "other"}:
            raise ValueError("invalid feedback category")
        if len(issue.strip()) < 3 or len(correction.strip()) < 1:
            raise ValueError("issue and correction are required")
        with self._lock:
            receipt = self._conn.execute("SELECT receipt_id FROM receipts WHERE receipt_id=?", (receipt_id,)).fetchone()
            if receipt is None:
                raise ValueError(f"unknown receipt_id: {receipt_id}")
            existing = self._conn.execute("SELECT * FROM feedback WHERE receipt_id=?", (receipt_id,)).fetchone()
            if existing is not None:
                return self._row_to_feedback(existing)
            fid = uuid.uuid4().hex
            now = utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO feedback(feedback_id, receipt_id, category, issue, correction, status, review_target, created_at_utc)
                VALUES (?, ?, ?, ?, ?, 'pending', 'none', ?)
                """,
                (fid, receipt_id, category, issue.strip(), correction.strip(), now),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM feedback WHERE feedback_id=?", (fid,)).fetchone()
            assert row is not None
            return self._row_to_feedback(row)

    @staticmethod
    def _row_to_feedback(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "feedback_id": row["feedback_id"],
            "receipt_id": row["receipt_id"],
            "category": row["category"],
            "issue": row["issue"],
            "correction": row["correction"],
            "status": row["status"],
            "review_target": row["review_target"],
            "created_at_utc": row["created_at_utc"],
            "reviewed_at_utc": row["reviewed_at_utc"],
        }

    def list_feedback(self, *, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT f.*, r.task_type, r.request_json, r.response_json, r.version_id
                FROM feedback f JOIN receipts r ON r.receipt_id = f.receipt_id
                ORDER BY f.rowid DESC LIMIT ?
                """,
                (min(max(limit, 1), 200),),
            ).fetchall()
            out = []
            for row in rows:
                item = self._row_to_feedback(row)
                req = json.loads(row["request_json"])
                item["task_type"] = row["task_type"]
                item["version_id"] = row["version_id"]
                item["question"] = req.get("question") or req.get("message") or ""
                out.append(item)
            return out

    def review_feedback(self, *, feedback_id: str, decision: str, target: str | None = None) -> dict[str, Any]:
        if decision not in {"approve", "reject"}:
            raise ValueError("decision must be 'approve' or 'reject'")
        if decision == "approve" and target not in {"harness", "skill", "data", "tool"}:
            raise ValueError("approved feedback must specify target: harness, skill, data, or tool")
        if decision == "reject" and target is not None:
            raise ValueError("rejected feedback cannot specify target")
        with self._lock:
            row = self._conn.execute("SELECT * FROM feedback WHERE feedback_id=?", (feedback_id,)).fetchone()
            if row is None:
                raise ValueError(f"unknown feedback_id: {feedback_id}")
            if row["status"] != "pending":
                raise ValueError("feedback already reviewed")
            status = "approved" if decision == "approve" else "rejected"
            self._conn.execute(
                "UPDATE feedback SET status=?, review_target=?, reviewed_at_utc=? WHERE feedback_id=?",
                (status, target or "none", utc_now_iso(), feedback_id),
            )
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM feedback WHERE feedback_id=?", (feedback_id,)).fetchone()
            assert updated is not None
            return self._row_to_feedback(updated)

    def approved_harness_feedback(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT f.*, r.task_type, r.request_json, r.response_json, r.trace_json
                FROM feedback f JOIN receipts r ON r.receipt_id = f.receipt_id
                WHERE f.status='approved' AND f.review_target IN ('harness', 'skill')
                ORDER BY f.rowid DESC LIMIT ?
                """,
                (min(max(limit, 1), 200),),
            ).fetchall()
            out = []
            for row in rows:
                req = json.loads(row["request_json"])
                out.append(
                    {
                        "feedback_id": row["feedback_id"],
                        "receipt_id": row["receipt_id"],
                        "category": row["category"],
                        "issue": row["issue"],
                        "correction": row["correction"],
                        "review_status": row["status"],
                        "review_target": row["review_target"],
                        "task_type": row["task_type"] or "trend",
                        "question": req.get("question") or req.get("message") or "",
                        "tool_trace": json.loads(row["trace_json"]),
                    }
                )
            return out

    # ---------- Regression Suite ----------

    def upsert_regression_case(
        self,
        *,
        case_id: str,
        task_type: str,
        failure_codes: list[str],
        origin: str,
        source_ref: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO regression_cases(
                    case_id, task_type, failure_codes_json, origin, source_ref, details_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(case_id) DO UPDATE SET
                    failure_codes_json = excluded.failure_codes_json,
                    origin = excluded.origin,
                    source_ref = excluded.source_ref
                """,
                (
                    case_id,
                    task_type,
                    json.dumps(sorted(set(failure_codes))),
                    origin,
                    source_ref,
                    json.dumps(details or {}, ensure_ascii=False),
                    now,
                ),
            )
            self._conn.commit()

    def list_regression_cases(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM regression_cases ORDER BY created_at_utc ASC, case_id ASC").fetchall()
            return [
                {
                    "case_id": row["case_id"],
                    "task_type": row["task_type"],
                    "failure_codes": json.loads(row["failure_codes_json"]),
                    "origin": row["origin"],
                    "source_ref": row["source_ref"],
                    "details": json.loads(row["details_json"]),
                    "created_at_utc": row["created_at_utc"],
                }
                for row in rows
            ]

    # ---------- Evolution Jobs & SSE Events ----------

    def create_job(
        self,
        *,
        job_id: str,
        idempotency_key: str | None,
        strategy: str,
        provider_name: str,
        base_version_id: str,
        config: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        """Insert a new evolution job or return existing one if idempotency_key matches."""
        with self._lock:
            if idempotency_key:
                existing = self._conn.execute(
                    "SELECT * FROM evolution_jobs WHERE idempotency_key=?", (idempotency_key,)
                ).fetchone()
                if existing is not None:
                    return self._row_to_job(existing), False
            now = utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO evolution_jobs(
                    job_id, idempotency_key, strategy, provider_name, base_version_id,
                    status, config_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)
                """,
                (
                    job_id,
                    idempotency_key,
                    strategy,
                    provider_name,
                    base_version_id,
                    json.dumps(config, ensure_ascii=False),
                    now,
                ),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM evolution_jobs WHERE job_id=?", (job_id,)).fetchone()
            assert row is not None
            return self._row_to_job(row), True

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "idempotency_key": row["idempotency_key"],
            "strategy": row["strategy"],
            "provider_name": row["provider_name"],
            "base_version_id": row["base_version_id"],
            "status": row["status"],
            "config": json.loads(row["config_json"]),
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
            "error": row["error"],
            "produced_version_id": row["produced_version_id"],
            "created_at_utc": row["created_at_utc"],
            "started_at_utc": row["started_at_utc"],
            "finished_at_utc": row["finished_at_utc"],
        }

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM evolution_jobs WHERE job_id=?", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM evolution_jobs ORDER BY rowid DESC LIMIT ?", (min(max(limit, 1), 200),)
            ).fetchall()
            return [self._row_to_job(row) for row in rows]

    def update_job(
        self,
        job_id: str,
        *,
        status: str,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        produced_version_id: str | None = None,
        started: bool = False,
        finished: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            now = utc_now_iso()
            current = self.get_job(job_id)
            if current is None:
                raise KeyError(f"unknown job_id: {job_id}")
            started_at = now if started else current["started_at_utc"]
            finished_at = now if finished else current["finished_at_utc"]
            self._conn.execute(
                """
                UPDATE evolution_jobs
                SET status=?, result_json=?, error=?, produced_version_id=?, started_at_utc=?, finished_at_utc=?
                WHERE job_id=?
                """,
                (
                    status,
                    json.dumps(result, ensure_ascii=False)
                    if result is not None
                    else (json.dumps(current["result"], ensure_ascii=False) if current["result"] is not None else None),
                    error if error is not None else current["error"],
                    produced_version_id if produced_version_id is not None else current["produced_version_id"],
                    started_at,
                    finished_at,
                    job_id,
                ),
            )
            self._conn.commit()
            return self.get_job(job_id)  # type: ignore[return-value]

    def append_job_event(
        self,
        *,
        job_id: str,
        event_type: str,
        round_number: int,
        candidate_id: str | None,
        message: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO job_events(job_id, event_type, round_number, candidate_id, message, payload_json, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    event_type,
                    int(round_number),
                    candidate_id,
                    message,
                    json.dumps(payload, ensure_ascii=False),
                    now,
                ),
            )
            self._conn.commit()
            return {
                "id": cur.lastrowid,
                "job_id": job_id,
                "event_type": event_type,
                "round_number": round_number,
                "candidate_id": candidate_id,
                "message": message,
                "payload": payload,
                "created_at_utc": now,
            }

    def list_job_events(self, job_id: str, *, after_id: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM job_events WHERE job_id=? AND id>? ORDER BY id ASC",
                (job_id, int(after_id)),
            ).fetchall()
            return [
                {
                    "id": row["id"],
                    "job_id": row["job_id"],
                    "event_type": row["event_type"],
                    "round_number": row["round_number"],
                    "candidate_id": row["candidate_id"],
                    "message": row["message"],
                    "payload": json.loads(row["payload_json"]),
                    "created_at_utc": row["created_at_utc"],
                }
                for row in rows
            ]

    # ---------- Circuit Breaker ----------

    def record_circuit_breaker_event(
        self,
        *,
        canary_version_id: str,
        fallback_version_id: str,
        reason: str,
        sample_count: int,
        p0_error_rate: float,
        failure_rate: float,
    ) -> dict[str, Any]:
        eid = uuid.uuid4().hex
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO circuit_breaker_events(
                    event_id, canary_version_id, fallback_version_id, reason,
                    sample_count, p0_error_rate, failure_rate, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (eid, canary_version_id, fallback_version_id, reason, sample_count, p0_error_rate, failure_rate, now),
            )
            self._conn.commit()
            return {
                "event_id": eid,
                "canary_version_id": canary_version_id,
                "fallback_version_id": fallback_version_id,
                "reason": reason,
                "sample_count": sample_count,
                "p0_error_rate": p0_error_rate,
                "failure_rate": failure_rate,
                "created_at_utc": now,
            }

    def list_circuit_breaker_events(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM circuit_breaker_events ORDER BY rowid DESC LIMIT ?", (min(max(limit, 1), 200),)
            ).fetchall()
            return [
                {
                    "event_id": row["event_id"],
                    "canary_version_id": row["canary_version_id"],
                    "fallback_version_id": row["fallback_version_id"],
                    "reason": row["reason"],
                    "sample_count": row["sample_count"],
                    "p0_error_rate": row["p0_error_rate"],
                    "failure_rate": row["failure_rate"],
                    "created_at_utc": row["created_at_utc"],
                }
                for row in rows
            ]
