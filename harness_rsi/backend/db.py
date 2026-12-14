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
                CREATE TABLE IF NOT EXISTS products (
                    product_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    brand TEXT NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS product_spec_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_id TEXT NOT NULL REFERENCES products(product_id),
                    revision TEXT NOT NULL,
                    effective_from TEXT NOT NULL,
                    source_format TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    diff_json TEXT,
                    created_at_utc TEXT NOT NULL,
                    UNIQUE(product_id, revision)
                );
                CREATE INDEX IF NOT EXISTS idx_product_specs_latest ON product_spec_snapshots(product_id, id DESC);
                CREATE TABLE IF NOT EXISTS xhs_reference_notes (
                    note_id TEXT PRIMARY KEY,
                    product_id TEXT NOT NULL REFERENCES products(product_id),
                    label TEXT NOT NULL CHECK(label IN ('hit','flop')),
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    likes INTEGER NOT NULL DEFAULT 0,
                    collects INTEGER NOT NULL DEFAULT 0,
                    comments INTEGER NOT NULL DEFAULT 0,
                    human_diagnosis TEXT NOT NULL DEFAULT '',
                    created_at_utc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ref_notes_prod ON xhs_reference_notes(product_id, label, likes DESC);
                CREATE TABLE IF NOT EXISTS product_watchlists (
                    product_id TEXT PRIMARY KEY REFERENCES products(product_id),
                    official_account_id TEXT NOT NULL DEFAULT '',
                    watched_note_ids_json TEXT NOT NULL,
                    search_keywords_json TEXT NOT NULL,
                    cron_expr TEXT NOT NULL DEFAULT '0 2 * * *',
                    connector_type TEXT NOT NULL DEFAULT 'demo_simulator',
                    export_path TEXT,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    last_run_at_utc TEXT,
                    updated_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS xhs_voc_snapshots (
                    item_id TEXT PRIMARY KEY,
                    product_id TEXT NOT NULL REFERENCES products(product_id),
                    channel TEXT NOT NULL CHECK(channel IN ('account_comment','search_note')),
                    note_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    likes INTEGER NOT NULL DEFAULT 0,
                    published_at_utc TEXT NOT NULL,
                    source_url TEXT,
                    content_hash TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_voc_snapshots_prod ON xhs_voc_snapshots(product_id, likes DESC);
                CREATE TABLE IF NOT EXISTS product_voc_insights (
                    product_id TEXT PRIMARY KEY REFERENCES products(product_id),
                    insight_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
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

    # ---------- 3C Products, Spec Snapshots & Historical XHS Notes ----------

    def upsert_product(
        self,
        *,
        product_id: str,
        name: str,
        brand: str = "联想 Lenovo",
        category: str = "3c_hardware",
        description: str = "",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO products(product_id, name, brand, category, description, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(product_id) DO UPDATE SET
                    name=excluded.name,
                    brand=excluded.brand,
                    category=excluded.category,
                    description=excluded.description
                """,
                (product_id, name, brand, category, description, now),
            )
            self._conn.commit()
            return self.get_product(product_id)  # type: ignore[return-value]

    def get_product(self, product_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM products WHERE product_id=?", (product_id,)).fetchone()
            if row is None:
                return None
            return {
                "product_id": row["product_id"],
                "name": row["name"],
                "brand": row["brand"],
                "category": row["category"],
                "description": row["description"],
                "created_at_utc": row["created_at_utc"],
            }

    def list_products(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM products ORDER BY created_at_utc DESC").fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                pid = row["product_id"]
                latest = self.get_latest_spec_snapshot(pid)
                notes_cnt = self._conn.execute(
                    "SELECT COUNT(*) FROM xhs_reference_notes WHERE product_id=?", (pid,)
                ).fetchone()[0]
                out.append(
                    {
                        "product_id": pid,
                        "name": row["name"],
                        "brand": row["brand"],
                        "category": row["category"],
                        "description": row["description"],
                        "created_at_utc": row["created_at_utc"],
                        "latest_revision": latest["revision"] if latest else None,
                        "reference_notes_count": int(notes_cnt),
                    }
                )
            return out

    def next_spec_revision(self, product_id: str) -> str:
        with self._lock:
            count = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM product_spec_snapshots WHERE product_id=?", (product_id,)
                ).fetchone()[0]
            )
            return f"rev_{count + 1}"

    def save_spec_snapshot(
        self,
        *,
        product_id: str,
        revision: str,
        effective_from: str,
        source_format: str,
        content_hash: str,
        snapshot: dict[str, Any],
        diff: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO product_spec_snapshots(
                    product_id, revision, effective_from, source_format,
                    content_hash, snapshot_json, diff_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(product_id, revision) DO UPDATE SET
                    effective_from=excluded.effective_from,
                    source_format=excluded.source_format,
                    content_hash=excluded.content_hash,
                    snapshot_json=excluded.snapshot_json,
                    diff_json=excluded.diff_json
                """,
                (
                    product_id,
                    revision,
                    effective_from,
                    source_format,
                    content_hash,
                    json.dumps(snapshot, ensure_ascii=False),
                    json.dumps(diff, ensure_ascii=False) if diff is not None else None,
                    now,
                ),
            )
            self._conn.commit()
            return self.get_latest_spec_snapshot(product_id)  # type: ignore[return-value]

    def get_latest_spec_snapshot(self, product_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM product_spec_snapshots WHERE product_id=? ORDER BY id DESC LIMIT 1",
                (product_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "product_id": row["product_id"],
                "revision": row["revision"],
                "effective_from": row["effective_from"],
                "source_format": row["source_format"],
                "content_hash": row["content_hash"],
                "snapshot": json.loads(row["snapshot_json"]),
                "diff": json.loads(row["diff_json"]) if row["diff_json"] else None,
                "created_at_utc": row["created_at_utc"],
            }

    def list_spec_snapshots(self, product_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM product_spec_snapshots WHERE product_id=? ORDER BY id DESC LIMIT ?",
                (product_id, min(max(limit, 1), 100)),
            ).fetchall()
            return [
                {
                    "product_id": row["product_id"],
                    "revision": row["revision"],
                    "effective_from": row["effective_from"],
                    "source_format": row["source_format"],
                    "content_hash": row["content_hash"],
                    "snapshot": json.loads(row["snapshot_json"]),
                    "diff": json.loads(row["diff_json"]) if row["diff_json"] else None,
                    "created_at_utc": row["created_at_utc"],
                }
                for row in rows
            ]

    def import_reference_notes(self, notes: list[dict[str, Any]]) -> int:
        now = utc_now_iso()
        with self._lock:
            for item in notes:
                self._conn.execute(
                    """
                    INSERT INTO xhs_reference_notes(
                        note_id, product_id, label, title, content, tags_json,
                        likes, collects, comments, human_diagnosis, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(note_id) DO UPDATE SET
                        product_id=excluded.product_id,
                        label=excluded.label,
                        title=excluded.title,
                        content=excluded.content,
                        tags_json=excluded.tags_json,
                        likes=excluded.likes,
                        collects=excluded.collects,
                        comments=excluded.comments,
                        human_diagnosis=excluded.human_diagnosis
                    """,
                    (
                        item["note_id"],
                        item["product_id"],
                        item["label"],
                        item["title"],
                        item["content"],
                        json.dumps(item.get("tags", []), ensure_ascii=False),
                        int(item.get("likes", 0)),
                        int(item.get("collects", 0)),
                        int(item.get("comments", 0)),
                        str(item.get("human_diagnosis") or ""),
                        now,
                    ),
                )
            self._conn.commit()
        return len(notes)

    def list_reference_notes(
        self,
        product_id: str,
        *,
        label: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if label in {"hit", "flop"}:
                rows = self._conn.execute(
                    "SELECT * FROM xhs_reference_notes WHERE product_id=? AND label=? ORDER BY likes DESC LIMIT ?",
                    (product_id, label, min(max(limit, 1), 200)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM xhs_reference_notes WHERE product_id=? ORDER BY likes DESC LIMIT ?",
                    (product_id, min(max(limit, 1), 200)),
                ).fetchall()
            return [
                {
                    "note_id": row["note_id"],
                    "product_id": row["product_id"],
                    "label": row["label"],
                    "title": row["title"],
                    "content": row["content"],
                    "tags": json.loads(row["tags_json"]),
                    "likes": row["likes"],
                    "collects": row["collects"],
                    "comments": row["comments"],
                    "human_diagnosis": row["human_diagnosis"],
                    "created_at_utc": row["created_at_utc"],
                }
                for row in rows
            ]

    # ---------- Product Watchlist & Crawled XHS VOC Snapshots ----------

    def upsert_watchlist(
        self,
        *,
        product_id: str,
        official_account_id: str = "lenovo_official_xhs",
        watched_note_ids: list[str] | None = None,
        search_keywords: list[str] | None = None,
        cron_expr: str = "0 2 * * *",
        connector_type: str = "demo_simulator",
        export_path: str | None = None,
        enabled: bool = True,
        last_run_at_utc: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            existing = self.get_watchlist(product_id)
            run_ts = last_run_at_utc if last_run_at_utc is not None else (existing["last_run_at_utc"] if existing else None)
            self._conn.execute(
                """
                INSERT INTO product_watchlists(
                    product_id, official_account_id, watched_note_ids_json, search_keywords_json,
                    cron_expr, connector_type, export_path, enabled, last_run_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(product_id) DO UPDATE SET
                    official_account_id=excluded.official_account_id,
                    watched_note_ids_json=excluded.watched_note_ids_json,
                    search_keywords_json=excluded.search_keywords_json,
                    cron_expr=excluded.cron_expr,
                    connector_type=excluded.connector_type,
                    export_path=excluded.export_path,
                    enabled=excluded.enabled,
                    last_run_at_utc=excluded.last_run_at_utc,
                    updated_at_utc=excluded.updated_at_utc
                """,
                (
                    product_id,
                    official_account_id,
                    json.dumps(watched_note_ids or [], ensure_ascii=False),
                    json.dumps(search_keywords or [], ensure_ascii=False),
                    cron_expr,
                    connector_type,
                    export_path,
                    1 if enabled else 0,
                    run_ts,
                    now,
                ),
            )
            self._conn.commit()
            return self.get_watchlist(product_id)  # type: ignore[return-value]

    def get_watchlist(self, product_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM product_watchlists WHERE product_id=?", (product_id,)).fetchone()
            if row is None:
                return None
            return {
                "product_id": row["product_id"],
                "official_account_id": row["official_account_id"],
                "watched_note_ids": json.loads(row["watched_note_ids_json"]),
                "search_keywords": json.loads(row["search_keywords_json"]),
                "cron_expr": row["cron_expr"],
                "connector_type": row["connector_type"],
                "export_path": row["export_path"],
                "enabled": bool(row["enabled"]),
                "last_run_at_utc": row["last_run_at_utc"],
                "updated_at_utc": row["updated_at_utc"],
            }

    def list_watchlists(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT product_id FROM product_watchlists WHERE enabled=1").fetchall()
            return [w for r in rows if (w := self.get_watchlist(r["product_id"])) is not None]

    def list_voc_hashes(self, product_id: str) -> set[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT content_hash FROM xhs_voc_snapshots WHERE product_id=?", (product_id,)
            ).fetchall()
            return {str(r["content_hash"]) for r in rows}

    def save_voc_items(self, items: list[dict[str, Any]]) -> int:
        now = utc_now_iso()
        with self._lock:
            for item in items:
                self._conn.execute(
                    """
                    INSERT INTO xhs_voc_snapshots(
                        item_id, product_id, channel, note_id, text, likes,
                        published_at_utc, source_url, content_hash, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(item_id) DO UPDATE SET
                        likes=excluded.likes,
                        text=excluded.text,
                        source_url=excluded.source_url
                    """,
                    (
                        item["item_id"],
                        item["product_id"],
                        item["channel"],
                        item["note_id"],
                        item["text"],
                        int(item.get("likes", 0)),
                        item["published_at_utc"],
                        item.get("source_url"),
                        item["content_hash"],
                        now,
                    ),
                )
            self._conn.commit()
        return len(items)

    def list_voc_items(self, product_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM xhs_voc_snapshots WHERE product_id=? ORDER BY likes DESC LIMIT ?",
                (product_id, min(max(limit, 1), 200)),
            ).fetchall()
            return [
                {
                    "item_id": r["item_id"],
                    "product_id": r["product_id"],
                    "channel": r["channel"],
                    "note_id": r["note_id"],
                    "text": r["text"],
                    "likes": r["likes"],
                    "published_at_utc": r["published_at_utc"],
                    "source_url": r["source_url"],
                    "content_hash": r["content_hash"],
                }
                for r in rows
            ]

    def save_voc_insight(self, product_id: str, insight: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO product_voc_insights(product_id, insight_json, updated_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(product_id) DO UPDATE SET
                    insight_json=excluded.insight_json,
                    updated_at_utc=excluded.updated_at_utc
                """,
                (product_id, json.dumps(insight, ensure_ascii=False), now),
            )
            self._conn.commit()
            return insight

    def get_latest_voc_insight(self, product_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT insight_json FROM product_voc_insights WHERE product_id=?", (product_id,)
            ).fetchone()
            return json.loads(row["insight_json"]) if row else None
