"""Local, reviewed corrections that can be frozen into an RSI experiment."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from medicalrsi.marketing.contracts import validate_run_id


DEFAULT_FEEDBACK_DB = Path("data/marketing/private/chat-feedback.sqlite")
RSI_TASKS = {"trend", "version", "claim"}
CATEGORIES = {"count", "evidence", "scope", "action", "other"}
REVIEW_TARGETS = {"skill", "data", "tool"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class FeedbackStore:
    """Keep original answers server-side; only approved corrections reach Improver."""

    def __init__(self, path: str | Path = DEFAULT_FEEDBACK_DB) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS responses (
                    id TEXT PRIMARY KEY, created_at_utc TEXT NOT NULL,
                    dataset_sha TEXT NOT NULL, source_kind TEXT NOT NULL,
                    question TEXT NOT NULL, model TEXT NOT NULL, route TEXT NOT NULL,
                    task_type TEXT, answer_json TEXT NOT NULL, trace_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    id TEXT PRIMARY KEY, response_id TEXT NOT NULL UNIQUE REFERENCES responses(id),
                    created_at_utc TEXT NOT NULL, category TEXT NOT NULL,
                    issue TEXT NOT NULL, correction TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected')),
                    reviewed_at_utc TEXT,
                    review_target TEXT NOT NULL DEFAULT 'none'
                );
                CREATE INDEX IF NOT EXISTS feedback_status_created ON feedback(status, created_at_utc);
                CREATE TABLE IF NOT EXISTS feedback_experiments (
                    feedback_id TEXT NOT NULL REFERENCES feedback(id),
                    run_id TEXT NOT NULL,
                    linked_at_utc TEXT NOT NULL,
                    PRIMARY KEY (feedback_id, run_id)
                );
            """)
            # Databases created by the first local preview did not have a target.
            # Existing approvals require explicit classification before RSI use.
            columns = {row["name"] for row in db.execute("PRAGMA table_info(feedback)")}
            if "review_target" not in columns:
                db.execute("ALTER TABLE feedback ADD COLUMN review_target TEXT NOT NULL DEFAULT 'none'")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def record_response(
        self, *, dataset_sha: str, source_kind: str, question: str,
        model: str, route: str, task_type: str | None,
        answer: dict[str, Any], trace: list[dict[str, Any]],
    ) -> str:
        response_id = uuid.uuid4().hex
        with self.lock, self._connect() as db:
            db.execute(
                "INSERT INTO responses VALUES (?,?,?,?,?,?,?,?,?,?)",
                (response_id, _now(), dataset_sha, source_kind, question, model, route,
                 task_type, json.dumps(answer, ensure_ascii=False, sort_keys=True),
                 json.dumps(trace, ensure_ascii=False, sort_keys=True)),
            )
        return response_id

    @staticmethod
    def _item(row: sqlite3.Row) -> dict[str, Any]:
        task_type = row["task_type"]
        answer = json.loads(row["answer_json"])
        citations = answer.get("citations", [])
        trace = json.loads(row["trace_json"])
        return {
            "id": row["id"], "response_id": row["response_id"],
            "created_at_utc": row["created_at_utc"], "category": row["category"],
            "issue": row["issue"], "correction": row["correction"],
            "status": row["status"], "task_type": task_type,
            "review_target": row["review_target"], "reviewed_at_utc": row["reviewed_at_utc"],
            "rsi_eligible": task_type in RSI_TASKS and row["route"] == "agent",
            "question": row["question"], "answer": answer.get("answer", ""),
            "citations": citations if isinstance(citations, list) else [],
            "tool_trace": trace if isinstance(trace, list) else [],
            "model": row["model"], "route": row["route"],
            "source_kind": row["source_kind"],
        }

    def submit(self, response_id: str, category: str, issue: str, correction: str) -> dict[str, Any]:
        if not isinstance(response_id, str) or len(response_id) != 32 or any(char not in "0123456789abcdef" for char in response_id):
            raise ValueError("回答标识无效，请重新提问后再提交")
        if category not in CATEGORIES:
            raise ValueError("请选择纠错类型")
        if not isinstance(issue, str) or not 3 <= len(issue.strip()) <= 600:
            raise ValueError("请用 3–600 字说明问题")
        if not isinstance(correction, str) or not 1 <= len(correction.strip()) <= 1500:
            raise ValueError("请填写你认为正确的结论")
        issue, correction = issue.strip(), correction.strip()
        with self.lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            original = db.execute("SELECT id FROM responses WHERE id=?", (response_id,)).fetchone()
            if original is None:
                raise ValueError("原回答已不存在，请重新提问后再提交")
            existing = db.execute("SELECT category,issue,correction FROM feedback WHERE response_id=?", (response_id,)).fetchone()
            if existing is not None:
                if (existing["category"], existing["issue"], existing["correction"]) == (category, issue, correction):
                    row = db.execute("SELECT f.*,r.question,r.answer_json,r.trace_json,r.model,r.route,r.task_type,r.source_kind FROM feedback f JOIN responses r ON r.id=f.response_id WHERE f.response_id=?", (response_id,)).fetchone()
                    assert row is not None
                    return self._item(row)
                raise ValueError("这条回答已有纠错记录")
            feedback_id = uuid.uuid4().hex
            db.execute(
                "INSERT INTO feedback(id,response_id,created_at_utc,category,issue,correction,status,reviewed_at_utc) VALUES (?,?,?,?,?,?,'pending',NULL)",
                (feedback_id, response_id, _now(), category, issue, correction),
            )
            row = db.execute("SELECT f.*,r.question,r.answer_json,r.trace_json,r.model,r.route,r.task_type,r.source_kind FROM feedback f JOIN responses r ON r.id=f.response_id WHERE f.id=?", (feedback_id,)).fetchone()
            assert row is not None
            return self._item(row)

    def list_items(self, *, limit: int = 100) -> dict[str, Any]:
        with self.lock, self._connect() as db:
            counts = {row["status"]: row["count"] for row in db.execute("SELECT status,COUNT(*) AS count FROM feedback GROUP BY status")}
            rows = db.execute(
                "SELECT f.*,r.question,r.answer_json,r.trace_json,r.model,r.route,r.task_type,r.source_kind FROM feedback f JOIN responses r ON r.id=f.response_id ORDER BY f.created_at_utc DESC,f.id DESC LIMIT ?",
                (min(max(limit, 1), 100),),
            ).fetchall()
            items = [self._item(row) for row in rows]
            if items:
                placeholders = ",".join("?" for _ in items)
                linked = db.execute(
                    f"SELECT feedback_id,run_id FROM feedback_experiments WHERE feedback_id IN ({placeholders}) ORDER BY linked_at_utc,run_id",
                    [item["id"] for item in items],
                ).fetchall()
                by_id = {item["id"]: item for item in items}
                for item in items:
                    item["experiment_runs"] = []
                for row in linked:
                    by_id[row["feedback_id"]]["experiment_runs"].append(row["run_id"])
        return {"counts": {key: counts.get(key, 0) for key in ("pending", "approved", "rejected")}, "items": items}

    def review(self, feedback_id: str, decision: str, target: str | None = None) -> dict[str, Any]:
        if decision not in {"approve", "reject"}:
            raise ValueError("复核决定无效")
        if not isinstance(feedback_id, str) or len(feedback_id) != 32:
            raise ValueError("纠错标识无效")
        if decision == "approve" and target not in REVIEW_TARGETS:
            raise ValueError("请指定这条纠错应改进技能、数据还是工具")
        if decision == "reject" and target is not None:
            raise ValueError("未采纳的纠错不能指定改进目标")
        with self.lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT status FROM feedback WHERE id=?", (feedback_id,)).fetchone()
            if current is None:
                raise ValueError("纠错记录不存在")
            if current["status"] != "pending":
                raise ValueError("这条纠错已经复核")
            status = "approved" if decision == "approve" else "rejected"
            db.execute("UPDATE feedback SET status=?,reviewed_at_utc=?,review_target=? WHERE id=?", (status, _now(), target or "none", feedback_id))
            row = db.execute("SELECT f.*,r.question,r.answer_json,r.trace_json,r.model,r.route,r.task_type,r.source_kind FROM feedback f JOIN responses r ON r.id=f.response_id WHERE f.id=?", (feedback_id,)).fetchone()
            assert row is not None
            return self._item(row)

    def approved_rsi_items(self, *, exclude_dataset_sha: str | None = None, limit: int = 100, only_unlinked: bool = False) -> list[dict[str, Any]]:
        """Supply human-confirmed structured corrections, never from the evaluation dataset."""
        query = (
            "SELECT f.*,r.question,r.model,r.route,r.task_type,r.dataset_sha,r.source_kind,r.answer_json,r.trace_json "
            "FROM feedback f JOIN responses r ON r.id=f.response_id "
            "WHERE f.status='approved' AND f.review_target='skill' AND r.route='agent' "
            "AND r.task_type IN ('trend','version','claim') "
        )
        params: list[Any] = []
        if exclude_dataset_sha is not None:
            query += "AND r.dataset_sha<>? "
            params.append(exclude_dataset_sha)
        if only_unlinked:
            query += "AND NOT EXISTS (SELECT 1 FROM feedback_experiments e WHERE e.feedback_id=f.id) "
        query += "ORDER BY f.created_at_utc,f.id LIMIT ?"
        params.append(min(max(limit, 1), 1000))
        with self.lock, self._connect() as db:
            rows = db.execute(query, params).fetchall()
        items = []
        for row in rows:
            if row["dataset_sha"] == exclude_dataset_sha:
                continue
            answer = json.loads(row["answer_json"])
            items.append({
                "feedback_id": row["id"], "source_dataset_sha": row["dataset_sha"],
                "review_status": row["status"], "review_target": row["review_target"],
                "reviewed_at_utc": row["reviewed_at_utc"],
                "source_kind": row["source_kind"], "task_type": row["task_type"],
                "question": row["question"], "failure_codes": ["reviewed_user_correction", row["category"]],
                "expected": {"correction": row["correction"], "issue": row["issue"]},
                "actual": {"answer": answer["answer"], "structured_answer": answer.get("structured_answer"), "skill_hash": answer.get("skill_hash"), "model": row["model"], "route": row["route"]},
                "tool_trace": json.loads(row["trace_json"]),
            })
        return items

    def link_experiment(self, run_id: str, feedback_ids: list[str]) -> None:
        """Record which confirmed corrections actually reached an Improver call."""
        validate_run_id(run_id)
        if len(set(feedback_ids)) != len(feedback_ids):
            raise ValueError("重复的纠错标识")
        with self.lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for feedback_id in feedback_ids:
                eligible = db.execute(
                    "SELECT 1 FROM feedback f JOIN responses r ON r.id=f.response_id "
                    "WHERE f.id=? AND f.status='approved' AND f.review_target='skill' "
                    "AND r.route='agent' AND r.task_type IN ('trend','version','claim')",
                    (feedback_id,),
                ).fetchone()
                if eligible is None:
                    raise ValueError("实验包含未确认或不适用的纠错")
                db.execute(
                    "INSERT OR IGNORE INTO feedback_experiments(feedback_id,run_id,linked_at_utc) VALUES (?,?,?)",
                    (feedback_id, run_id, _now()),
                )
