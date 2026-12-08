"""Transactional run state, immutable episodes and cross-platform run locks."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from medicalrsi.marketing.contracts import ContractError, canonical_bytes, read_json, write_json


class RunStore:
    """Own one run directory and prevent duplicate terminal case records."""

    def __init__(self, run_dir: Path, manifest: dict[str, Any] | None = None, *, resume: bool = False) -> None:
        self.run_dir = run_dir
        self.manifest = manifest
        self.resume = resume
        self.lock_handle: Any = None
        self.db: sqlite3.Connection | None = None

    def __enter__(self) -> "RunStore":
        if self.manifest is not None:
            if self.run_dir.exists() and not self.resume:
                raise ContractError(f"run already exists: {self.run_dir}; use --resume or a new run ID")
            self.run_dir.mkdir(parents=True, exist_ok=True)
        elif not self.run_dir.is_dir():
            raise ContractError(f"run does not exist: {self.run_dir}")
        self.lock_handle = (self.run_dir / "run.lock").open("a+b")
        self.lock_handle.seek(0, os.SEEK_END)
        if self.lock_handle.tell() == 0:
            self.lock_handle.write(b"0")
            self.lock_handle.flush()
        self.lock_handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.lock_handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.lock_handle.close()
            raise ContractError(f"run is already active: {self.run_dir}") from exc
        path = self.run_dir / "manifest.json"
        if self.manifest is not None:
            if path.exists():
                existing = read_json(path)
                if existing.get("base_fp") != self.manifest.get("base_fp"):
                    self.__exit__(None, None, None)
                    raise ContractError("run fingerprint changed; use a new run ID")
                self.manifest = existing
            else:
                write_json(path, self.manifest)
        else:
            self.manifest = read_json(path)
        self.db = sqlite3.connect(self.run_dir / "state.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY,
                phase TEXT NOT NULL, round INTEGER NOT NULL, skill_hash TEXT NOT NULL, arm TEXT NOT NULL,
                case_id TEXT NOT NULL, seed INTEGER NOT NULL, episode_json TEXT NOT NULL, grade_json TEXT NOT NULL,
                UNIQUE(phase,round,skill_hash,arm,case_id,seed)
            );
            CREATE TABLE IF NOT EXISTS skills (
                skill_hash TEXT PRIMARY KEY, version TEXT NOT NULL, parent_hash TEXT, skill_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS candidates (
                candidate_id TEXT PRIMARY KEY, round INTEGER NOT NULL, parent_hash TEXT NOT NULL,
                skill_hash TEXT, decision_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value_json TEXT NOT NULL);
        """)
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self.db is not None:
            self.db.close()
            self.db = None
        if self.lock_handle is not None:
            try:
                self.lock_handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(self.lock_handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.lock_handle, fcntl.LOCK_UN)
            finally:
                self.lock_handle.close()
                self.lock_handle = None

    def set_meta(self, key: str, value: Any) -> None:
        assert self.db is not None
        with self.db:
            self.db.execute("INSERT INTO meta(key,value_json) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json", (key, canonical_bytes(value).decode("utf-8")))

    def get_meta(self, key: str, default: Any = None) -> Any:
        assert self.db is not None
        row = self.db.execute("SELECT value_json FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def save_skill(self, skill_hash: str, version: str, parent_hash: str | None, skill: dict[str, Any]) -> None:
        assert self.db is not None
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO skills VALUES (?,?,?,?)", (skill_hash, version, parent_hash, canonical_bytes(skill).decode("utf-8")))
        skill_dir = self.run_dir / "skills"
        skill_dir.mkdir(exist_ok=True)
        write_json(skill_dir / f"{version}-{skill_hash[:12]}.json", {"version": version, "parent_hash": parent_hash, "skill_hash": skill_hash, "skill": skill})

    def get_skill(self, skill_hash: str) -> dict[str, Any]:
        assert self.db is not None
        row = self.db.execute("SELECT skill_json FROM skills WHERE skill_hash=?", (skill_hash,)).fetchone()
        if not row:
            raise ContractError(f"skill missing from run: {skill_hash}")
        return json.loads(row[0])

    def record_episode(self, phase: str, round_number: int, skill_hash: str, arm: str, case_id: str, seed: int, episode: dict[str, Any], grade: dict[str, Any]) -> dict[str, Any]:
        assert self.db is not None
        existing = self.get_episode(phase, round_number, skill_hash, arm, case_id, seed)
        if existing:
            return existing
        with self.db:
            self.db.execute("INSERT INTO episodes(phase,round,skill_hash,arm,case_id,seed,episode_json,grade_json) VALUES (?,?,?,?,?,?,?,?)", (
                phase, round_number, skill_hash, arm, case_id, seed, canonical_bytes(episode).decode("utf-8"), canonical_bytes(grade).decode("utf-8"),
            ))
        return self.get_episode(phase, round_number, skill_hash, arm, case_id, seed)  # type: ignore[return-value]

    def get_episode(self, phase: str, round_number: int, skill_hash: str, arm: str, case_id: str, seed: int) -> dict[str, Any] | None:
        assert self.db is not None
        row = self.db.execute("SELECT * FROM episodes WHERE phase=? AND round=? AND skill_hash=? AND arm=? AND case_id=? AND seed=?", (phase, round_number, skill_hash, arm, case_id, seed)).fetchone()
        if not row:
            return None
        return {"id": row["id"], "phase": row["phase"], "round": row["round"], "skill_hash": row["skill_hash"], "arm": row["arm"], "case_id": row["case_id"], "seed": row["seed"], "episode": json.loads(row["episode_json"]), "grade": json.loads(row["grade_json"])}

    def episodes(self, phase: str | None = None) -> list[dict[str, Any]]:
        assert self.db is not None
        if phase is None:
            rows = self.db.execute("SELECT * FROM episodes ORDER BY phase,round,case_id,arm,skill_hash").fetchall()
        else:
            rows = self.db.execute("SELECT * FROM episodes WHERE phase=? ORDER BY case_id,arm,round", (phase,)).fetchall()
        return [{"id": row["id"], "phase": row["phase"], "round": row["round"], "skill_hash": row["skill_hash"], "arm": row["arm"], "case_id": row["case_id"], "seed": row["seed"], "episode": json.loads(row["episode_json"]), "grade": json.loads(row["grade_json"])} for row in rows]

    def record_candidate(self, candidate_id: str, round_number: int, parent_hash: str, skill_hash: str | None, decision: dict[str, Any]) -> None:
        assert self.db is not None
        with self.db:
            self.db.execute("INSERT INTO candidates VALUES (?,?,?,?,?) ON CONFLICT(candidate_id) DO UPDATE SET decision_json=excluded.decision_json", (
                candidate_id, round_number, parent_hash, skill_hash, canonical_bytes(decision).decode("utf-8"),
            ))

    def candidates(self) -> list[dict[str, Any]]:
        assert self.db is not None
        return [{"candidate_id": row["candidate_id"], "round": row["round"], "parent_hash": row["parent_hash"], "skill_hash": row["skill_hash"], "decision": json.loads(row["decision_json"])} for row in self.db.execute("SELECT * FROM candidates ORDER BY round,candidate_id")]

    def update_manifest(self, values: dict[str, Any]) -> None:
        assert self.manifest is not None
        self.manifest.update(values)
        write_json(self.run_dir / "manifest.json", self.manifest)
