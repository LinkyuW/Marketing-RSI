"""Load a frozen marketing snapshot and build its read-only tool index."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from medicalrsi.marketing.contracts import ContractError, file_sha, read_json


def normalize(text: str) -> str:
    """Normalize text for alias and duplicate matching."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    value = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
                    if not isinstance(value, dict):
                        raise ContractError(f"{path}:{number} must be an object")
                    rows.append(value)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ContractError(f"Invalid JSONL {path}: {exc}") from exc
    return rows


def _unique(rows: list[dict[str, Any]], key: str, file_name: str) -> None:
    values = [row.get(key) for row in rows]
    if any(not isinstance(value, str) or not value for value in values) or len(values) != len(set(values)):
        raise ContractError(f"{file_name}: missing or duplicate {key}")


def _utc(value: str) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ContractError("timestamps must be UTC ISO 8601 strings ending in Z")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise ContractError(f"invalid timestamp: {value}") from exc
    if parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ContractError("timestamp must be UTC")
    return parsed


@dataclass(frozen=True)
class Dataset:
    """Validated data, with holdout answers loaded only for final evaluation."""

    root: Path
    manifest: dict[str, Any]
    catalog: dict[str, Any]
    groups: list[dict[str, Any]]
    posts: list[dict[str, Any]]
    claims: list[dict[str, Any]]
    cases: list[dict[str, Any]]
    split: dict[str, list[str]]
    replay: dict[str, dict[str, Any]]
    gold: dict[str, dict[str, Any]]

    def cases_for(self, phase: str) -> list[dict[str, Any]]:
        """Return the phase's cases in stable order."""
        allowed = set(self.split[phase])
        return sorted((case for case in self.cases if case["group_id"] in allowed), key=lambda row: row["case_id"])

    def group(self, group_id: str) -> dict[str, Any]:
        """Find a group or reject an invalid case reference."""
        for group in self.groups:
            if group["group_id"] == group_id:
                return group
        raise ContractError(f"unknown group {group_id}")


def load_dataset(root: str | Path, *, include_holdout_gold: bool = False, for_analysis: bool = False) -> Dataset:
    """Verify a benchmark or a gold-free operational snapshot."""
    root = Path(root).resolve()
    manifest = read_json(root / "dataset.json")
    if manifest.get("schema_version") != 1 or manifest.get("source_kind") not in {"synthetic", "authorized_snapshot"}:
        raise ContractError("unsupported dataset manifest")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ContractError("dataset files must be a list")
    file_meta = {entry.get("path"): entry for entry in files if isinstance(entry, dict)}
    if len(file_meta) != len(files):
        raise ContractError("dataset manifest has duplicate or invalid file entries")
    required = {"catalog.json", "groups.jsonl", "posts.jsonl", "claims.jsonl", "cases.jsonl"}
    if not for_analysis:
        required |= {"split.json", "gold-feedback.jsonl", "gold-validation.jsonl", "gold-holdout.jsonl", "replay.jsonl"}
    if not required.issubset(file_meta):
        raise ContractError(f"dataset manifest lacks {sorted(required - set(file_meta))}")
    for name, meta in file_meta.items():
        if not isinstance(name, str) or Path(name).name != name or name.startswith("."):
            raise ContractError(f"unsafe dataset path: {name}")
        if name == "gold-holdout.jsonl" and not include_holdout_gold:
            continue
        path = root / name
        if not path.is_file() or file_sha(path) != meta.get("sha256"):
            raise ContractError(f"missing or changed dataset file: {name}")
        if name.endswith(".jsonl") and path.read_bytes().count(b"\n") != meta.get("rows"):
            raise ContractError(f"wrong dataset row count: {name}")
    catalog = read_json(root / "catalog.json")
    groups = _read_jsonl(root / "groups.jsonl")
    posts = _read_jsonl(root / "posts.jsonl")
    claims = _read_jsonl(root / "claims.jsonl")
    cases = _read_jsonl(root / "cases.jsonl")
    split = {"operational": sorted(row["group_id"] for row in groups)} if for_analysis else read_json(root / "split.json")
    replay_rows = [] if for_analysis else _read_jsonl(root / "replay.jsonl")
    _unique(groups, "group_id", "groups.jsonl")
    _unique(posts, "post_id", "posts.jsonl")
    _unique(claims, "claim_id", "claims.jsonl")
    _unique(cases, "case_id", "cases.jsonl")
    _unique(replay_rows, "case_id", "replay.jsonl")
    if not for_analysis and set(split) != {"feedback", "validation", "holdout"}:
        raise ContractError("split must contain feedback, validation, holdout")
    group_ids = {row["group_id"] for row in groups}
    split_ids = [group_id for phase in split for group_id in split[phase]]
    if set(split_ids) != group_ids or len(split_ids) != len(set(split_ids)):
        raise ContractError("split groups must partition all groups")
    group_phase = {group_id: phase for phase in split for group_id in split[phase]}
    for key in ("campaign_id", "snapshot_id"):
        seen: dict[str, str] = {}
        for group in groups:
            value = group.get(key)
            if not isinstance(value, str) or not value:
                raise ContractError(f"group missing {key}")
            prior = seen.setdefault(value, group_phase[group["group_id"]])
            if prior != group_phase[group["group_id"]]:
                raise ContractError(f"{key} crosses splits")
    if any(row.get("group_id") not in group_ids for row in posts + claims + cases):
        raise ContractError("unknown group foreign key")
    case_counts = Counter(row["group_id"] for row in cases)
    if not for_analysis and (any(count != 3 for count in case_counts.values()) or any({row["task_type"] for row in cases if row["group_id"] == group_id} != {"trend", "version", "claim"} for group_id in group_ids)):
        raise ContractError("each group must have trend, version and claim cases")
    if not for_analysis and manifest["source_kind"] == "synthetic" and (len(groups) != 20 or len(cases) != 60 or [len(split[x]) for x in ("feedback", "validation", "holdout")] != [6, 4, 10]):
        raise ContractError("synthetic benchmark requires 20 groups and 18/12/30 cases")
    post_ids = {row["post_id"]: row for row in posts}
    for post in posts:
        parent_id = post.get("repost_of")
        if parent_id and (parent_id not in post_ids or post_ids[parent_id]["group_id"] != post["group_id"]):
            raise ContractError("repost chain crosses or leaves a group")
        if len(post.get("text", "")) > 10000:
            raise ContractError("post text exceeds the import limit")
        _utc(post["posted_at_utc"])
    source_groups: dict[tuple[str, str], str] = {}
    text_groups: dict[str, str] = {}
    for post in posts:
        key = (post["platform"], post["thread_id"])
        old = source_groups.setdefault(key, post["group_id"])
        if old != post["group_id"]:
            raise ContractError("thread crosses split groups")
        text_key = normalize(post["text"])
        old_text_group = text_groups.setdefault(text_key, group_phase[post["group_id"]])
        if old_text_group != group_phase[post["group_id"]]:
            raise ContractError("duplicate post text crosses splits")
    for claim in claims:
        _utc(claim["published_at_utc"])
        if claim.get("expires_at_utc") is not None and _utc(claim["expires_at_utc"]) <= _utc(claim["published_at_utc"]):
            raise ContractError("claim expiry must follow publication")
    product_ids = {row["product_id"] for row in catalog["products"]}
    topic_ids = {row["topic_id"] for row in catalog["topics"]}
    for case in cases:
        if case.get("task_type") not in {"trend", "version", "claim"} or case.get("product_id") not in product_ids or case.get("topic_id") not in topic_ids:
            raise ContractError("case has unknown task, product or topic")
        if not isinstance(case.get("allowed_platforms"), list) or not case["allowed_platforms"] or len(case["allowed_platforms"]) != len(set(case["allowed_platforms"])):
            raise ContractError("case must allow one or more unique platforms")
        try:
            ZoneInfo(case["timezone"])
        except (ZoneInfoNotFoundError, KeyError, TypeError) as exc:
            raise ContractError("invalid case timezone") from exc
        windows = case.get("windows")
        if not isinstance(windows, dict) or set(windows) != {"reference", "current"}:
            raise ContractError("case needs current and reference windows")
        ref_start, ref_end = _utc(windows["reference"]["start"]), _utc(windows["reference"]["end"])
        cur_start, cur_end = _utc(windows["current"]["start"]), _utc(windows["current"]["end"])
        if not (ref_start < ref_end <= cur_start < cur_end <= _utc(case["as_of_utc"])) or ref_end - ref_start != cur_end - cur_start:
            raise ContractError("case windows must be nonoverlapping, equal length and no later than as_of")
        if case["task_type"] == "claim" and not case.get("claim_field"):
            raise ContractError("claim case requires claim_field")
        group = next(group for group in groups if group["group_id"] == case["group_id"])
        for platform in case["allowed_platforms"]:
            for window_name in ("reference", "current"):
                coverage = [row for row in group["coverage"] if row["platform"] == platform and row["window"] == window_name]
                if len(coverage) != 1 or coverage[0]["status"] not in {"complete", "partial", "missing"}:
                    raise ContractError("case coverage is missing or duplicated")
    if not for_analysis and {row["case_id"] for row in replay_rows} != {row["case_id"] for row in cases}:
        raise ContractError("replay keys must match cases")
    gold: dict[str, dict[str, Any]] = {}
    for name in () if for_analysis else ("gold-feedback.jsonl", "gold-validation.jsonl") + (("gold-holdout.jsonl",) if include_holdout_gold else ()):
        rows = _read_jsonl(root / name)
        _unique(rows, "case_id", name)
        phase = name.removeprefix("gold-").removesuffix(".jsonl")
        expected_ids = {row["case_id"] for row in cases if row["group_id"] in split[phase]}
        if {row["case_id"] for row in rows} != expected_ids:
            raise ContractError(f"{name} does not match its case split")
        gold.update({row["case_id"]: row for row in rows})
    return Dataset(root, manifest, catalog, groups, posts, claims, cases, split, {row["case_id"]: row for row in replay_rows}, gold)


def _product_for(text: str, catalog: dict[str, Any]) -> str | None:
    normalized = normalize(text)
    matches: list[tuple[int, str]] = []
    for product in catalog["products"]:
        for alias in product["aliases"]:
            if normalize(alias) in normalized:
                matches.append((len(normalize(alias)), product["product_id"]))
    if not matches:
        return None
    longest = max(length for length, _ in matches)
    selected = {product_id for length, product_id in matches if length == longest}
    return next(iter(selected)) if len(selected) == 1 else None


def _version_for(text: str | None, product_id: str | None, catalog: dict[str, Any]) -> str:
    if not text or not product_id:
        return "unknown"
    value = normalize(text)
    matches = {row["version_id"] for row in catalog["versions"] if row["product_id"] == product_id and value in {normalize(alias) for alias in row["aliases"]}}
    return next(iter(matches)) if len(matches) == 1 else "unknown"


def build_index(dataset: Dataset) -> Path:
    """Build a deterministic SQLite index; tools later open it read-only."""
    path = dataset.root / ".marketing-index.sqlite"
    digest = file_sha(dataset.root / "dataset.json")
    if path.exists():
        try:
            with sqlite3.connect(path) as db:
                if db.execute("SELECT value FROM meta WHERE key='dataset_digest'").fetchone() == (digest,) and db.execute("SELECT value FROM meta WHERE key='index_version'").fetchone() == ("2",):
                    return path
        except sqlite3.DatabaseError:
            pass
        path.unlink()
    roots = {row["post_id"]: row for row in dataset.posts}
    def root_post(row: dict[str, Any]) -> str:
        seen: set[str] = set()
        current = row
        while current.get("repost_of"):
            if current["post_id"] in seen:
                raise ContractError("cyclic repost chain")
            seen.add(current["post_id"])
            current = roots[current["repost_of"]]
        return current["post_id"]
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE posts (post_id TEXT PRIMARY KEY, group_id TEXT, platform TEXT, thread_id TEXT, posted_at_utc TEXT, text TEXT, product_id TEXT, topic_id TEXT, version_id TEXT, canonical_id TEXT, source_url TEXT);
            CREATE TABLE claims (claim_id TEXT PRIMARY KEY, group_id TEXT, product_id TEXT, claim_field TEXT, kind TEXT, revision INTEGER, published_at_utc TEXT, expires_at_utc TEXT, normalized_value TEXT, excerpt TEXT);
            CREATE INDEX idx_posts_scope ON posts(group_id, product_id, platform, posted_at_utc);
            CREATE INDEX idx_claims_scope ON claims(group_id, product_id, claim_field, kind);
        """)
        db.execute("INSERT INTO meta VALUES (?,?)", ("dataset_digest", digest))
        db.execute("INSERT INTO meta VALUES (?,?)", ("index_version", "2"))
        for row in sorted(dataset.posts, key=lambda r: r["post_id"]):
            product_id = _product_for(row["text"], dataset.catalog)
            normalized = normalize(row["text"])
            topics = [topic["topic_id"] for topic in dataset.catalog["topics"] if any(normalize(term) in normalized for term in topic["terms"])]
            topic_id = topics[0] if len(topics) == 1 else None
            canonical_id = f"{row['group_id']}:{normalize(roots[root_post(row)]['text'])}"
            db.execute("INSERT INTO posts VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                row["post_id"], row["group_id"], row["platform"], row["thread_id"], row["posted_at_utc"], row["text"], product_id, topic_id,
                _version_for(row.get("version_text"), product_id, dataset.catalog), canonical_id, row.get("source_url"),
            ))
        for row in sorted(dataset.claims, key=lambda r: r["claim_id"]):
            db.execute("INSERT INTO claims VALUES (?,?,?,?,?,?,?,?,?,?)", (
                row["claim_id"], row["group_id"], row["product_id"], row["claim_field"], row["kind"], row["revision"], row["published_at_utc"], row.get("expires_at_utc"),
                json.dumps(row["normalized_value"], sort_keys=True), row["excerpt"],
            ))
    return path
