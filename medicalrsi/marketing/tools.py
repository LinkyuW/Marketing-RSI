"""Case-bound, read-only SQL tools for marketing analysis."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from medicalrsi.marketing.dataset import Dataset, build_index


class ToolError(ValueError):
    """A tool request is invalid or exceeds the current case scope."""


class ToolRunner:
    """Execute only static queries bound to one visible case."""

    def __init__(self, dataset: Dataset, case: dict[str, Any]) -> None:
        self.dataset = dataset
        self.case = case
        self.index_path = build_index(dataset)
        self.group = dataset.group(case["group_id"])

    def _open(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.index_path.as_uri() + "?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        return db

    def _coverage(self, window: str) -> str:
        rows = [row for row in self.group["coverage"] if row["window"] == window and row["platform"] in self.case["allowed_platforms"]]
        if {row["platform"] for row in rows} != set(self.case["allowed_platforms"]) or any(row["status"] == "missing" for row in rows):
            return "missing"
        if any(row["status"] == "partial" for row in rows):
            return "partial"
        return "complete"

    def _posts(self, window: str, dedupe: str = "canonical") -> list[dict[str, Any]]:
        bounds = self.case["windows"][window]
        platforms = self.case["allowed_platforms"]
        placeholders = ",".join("?" for _ in platforms)
        query = f"SELECT post_id, platform, posted_at_utc, text, topic_id, version_id, canonical_id, source_url FROM posts WHERE group_id=? AND product_id=? AND platform IN ({placeholders}) AND posted_at_utc>=? AND posted_at_utc<? AND posted_at_utc<=? ORDER BY posted_at_utc, post_id"
        params = [self.case["group_id"], self.case["product_id"], *platforms, bounds["start"], bounds["end"], self.case["as_of_utc"]]
        with self._open() as db:
            rows = [dict(row) for row in db.execute(query, params)]
        if dedupe == "raw":
            return rows
        seen: set[str] = set()
        canonical: list[dict[str, Any]] = []
        for row in rows:
            if row["canonical_id"] not in seen:
                seen.add(row["canonical_id"])
                canonical.append(row)
        return canonical

    def dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate a model action and return bounded structured observations."""
        if not isinstance(arguments, dict):
            raise ToolError("tool arguments must be an object")
        if name == "count_posts":
            if set(arguments) != {"window", "dedupe", "group_by"}:
                raise ToolError("count_posts accepts only window, dedupe and group_by")
            window, dedupe, group_by = arguments["window"], arguments["dedupe"], arguments["group_by"]
            if window not in {"current", "reference"} or dedupe not in {"canonical", "raw"} or group_by not in {"none", "version"}:
                raise ToolError("invalid count_posts parameter")
            coverage = self._coverage(window)
            result: dict[str, Any] = {"window": window, "coverage": coverage, "dedupe": dedupe, "group_by": group_by}
            if coverage != "complete":
                result.update(total_posts=None, issue_posts=None, by_version=[], unknown_count=None)
                return result
            rows = self._posts(window, dedupe)
            issue_rows = [row for row in rows if row["topic_id"] == self.case["topic_id"]]
            counts: dict[str, int] = {}
            if group_by == "version":
                for row in issue_rows:
                    counts[row["version_id"]] = counts.get(row["version_id"], 0) + 1
            result.update(
                total_posts=len(rows), issue_posts=len(issue_rows),
                by_version=[{"version_id": key, "count": counts[key]} for key in sorted(counts) if key != "unknown"],
                unknown_count=counts.get("unknown", 0) if group_by == "version" else None,
            )
            return result
        if name == "find_evidence":
            if not {"window", "group_by", "limit"}.issuperset(arguments) or "window" not in arguments:
                raise ToolError("find_evidence accepts only window, group_by and limit")
            window = arguments["window"]
            group_by = arguments.get("group_by", "none")
            limit = arguments.get("limit", 5)
            if window not in {"current", "reference"} or group_by not in {"none", "version"} or type(limit) is not int or not 1 <= limit <= 5:
                raise ToolError("invalid find_evidence parameter")
            if group_by == "version" and limit != 5:
                raise ToolError("version evidence requires limit=5")
            if self._coverage(window) != "complete":
                return {"window": window, "coverage": self._coverage(window), "items": []}
            issue_rows = [row for row in self._posts(window) if row["topic_id"] == self.case["topic_id"]]
            if group_by == "version":
                picked: dict[str, dict[str, Any]] = {}
                for row in issue_rows:
                    picked.setdefault(row["version_id"], row)
                selected = [picked[key] for key in sorted(picked)][:5]
            else:
                selected = issue_rows[:limit]
            return {"window": window, "coverage": "complete", "items": [
                {"post_id": row["post_id"], "platform": row["platform"], "posted_at_utc": row["posted_at_utc"], "version_id": row["version_id"], "source_url": row["source_url"], "excerpt": row["text"][:160]}
                for row in selected
            ]}
        if name == "read_claims":
            if arguments or self.case["task_type"] != "claim":
                raise ToolError("read_claims accepts no arguments and only a claim case")
            with self._open() as db:
                rows = [dict(row) for row in db.execute(
                    "SELECT claim_id, kind, normalized_value, published_at_utc, revision FROM claims WHERE group_id=? AND product_id=? AND claim_field=? AND published_at_utc<=? AND (expires_at_utc IS NULL OR expires_at_utc>?) ORDER BY published_at_utc DESC, revision DESC, claim_id DESC",
                    (self.case["group_id"], self.case["product_id"], self.case["claim_field"], self.case["as_of_utc"], self.case["as_of_utc"]),
                )]
            picked: dict[str, Any] = {"creative": None, "terms": None}
            for row in rows:
                if row["kind"] in picked and picked[row["kind"]] is None:
                    picked[row["kind"]] = {"claim_id": row["claim_id"], "normalized_value": json.loads(row["normalized_value"]), "published_at_utc": row["published_at_utc"]}
            return {"claim_field": self.case["claim_field"], "creative": picked["creative"], "terms": picked["terms"]}
        raise ToolError(f"forbidden tool: {name}")
