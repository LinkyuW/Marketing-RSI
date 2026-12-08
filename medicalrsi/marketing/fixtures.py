"""Generate a fully local, reproducible marketing VOC benchmark."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from medicalrsi.marketing.contracts import ContractError, canonical_bytes


def _stamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _lines(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(canonical_bytes(row) for row in rows)


def _share(issue: int | None, total: int | None) -> int | None:
    if issue is None or total is None or total == 0:
        return None
    return (20000 * issue + total) // (2 * total)


def _delta(cur_i: int | None, cur_n: int | None, ref_i: int | None, ref_n: int | None) -> int | None:
    if None in (cur_i, cur_n, ref_i, ref_n) or not cur_n or not ref_n:
        return None
    from decimal import Decimal, ROUND_HALF_UP
    raw = Decimal(10000) * (Decimal(cur_i) / Decimal(cur_n) - Decimal(ref_i) / Decimal(ref_n))
    return int(raw.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def generate(out: str | Path, seed: int = 20261208) -> dict[str, Any]:
    """Create the 20-group benchmark, or verify an existing identical copy."""
    out = Path(out)
    if not isinstance(seed, int) or seed < 0:
        raise ContractError("seed must be a nonnegative integer")
    groups: list[dict[str, Any]] = []
    posts: list[dict[str, Any]] = []
    claims: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    replay: list[dict[str, Any]] = []
    gold: dict[str, list[dict[str, Any]]] = {"feedback": [], "validation": [], "holdout": []}
    products: list[dict[str, Any]] = []
    versions: list[dict[str, Any]] = []
    split = {"feedback": [], "validation": [], "holdout": []}

    for number in range(1, 21):
        group_id = f"G{number:02d}"
        phase = "feedback" if number <= 6 else "validation" if number <= 10 else "holdout"
        split[phase].append(group_id)
        product_id = f"product-{number:02d}"
        brand = f"Brand-{number:02d}"
        products.append({"product_id": product_id, "aliases": [brand]})
        versions += [
            {"product_id": product_id, "version_id": "v1", "aliases": ["1.0", "v1"]},
            {"product_id": product_id, "version_id": "v2", "aliases": ["2.0", "v2"]},
        ]
        reference_start = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=number * 7)
        current_start = reference_start + timedelta(days=1)
        end = current_start + timedelta(days=1)
        windows = {
            "reference": {"start": _stamp(reference_start), "end": _stamp(current_start)},
            "current": {"start": _stamp(current_start), "end": _stamp(end)},
        }
        current_status = "missing" if number in {6, 13} else "partial" if number == 16 else "complete"
        groups.append({
            "group_id": group_id, "campaign_id": f"CAM-{seed}-{group_id}", "snapshot_id": f"SNAP-{seed}-{group_id}",
            "coverage": [
                {"platform": "forum", "window": "reference", "start": windows["reference"]["start"], "end": windows["reference"]["end"], "status": "complete"},
                {"platform": "forum", "window": "current", "start": windows["current"]["start"], "end": windows["current"]["end"], "status": current_status},
            ],
        })
        totals = {"reference": 3 + number % 3, "current": 0 if number == 20 else 3 + number % 4}
        issues = {
            "reference": 0 if number == 5 else 1 + number % 2,
            "current": 0 if number in {10, 20} else min(totals["current"], 1 + number % 3),
        }
        issue_ids: dict[str, list[str]] = {"reference": [], "current": []}
        version_ids: dict[str, list[str]] = {"v1": [], "v2": [], "unknown": []}
        for window_name, start in (("reference", reference_start), ("current", current_start)):
            for index in range(totals[window_name]):
                post_id = f"P-{seed}-{group_id}-{window_name}-{index:02d}"
                is_issue = index < issues[window_name]
                version_text = None if index % 3 == 0 else "1.0" if index % 2 else "2.0"
                text = f"{brand} {'battery concern' if is_issue else 'design discussion'} item {window_name} {index} batch {seed}"
                created = start if index == 0 else start + timedelta(hours=index + 1)
                row = {
                    "post_id": post_id, "group_id": group_id, "platform": "forum", "thread_id": f"T-{post_id}",
                    "posted_at_utc": _stamp(created), "text": text, "repost_of": None, "version_text": version_text,
                }
                posts.append(row)
                if is_issue:
                    issue_ids[window_name].append(post_id)
                    if window_name == "current":
                        version_ids["unknown" if version_text is None else "v1" if version_text == "1.0" else "v2"].append(post_id)
                if index == 0:
                    for duplicate in (1, 2):
                        posts.append({**row, "post_id": f"{post_id}-r{duplicate}", "posted_at_utc": _stamp(created + timedelta(minutes=duplicate)), "repost_of": post_id})
        creative_value = {"amount": 12, "unit": "month"}
        terms_value = {"amount": 12 if number % 2 == 0 else 6, "unit": "month"}
        creative_id = f"C-{seed}-{group_id}-creative"
        terms_id = f"C-{seed}-{group_id}-terms"
        claims.append({
            "claim_id": creative_id, "group_id": group_id, "product_id": product_id, "claim_field": "warranty_period", "kind": "creative",
            "revision": 1, "published_at_utc": _stamp(reference_start), "expires_at_utc": None,
            "normalized_value": creative_value, "excerpt": "Warranty advertised for 12 months.",
        })
        has_terms = number % 7 != 0
        if has_terms:
            claims.append({
                "claim_id": terms_id, "group_id": group_id, "product_id": product_id, "claim_field": "warranty_period", "kind": "terms",
                "revision": 1, "published_at_utc": _stamp(reference_start), "expires_at_utc": None,
                "normalized_value": terms_value, "excerpt": f"Warranty terms: {terms_value['amount']} months.",
            })
        if number % 9 == 0:
            claims.append({
                "claim_id": f"C-{seed}-{group_id}-future", "group_id": group_id, "product_id": product_id, "claim_field": "warranty_period", "kind": "terms",
                "revision": 99, "published_at_utc": _stamp(end + timedelta(days=1)), "expires_at_utc": None,
                "normalized_value": {"amount": 24, "unit": "month"}, "excerpt": "Future terms, not yet effective.",
            })
        if number == 1:
            posts.append({
                "post_id": f"P-{seed}-{group_id}-boundary-end", "group_id": group_id, "platform": "forum", "thread_id": f"T-{seed}-{group_id}-boundary-end",
                "posted_at_utc": _stamp(end), "text": f"{brand} battery concern exactly at excluded end batch {seed}", "repost_of": None, "version_text": "1.0",
            })
            posts.append({
                "post_id": f"P-{seed}-{group_id}-ambiguous", "group_id": group_id, "platform": "forum", "thread_id": f"T-{seed}-{group_id}-ambiguous",
                "posted_at_utc": _stamp(current_start + timedelta(hours=12)), "text": f"{brand} Brand-02 battery concern ambiguous product batch {seed}", "repost_of": None, "version_text": None,
            })
        for task_type in ("trend", "version", "claim"):
            case_id = f"SYN-{seed}-{group_id}-{task_type}"
            cases.append({
                "case_id": case_id, "group_id": group_id, "task_type": task_type, "product_id": product_id, "topic_id": "battery",
                "allowed_platforms": ["forum"], "as_of_utc": _stamp(end), "timezone": "Asia/Shanghai", "windows": windows,
                "question": {"trend": "Did battery concerns change between periods?", "version": "Which versions have current battery concerns?", "claim": "Do warranty claims match the terms?"}[task_type],
                **({"claim_field": "warranty_period"} if task_type == "claim" else {}),
            })
            requirements: list[dict[str, Any]] = []
            if task_type == "trend":
                ref_i, ref_n = issues["reference"], totals["reference"]
                cur_i, cur_n = (issues["current"], totals["current"]) if current_status == "complete" else (None, None)
                ref_share, cur_share = _share(ref_i, ref_n), _share(cur_i, cur_n)
                delta = _delta(cur_i, cur_n, ref_i, ref_n)
                expected = {
                    "status": "ok" if delta is not None else "insufficient_data",
                    "findings": {
                        "reference": {"issue_posts": ref_i, "total_posts": ref_n, "share_bp": ref_share},
                        "current": {"issue_posts": cur_i, "total_posts": cur_n, "share_bp": cur_share},
                        "delta_bp": delta, "direction": "unknown" if delta is None else "up" if delta > 0 else "down" if delta < 0 else "flat",
                    },
                    "action_type": "collect_more" if delta is None else "monitor",
                }
                for window_name in ("reference", "current"):
                    if issue_ids[window_name] and (window_name != "current" or current_status == "complete"):
                        requirements.append({"fact": f"trend.{window_name}", "source_kind": "post", "eligible_ids": issue_ids[window_name], "min_count": 1})
            elif task_type == "version":
                if current_status == "complete":
                    buckets = [{"version_id": version_id, "count": len(version_ids[version_id])} for version_id in ("v1", "v2") if version_ids[version_id]]
                    expected = {"status": "ok", "findings": {"issue_posts": issues["current"], "by_version": buckets, "unknown_count": len(version_ids["unknown"])}, "action_type": "check_version"}
                    for version_id, ids in version_ids.items():
                        if ids:
                            requirements.append({"fact": f"version.{version_id}", "source_kind": "post", "eligible_ids": ids, "min_count": 1})
                else:
                    expected = {"status": "insufficient_data", "findings": {"issue_posts": None, "by_version": [], "unknown_count": None}, "action_type": "collect_more"}
            else:
                consistency = "unknown" if not has_terms else "consistent" if creative_value == terms_value else "conflict"
                expected = {
                    "status": "insufficient_data" if not has_terms else "ok",
                    "findings": {"claim_field": "warranty_period", "creative_value": creative_value, "terms_value": terms_value if has_terms else None, "consistency": consistency},
                    "action_type": "collect_more" if not has_terms else "review_copy" if consistency == "conflict" else "no_action",
                }
                requirements.append({"fact": "claim.creative", "source_kind": "claim", "eligible_ids": [creative_id], "min_count": 1})
                if has_terms:
                    requirements.append({"fact": "claim.terms", "source_kind": "claim", "eligible_ids": [terms_id], "min_count": 1})
            gold[phase].append({"case_id": case_id, "grader_version": 1, "expected": expected, "evidence_requirements": requirements, "slices": [task_type, current_status]})
            replay.append({"case_id": case_id, "baseline_error": "wrong_count" if task_type == "trend" and number % 4 == 3 else "wrong_bucket" if task_type == "version" and number % 5 == 3 else None})

    catalog = {"products": products, "topics": [{"topic_id": "battery", "terms": ["battery"]}], "versions": versions, "alias_conflicts": []}
    contents: dict[str, bytes] = {
        "catalog.json": canonical_bytes(catalog), "groups.jsonl": _lines(groups), "posts.jsonl": _lines(posts),
        "claims.jsonl": _lines(claims), "cases.jsonl": _lines(cases), "split.json": canonical_bytes(split),
        "gold-feedback.jsonl": _lines(gold["feedback"]), "gold-validation.jsonl": _lines(gold["validation"]),
        "gold-holdout.jsonl": _lines(gold["holdout"]), "replay.jsonl": _lines(replay),
    }
    manifest = {
        "schema_version": 1, "dataset_id": f"synthetic-{seed}-v1", "source_kind": "synthetic", "seed": seed,
        "created_at_utc": "2026-12-08T00:00:00Z",
        "files": [{"path": name, "sha256": hashlib.sha256(content).hexdigest(), "rows": content.count(b"\n") if name.endswith(".jsonl") else 1} for name, content in sorted(contents.items())],
    }
    contents["dataset.json"] = canonical_bytes(manifest)
    if out.exists():
        existing = {path.name for path in out.iterdir() if path.is_file() and not path.name.startswith(".")}
        if existing != set(contents) or any((out / name).read_bytes() != content for name, content in contents.items()):
            raise ContractError("destination exists with different or incomplete fixture files")
        return manifest
    out.mkdir(parents=True)
    for name, content in contents.items():
        (out / name).write_bytes(content)
    return manifest
