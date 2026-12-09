"""Build reviewable WorkBuddy snapshots from two daily Xiaohongshu exports."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse, urlunparse
from zoneinfo import ZoneInfo

import yaml

from medicalrsi.marketing.contracts import ContractError, canonical_bytes, digest, file_sha, read_json
from medicalrsi.marketing.dataset import normalize


CHANNELS = ("account", "search")
SOURCE_KINDS = {"synthetic", "authorized_snapshot"}


def load_profile(path: str | Path) -> dict[str, Any]:
    """Read the fixed WorkBuddy collection scope without accepting credentials."""
    try:
        profile = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ContractError(f"invalid daily profile: {exc}") from exc
    required = {
        "schema_version", "product_id", "product_aliases", "official_account_id", "search_keyword",
        "account_query_id", "search_query_id", "timezone", "window_days", "topic_id", "topic_terms",
    }
    if not isinstance(profile, dict) or set(profile) != required or profile["schema_version"] != 1:
        raise ContractError("invalid daily profile fields")
    if profile["product_id"] != "workbuddy" or profile["search_keyword"] != "WorkBuddy":
        raise ContractError("this daily profile must target WorkBuddy and its exact search keyword")
    if not re.fullmatch(r"[0-9a-f]{24}", str(profile["official_account_id"])):
        raise ContractError("official_account_id must be a Xiaohongshu profile ID")
    for key in ("product_aliases", "topic_terms"):
        values = profile[key]
        if not isinstance(values, list) or not values or any(not isinstance(value, str) or not value.strip() for value in values) or len({normalize(value) for value in values}) != len(values):
            raise ContractError(f"{key} must contain unique nonempty strings")
    if "WorkBuddy" not in profile["product_aliases"]:
        raise ContractError("product_aliases must contain WorkBuddy")
    if not isinstance(profile["window_days"], int) or isinstance(profile["window_days"], bool) or not 1 <= profile["window_days"] <= 30:
        raise ContractError("window_days must be 1-30")
    for key in ("account_query_id", "search_query_id", "topic_id"):
        if not isinstance(profile[key], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", profile[key]):
            raise ContractError(f"invalid {key}")
    try:
        ZoneInfo(profile["timezone"])
    except (KeyError, ValueError) as exc:
        raise ContractError("invalid daily timezone") from exc
    return profile


def _report_date(value: str) -> date:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ContractError("--as-of must be a local YYYY-MM-DD date")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ContractError("invalid --as-of date") from exc


def _utc(value: Any) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ContractError("timestamps must be UTC ISO 8601 strings ending in Z")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise ContractError(f"invalid timestamp: {value}") from exc
    return parsed.astimezone(timezone.utc)


def _stamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _lines(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(canonical_bytes(row) for row in rows)


def _validated_note(row: Any, collected: datetime, channel: str) -> dict[str, Any]:
    required = {"note_id", "published_at_utc", "text", "is_official"}
    allowed = required | {"source_url", "engagement"}
    if not isinstance(row, dict) or not required.issubset(row) or not set(row).issubset(allowed):
        raise ContractError("daily note has missing or unsupported fields")
    if not isinstance(row["note_id"], str) or not 1 <= len(row["note_id"]) <= 256 or not isinstance(row["text"], str) or not 1 <= len(row["text"]) <= 10000:
        raise ContractError("daily note needs a stable ID and nonempty bounded text")
    if _utc(row["published_at_utc"]) > collected:
        raise ContractError(f"note {row['note_id']} was published after collection")
    if type(row["is_official"]) is not bool or channel == "account" and not row["is_official"]:
        raise ContractError("account notes must be official; search notes need an is_official boolean")
    url = row.get("source_url")
    if url is not None:
        try:
            parsed = urlparse(url) if isinstance(url, str) else None
            valid = parsed is not None and parsed.scheme == "https" and parsed.hostname in {"xiaohongshu.com", "www.xiaohongshu.com", "xhslink.com"} and not parsed.username and not parsed.password and parsed.port is None and parsed.path.startswith("/")
        except ValueError:
            valid = False
        if not valid:
            raise ContractError("source_url must be a Xiaohongshu HTTPS link or null")
        # Tracking and session query parameters, including xsec_token, must not enter a report.
        url = urlunparse(("https", parsed.hostname, quote(parsed.path, safe="/%-._~"), "", "", ""))
    engagement = row.get("engagement")
    if engagement is not None:
        if not isinstance(engagement, dict) or set(engagement) != {"likes", "comments", "collects"} or any(value is not None and (type(value) is not int or value < 0) for value in engagement.values()):
            raise ContractError("engagement must contain nonnegative likes, comments and collects or nulls")
    return {
        "note_id": row["note_id"], "published_at_utc": row["published_at_utc"], "text": row["text"],
        "is_official": row["is_official"], "source_url": url, "engagement": engagement,
    }


def _read_day(root: Path, channel: str, day: date, profile: dict[str, Any], zone: ZoneInfo) -> tuple[str, list[dict[str, Any]], dict[str, Any], str | None, datetime | None]:
    folder = root / channel
    stem = day.isoformat()
    meta_path, rows_path = folder / f"{stem}.meta.json", folder / f"{stem}.jsonl"
    if not meta_path.exists() and not rows_path.exists():
        return "missing", [], {"channel": channel, "date": stem, "status": "missing", "meta_sha256": None, "rows_sha256": None}, None, None
    if not meta_path.is_file():
        raise ContractError(f"daily data has no metadata: {channel}/{stem}")
    meta = read_json(meta_path)
    keys = {"schema_version", "date", "channel", "query_id", "status", "source_kind", "collected_at_utc", "rows"}
    expected_query = profile[f"{channel}_query_id"]
    if not isinstance(meta, dict) or set(meta) != keys or meta["schema_version"] != 1 or meta["date"] != stem or meta["channel"] != channel or meta["query_id"] != expected_query or meta["status"] not in {"complete", "partial", "missing"} or meta["source_kind"] not in SOURCE_KINDS or type(meta["rows"]) is not int or meta["rows"] < 0:
        raise ContractError(f"invalid collection metadata: {channel}/{stem}")
    if meta["status"] == "missing":
        if rows_path.exists() or meta["rows"] != 0 or meta["collected_at_utc"] is not None:
            raise ContractError("missing collection cannot contain rows")
        record = {"channel": channel, "date": stem, "status": "missing", "meta_sha256": file_sha(meta_path), "rows_sha256": None}
        return "missing", [], record, meta["source_kind"], None
    collected = _utc(meta["collected_at_utc"])
    if collected.astimezone(zone).date() != day:
        raise ContractError("collection timestamp must fall on its local collection date")
    if not rows_path.is_file():
        raise ContractError(f"daily data file missing: {channel}/{stem}")
    rows: list[dict[str, Any]] = []
    try:
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(_validated_note(json.loads(line), collected, channel))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"invalid daily JSONL: {channel}/{stem}: {exc}") from exc
    if len(rows) != meta["rows"] or len({row["note_id"] for row in rows}) != len(rows):
        raise ContractError(f"daily row count or note ID mismatch: {channel}/{stem}")
    record = {"channel": channel, "date": stem, "status": meta["status"], "meta_sha256": file_sha(meta_path), "rows_sha256": file_sha(rows_path)}
    return meta["status"], rows, record, meta["source_kind"], collected


def _coverage(statuses: list[str]) -> str:
    if "missing" in statuses:
        return "missing"
    return "partial" if "partial" in statuses else "complete"


def ingest_day(
    profile_path: str | Path,
    daily_dir: str | Path,
    collection_date: str,
    account_path: str | Path | None,
    search_path: str | Path | None,
    *,
    account_status: str = "complete",
    search_status: str = "complete",
    collected_at_utc: str | None = None,
) -> dict[str, Any]:
    """Validate two crawler exports and freeze a dated, immutable local archive."""
    profile = load_profile(profile_path)
    day = _report_date(collection_date)
    collected = _utc(collected_at_utc) if collected_at_utc else datetime.now(timezone.utc)
    if collected.astimezone(ZoneInfo(profile["timezone"])).date() != day:
        raise ContractError("collection timestamp must fall on --date in the profile timezone")
    if account_path is None and search_path is None:
        raise ContractError("provide at least one of --account or --search; omitted sources are marked missing")
    inputs = {"account": account_path, "search": search_path}
    statuses = {"account": account_status, "search": search_status}
    prepared: dict[Path, bytes] = {}
    counts: dict[str, int] = {}
    root = Path(daily_dir)
    for channel in CHANNELS:
        source = inputs[channel]
        status = statuses[channel] if source is not None else "missing"
        if source is not None and status not in {"complete", "partial"}:
            raise ContractError(f"invalid {channel} status")
        rows: list[dict[str, Any]] = []
        if source is not None:
            try:
                for number, line in enumerate(Path(source).read_text(encoding="utf-8").splitlines(), 1):
                    if line.strip():
                        rows.append(_validated_note(json.loads(line), collected, channel))
            except (OSError, json.JSONDecodeError) as exc:
                raise ContractError(f"invalid {channel} JSONL: {exc}") from exc
            if len({row["note_id"] for row in rows}) != len(rows):
                raise ContractError(f"duplicate note ID in {channel} export")
        counts[channel] = len(rows)
        meta = {
            "schema_version": 1, "date": collection_date, "channel": channel,
            "query_id": profile[f"{channel}_query_id"], "status": status,
            "source_kind": "authorized_snapshot",
            "collected_at_utc": _stamp(collected) if source is not None else None,
            "rows": len(rows),
        }
        folder = root / channel
        prepared[folder / f"{collection_date}.meta.json"] = canonical_bytes(meta)
        if source is not None:
            prepared[folder / f"{collection_date}.jsonl"] = _lines(rows)
    for path, content in prepared.items():
        if path.exists() and (not path.is_file() or path.read_bytes() != content):
            raise ContractError(f"daily archive already contains different data: {path}")
    for path, content in prepared.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(content)
    return {"daily_dir": str(root.resolve()), "collection_date": collection_date, "account_rows": counts["account"], "search_rows": counts["search"], "account_status": statuses["account"] if account_path else "missing", "search_status": statuses["search"] if search_path else "missing"}


def build_snapshot(profile_path: str | Path, daily_dir: str | Path, as_of: str, out: str | Path) -> dict[str, Any]:
    """Freeze two seven-day windows; keep official posts out of customer VOC counts."""
    profile = load_profile(profile_path)
    report_date = _report_date(as_of)
    zone = ZoneInfo(profile["timezone"])
    days = [report_date - timedelta(days=offset) for offset in range(profile["window_days"] * 2, 0, -1)]
    root = Path(daily_dir)
    channel_rows: dict[str, dict[str, dict[str, Any]]] = {channel: {} for channel in CHANNELS}
    observations: dict[str, int] = {channel: 0 for channel in CHANNELS}
    statuses: dict[str, list[str]] = {channel: [] for channel in CHANNELS}
    provenance: list[dict[str, Any]] = []
    kinds: set[str] = set()
    collected_times: list[datetime] = []
    for channel in CHANNELS:
        for day in days:
            status, rows, record, source_kind, collected = _read_day(root, channel, day, profile, zone)
            statuses[channel].append(status)
            provenance.append(record)
            if source_kind:
                kinds.add(source_kind)
            if collected:
                collected_times.append(collected)
            for row in rows:
                observations[channel] += 1
                previous = channel_rows[channel].setdefault(row["note_id"], row)
                if previous["published_at_utc"] != row["published_at_utc"] or previous["is_official"] != row["is_official"]:
                    raise ContractError(f"inconsistent repeated note: {row['note_id']}")
    if len(kinds) != 1:
        raise ContractError("daily exports need one consistent source_kind and at least one collection")
    source_kind = next(iter(kinds))
    group_id = f"WB-XHS-{report_date:%Y%m%d}"
    window_days = profile["window_days"]
    ref_start = datetime.combine(report_date - timedelta(days=2 * window_days), time.min, tzinfo=zone)
    cur_start = datetime.combine(report_date - timedelta(days=window_days), time.min, tzinfo=zone)
    end = datetime.combine(report_date, time.min, tzinfo=zone)
    def within_window(row: dict[str, Any]) -> bool:
        return ref_start <= _utc(row["published_at_utc"]).astimezone(zone) < end
    account_all = list(channel_rows["account"].values())
    search_all = [row for row in channel_rows["search"].values() if within_window(row)]
    account_ids = set(channel_rows["account"])
    search_posts = [row for row in search_all if not row["is_official"] and row["note_id"] not in account_ids]
    excluded_official = len(search_all) - len(search_posts)
    windows = {"reference": {"start": _stamp(ref_start), "end": _stamp(cur_start)}, "current": {"start": _stamp(cur_start), "end": _stamp(end)}}
    status_windows = {channel: {"reference": _coverage(values[:window_days]), "current": _coverage(values[window_days:])} for channel, values in statuses.items()}
    official_rows = [{"post_id": row["note_id"], "posted_at_utc": row["published_at_utc"], "text": row["text"], "source_url": row["source_url"], "engagement": row["engagement"]} for row in account_all if within_window(row)]
    posts = [{"post_id": row["note_id"], "group_id": group_id, "platform": "xiaohongshu", "thread_id": row["note_id"], "posted_at_utc": row["published_at_utc"], "text": row["text"], "repost_of": None, "version_text": None, "source_url": row["source_url"]} for row in search_posts]
    catalog = {"products": [{"product_id": profile["product_id"], "aliases": profile["product_aliases"]}], "topics": [{"topic_id": profile["topic_id"], "terms": profile["topic_terms"]}], "versions": [], "alias_conflicts": []}
    group = {"group_id": group_id, "campaign_id": group_id, "snapshot_id": f"{group_id}-{digest(provenance)[:12]}", "source_channel": "search", "coverage": [
        {"platform": "xiaohongshu", "window": window, "start": bounds["start"], "end": bounds["end"], "status": status_windows["search"][window]}
        for window, bounds in windows.items()
    ]}
    case = {"case_id": f"{group_id}-{profile['topic_id']}-trend", "group_id": group_id, "task_type": "trend", "product_id": profile["product_id"], "topic_id": profile["topic_id"], "allowed_platforms": ["xiaohongshu"], "as_of_utc": _stamp(end), "timezone": profile["timezone"], "windows": windows, "question": f"WorkBuddy 小红书搜索结果中，前后各 {window_days} 天的使用问题占比如何变化？"}
    summary = {
        "schema_version": 1, "product_id": profile["product_id"], "official_account_id": profile["official_account_id"],
        "search_keyword": profile["search_keyword"], "as_of_local_date": as_of, "window_days": window_days,
        "coverage": status_windows, "official_posts": {"reference": sum(ref_start <= _utc(row["posted_at_utc"]).astimezone(zone) < cur_start for row in official_rows), "current": sum(cur_start <= _utc(row["posted_at_utc"]).astimezone(zone) < end for row in official_rows)},
        "search_observations": observations["search"], "account_observations": observations["account"],
        "search_rows": len(search_all), "search_official_excluded": excluded_official,
        "search_customer_rows": len(search_posts), "search_product_matched": sum(any(normalize(alias) in normalize(row["text"]) for alias in profile["product_aliases"]) for row in search_posts),
        "source_kind": source_kind, "review_required": True,
    }
    contents = {
        "catalog.json": canonical_bytes(catalog), "groups.jsonl": _lines([group]), "posts.jsonl": _lines(posts),
        "claims.jsonl": b"", "cases.jsonl": _lines([case]), "official_posts.jsonl": _lines(official_rows),
        "snapshot_summary.json": canonical_bytes(summary),
    }
    manifest = {"schema_version": 1, "dataset_id": f"workbuddy-xhs-{report_date:%Y%m%d}-{digest(provenance)[:12]}", "source_kind": source_kind, "created_at_utc": _stamp(max(collected_times) if collected_times else end), "collection_provenance": provenance, "files": [
        {"path": name, "sha256": hashlib.sha256(content).hexdigest(), "rows": content.count(b"\n") if name.endswith(".jsonl") else 1}
        for name, content in sorted(contents.items())
    ]}
    contents["dataset.json"] = canonical_bytes(manifest)
    destination = Path(out)
    if destination.exists():
        if not destination.is_dir() or any(not (destination / name).is_file() or (destination / name).read_bytes() != content for name, content in contents.items()):
            raise ContractError("snapshot destination exists with different or incomplete data; choose a new directory")
        return summary
    destination.mkdir(parents=True)
    for name, content in contents.items():
        (destination / name).write_bytes(content)
    return summary


def generate_sample(profile_path: str | Path, daily_dir: str | Path, as_of: str) -> dict[str, Any]:
    """Write two daily feeds with repeated older notes, never replacing real exports."""
    profile = load_profile(profile_path)
    report_date = _report_date(as_of)
    zone = ZoneInfo(profile["timezone"])
    root = Path(daily_dir)
    created = 0
    issue_examples = (
        "打开工作区后偶尔闪退，刚写的待办草稿没有保存；我在桌面端遇到两次。",
        "登录时报错，输入验证码后又回到登录页；换了浏览器才暂时恢复。",
        "切换项目时有点卡顿，任务列表要等几秒才出现；希望能看到加载进度。",
        "整理会议纪要时页面崩溃，重新打开后找不到刚写的摘要。",
        "手机上打不开同事发来的共享链接，点击后会跳回首页。",
        "创建任务后页面报错，不过刷新后任务已经出现，我不确定是否重复提交。",
        "消息提醒点开后明显卡顿，连续查看多个任务时更容易碰到。",
    )
    experience_examples = (
        "我把每周待办放在一个看板，回顾会议行动项方便了一些。",
        "客户沟通记录和待办放到同一个工作区，交接时少翻几处聊天记录。",
        "搜索上周的会议纪要比较方便，不过我还在摸索怎样用标签整理。",
        "团队试着分配任务，负责人和截止日期可以在列表里一起看。",
        "临时记下的想法可以在周末整理进项目清单，适合我的工作习惯。",
        "先从个人待办开始用，等团队熟悉流程后再尝试共享清单。",
        "例会前扫一眼未完成事项，能更快决定今天先跟进什么。",
    )
    sharing_examples = (
        "把会议纪要里的待办整理成清单，给每项写上负责人和日期。",
        "按项目分组放文档，小范围协作时比较容易找到资料。",
        "每天看一次任务面板，能早点发现还没推进的事项。",
        "用标签区分客户需求和内部事项，回头检索会清楚些。",
        "把例会讨论结果记在同一页面，减少在不同文档之间复制。",
        "周会前用共享清单收集每个人的进度，再统一讨论。",
        "把常用流程写成模板，下次可以从已有清单开始。",
    )

    def search_text(day: date, kind: str) -> str:
        index = day.toordinal() % 7
        if kind == "issue":
            detail = issue_examples[index]
            return f"WorkBuddy 使用问题：{detail}（合成示例，{day.isoformat()}）"
        if kind == "experience":
            detail = experience_examples[index]
            return f"WorkBuddy 使用体验：{detail}（合成示例，{day.isoformat()}）"
        detail = sharing_examples[index]
        return f"WorkBuddy 功能分享：{detail}（合成示例，{day.isoformat()}）"

    for offset in range(profile["window_days"] * 2, 0, -1):
        day = report_date - timedelta(days=offset)
        noon = datetime.combine(day, time(12), tzinfo=zone)
        official_id = f"SYN-WB-A-{day:%Y%m%d}"
        samples = {
            "account": [{"note_id": official_id, "published_at_utc": _stamp(noon), "text": f"WorkBuddy 官方功能说明 {day.isoformat()}", "source_url": None, "is_official": True, "engagement": {"likes": 10, "comments": 2, "collects": 1}}],
            "search": [
                {"note_id": f"SYN-WB-S-{day:%Y%m%d}-0", "published_at_utc": _stamp(noon + timedelta(hours=1)), "text": search_text(day, "issue" if offset % 2 else "experience"), "source_url": None, "is_official": False},
                {"note_id": f"SYN-WB-S-{day:%Y%m%d}-1", "published_at_utc": _stamp(noon + timedelta(hours=2)), "text": search_text(day, "sharing"), "source_url": None, "is_official": False},
                {"note_id": official_id, "published_at_utc": _stamp(noon), "text": f"WorkBuddy 官方功能说明 {day.isoformat()}", "source_url": None, "is_official": True},
            ],
        }
        if offset < profile["window_days"] * 2:
            yesterday = day - timedelta(days=1)
            previous_noon = datetime.combine(yesterday, time(12), tzinfo=zone)
            samples["account"].append({"note_id": f"SYN-WB-A-{yesterday:%Y%m%d}", "published_at_utc": _stamp(previous_noon), "text": f"WorkBuddy 官方功能说明 {yesterday.isoformat()}", "source_url": None, "is_official": True, "engagement": {"likes": 10, "comments": 2, "collects": 1}})
            samples["search"].append({"note_id": f"SYN-WB-S-{yesterday:%Y%m%d}-1", "published_at_utc": _stamp(previous_noon + timedelta(hours=2)), "text": search_text(yesterday, "sharing"), "source_url": None, "is_official": False})
        for channel in CHANNELS:
            meta = {"schema_version": 1, "date": day.isoformat(), "channel": channel, "query_id": profile[f"{channel}_query_id"], "status": "complete", "source_kind": "synthetic", "collected_at_utc": _stamp(datetime.combine(day, time(23, 30), tzinfo=zone)), "rows": len(samples[channel])}
            files = {f"{day}.meta.json": canonical_bytes(meta), f"{day}.jsonl": _lines(samples[channel])}
            folder = root / channel
            folder.mkdir(parents=True, exist_ok=True)
            for name, content in files.items():
                path = folder / name
                if path.exists():
                    if path.read_bytes() != content:
                        raise ContractError(f"sample would overwrite changed data: {path}")
                else:
                    path.write_bytes(content)
                    created += 1
    return {"daily_dir": str(root.resolve()), "as_of_local_date": as_of, "days": profile["window_days"] * 2, "files_created": created, "source_kind": "synthetic"}


def _markdown(value: str, limit: int = 240) -> str:
    text = re.sub(r"\s+", " ", value).strip()[:limit]
    return "".join("\\" + char if char in "\\`*_{}[]<>|" else char for char in text)


def _percent(basis_points: int | None) -> str:
    return "无法计算" if basis_points is None else f"{basis_points / 100:.2f}%"


def _coverage_label(status: str) -> str:
    return {"complete": "已完成", "partial": "部分完成", "missing": "缺失"}[status]


def render_report(snapshot_dir: str | Path, run_dir: str | Path, out: str | Path) -> dict[str, Any]:
    """Combine the official archive and one verified VOC result for human review."""
    from medicalrsi.marketing.analyze import verify_analysis

    snapshot = Path(snapshot_dir)
    run = Path(run_dir)
    summary = read_json(snapshot / "snapshot_summary.json")
    run_manifest = read_json(run / "manifest.json")
    verify_analysis(run, run_manifest["backend"])
    if run_manifest["bound"]["dataset_sha"] != file_sha(snapshot / "dataset.json"):
        raise ContractError("analysis run does not belong to this WorkBuddy snapshot")
    rows = [json.loads(line) for line in (run / "analysis_results.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != 1:
        raise ContractError("WorkBuddy daily report expects one search trend case")
    result = rows[0]
    official = [json.loads(line) for line in (snapshot / "official_posts.jsonl").read_text(encoding="utf-8").splitlines() if line]
    search = {row["post_id"]: row for row in (json.loads(line) for line in (snapshot / "posts.jsonl").read_text(encoding="utf-8").splitlines() if line)}
    lines = [
        f"# WorkBuddy 小红书日报 · {summary['as_of_local_date']}", "",
        f"> {'合成数据演示' if summary['source_kind'] == 'synthetic' else '真实数据待人工审核'}。统计范围是已采集的 WorkBuddy 账号笔记与关键词搜索结果，不代表小红书全站。", "",
        "## 采集状态", "",
        "| 来源 | 前 7 天 | 最近 7 天 |", "|---|---|---|",
        f"| 官方账号 | {_coverage_label(summary['coverage']['account']['reference'])} | {_coverage_label(summary['coverage']['account']['current'])} |",
        f"| 关键词搜索 | {_coverage_label(summary['coverage']['search']['reference'])} | {_coverage_label(summary['coverage']['search']['current'])} |", "",
        f"官方账号笔记：前期 **{summary['official_posts']['reference']}** 条，最近一期 **{summary['official_posts']['current']}** 条。", "",
        f"搜索采集记录：**{summary['search_observations']}** 条；去重且限于比较窗口后 **{summary['search_rows']}** 条；排除官方笔记 **{summary['search_official_excluded']}** 条；保留用户结果 **{summary['search_customer_rows']}** 条，其中正文明确提到 WorkBuddy 的有 **{summary['search_product_matched']}** 条。", "",
        "## 用户反馈趋势", "",
    ]
    answer = result["answer"]
    if result["status"] != "complete" or answer is None:
        lines += [f"模型执行状态：**{result['status']}**。本期没有可审核的模型结论，需排查后用新运行 ID 重试。", ""]
    else:
        findings = answer["findings"]
        if run_manifest["backend"] == "replay":
            lines += ["> 以下结论由工程回放生成，只用于检查流程，不是模型效果验证。", ""]
        for window, label in (("reference", "前 7 天"), ("current", "最近 7 天")):
            item = findings[window]
            counts = "缺少完整采集" if item["issue_posts"] is None else f"{item['issue_posts']}/{item['total_posts']}"
            lines.append(f"- {label}：使用问题 **{counts}**，占比 **{_percent(item['share_bp'])}**。")
        delta = findings["delta_bp"]
        direction = {"up": "上升", "down": "下降", "flat": "基本持平", "unknown": "无法判断"}.get(findings["direction"], findings["direction"])
        action = {"monitor": "持续观察", "check_version": "核查版本", "review_copy": "复核文案", "collect_more": "补充采集", "no_action": "暂不行动"}.get(answer["action"]["type"], answer["action"]["type"])
        rationale = "工程回放只验证流程，不能作为业务建议。" if run_manifest["backend"] == "replay" else _markdown(answer["action"]["rationale"])
        lines += [f"- 占比变化：**{'无法计算' if delta is None else f'{delta / 100:+.2f} 个百分点'}**；方向：**{direction}**。", "",
                  f"建议：**{action}**。{rationale}", "",
                  "### 依据", ""]
        if answer["evidence"]:
            for cited in answer["evidence"]:
                post = search.get(cited["id"])
                if post is None:
                    raise ContractError(f"report evidence missing from snapshot: {cited['id']}")
                display = f"[{_markdown(cited['id'])}]({post['source_url']})" if post.get("source_url") else _markdown(cited["id"])
                lines.append(f"- {cited['fact']}：{display} · {_markdown(post['text'], 160)}")
        else:
            lines.append("- 本期没有可引用的问题笔记。")
        lines.append("")
    lines += ["## 官方账号最近一期笔记", ""]
    current_start = datetime.fromisoformat(summary["as_of_local_date"]).date() - timedelta(days=summary["window_days"])
    recent = sorted((row for row in official if _utc(row["posted_at_utc"]).astimezone(ZoneInfo("Asia/Shanghai")).date() >= current_start), key=lambda row: row["posted_at_utc"], reverse=True)
    if recent:
        for row in recent[:10]:
            display = f"[{_markdown(row['post_id'])}]({row['source_url']})" if row.get("source_url") else _markdown(row["post_id"])
            lines.append(f"- {display} · {_markdown(row['text'], 120)}")
    else:
        lines.append("- 最近一期没有已采集的官方笔记。")
    lines += ["", "---", "本报告只用于人工复核。关键词筛选可能漏掉图片中的文字、别名、否定表达和未完整返回的搜索结果。", ""]
    text = "\n".join(lines)
    path = Path(out)
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ContractError("report destination exists with different content; choose a new file")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return {"report": str(path.resolve()), "analysis_status": result["status"], "review_required": True}
