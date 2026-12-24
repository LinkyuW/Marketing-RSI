#!/usr/bin/env python3
"""Standalone local helper for converting, sanitizing, and validating Legion Y9000P Xiaohongshu exports.

Python 3.10+ stdlib only for `convert` and `validate` modes.
Optional `scaffold-playwright` writes a local Playwright collector script for your own logged-in browser.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse, urlunparse

DEFAULT_PRODUCT_ID = "lenovo_legion_y9000p_2026"
DEFAULT_DATE_FROM = "2026-10-01"
DEFAULT_DATE_TO = "2026-12-31"

LOW_VALUE_PATTERNS = (
    re.compile(r"^[哈呵嘿嘻呜啊哦嗯]+[!！~。\s]*$"),
    re.compile(r"^(?:蹲|蹲一个|mark|马克|已收藏|收藏了|赞|顶|沙发|打卡|互关|抽我)[!！~。\s]*$", re.IGNORECASE),
)

VOC_ALLOWED_FIELDS = {
    "item_id",
    "product_id",
    "channel",
    "note_id",
    "text",
    "likes",
    "published_at_utc",
    "source_url",
}

NOTE_ALLOWED_FIELDS = {
    "note_id",
    "product_id",
    "label",
    "title",
    "content",
    "tags",
    "likes",
    "collects",
    "comments",
    "human_diagnosis",
}


def sanitize_xhs_url(url: str | None, fallback_note_id: str | None = None) -> str | None:
    """Strip xsec_token and tracking query parameters from Xiaohongshu links."""
    raw = (url or "").strip()
    if not raw and fallback_note_id:
        clean_id = re.sub(r"[^A-Za-z0-9_-]", "", str(fallback_note_id))
        return f"https://www.xiaohongshu.com/explore/{clean_id}" if clean_id else None
    if not raw:
        return None
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    host = parsed.hostname.lower()
    if host not in {"xiaohongshu.com", "www.xiaohongshu.com", "xhslink.com"}:
        return None
    return urlunparse(("https", host, quote(parsed.path or "/", safe="/%-._~"), "", "", ""))


def parse_timestamp_utc(raw: Any) -> datetime | None:
    """Parse ISO string, Unix timestamp (s/ms), or common CN/XHS date strings into UTC datetime."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)):
        ts = float(raw)
        if ts > 1e12:
            ts /= 1000.0
        try:
            return datetime.fromtimestamp(ts, tz=UTC)
        except (OverflowError, OSError, ValueError):
            return None

    s = str(raw).strip()
    if not s:
        return None
    if s.isdigit():
        return parse_timestamp_utc(int(s))

    m_short = re.fullmatch(r"(\d{1,2})-(\d{1,2})", s)
    if m_short:
        month, day = int(m_short.group(1)), int(m_short.group(2))
        try:
            return datetime(2026, month, day, 12, 0, 0, tzinfo=UTC)
        except ValueError:
            return None

    iso_try = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso_try)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone(timedelta(hours=8)))
        return dt.astimezone(UTC)
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.replace(tzinfo=timezone(timedelta(hours=8))).astimezone(UTC)
        except ValueError:
            continue
    return None


def _parse_bound(date_str: str, *, end_of_day: bool) -> datetime:
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    if end_of_day:
        dt = dt.replace(hour=23, minute=59, second=59)
    return dt.replace(tzinfo=UTC)


def is_noise_text(text: str) -> bool:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) < 5:
        return True
    return any(pat.match(clean) for pat in LOW_VALUE_PATTERNS)


def parse_int_metric(val: Any) -> int:
    if val is None or val == "":
        return 0
    if isinstance(val, (int, float)):
        return max(0, int(val))
    s = str(val).strip().lower().replace(",", "")
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*[w万]", s)
    if m:
        return max(0, int(float(m.group(1)) * 10000))
    m_k = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*k", s)
    if m_k:
        return max(0, int(float(m_k.group(1)) * 1000))
    digits = re.sub(r"[^\d]", "", s)
    return max(0, int(digits)) if digits else 0


def read_raw_rows(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8-sig").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".csv":
        return [dict(row) for row in csv.DictReader(raw.splitlines())]
    if raw.startswith("["):
        data = json.loads(raw)
        return [dict(r) for r in data] if isinstance(data, list) else []
    if raw.startswith("{"):
        lines = [line for line in raw.splitlines() if line.strip()]
        if len(lines) == 1:
            obj = json.loads(lines[0])
            if isinstance(obj, dict):
                for key in ("items", "data", "notes", "comments", "rows"):
                    if isinstance(obj.get(key), list):
                        return [dict(r) for r in obj[key]]
                return [obj]
        return [json.loads(line) for line in lines]
    raise ValueError(f"Unsupported input format: {path}")


def normalize_voc_row(
    row: dict[str, Any],
    idx: int,
    *,
    product_id: str,
    start_dt: datetime | None,
    end_dt: datetime | None,
) -> tuple[dict[str, Any] | None, str | None]:
    text = str(row.get("text") or row.get("content") or row.get("comment") or row.get("desc") or "").strip()
    title = str(row.get("title") or "").strip()
    if title and title not in text:
        text = f"【{title}】{text}" if text else title
    if not text or is_noise_text(text):
        return None, "noise"

    raw_ts = (
        row.get("published_at_utc")
        or row.get("create_time")
        or row.get("time")
        or row.get("publish_time")
        or row.get("created_at")
    )
    dt = parse_timestamp_utc(raw_ts)
    if start_dt is not None and end_dt is not None and (dt is None or not (start_dt <= dt <= end_dt)):
        return None, "out_of_date_window"
    published_at = (dt or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")

    raw_channel = str(row.get("channel") or row.get("source_type") or "").strip().lower()
    if raw_channel in {"account_comment", "official_comment", "comment"}:
        channel = "account_comment"
    elif raw_channel in {"search_note", "search", "note", "post"}:
        channel = "search_note"
    else:
        channel = "account_comment" if row.get("comment_id") or row.get("parent_comment_id") else "search_note"

    note_id = str(row.get("note_id") or row.get("id") or f"Y9P-NOTE-{idx:04d}").strip()[:120]
    item_id = str(row.get("item_id") or row.get("comment_id") or f"Y9P-VOC-{idx:04d}").strip()
    likes = parse_int_metric(row.get("likes") or row.get("liked_count") or row.get("like_count"))
    src_url = sanitize_xhs_url(row.get("source_url") or row.get("note_url") or row.get("url"), fallback_note_id=note_id)

    return {
        "item_id": item_id,
        "product_id": product_id,
        "channel": channel,
        "note_id": note_id,
        "text": text[:4000],
        "likes": likes,
        "published_at_utc": published_at,
        "source_url": src_url,
    }, None


def normalize_note_row(row: dict[str, Any], idx: int, *, product_id: str) -> dict[str, Any] | None:
    label = str(row.get("label") or "").strip().lower()
    if label not in {"hit", "flop"}:
        return None
    title = str(row.get("title") or "").strip()[:200]
    content = str(row.get("content") or row.get("desc") or row.get("text") or "").strip()[:6000]
    if not title or not content:
        return None
    raw_tags = row.get("tags") or []
    if isinstance(raw_tags, str):
        tags = [t.strip().lstrip("#") for t in re.split(r"[,，\s]+", raw_tags) if t.strip()]
    elif isinstance(raw_tags, list):
        tags = [str(t).strip().lstrip("#") for t in raw_tags if str(t).strip()]
    else:
        tags = []

    return {
        "note_id": str(row.get("note_id") or row.get("id") or f"Y9P-REF-{idx:04d}").strip()[:120],
        "product_id": product_id,
        "label": label,
        "title": title,
        "content": content,
        "tags": tags[:15],
        "likes": parse_int_metric(row.get("likes") or row.get("liked_count")),
        "collects": parse_int_metric(row.get("collects") or row.get("collected_count")),
        "comments": parse_int_metric(row.get("comments") or row.get("comment_count")),
        "human_diagnosis": str(row.get("human_diagnosis") or "").strip()[:500],
    }


def cmd_convert(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_raw_rows(in_path)

    start_dt = None if args.no_date_filter else _parse_bound(args.date_from, end_of_day=False)
    end_dt = None if args.no_date_filter else _parse_bound(args.date_to, end_of_day=True)

    seen_hashes: set[str] = set()
    voc_items: list[dict[str, Any]] = []
    note_items: list[dict[str, Any]] = []
    dropped = {"noise": 0, "out_of_date_window": 0, "duplicate": 0}

    for idx, row in enumerate(rows, start=1):
        if str(row.get("label") or "").strip().lower() in {"hit", "flop"}:
            note = normalize_note_row(row, idx, product_id=args.product_id)
            if note is not None:
                note_items.append(note)
            if not args.also_voc_from_labeled_notes:
                continue

        voc, reason = normalize_voc_row(
            row,
            idx,
            product_id=args.product_id,
            start_dt=start_dt,
            end_dt=end_dt,
        )
        if voc is None:
            if reason:
                dropped[reason] = dropped.get(reason, 0) + 1
            continue
        h = hashlib.sha256(re.sub(r"\s+", " ", voc["text"].lower()).encode("utf-8")).hexdigest()
        if h in seen_hashes:
            dropped["duplicate"] += 1
            continue
        seen_hashes.add(h)
        voc_items.append(voc)

    voc_path = out_dir / "y9000p_xhs_voc.jsonl"
    voc_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in voc_items) + ("\n" if voc_items else ""),
        encoding="utf-8",
    )
    notes_path = out_dir / "y9000p_xhs_hit_flop_notes.jsonl"
    notes_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in note_items) + ("\n" if note_items else ""),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "input_rows": len(rows),
                "voc_written": len(voc_items),
                "hit_flop_notes_written": len(note_items),
                "dropped": dropped,
                "voc_path": str(voc_path),
                "notes_path": str(notes_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    errors: list[str] = []
    voc_stats = {"total": 0, "account_comment": 0, "search_note": 0, "has_query_param": 0}
    note_stats = {"total": 0, "hit": 0, "flop": 0}

    if args.voc:
        voc_path = Path(args.voc)
        for line_no, line in enumerate(voc_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            voc_stats["total"] += 1
            obj = json.loads(line)
            extra = set(obj) - VOC_ALLOWED_FIELDS
            missing = VOC_ALLOWED_FIELDS - set(obj)
            if extra or missing:
                errors.append(f"voc line {line_no}: extra={sorted(extra)} missing={sorted(missing)}")
                continue
            if obj["channel"] not in {"account_comment", "search_note"}:
                errors.append(f"voc line {line_no}: invalid channel={obj['channel']!r}")
            else:
                voc_stats[obj["channel"]] += 1
            if not str(obj["text"]).strip():
                errors.append(f"voc line {line_no}: empty text")
            if obj.get("source_url") and ("?" in str(obj["source_url"]) or "xsec_token" in str(obj["source_url"])):
                voc_stats["has_query_param"] += 1
                errors.append(f"voc line {line_no}: unsanitized source_url contains query params")
            if any(secret in line.lower() for secret in ("web_session=", "xsec_token=", "cookie:")):
                errors.append(f"voc line {line_no}: possible credential leak detected")

    if args.notes:
        notes_path = Path(args.notes)
        for line_no, line in enumerate(notes_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            note_stats["total"] += 1
            obj = json.loads(line)
            extra = set(obj) - NOTE_ALLOWED_FIELDS
            missing = NOTE_ALLOWED_FIELDS - set(obj)
            if extra or missing:
                errors.append(f"notes line {line_no}: extra={sorted(extra)} missing={sorted(missing)}")
                continue
            if obj["label"] not in {"hit", "flop"}:
                errors.append(f"notes line {line_no}: invalid label={obj['label']!r}")
            else:
                note_stats[obj["label"]] += 1

    ok = len(errors) == 0 and (voc_stats["total"] > 0 or note_stats["total"] > 0)
    print(
        json.dumps(
            {"passed": ok, "voc_stats": voc_stats, "note_stats": note_stats, "errors": errors[:20]},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if ok else 1


PLAYWRIGHT_TEMPLATE = '''"""Local Playwright Legion Y9000P Xiaohongshu collector (runs on YOUR machine).

Install once locally:
    pip install playwright && playwright install chromium

Usage:
    python local_y9000p_playwright_collect.py --out raw_y9000p_xhs.jsonl
    python local_xhs_bundle_y9000p.py convert --input raw_y9000p_xhs.jsonl --out-dir ./y9000p_output
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

KEYWORDS = [
    "拯救者Y9000P",
    "Y9000P 2026",
    "Y9000P 真实体验",
    "Y9000P 踩坑",
    "Y9000P 散热 噪音",
    "Y9000P 5060 5070Ti",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user-data-dir", default="./xhs_chrome_profile")
    parser.add_argument("--official-url", default="", help="Optional official Legion XHS note/profile URL")
    parser.add_argument("--max-notes-per-query", type=int, default=8)
    parser.add_argument("--out", default="raw_y9000p_xhs.jsonl")
    args = parser.parse_args()

    rows: list[dict] = []
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(args.user_data_dir, headless=False)
        page = ctx.new_page()
        page.goto("https://www.xiaohongshu.com", wait_until="domcontentloaded")
        input("请在弹出的浏览器中确认已登录小红书，然后按 Enter 继续采集...")

        targets = [("search_note", f"https://www.xiaohongshu.com/search_result?keyword={kw}") for kw in KEYWORDS]
        if args.official_url:
            targets.insert(0, ("account_comment", args.official_url))

        for channel, url in targets:
            page.goto(url, wait_until="domcontentloaded")
            time.sleep(3)
            links = page.eval_on_selector_all(
                "a[href*='/explore/']",
                "els => Array.from(new Set(els.map(e => e.href))).slice(0, 12)",
            )
            for note_url in links[: args.max_notes_per_query]:
                note_page = ctx.new_page()
                note_page.goto(note_url, wait_until="domcontentloaded")
                time.sleep(2.5)
                data = note_page.evaluate(
                    """() => {
                      const title = document.querySelector('#detail-title, .title')?.innerText?.trim() || '';
                      const desc = document.querySelector('#detail-desc, .desc')?.innerText?.trim() || '';
                      const dateText = document.querySelector('.date, .bottom-container')?.innerText?.trim() || '';
                      const comments = Array.from(document.querySelectorAll('.comment-item')).slice(0, 20).map(c => ({
                        text: c.querySelector('.content')?.innerText?.trim() || '',
                        likes: c.querySelector('.like-wrapper .count')?.innerText?.trim() || '0',
                        time: c.querySelector('.date')?.innerText?.trim() || ''
                      }));
                      return {title, desc, dateText, comments};
                    }"""
                )
                note_id = note_url.split("/explore/")[-1].split("?")[0]
                rows.append({
                    "channel": "search_note",
                    "note_id": note_id,
                    "title": data["title"],
                    "text": data["desc"],
                    "publish_time": data["dateText"],
                    "source_url": note_url,
                })
                for idx, c in enumerate(data["comments"]):
                    if c["text"]:
                        rows.append({
                            "item_id": f"{note_id}-c{idx}",
                            "channel": channel,
                            "note_id": note_id,
                            "text": c["text"],
                            "likes": c["likes"],
                            "publish_time": c["time"] or data["dateText"],
                            "source_url": note_url,
                        })
                note_page.close()
        ctx.close()

    Path(args.out).write_text("\\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\\n", encoding="utf-8")
    print(f"Saved {len(rows)} raw rows to {args.out}")


if __name__ == "__main__":
    main()
'''


def cmd_scaffold(args: argparse.Namespace) -> int:
    target = Path(args.out)
    target.write_text(PLAYWRIGHT_TEMPLATE, encoding="utf-8")
    print(f"Wrote local Playwright template to {target}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local Legion Y9000P Xiaohongshu converter & validator")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_conv = sub.add_parser("convert", help="Convert raw JSON/JSONL/CSV into sanitized Y9000P JSONLs")
    p_conv.add_argument("--input", required=True, help="Raw exported JSON, JSONL, or CSV file")
    p_conv.add_argument("--out-dir", default="./y9000p_output", help="Output directory")
    p_conv.add_argument("--product-id", default=DEFAULT_PRODUCT_ID)
    p_conv.add_argument("--date-from", default=DEFAULT_DATE_FROM, help="Inclusive start date YYYY-MM-DD (UTC)")
    p_conv.add_argument("--date-to", default=DEFAULT_DATE_TO, help="Inclusive end date YYYY-MM-DD (UTC)")
    p_conv.add_argument("--no-date-filter", action="store_true", help="Disable date range filter")
    p_conv.add_argument("--also-voc-from-labeled-notes", action="store_true")
    p_conv.set_defaults(func=cmd_convert)

    p_val = sub.add_parser("validate", help="Validate generated JSONL files against Marketing-RSI schemas")
    p_val.add_argument("--voc", default="", help="Path to y9000p_xhs_voc.jsonl")
    p_val.add_argument("--notes", default="", help="Path to y9000p_xhs_hit_flop_notes.jsonl")
    p_val.set_defaults(func=cmd_validate)

    p_pw = sub.add_parser("scaffold-playwright", help="Write local Playwright collector template")
    p_pw.add_argument("--out", default="local_y9000p_playwright_collect.py")
    p_pw.set_defaults(func=cmd_scaffold)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
