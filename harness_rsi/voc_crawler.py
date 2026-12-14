"""Product-bound Xiaohongshu comment & search VOC snapshot ingestion, sanitization, mining, and scheduling."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import quote, urlparse, urlunparse

from pydantic import BaseModel, ConfigDict, Field

from harness_rsi.models import utc_now_iso

ConnectorType = Literal["authorized_snapshot", "local_playwright", "mediacrawler_export", "demo_simulator"]
ChannelType = Literal["account_comment", "search_note"]


def sanitize_xhs_url(url: str | None) -> str | None:
    """Strip tracking and session query params (such as xsec_token) from Xiaohongshu links."""
    if url is None or not str(url).strip():
        return None
    parsed = urlparse(str(url).strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    host = parsed.hostname.lower()
    if host not in {"xiaohongshu.com", "www.xiaohongshu.com", "xhslink.com"}:
        return None
    return urlunparse(("https", host, quote(parsed.path or "/", safe="/%-._~"), "", "", ""))


def _text_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


class ProductWatchlist(BaseModel):
    """Product-bound Xiaohongshu monitoring configuration and schedule."""

    model_config = ConfigDict(extra="forbid")

    product_id: str = Field(min_length=2, max_length=64)
    official_account_id: str = Field(default="lenovo_official_xhs", max_length=120)
    watched_note_ids: list[str] = Field(default_factory=list)
    search_keywords: list[str] = Field(default_factory=list)
    cron_expr: str = Field(default="0 2 * * *", max_length=64)
    connector_type: ConnectorType = "demo_simulator"
    export_path: str | None = None
    enabled: bool = True
    last_run_at_utc: str | None = None
    updated_at_utc: str = Field(default_factory=utc_now_iso)


class CrawledVOCItem(BaseModel):
    """One sanitized Xiaohongshu comment or search result note."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    product_id: str
    channel: ChannelType
    note_id: str
    text: str = Field(min_length=1, max_length=4000)
    likes: int = Field(default=0, ge=0)
    published_at_utc: str = Field(default_factory=utc_now_iso)
    source_url: str | None = None
    content_hash: str = ""

    def model_post_init(self, context: Any, /) -> None:
        del context
        if self.source_url is not None:
            object.__setattr__(self, "source_url", sanitize_xhs_url(self.source_url))
        if not self.content_hash:
            object.__setattr__(self, "content_hash", _text_hash(self.text))


class LiveVOCInsight(BaseModel):
    """Aggregated pain points, backfire claims, and positive cues mined from XHS comments & search."""

    model_config = ConfigDict(extra="forbid")

    product_id: str
    generated_at_utc: str = Field(default_factory=utc_now_iso)
    total_ingested: int = 0
    deduped_items: int = 0
    filtered_noise: int = 0
    top_pain_questions: list[dict[str, Any]] = Field(default_factory=list)
    backfire_claims: list[dict[str, Any]] = Field(default_factory=list)
    positive_cues: list[str] = Field(default_factory=list)
    suggested_hook_angles: list[str] = Field(default_factory=list)


class SnapshotConnector(Protocol):
    """Pluggable connector fetching raw comment/search snapshot rows for a bound product."""

    name: str

    def fetch_raw_items(self, watchlist: ProductWatchlist) -> list[dict[str, Any]]:
        """Return raw comment and search note rows ready for ingest sanitization."""


def build_tianxi_demo_voc_rows(product_id: str = "lenovo_tianxi_ai_2026") -> list[dict[str, Any]]:
    """Deterministic demo comment-section + search VOC snapshot for Lenovo Tianxi AI."""
    return [
        {
            "item_id": "cmt-tx-01",
            "channel": "account_comment",
            "note_id": "XHS-OFFICIAL-101",
            "text": "请问高负载下风扇噪音大不大？在图书馆用会不会起飞啊",
            "likes": 128,
            "source_url": "https://www.xiaohongshu.com/explore/66aabb01?xsec_token=SECRET_SHOULD_STRIP",
        },
        {
            "item_id": "cmt-tx-02",
            "channel": "account_comment",
            "note_id": "XHS-OFFICIAL-101",
            "text": "2023老款小新能OTA升级这个离线会议纪要吗？别光写天禧AI结果老款用不了",
            "likes": 94,
            "source_url": "https://www.xiaohongshu.com/explore/66aabb01?xsec_token=ANOTHER_SECRET",
        },
        {
            "item_id": "cmt-tx-03",
            "channel": "account_comment",
            "note_id": "XHS-OFFICIAL-102",
            "text": "博主瞎说吧，我实测办公续航只有9小时左右，18小时必须150nit本地视频才行，不写条件纯误导",
            "likes": 76,
            "source_url": "https://www.xiaohongshu.com/explore/66aabb02",
        },
        {
            "item_id": "cmt-tx-04",
            "channel": "account_comment",
            "note_id": "XHS-OFFICIAL-102",
            "text": "哈哈哈哈",
            "likes": 1,
        },
        {
            "item_id": "cmt-tx-05",
            "channel": "account_comment",
            "note_id": "XHS-OFFICIAL-102",
            "text": "哈哈哈哈",
            "likes": 0,
        },
        {
            "item_id": "src-tx-01",
            "channel": "search_note",
            "note_id": "XHS-SRC-201",
            "text": "高铁出差党真实评价：ThinkBook 16+ 酷睿版开天禧AI离线纪要确实救命，断网一小时会议直接出待办，讲清适配机型好评！",
            "likes": 310,
            "source_url": "https://www.xiaohongshu.com/explore/77ccdd01?xsec_token=TRACKING_PARAM",
        },
        {
            "item_id": "src-tx-02",
            "channel": "search_note",
            "note_id": "XHS-SRC-202",
            "text": "避坑！某达人笔记吹联想天禧AI全网最强、免费送1年大会员，问了客服根本没有这个活动，妥妥硬广打脸",
            "likes": 165,
            "source_url": "https://www.xiaohongshu.com/explore/77ccdd02",
        },
    ]


class DemoSimulatedConnector:
    """Offline deterministic connector returning realistic Tianxi AI comment & search VOC."""

    name = "demo_simulator"

    def fetch_raw_items(self, watchlist: ProductWatchlist) -> list[dict[str, Any]]:
        return build_tianxi_demo_voc_rows(watchlist.product_id)


class LocalExportFileConnector:
    """Reads sanitized JSON or JSONL exported from Playwright / MediaCrawler local collector."""

    name = "mediacrawler_export"

    def fetch_raw_items(self, watchlist: ProductWatchlist) -> list[dict[str, Any]]:
        if not watchlist.export_path:
            return []
        path = Path(watchlist.export_path)
        if not path.is_file():
            raise FileNotFoundError(f"watchlist export_path not found: {path}")
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        if raw.startswith("["):
            data = json.loads(raw)
            return list(data) if isinstance(data, list) else []
        return [json.loads(line) for line in raw.splitlines() if line.strip()]


def build_connector(connector_type: ConnectorType) -> SnapshotConnector:
    if connector_type in {"local_playwright", "mediacrawler_export"}:
        return LocalExportFileConnector()
    return DemoSimulatedConnector()


_PAIN_TOPICS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("风扇噪音与散热", ("噪音", "风扇", "啸叫", "发热", "烫")),
    ("机型适配与老款OTA", ("老款", "适配", "ota", "支持", "机型")),
    ("续航与实测条件", ("续航", "电池", "小时", "掉电", "150nit")),
    ("接口与外接扩展", ("接口", "type-c", "雷电", "hdmi", "扩展")),
    ("断网离线与隐私", ("断网", "离线", "高铁", "出差", "本地", "隐私")),
)

_BACKFIRE_MARKERS: tuple[str, ...] = (
    "瞎说",
    "误导",
    "虚假",
    "打脸",
    "根本没有",
    "硬广",
    "恰饭",
    "不写条件",
    "避坑",
    "退货",
)

_POSITIVE_MARKERS: tuple[str, ...] = (
    "救命",
    "好评",
    "真实",
    "实用",
    "干货",
    "真香",
    "救场",
)


def ingest_and_mine_voc(
    *,
    product_id: str,
    raw_items: list[dict[str, Any]],
    existing_hashes: set[str] | None = None,
) -> tuple[list[CrawledVOCItem], LiveVOCInsight]:
    """Sanitize URLs, filter spam/noise, deduplicate by content hash, and mine LiveVOCInsight."""
    seen = set(existing_hashes or set())
    accepted: list[CrawledVOCItem] = []
    filtered_noise = 0

    for idx, row in enumerate(raw_items):
        text = str(row.get("text") or "").strip()
        # Filter noise / pure laughter / too short spam
        if len(text) < 6 or re.fullmatch(r"[哈呵啊哦嗯~！!。.\s]+", text):
            filtered_noise += 1
            continue
        ch = _text_hash(text)
        if ch in seen:
            filtered_noise += 1
            continue
        seen.add(ch)
        channel = str(row.get("channel") or "account_comment")
        if channel not in {"account_comment", "search_note"}:
            channel = "account_comment"
        item = CrawledVOCItem(
            item_id=str(row.get("item_id") or f"voc-{product_id}-{idx + 1}-{ch[:8]}"),
            product_id=product_id,
            channel=channel,  # type: ignore[arg-type]
            note_id=str(row.get("note_id") or "unknown-note"),
            text=text[:4000],
            likes=max(0, int(row.get("likes") or 0)),
            published_at_utc=str(row.get("published_at_utc") or utc_now_iso()),
            source_url=sanitize_xhs_url(row.get("source_url")),
            content_hash=ch,
        )
        accepted.append(item)

    topic_counts: Counter[str] = Counter()
    topic_samples: dict[str, dict[str, Any]] = {}
    backfire_claims: list[dict[str, Any]] = []
    positive_cues: list[str] = []

    for item in accepted:
        low = item.text.lower()
        for topic_name, kws in _PAIN_TOPICS:
            if any(kw in low for kw in kws):
                topic_counts[topic_name] += 1
                prev = topic_samples.get(topic_name)
                if prev is None or item.likes > prev["likes"]:
                    topic_samples[topic_name] = {
                        "topic": topic_name,
                        "sample_text": item.text[:180],
                        "likes": item.likes,
                        "channel": item.channel,
                        "item_id": item.item_id,
                    }
        if any(m in low for m in _BACKFIRE_MARKERS):
            backfire_claims.append(
                {
                    "item_id": item.item_id,
                    "channel": item.channel,
                    "likes": item.likes,
                    "text": item.text[:240],
                    "lesson_cue": _infer_backfire_cue(item.text),
                }
            )
        for pos in _POSITIVE_MARKERS:
            if pos in item.text and pos not in positive_cues:
                positive_cues.append(pos)

    top_pain = [
        {**topic_samples[t], "mentions": cnt}
        for t, cnt in topic_counts.most_common(4)
    ]
    hooks = [
        f"回应高频关切「{p['topic']}」：{p['sample_text'][:60]}"
        for p in top_pain[:3]
    ]
    insight = LiveVOCInsight(
        product_id=product_id,
        total_ingested=len(raw_items),
        deduped_items=len(accepted),
        filtered_noise=filtered_noise,
        top_pain_questions=top_pain,
        backfire_claims=backfire_claims,
        positive_cues=positive_cues,
        suggested_hook_angles=hooks,
    )
    return accepted, insight


def _infer_backfire_cue(text: str) -> str:
    low = text.lower()
    if "续航" in low or "150nit" in low or "条件" in low:
        return "写续航数据必须同步标明150nit/本地播放实测前提，禁止省略生效条件"
    if "老款" in low or "适配" in low or "ota" in low:
        return "写天禧AI离线功能必须标明适配机型限制，严禁暗示全系老款支持"
    if "大会员" in low or "活动" in low or "最强" in low:
        return "严禁引用已过期赠品话术或绝对化夸大词，避免评论区打脸"
    return "保持客观实测表达并补充完整适用前提，避免硬广反感"
