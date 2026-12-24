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


_GIVEAWAY_SPAM_MARKERS: tuple[str, ...] = (
    "揪个",
    "抽奖送",
    "恭喜获奖",
    "私信官方账号",
    "获奖地址",
    "关🐷",
    "转赞评",
)
_GIVEAWAY_KEEP_MARKERS: tuple[str, ...] = ("避雷", "避坑", "翻车", "主板", "黑屏")
_SECONDHAND_SPAM_MARKERS: tuple[str, ...] = ("有无闲置", "收闲置", "想卖掉", "出二手", "出闲置", "高价回收")
_CELEB_SPAM_MARKERS: tuple[str, ...] = ("张凌赫", "凌赫", "代言人", "王一博", "迪丽热巴", "好帅", "双子塔", "新广告")
_CELEB_KEEP_MARKERS: tuple[str, ...] = (
    "卡",
    "卸载",
    "内存",
    "dram",
    "能量值",
    "会员",
    "收费",
    "避雷",
    "避坑",
    "弹窗",
    "自启",
    "元启",
    "幻觉",
    "噪音",
    "风扇",
    "散热",
    "续航",
    "显卡",
    "主板",
    "黑屏",
    "售后",
    "国补",
    "涨价",
    "电源",
    "配置",
    "屏幕",
    "oled",
    "ips",
)


def _is_noise_voc_text(text: str) -> bool:
    """Detect short spam, pure laughter, giveaway/winner spam, resellers, and endorsement-only fan posts."""
    if len(text) < 6 or re.fullmatch(r"[哈呵啊哦嗯~！!。.\s]+", text):
        return True
    low = text.lower()
    if any(m in text for m in _GIVEAWAY_SPAM_MARKERS) and not any(k in text for k in _GIVEAWAY_KEEP_MARKERS):
        return True
    if any(m in text for m in _SECONDHAND_SPAM_MARKERS):
        return True
    return bool(any(m in text for m in _CELEB_SPAM_MARKERS) and not any(k in low for k in _CELEB_KEEP_MARKERS))


_PAIN_TOPICS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("风扇噪音与散热", ("噪音", "噪声", "风扇", "啸叫", "肖叫", "散热", "发热", "发烫", "好吵", "太吵", "清灰", "硅脂", "液金", "起飞")),
    ("涨价溢价与国补价差", ("涨价", "大冤种", "太贵", "溢价", "国补", "买不起", "价差", "降价", "原价", "多花")),
    ("品控故障与售后保修", ("主板", "烧了", "黑屏", "裂纹", "虚焊", "蓝屏", "死机", "卡住", "开机慢", "售后", "拒保", "没货", "延保", "续保", "保修", "品控", "翻车", "漏液", "漏光")),
    ("电源重量与便携取舍", ("适配器", "砖头", "太沉", "对腰不好", "便携充电器", "充电器", "氮化镓", "140w", "pd快充", "背不动", "便携")),
    ("SKU选配与显卡屏幕", ("5060", "5070", "5080", "5090", "显存", "至尊版", "标准版", "单通道", "双通道", "独显", "没激活", "legion zone", "野兽模式", "oled", "烧屏", "ips", "雾面屏")),
    ("机型适配与老款OTA", ("老款", "ota", "非元启", "元启", "适配机型", "机型适配", "能不能装", "能装吗", "安装不了")),
    ("续航与实测条件", ("续航", "电池", "掉电", "150nit", "离电", "拔电")),
    ("能量值额度与收费边界", ("能量值", "收费", "要钱", "额度", "token", "大会员", "省着用")),
    ("后台占用弹窗与软件体验", ("弹窗", "自启", "dram", "内存占用", "卸载", "没法关", "幻觉", "假单号", "虚构")),
    ("断网离线与隐私", ("断网", "离线", "本地部署", "本地算力", "本地知识库", "本地文档", "本地转写", "本地视频", "隐私", "高铁")),
    ("接口与外接扩展", ("接口", "type-c", "雷电", "hdmi", "扩展坞")),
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
    "避雷",
    "退货",
    "大冤种",
    "翻车",
    "拒保",
    "不保修",
    "主板烧",
    "烧了",
    "质量太差",
    "质量也太差",
    "虚焊",
    "没货",
    "后悔",
    "买不起",
    "割韭菜",
    "欺骗",
    "编造",
    "能量值",
    "除了贵",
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
        if _is_noise_voc_text(text):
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
    all_backfire_candidates: list[dict[str, Any]] = []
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
            all_backfire_candidates.append(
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

    all_backfire_candidates.sort(key=lambda row: (-int(row["likes"]), str(row["item_id"])))
    backfire_claims: list[dict[str, Any]] = []
    cue_counts: Counter[str] = Counter()
    for bf in all_backfire_candidates:
        cue = str(bf["lesson_cue"])
        if cue_counts[cue] >= 2:
            continue
        backfire_claims.append(bf)
        cue_counts[cue] += 1
        if len(backfire_claims) >= 8:
            break

    ranked_topics = sorted(
        topic_counts.items(),
        key=lambda pair: (-pair[1], -int(topic_samples[pair[0]]["likes"]), pair[0]),
    )[:5]
    top_pain = [{**topic_samples[t], "mentions": cnt} for t, cnt in ranked_topics]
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
    if any(k in low for k in ("涨价", "大冤种", "买不起", "除了贵", "溢价", "太贵", "原价", "国补", "价差", "割韭菜", "多花")):
        return "禁止写『闭眼冲/全网最低价』，必须绑定具体SKU并核对国补/渠道实付价与价格预期"
    if any(k in low for k in ("主板", "烧了", "黑屏", "裂纹", "售后", "拒保", "不保修", "虚焊", "没货", "质量太差", "质量也太差", "翻车", "延保", "保修")):
        return "禁止吹嘘『零故障/全系五年保修』，保修以常规三包及订单服务条款为准，并提醒正规验机与理性评估延保"
    if any(k in low for k in ("适配器", "充电器", "太沉", "对腰不好", "砖头", "140w", "pd", "便携")):
        return "坦诚写清整套含原装电源重量取舍，便携/PD快充仅限轻办公补电，重载场景须接原装电源"
    if any(k in low for k in ("能量值", "大会员", "活动", "免费送", "收费", "要钱", "编造", "假单号", "欺骗")):
        return "严禁笼统宣称『完全免费/无门槛福利』或未核实赠品，须区分本地能力与云端额度并提示核对官方页面"
    if any(k in low for k in ("噪音", "噪声", "风扇", "啸叫", "肖叫", "散热", "发热", "发烫", "好吵", "太吵", "清灰")):
        return "高负载风扇声与散热体感须如实说明，建议补充模式切换（安静/均衡/超能）与定期清灰提示"
    if any(k in low for k in ("续航", "150nit", "掉电", "电池", "不写条件")):
        return "写续航数据必须同步标明测试亮度与场景前提，禁止省略生效条件"
    if any(k in low for k in ("老款", "适配", "ota", "非元启", "元启", "最强")):
        return "写功能兼容性必须标明适配机型门槛与限制，严禁暗示全系通用或使用绝对化夸大词"
    return "保持客观实测表达并补充完整适用前提与取舍，避免硬广反感"
