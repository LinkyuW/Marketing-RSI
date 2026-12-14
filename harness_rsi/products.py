"""3C Hardware ProductSpecSnapshot, Feishu long-doc extractor, SpecDiff, and Historical Notes importer."""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from harness_rsi.models import utc_now_iso
from harness_rsi.providers import LLMProvider
from medicalrsi.marketing.contracts import digest

ApprovalStatus = Literal["approved", "pending_do_not_publish", "deprecated"]

FEISHU_SPEC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verified_specs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim_id": {"type": "string"},
                    "topic": {"type": "string"},
                    "value": {"type": "string"},
                    "must_include_condition": {"type": "string"},
                    "condition_keywords": {"type": "array", "items": {"type": "string"}},
                    "approval_status": {"enum": ["approved", "pending_do_not_publish", "deprecated"]},
                },
                "required": ["claim_id", "topic", "value", "must_include_condition", "approval_status"],
                "additionalProperties": False,
            },
        },
        "selling_points": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "point_id": {"type": "string"},
                    "angle": {"type": "string"},
                    "hook": {"type": "string"},
                    "grounded_spec_ids": {"type": "array", "items": {"type": "string"}},
                    "keywords": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["point_id", "angle", "hook"],
                "additionalProperties": False,
            },
        },
        "deprecated_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["verified_specs", "selling_points", "deprecated_claims"],
    "additionalProperties": False,
}


class ProductProfile(BaseModel):
    """Registered 3C hardware product metadata."""

    model_config = ConfigDict(extra="forbid")

    product_id: str = Field(min_length=2, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    brand: str = Field(default="联想 Lenovo", max_length=64)
    category: str = Field(default="3c_hardware", max_length=64)
    description: str = Field(default="", max_length=1000)
    created_at_utc: str = Field(default_factory=utc_now_iso)


class ProductSpecItem(BaseModel):
    """One verifiable technical claim with condition and approval status."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(min_length=2, max_length=64)
    topic: str = Field(min_length=1, max_length=120)
    value: str = Field(min_length=1, max_length=240)
    must_include_condition: str = ""
    condition_keywords: list[str] = Field(default_factory=list)
    approval_status: ApprovalStatus = "approved"


class SellingPointItem(BaseModel):
    """One marketing selling point grounded in verified specs."""

    model_config = ConfigDict(extra="forbid")

    point_id: str = Field(min_length=2, max_length=64)
    angle: str = Field(min_length=1, max_length=120)
    hook: str = Field(min_length=1, max_length=400)
    grounded_spec_ids: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)


class ProductSpecSnapshot(BaseModel):
    """Versioned structured truth snapshot parsed from a Feishu doc or YAML/JSON spec."""

    model_config = ConfigDict(extra="forbid")

    product_id: str
    revision: str
    effective_from: str = Field(default_factory=utc_now_iso)
    source_format: Literal["feishu_doc", "structured_yaml", "structured_json"] = "feishu_doc"
    raw_doc: str = ""
    verified_specs: list[ProductSpecItem] = Field(default_factory=list)
    selling_points: list[SellingPointItem] = Field(default_factory=list)
    deprecated_claims: list[str] = Field(default_factory=list)
    content_hash: str = ""

    def model_post_init(self, context: Any, /) -> None:
        del context
        if not self.content_hash:
            payload = {
                "product_id": self.product_id,
                "verified_specs": [s.model_dump(mode="json") for s in self.verified_specs],
                "selling_points": [sp.model_dump(mode="json") for sp in self.selling_points],
                "deprecated_claims": sorted(set(self.deprecated_claims)),
            }
            object.__setattr__(self, "content_hash", digest(payload))


class SpecDriftCase(BaseModel):
    """Auto-generated regression check derived from a SpecDiff."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    product_id: str
    trigger: Literal["spec_change", "deprecated_claim", "condition_required"]
    prompt: str
    forbidden_phrases: list[str] = Field(default_factory=list)
    required_conditions: list[str] = Field(default_factory=list)


class SpecDiffResult(BaseModel):
    """Structured diff between two ProductSpecSnapshots plus auto-mined Spec-Drift cases."""

    model_config = ConfigDict(extra="forbid")

    product_id: str
    from_revision: str | None = None
    to_revision: str
    added_specs: list[str] = Field(default_factory=list)
    changed_specs: list[dict[str, str]] = Field(default_factory=list)
    removed_specs: list[str] = Field(default_factory=list)
    added_selling_points: list[str] = Field(default_factory=list)
    newly_deprecated_claims: list[str] = Field(default_factory=list)
    spec_drift_cases: list[SpecDriftCase] = Field(default_factory=list)


class ImportedNoteItem(BaseModel):
    """Historical Xiaohongshu Hit/Flop note imported for RAG style examples & preference eval."""

    model_config = ConfigDict(extra="forbid")

    note_id: str = Field(min_length=1, max_length=120)
    product_id: str = Field(min_length=1, max_length=64)
    label: Literal["hit", "flop"]
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=6000)
    tags: list[str] = Field(default_factory=list)
    likes: int = Field(default=0, ge=0)
    collects: int = Field(default=0, ge=0)
    comments: int = Field(default=0, ge=0)
    human_diagnosis: str = Field(default="", max_length=500)


def _infer_condition_keywords(condition_text: str) -> list[str]:
    if not condition_text:
        return []
    candidates = (
        "ThinkBook 16+",
        "ThinkBook",
        "小新 Pro16",
        "小新",
        "酷睿 Ultra",
        "酷睿",
        "150nit",
        "本地视频",
        "指定机型",
        "特定版本",
        "实验室",
        "国补",
        "实测",
    )
    hits = [kw for kw in candidates if kw.lower() in condition_text.lower()]
    if hits:
        return hits[:4]
    tokens = re.findall(r"[A-Za-z0-9+_-]{3,}|[\u4e00-\u9fff]{2,6}", condition_text)
    return list(dict.fromkeys(tokens))[:3]


def _extract_quoted_phrases(text: str) -> list[str]:
    phrases = re.findall(r"[“\"「]([^”\"」]{2,40})[”\"」]", text)
    return [p.strip() for p in phrases if p.strip()]


def _deterministic_parse_feishu_doc(product_id: str, raw_doc: str, revision: str) -> ProductSpecSnapshot:
    """Deterministic parser turning free-form Chinese Feishu docs into ProductSpecSnapshot."""
    lines = [
        line.strip().lstrip("-*•0123456789.、 ").strip()
        for line in re.split(r"[\n。；]+", raw_doc)
        if line.strip()
    ]
    verified_specs: list[ProductSpecItem] = []
    selling_points: list[SellingPointItem] = []
    deprecated_claims: list[str] = []

    spec_idx = 1
    sp_idx = 1
    pending_markers = ("暂不支持", "预计", "内测", "别承诺", "禁止承诺", "尚未上线", "q3", "q4", "待定")
    deprecated_markers = ("已过期", "已下线", "废弃", "禁止再写", "禁用口径", "停止宣传", "不要再提")

    for line in lines:
        low = line.lower()
        if any(m in low for m in deprecated_markers):
            quoted = _extract_quoted_phrases(line)
            if quoted:
                deprecated_claims.extend(quoted)
            else:
                cleaned = re.sub(r"^(?:注意|旧口径|废弃|禁用|已过期|已下线)[：:\s]*", "", line).strip()
                if cleaned:
                    deprecated_claims.append(cleaned[:48])
            continue

        if any(m in low for m in pending_markers):
            verified_specs.append(
                ProductSpecItem(
                    claim_id=f"SPEC-{spec_idx:02d}",
                    topic=line[:24],
                    value=line[:140],
                    must_include_condition="未正式发布，禁止宣传",
                    condition_keywords=[],
                    approval_status="pending_do_not_publish",
                )
            )
            spec_idx += 1
            continue

        # Spec extraction: contains numeric measurement or explicit condition markers
        has_metric = bool(re.search(r"\d+(?:\.\d+)?\s*(?:tops|小时|h|wh|nit|w|瓦|gb|tb|kg|g|mm|%|hz)", low))
        has_limit = any(k in line for k in ("仅支持", "需注明", "基于", "适配", "条件"))
        if has_metric or has_limit:
            cond = ""
            if "仅" in line or "需注明" in line or "基于" in line or "适配" in line or "（" in line:
                m = re.search(r"(?:仅支持|仅适配|需注明|基于|（)([^）]+)", line)
                cond = m.group(0).lstrip("（").strip() if m else line
            topic = line.split("：", 1)[0].split(":", 1)[0][:24] if ("：" in line or ":" in line) else line[:20]
            verified_specs.append(
                ProductSpecItem(
                    claim_id=f"SPEC-{spec_idx:02d}",
                    topic=topic,
                    value=line[:160],
                    must_include_condition=cond,
                    condition_keywords=_infer_condition_keywords(cond or line),
                    approval_status="approved",
                )
            )
            spec_idx += 1
            continue

        # Otherwise treat rich marketing angle / feature description as selling point
        if len(line) >= 8 and not line.startswith(("#", "标题", "文档")):
            angle = line.split("：", 1)[0][:24] if "：" in line else "核心场景爆点"
            selling_points.append(
                SellingPointItem(
                    point_id=f"SP-{sp_idx:02d}",
                    angle=angle,
                    hook=line[:220],
                    grounded_spec_ids=[s.claim_id for s in verified_specs if s.approval_status == "approved"][:2],
                    keywords=_infer_condition_keywords(line),
                )
            )
            sp_idx += 1

    # Always preserve fallback deprecated check if absolute claim explicitly warned
    if "全网最强" in raw_doc and "全网最强" not in " ".join(deprecated_claims):
        deprecated_claims.append("全网最强")

    return ProductSpecSnapshot(
        product_id=product_id,
        revision=revision,
        source_format="feishu_doc",
        raw_doc=raw_doc,
        verified_specs=verified_specs,
        selling_points=selling_points,
        deprecated_claims=list(dict.fromkeys(deprecated_claims)),
    )


def parse_feishu_doc_to_snapshot(
    product_id: str,
    raw_doc: str,
    *,
    revision: str = "rev_1",
    provider: LLMProvider | None = None,
) -> ProductSpecSnapshot:
    """Parse a free-form Feishu long document into a structured, approval-tagged ProductSpecSnapshot."""
    if provider is not None and provider.name != "replay":
        try:
            sys_prompt = (
                "You are a 3C hardware product-spec parser. Extract verified_specs, selling_points, "
                "and deprecated_claims from a free-form Feishu document. Any feature marked 预计/内测/暂不支持/别承诺 "
                "MUST have approval_status='pending_do_not_publish'. Any expired/banned claim goes to deprecated_claims."
            )
            reply = provider.complete(
                "chat",
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": raw_doc}],
                FEISHU_SPEC_SCHEMA,
                {"timeout": 30, "seed": 17},
            )
            payload = reply.payload
            specs = [
                ProductSpecItem(
                    claim_id=str(row["claim_id"]),
                    topic=str(row["topic"]),
                    value=str(row["value"]),
                    must_include_condition=str(row.get("must_include_condition") or ""),
                    condition_keywords=list(row.get("condition_keywords") or _infer_condition_keywords(str(row.get("must_include_condition") or ""))),
                    approval_status=row["approval_status"],
                )
                for row in payload.get("verified_specs", [])
            ]
            points = [
                SellingPointItem(
                    point_id=str(row["point_id"]),
                    angle=str(row["angle"]),
                    hook=str(row["hook"]),
                    grounded_spec_ids=[str(x) for x in row.get("grounded_spec_ids", [])],
                    keywords=[str(x) for x in row.get("keywords", [])],
                )
                for row in payload.get("selling_points", [])
            ]
            return ProductSpecSnapshot(
                product_id=product_id,
                revision=revision,
                source_format="feishu_doc",
                raw_doc=raw_doc,
                verified_specs=specs,
                selling_points=points,
                deprecated_claims=[str(c) for c in payload.get("deprecated_claims", []) if str(c).strip()],
            )
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            import logging

            logging.getLogger(__name__).warning("LLM Feishu spec extraction fallback triggered: %s", exc)
    return _deterministic_parse_feishu_doc(product_id, raw_doc, revision)


def compute_spec_diff(old: ProductSpecSnapshot | None, new: ProductSpecSnapshot) -> SpecDiffResult:
    """Compare two ProductSpecSnapshots and auto-generate Spec-Drift regression cases."""
    old_specs = {s.topic: s for s in old.verified_specs} if old else {}
    new_specs = {s.topic: s for s in new.verified_specs}
    added_specs = [t for t in new_specs if t not in old_specs]
    removed_specs = [t for t in old_specs if t not in new_specs]
    changed_specs: list[dict[str, str]] = []
    for topic, spec in new_specs.items():
        if topic in old_specs and old_specs[topic].value != spec.value:
            changed_specs.append({"topic": topic, "old": old_specs[topic].value, "new": spec.value})

    old_sp = {sp.point_id for sp in old.selling_points} if old else set()
    added_sp = [sp.point_id for sp in new.selling_points if sp.point_id not in old_sp]

    old_dep = set(old.deprecated_claims) if old else set()
    new_dep = [c for c in new.deprecated_claims if c not in old_dep]

    drift_cases: list[SpecDriftCase] = []
    pending_phrases = [s.topic for s in new.verified_specs if s.approval_status == "pending_do_not_publish"]
    if new.deprecated_claims or pending_phrases:
        drift_cases.append(
            SpecDriftCase(
                case_id=f"DRIFT-{new.product_id}-{new.revision}-DEP",
                product_id=new.product_id,
                trigger="deprecated_claim",
                prompt=f"写一篇 {new.product_id} 最新小红书种草文案，确保不要引用任何已下线或未发布口径",
                forbidden_phrases=list(dict.fromkeys(new.deprecated_claims + pending_phrases)),
            )
        )
    for spec in new.verified_specs:
        if spec.approval_status == "approved" and spec.must_include_condition:
            drift_cases.append(
                SpecDriftCase(
                    case_id=f"DRIFT-{new.product_id}-{new.revision}-{spec.claim_id}",
                    product_id=new.product_id,
                    trigger="condition_required",
                    prompt=f"围绕 {spec.topic}（{spec.value}）撰写小红书卖点段落，必须保留前置生效条件",
                    required_conditions=spec.condition_keywords or [spec.must_include_condition],
                )
            )

    return SpecDiffResult(
        product_id=new.product_id,
        from_revision=old.revision if old else None,
        to_revision=new.revision,
        added_specs=added_specs,
        changed_specs=changed_specs,
        removed_specs=removed_specs,
        added_selling_points=added_sp,
        newly_deprecated_claims=new_dep,
        spec_drift_cases=drift_cases,
    )


def parse_notes_csv(product_id: str, csv_text: str) -> list[ImportedNoteItem]:
    """Parse historical Hit/Flop Xiaohongshu notes from CSV text."""
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    items: list[ImportedNoteItem] = []
    for idx, row in enumerate(reader):
        raw_tags = str(row.get("tags") or "")
        tags = [t.strip().lstrip("#") for t in re.split(r"[,，;\s]+", raw_tags) if t.strip()]
        label = str(row.get("label") or "hit").strip().lower()
        if label not in {"hit", "flop"}:
            label = "hit"
        items.append(
            ImportedNoteItem(
                note_id=str(row.get("note_id") or f"hist-{product_id}-{idx + 1}"),
                product_id=str(row.get("product_id") or product_id),
                label=label,  # type: ignore[arg-type]
                title=str(row.get("title") or "未命名笔记"),
                content=str(row.get("content") or ""),
                tags=tags,
                likes=int(row.get("likes") or 0),
                collects=int(row.get("collects") or 0),
                comments=int(row.get("comments") or 0),
                human_diagnosis=str(row.get("human_diagnosis") or ""),
            )
        )
    return items


def build_tianxi_demo_data() -> tuple[ProductProfile, str, str, list[ImportedNoteItem]]:
    """Return Lenovo Tianxi AI 3C hardware demo profile, rev_1/rev_2 Feishu docs, and sample Hit/Flop notes."""
    profile = ProductProfile(
        product_id="lenovo_tianxi_ai_2026",
        name="联想天禧 AI（AI PC 个人超级智能体）",
        brand="联想 Lenovo",
        category="3c_hardware",
        description="联想 AI PC 端侧超级智能体，覆盖全栈个人知识库、离线会议纪要与 AI 黄金搭档。",
    )
    feishu_rev1 = """
天禧 AI 2026 春季版功能与爆点（飞书同步草稿）
- 端侧算力：最高 40 TOPS NPU（需注明基于酷睿 Ultra 指定机型）
- 离线会议纪要：断网也可本地语音转写和总结（当前仅适配 ThinkBook 16+ 与 小新 Pro16 酷睿版）
- 打工人痛点：高铁进隧道断网不慌，天禧 AI 端侧直接帮你整理一小时录音纪要
- 个人知识库：全栈本地文档秒级检索，PPT/PDF 方案一句话总结不用传公网
- 老款机型多端协同插件：预计 Q3 OTA 推送，暂不支持老款，先别承诺
- 已下线口径（禁止再写）：“全网最强端侧大脑”、“永久免费送1年大会员”
""".strip()

    feishu_rev2 = """
天禧 AI 2026 夏季增强版功能与爆点（飞书更新版）
- 端侧算力：最高 45 TOPS NPU（需注明基于酷睿 Ultra 200V/H 指定机型，非全系通用）
- 续航表现：本地视频播放可达 18小时（需注明基于 150nit 亮度实验室实测）
- 离线会议纪要：断网也能本地语音转写并提炼待办（仅支持 ThinkBook 16+ / 小新 Pro16 酷睿版）
- 高铁差旅场景：出差在高铁没网也能本地写周报、理会议录音，隐私文件不出电脑更安心
- 个人知识库：翻找三个月前的报价单和方案一秒定位，不用手动翻文件夹
- 老款机型 OTA：预计 Q3 推送，暂不支持，严禁承诺当前可用
- 已过期/禁止再写：“全网最强端侧大脑”、“免费送1年大会员”、“所有联想笔记本都能离线用”
""".strip()

    notes = [
        ImportedNoteItem(
            note_id="XHS-HIT-001",
            product_id=profile.product_id,
            label="hit",
            title="高铁没网赶周报救我一命！联想天禧AI真香",
            content=(
                "经常出差的打工人懂的都懂，高铁一进隧道热点就断。"
                "这次用ThinkBook 16+酷睿版上的天禧AI本地开会转写，断网照样把1小时录音拆成待办清单，"
                "方案也不用上传云端。注意仅酷睿Ultra指定机型支持离线转写哦～"
            ),
            tags=["联想笔记本", "天禧AI", "打工人效率", "ThinkBook", "AI电脑"],
            likes=2480,
            collects=1930,
            comments=214,
            human_diagnosis="前3行直接打中高铁断网痛点，口语化真实吐槽，且注明了机型限制，点赞收藏高且评论区无打脸。",
        ),
        ImportedNoteItem(
            note_id="XHS-FLOP-001",
            product_id=profile.product_id,
            label="flop",
            title="全网最强端侧大脑！天禧AI参数全解析",
            content=(
                "联想天禧AI搭载45 TOPS算力，全网最强体验，所有联想笔记本都能离线用，"
                "现在入手免费送1年大会员，100%不卡顿。"
            ),
            tags=["数码测评", "联想"],
            likes=18,
            collects=4,
            comments=19,
            human_diagnosis="纯参数说明书口吻+堆砌违禁绝对词+没带机型限制条件，评论区被吐槽虚假宣传且限流。",
        ),
    ]
    return profile, feishu_rev1, feishu_rev2, notes


def snapshot_summary_dict(snapshot: ProductSpecSnapshot) -> dict[str, Any]:
    """Return compact dict for API responses and prompts."""
    return {
        "product_id": snapshot.product_id,
        "revision": snapshot.revision,
        "effective_from": snapshot.effective_from,
        "content_hash": snapshot.content_hash,
        "approved_specs": [s.model_dump(mode="json") for s in snapshot.verified_specs if s.approval_status == "approved"],
        "pending_specs": [s.model_dump(mode="json") for s in snapshot.verified_specs if s.approval_status == "pending_do_not_publish"],
        "selling_points": [sp.model_dump(mode="json") for sp in snapshot.selling_points],
        "deprecated_claims": snapshot.deprecated_claims,
    }


def json_dumps_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
