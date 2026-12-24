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


_EDITORIAL_STOPWORDS = ("需注明", "必须注明", "违规原因", "禁止写成", "禁止", "严禁", "请注明")
_CONDITION_PARENS_MARKERS = (
    "需注明",
    "必须注明",
    "仅支持",
    "仅适配",
    "基于",
    "对应",
    "以具体",
    "以购买页",
    "非全系",
    "部分深度能力",
)
_DIRECTIVE_PREFIX_RE = re.compile(r"^(?:文案)?(?:必须|需|请)?(?:注明|说明|标注|写明|写清)[:：\s]*")
_EDITORIAL_PARENS_RE = re.compile(r"（(?:违规原因|禁止写成)[^）]*）|\((?:违规原因|禁止写成)[^)]*\)")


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
        "Ultra",
        "AI 元启",
        "元启",
        "至尊版",
        "标准版",
        "超能模式",
        "原装电源",
        "轻办公",
        "3.5kg",
        "双通道",
        "PCIe 4.0",
        "SKU",
        "面板",
        "显存",
        "订单",
        "服务条款",
        "P7",
        "2025",
        "2026",
        "5060",
        "5070",
        "年份",
        "处理器",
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
    cleaned = condition_text
    for stop in _EDITORIAL_STOPWORDS:
        cleaned = cleaned.replace(stop, " ")
    tokens = re.findall(r"[A-Za-z0-9+._-]{3,}|[\u4e00-\u9fff]{2,6}", cleaned)
    return list(dict.fromkeys(t for t in tokens if t not in _EDITORIAL_STOPWORDS))[:3]


def _extract_quoted_phrases(text: str) -> list[str]:
    phrases = re.findall(r"[“\"「]([^”\"」]{2,60})[”\"」]", text)
    return [p.strip() for p in phrases if p.strip()]


def _strip_editorial_condition(text: str) -> tuple[str, str]:
    """Strip editorial parentheticals ('违规原因'/'禁止写成') and pull factual conditions out of spec value."""
    cleaned = _EDITORIAL_PARENS_RE.sub("", text).strip()
    extracted_conditions: list[str] = []

    def _pull_cond(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if any(marker in inner for marker in _CONDITION_PARENS_MARKERS):
            factual = _DIRECTIVE_PREFIX_RE.sub("", inner).strip(" ，,；;。")
            if factual:
                extracted_conditions.append(factual)
            return ""
        return match.group(0)

    cleaned = re.sub(r"（([^）]+)）", _pull_cond, cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ，,；;。")
    # Also remove trailing inline directive phrases left outside parentheses
    cleaned = _EDITORIAL_PARENS_RE.sub("", cleaned).strip()
    cond = "；".join(dict.fromkeys(extracted_conditions))
    cond = _EDITORIAL_PARENS_RE.sub("", cond).strip()
    cond = _DIRECTIVE_PREFIX_RE.sub("", cond).strip(" ，,；;。")
    return cleaned, cond


def _deterministic_parse_feishu_doc(product_id: str, raw_doc: str, revision: str) -> ProductSpecSnapshot:
    """Deterministic parser turning free-form Chinese Feishu docs into ProductSpecSnapshot."""
    verified_specs: list[ProductSpecItem] = []
    selling_points: list[SellingPointItem] = []
    deprecated_claims: list[str] = []

    spec_idx = 1
    sp_idx = 1
    pending_markers = ("暂不支持", "预计", "内测", "别承诺", "禁止承诺", "尚未上线", "q3", "q4", "待定", "pending_do_not_publish")
    deprecated_markers = (
        "已过期",
        "已下线",
        "废弃",
        "禁止再写",
        "禁用口径",
        "停止宣传",
        "不要再提",
        "违规原因",
        "禁止写成",
        "严禁宣传",
    )
    deprecated_heading_markers = ("已过期", "禁止再写", "禁用口径", "prohibited", "deprecated")
    sources_heading_markers = ("信息来源", "数据核验来源", "verified sources", "参考来源")
    spec_heading_markers = ("已核准", "approved specs", "功能与爆点", "核心功能")
    selling_heading_markers = ("核心营销", "selling points", "营销切入")

    in_deprecated_section = False
    in_sources_section = False
    in_selling_section = False
    in_deprecated_subsection = False

    for raw_line in raw_doc.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped == "---" or stripped.startswith(">"):
            continue
        if stripped.startswith("#"):
            head_low = stripped.lower()
            is_h2 = stripped.startswith("##") and not stripped.startswith("###")
            if is_h2:
                in_deprecated_section = False
                in_deprecated_subsection = False
                in_sources_section = any(m in head_low for m in sources_heading_markers)
                in_selling_section = any(m in head_low for m in selling_heading_markers)
            if any(m in head_low for m in sources_heading_markers):
                in_sources_section = True
            elif any(m in head_low for m in deprecated_heading_markers) and not any(m in head_low for m in spec_heading_markers):
                # Mixed section like "未全量发布 / 禁用边界（Pending & Prohibited）" keeps pending detection active
                in_deprecated_section = "pending" not in head_low and "未全量" not in head_low and "未发布" not in head_low
                in_sources_section = False
                in_selling_section = False
            elif any(m in head_low for m in spec_heading_markers):
                in_deprecated_section = False
                in_deprecated_subsection = False
            continue

        if in_sources_section:
            continue

        is_indented = len(raw_line) - len(raw_line.lstrip(" \t")) >= 2
        if not is_indented:
            in_deprecated_subsection = False

        line = re.sub(r"^(?:[-*•]+|\d+[.、)）])\s*", "", stripped).strip()
        line = line.replace("**", "").replace("`", "").strip()
        if not line:
            continue
        # Skip pure reference URL lines
        if re.search(r"https?://", line) and len(re.sub(r"https?://\S+", "", line).strip()) < 45:
            continue

        low = line.lower()

        # Parent bullet introducing nested prohibited claims
        if any(m in low for m in deprecated_heading_markers) and line.endswith(("：", ":")):
            in_deprecated_subsection = True
            quoted = _extract_quoted_phrases(_EDITORIAL_PARENS_RE.sub("", line))
            deprecated_claims.extend(quoted)
            continue

        if in_deprecated_section or in_deprecated_subsection or any(m in low for m in deprecated_markers):
            no_editorial = _EDITORIAL_PARENS_RE.sub("", line)
            quoted = _extract_quoted_phrases(no_editorial)
            if quoted:
                for q in quoted:
                    parts = [p.strip() for p in re.split(r"\s*/\s*", q) if len(p.strip()) >= 4]
                    if len(parts) > 1 and any(k in q for k in ("永久免费", "免费送", "无门槛", "绝对零")):
                        deprecated_claims.extend(parts)
                    else:
                        deprecated_claims.append(q)
            else:
                cleaned = re.sub(r"^(?:注意|旧口径|废弃|禁用|已过期|已下线)[：:\s]*", "", no_editorial).strip()
                cleaned = cleaned.rstrip("。；;")
                if cleaned:
                    deprecated_claims.append(cleaned[:48])
            continue

        if any(m in low for m in pending_markers):
            clean_val, _ = _strip_editorial_condition(line)
            topic = clean_val.split("：", 1)[0].split(":", 1)[0][:24] if ("：" in clean_val or ":" in clean_val) else clean_val[:24]
            if clean_val.startswith((f"{topic}：", f"{topic}:")):
                body_val = clean_val[len(topic) + 1 :].strip()
            else:
                body_val = clean_val
            verified_specs.append(
                ProductSpecItem(
                    claim_id=f"SPEC-{spec_idx:02d}",
                    topic=topic.strip(),
                    value=(body_val or clean_val)[:200],
                    must_include_condition="未正式发布，禁止宣传",
                    condition_keywords=[],
                    approval_status="pending_do_not_publish",
                )
            )
            spec_idx += 1
            continue

        # Spec extraction: contains numeric measurement or explicit condition markers (unless in selling points section)
        has_metric = bool(re.search(r"\d+(?:\.\d+)?\s*(?:tops|小时|h|wh|nit|w|瓦|gb|tb|kg|g|mm|%|hz)", low))
        has_limit = any(k in line for k in ("仅支持", "需注明", "基于", "适配", "条件"))
        if (has_metric or has_limit) and not in_selling_section:
            clean_val, cond = _strip_editorial_condition(line)
            if "：" in clean_val or ":" in clean_val:
                sep = "：" if "：" in clean_val else ":"
                topic_raw, rest = clean_val.split(sep, 1)
                topic = topic_raw.strip()[:24]
                body_val = rest.strip() or clean_val
            else:
                topic = clean_val[:20].strip()
                body_val = clean_val
            if not cond and any(k in line for k in ("仅支持", "仅适配")):
                m = re.search(r"(?:仅支持|仅适配)[^。；，）]+", _EDITORIAL_PARENS_RE.sub("", line))
                cond = _DIRECTIVE_PREFIX_RE.sub("", m.group(0)).strip() if m else ""
            verified_specs.append(
                ProductSpecItem(
                    claim_id=f"SPEC-{spec_idx:02d}",
                    topic=topic,
                    value=body_val[:220],
                    must_include_condition=cond,
                    condition_keywords=_infer_condition_keywords(cond),
                    approval_status="approved",
                )
            )
            spec_idx += 1
            continue

        # Otherwise treat rich marketing angle / feature description as selling point
        clean_sp, _ = _strip_editorial_condition(line)
        if len(clean_sp) >= 8 and not clean_sp.startswith(("#", "标题", "文档")):
            if "：" in clean_sp:
                angle_raw, hook_raw = clean_sp.split("：", 1)
                angle = angle_raw.strip()[:24]
                hook = hook_raw.strip() or clean_sp
            else:
                angle = "核心场景爆点"
                hook = clean_sp
            selling_points.append(
                SellingPointItem(
                    point_id=f"SP-{sp_idx:02d}",
                    angle=angle,
                    hook=hook[:240],
                    grounded_spec_ids=[s.claim_id for s in verified_specs if s.approval_status == "approved"][:2],
                    keywords=_infer_condition_keywords(clean_sp),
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
        description="联想「一体多端」个人超级智能体（天禧 4.5），覆盖超能模式办公、AI 妙记会议协同、个人知识库与跨端远程接力。",
    )
    feishu_rev1 = """
天禧 AI 3.5 功能与爆点（飞书基线版）
- 端侧入口：支持 F12 快捷键一键唤醒或 Windows 搜索栏启动（不同机型功能随配置有所差异）
- 端侧算力：最高 40 TOPS NPU（需注明基于指定 AI PC 硬件机型）
- 个人知识库：支持拖拽文件建库与主动记忆、本地文档秒级检索（部分深度能力仅限指定机型）
- AI 会议助手：支持区分发言人、提炼议程与热点纪要，集成 AI 修图/ChatPPT/ChatExcel
- 老款非元启机型适配：预计后续版本评估推送，暂不支持老款，先别承诺
- 已下线口径（禁止再写）：“全网最强端侧大脑”、“永久免费送1年大会员”
""".strip()

    feishu_rev2 = """
天禧 AI 4.5（2026年10-11月版）功能与爆点（飞书更新版）
- 端侧与主机算力：支持端云 Auto 路由，个人 AI 主机 P7 搭载此芯 P1（45 TOPS 异构算力）+ 后摩 M50（160 TOPS @ 10W）（需注明对应指定机型，非全系笔记本通用）
- 超能模式与连接器：原生打通飞书、联想浏览器、企业微信，一句话跨应用读取个人知识库并发送群通知；含系统级操控技能包 2.0
- AI 妙记会中协同：支持同传级实时字幕，AI 作为第三方视角参与头脑风暴并基于实时转录回答提问，会后纪要个人云同步
- 个人知识库扩容：单次对话支持上传最多 20 份文档并支持直接传图进行跨文档对比分析（适配 ThinkBook / 小新 / Yoga 等 AI 元启机型）
- 全双工语音与远程接力：手机/平板全双工随时打断语音交互，并可远程唤起办公室 AI PC 超能模式实时看进度
- 模型广场与服务：支持切换 DeepSeek、通义千问、文心一言、豆包、Kimi，预装联想百应 AI 服务
- 机型安装限制：官网下载器（v4.4.1.10151，2026-11-19）明确仅支持 AI 元启机型下载使用，老款非元启机型预计后续评估，暂不支持，严禁承诺当前可用
- 已过期/禁止再写：“全网最强端侧大脑”、“免费送1年大会员”、“万亿Token无门槛永久免费送（仅限双11特定购机活动）”、“所有联想笔记本都能安装天禧4.5”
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


def snapshot_summary_dict(
    snapshot: ProductSpecSnapshot,
    *,
    compact: bool = False,
    max_specs: int = 10,
    max_selling_points: int = 6,
) -> dict[str, Any]:
    """Return full API dict or compact prompt dict for copywriting calls."""
    if compact:
        approved_compact: list[dict[str, str]] = []
        for s in snapshot.verified_specs:
            if s.approval_status != "approved":
                continue
            row: dict[str, str] = {"id": s.claim_id, "topic": s.topic, "fact": s.value}
            if s.must_include_condition:
                row["condition"] = s.must_include_condition
            approved_compact.append(row)
            if len(approved_compact) >= max_specs:
                break
        return {
            "product_id": snapshot.product_id,
            "revision": snapshot.revision,
            "approved_specs": approved_compact,
            "pending_do_not_publish": [
                s.topic for s in snapshot.verified_specs if s.approval_status == "pending_do_not_publish"
            ],
            "selling_points": [
                {"angle": sp.angle, "hook": sp.hook}
                for sp in snapshot.selling_points[:max_selling_points]
            ],
            "deprecated_claims": snapshot.deprecated_claims,
        }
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
