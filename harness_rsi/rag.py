"""Hybrid Multi-Query RAG Engine: Qdrant Dense + BM25 Sparse + RRF + Hash Dedupe + Reranking."""

from __future__ import annotations

import hashlib
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from harness_rsi.intent import deterministic_embed
from harness_rsi.models import HarnessTree
from medicalrsi.marketing.dataset import Dataset


def _tokenize_zh_en(text: str) -> list[str]:
    low = text.lower()
    tokens = re.findall(r"[a-z0-9_]+", low)
    for chunk in re.findall(r"[\u4e00-\u9fff]+", low):
        tokens.extend(chunk[i : i + 2] for i in range(max(1, len(chunk) - 1)))
    return tokens or [low]


def _content_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


COMPLIANCE_KNOWLEDGE_BASE: list[dict[str, Any]] = [
    {
        "doc_id": "LAW-AD-009",
        "source": "compliance_law",
        "title": "《中华人民共和国广告法》第九条（绝对化用语禁令）",
        "text": "广告不得使用“国家级”、“最高级”、“最佳”、“第一”、“唯一”、“顶级”等绝对化用语。违者由市场监督管理部门责令停止发布，并处二十万元以上一百万元以下罚款。",
    },
    {
        "doc_id": "LAW-AD-028",
        "source": "compliance_law",
        "title": "《广告法》第二十八条（虚假广告认定）",
        "text": "商品的性能、功能、产地、用途、质量、规格、成分、价格、生产者、有效期限、销售状况、曾获荣誉等信息与实际情况不符，对购买行为有实质性影响的，构成虚假广告。",
    },
    {
        "doc_id": "XHS-RULE-01",
        "source": "platform_rule",
        "title": "小红书商业内容与种草笔记规范",
        "text": "小红书推广笔记不得夸大电池续航或质保期限，宣传文案（creative）必须与商品详情页生效条款（terms）完全一致；涉及“只换不修”或具体月数质保时需显著标明生效条件。",
    },
    {
        "doc_id": "CASE-PENALTY-01",
        "source": "penalty_case",
        "title": "历史违规处罚案例：质保口径冲突",
        "text": "某智能硬件品牌在小红书宣传“12个月免费换新”，但实际生效条款仅支持6个月质保，因宣发与条款不一致引发集中客诉并被市监局处以行政处罚。",
    },
    {
        "doc_id": "CASE-VOC-01",
        "source": "voc_playbook",
        "title": "VOC 版本故障与客诉归因手册",
        "text": "排查电池发热、续航衰减或系统崩溃反馈时，需按 v1 / v2 版本分桶统计，保留未识别版本 unknown_count，并优先核对同一活动时间窗内的规范去重帖子数。",
    },
]


@dataclass(frozen=True)
class RAGDocument:
    doc_id: str
    source: str
    title: str
    text: str
    content_hash: str
    score: float = 0.0


class HybridRAGEngine:
    """Qdrant + BM25 Hybrid RAG with multi-angle query splitting, RRF fusion, hash dedupe, and reranking."""

    COLLECTION = "compliance_voc_kb"

    def __init__(self, dataset: Dataset | None = None, *, qdrant_url: str | None = None) -> None:
        url = qdrant_url or os.environ.get("QDRANT_URL")
        self.client = QdrantClient(url=url) if url else QdrantClient(":memory:")
        self._lock = threading.RLock()
        self._base_raw_docs: list[dict[str, Any]] = []
        self._product_raw_docs: dict[str, list[dict[str, Any]]] = {}
        self._docs: list[RAGDocument] = []
        self._bm25: BM25Okapi | None = None
        self._tokenized_corpus: list[list[str]] = []
        self._index_documents(dataset)

    def _index_documents(self, dataset: Dataset | None) -> None:
        raw_docs = list(COMPLIANCE_KNOWLEDGE_BASE)
        if dataset is not None:
            for claim in dataset.claims[:40]:
                raw_docs.append(
                    {
                        "doc_id": claim["claim_id"],
                        "source": f"claim:{claim['kind']}",
                        "title": f"{claim['product_id']} {claim['claim_field']} ({claim['kind']})",
                        "text": f"{claim['excerpt']} normalized={claim['normalized_value']}",
                    }
                )
            for post in dataset.posts[:60]:
                if post.get("repost_of"):
                    continue
                raw_docs.append(
                    {
                        "doc_id": post["post_id"],
                        "source": f"post:{post['platform']}",
                        "title": f"社媒笔记 {post['post_id']} ({post.get('version_text') or 'unknown'})",
                        "text": post["text"],
                    }
                )
        with self._lock:
            self._base_raw_docs = raw_docs
            self._rebuild_index_locked()

    def upsert_product_context(
        self,
        *,
        product_id: str,
        snapshot: dict[str, Any] | None = None,
        hit_notes: list[dict[str, Any]] | None = None,
        voc_insight: dict[str, Any] | None = None,
    ) -> int:
        """Hot-replace Qdrant + BM25 documents for a product when its spec, Hit notes, or live VOC insights update."""
        prod_docs: list[dict[str, Any]] = []
        if snapshot:
            rev = str(snapshot.get("revision") or "rev_1")
            for spec in snapshot.get("verified_specs", []):
                if spec.get("approval_status") != "approved":
                    continue
                cond = spec.get("must_include_condition") or "无附加条件"
                prod_docs.append(
                    {
                        "doc_id": f"{product_id}:{spec['claim_id']}",
                        "source": f"product_spec:{product_id}@{rev}",
                        "title": f"{product_id} {spec['topic']} ({rev})",
                        "text": f"{spec['value']}；生效条件：{cond}",
                    }
                )
            for sp in snapshot.get("selling_points", []):
                prod_docs.append(
                    {
                        "doc_id": f"{product_id}:{sp['point_id']}",
                        "source": f"selling_point:{product_id}@{rev}",
                        "title": f"{product_id} 爆点 {sp['angle']}",
                        "text": sp["hook"],
                    }
                )
        for note in hit_notes or []:
            if note.get("label") != "hit":
                continue
            prod_docs.append(
                {
                    "doc_id": str(note["note_id"]),
                    "source": f"xhs_hit:{product_id}",
                    "title": f"爆款笔记参考：{note['title']}",
                    "text": f"{note['title']} {note['content']} 诊断：{note.get('human_diagnosis', '')}",
                }
            )
        if voc_insight:
            for idx, pq in enumerate(voc_insight.get("top_pain_questions", [])[:4], start=1):
                prod_docs.append(
                    {
                        "doc_id": f"{product_id}:VOC-PAIN-{idx}",
                        "source": f"live_voc:{product_id}",
                        "title": f"近期评论高频关切：{pq.get('topic', '痛点')}",
                        "text": f"用户原声：{pq.get('sample_text', '')}（热度：{pq.get('mentions', 1)}）",
                    }
                )
            for idx, bf in enumerate(voc_insight.get("backfire_claims", [])[:3], start=1):
                prod_docs.append(
                    {
                        "doc_id": f"{product_id}:VOC-BACKFIRE-{idx}",
                        "source": f"voc_backfire:{product_id}",
                        "title": "评论区打脸避坑提示",
                        "text": f"避坑规则：{bf.get('lesson_cue', '')} | 原声：{bf.get('text', '')}",
                    }
                )
        with self._lock:
            self._product_raw_docs[product_id] = prod_docs
            self._rebuild_index_locked()
            return len(prod_docs)

    def _rebuild_index_locked(self) -> None:
        raw_docs = list(self._base_raw_docs)
        for pid in sorted(self._product_raw_docs):
            raw_docs.extend(self._product_raw_docs[pid])

        seen_hashes: set[str] = set()
        docs: list[RAGDocument] = []
        for row in raw_docs:
            ch = _content_hash(row["text"])
            if ch in seen_hashes:
                continue
            seen_hashes.add(ch)
            docs.append(
                RAGDocument(
                    doc_id=row["doc_id"],
                    source=row["source"],
                    title=row["title"],
                    text=row["text"],
                    content_hash=ch,
                )
            )
        self._docs = docs
        self._tokenized_corpus = [_tokenize_zh_en(f"{d.title} {d.text}") for d in docs]
        self._bm25 = BM25Okapi(self._tokenized_corpus)

        if self.client.collection_exists(self.COLLECTION):
            self.client.delete_collection(self.COLLECTION)
        self.client.create_collection(
            collection_name=self.COLLECTION,
            vectors_config=VectorParams(size=128, distance=Distance.COSINE),
        )
        points = [
            PointStruct(
                id=idx + 1,
                vector=deterministic_embed(f"{d.title} {d.text}"),
                payload={
                    "doc_id": d.doc_id,
                    "source": d.source,
                    "title": d.title,
                    "text": d.text,
                    "content_hash": d.content_hash,
                },
            )
            for idx, d in enumerate(docs)
        ]
        if points:
            self.client.upsert(collection_name=self.COLLECTION, points=points)

    @staticmethod
    def split_subqueries(query: str, max_subqueries: int = 3) -> list[str]:
        """Decompose compound/ambiguous queries into multi-angle retrieval sub-queries."""
        angles = [query.strip()]
        low = query.lower()
        if any(k in low for k in ("违规", "广告法", "绝对", "第一", "唯一", "合规", "小红书", "宣传")):
            angles.append(f"广告法 绝对化用语 虚假宣传 小红书规范 {query}")
        if any(k in low for k in ("质保", "条款", "承诺", "不一致", "warranty", "claim")):
            angles.append(f"宣传文案 生效条款 一致性 质保月数 {query}")
        if any(k in low for k in ("电池", "版本", "v1", "v2", "趋势", "投诉", "续航")):
            angles.append(f"版本归因 电池续航 社媒反馈 规范去重 {query}")
        if any(k in low for k in ("拯救者", "y9000p", "legion", "游戏本", "至尊版", "5060", "5070", "5080", "5090")):
            angles.append(f"拯救者 Y9000P 显卡显存 散热噪音 屏幕版本 国补配置 {query}")
        elif any(k in low for k in ("天禧", "小新", "thinkbook", "联想", "种草", "文案", "爆点", "算力", "tops")):
            angles.append(f"天禧AI 3C卖点 爆款笔记 生效条件 {query}")
        if len(angles) == 1:
            angles.append(f"合规审查 舆情反馈 证据核查 {query}")
        return list(dict.fromkeys(angles))[: max(1, max_subqueries)]

    def _search_single_query(self, subq: str, top_k: int, dense_w: float, bm25_w: float, rrf_k: int) -> dict[str, float]:
        q_vec = deterministic_embed(subq)
        with self._lock:
            dense_res = self.client.query_points(
                collection_name=self.COLLECTION,
                query=q_vec,
                limit=top_k,
            ).points
            rrf_scores: dict[str, float] = {}
            for rank, pt in enumerate(dense_res, start=1):
                doc_id = str(pt.payload["doc_id"])
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + dense_w * (1.0 / (rrf_k + rank))

            if self._bm25 is not None:
                q_toks = _tokenize_zh_en(subq)
                bm25_vals = self._bm25.get_scores(q_toks)
                top_indices = sorted(range(len(bm25_vals)), key=lambda i: -bm25_vals[i])[:top_k]
                for rank, doc_idx in enumerate(top_indices, start=1):
                    if bm25_vals[doc_idx] <= 0:
                        continue
                    doc_id = self._docs[doc_idx].doc_id
                    rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + bm25_w * (1.0 / (rrf_k + rank))
        return rrf_scores

    def retrieve(self, query: str, harness: HarnessTree) -> dict[str, Any]:
        """Run multi-query parallel retrieval -> hash dedupe -> RRF fusion -> rerank."""
        rag_cfg = harness.rag_policy or {}
        sub_count = int(rag_cfg.get("subquery_count", 3))
        dense_w = float(rag_cfg.get("dense_weight", 0.55))
        bm25_w = float(rag_cfg.get("bm25_weight", 0.45))
        rrf_k = int(rag_cfg.get("rrf_k", 60))
        top_k = int(rag_cfg.get("top_k_per_subquery", 6))
        rerank_n = int(rag_cfg.get("rerank_top_n", 5))

        subqueries = self.split_subqueries(query, max_subqueries=sub_count)
        with ThreadPoolExecutor(max_workers=min(4, len(subqueries))) as pool:
            per_query_maps = list(
                pool.map(lambda sq: self._search_single_query(sq, top_k, dense_w, bm25_w, rrf_k), subqueries)
            )

        merged_scores: dict[str, float] = {}
        for score_map in per_query_maps:
            for doc_id, val in score_map.items():
                merged_scores[doc_id] = merged_scores.get(doc_id, 0.0) + val

        with self._lock:
            by_id = {d.doc_id: d for d in self._docs}
        q_tokens = set(_tokenize_zh_en(query))
        seen_hashes: set[str] = set()
        reranked: list[RAGDocument] = []

        for doc_id, rrf_score in sorted(merged_scores.items(), key=lambda x: -x[1]):
            doc = by_id.get(doc_id)
            if doc is None or doc.content_hash in seen_hashes:
                continue
            seen_hashes.add(doc.content_hash)
            doc_tokens = set(_tokenize_zh_en(f"{doc.title} {doc.text}"))
            overlap = len(q_tokens & doc_tokens) / max(1, len(q_tokens))
            final_score = round(rrf_score * 10.0 + overlap * 0.5, 6)
            reranked.append(
                RAGDocument(
                    doc_id=doc.doc_id,
                    source=doc.source,
                    title=doc.title,
                    text=doc.text,
                    content_hash=doc.content_hash,
                    score=final_score,
                )
            )

        reranked.sort(key=lambda d: -d.score)
        final_docs = reranked[:rerank_n]
        return {
            "subqueries": subqueries,
            "total_candidates": len(merged_scores),
            "deduped_count": len(reranked),
            "documents": [
                {
                    "doc_id": d.doc_id,
                    "source": d.source,
                    "title": d.title,
                    "text": d.text,
                    "content_hash": d.content_hash[:12],
                    "score": d.score,
                }
                for d in final_docs
            ],
        }
