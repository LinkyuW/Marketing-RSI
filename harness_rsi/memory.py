"""3-Tier Memory Architecture: Async Redis Working Memory + Qdrant Episodic & User Profile Memory."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import uuid
from typing import Any

import fakeredis.aioredis
import redis.asyncio as aioredis
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from harness_rsi.intent import deterministic_embed
from harness_rsi.models import utc_now_iso


def _text_tokens(text: str) -> set[str]:
    low = text.lower()
    tokens = set(re.findall(r"[a-z0-9_]+", low))
    for chunk in re.findall(r"[\u4e00-\u9fff]+", low):
        tokens.update(chunk[i : i + 2] for i in range(max(1, len(chunk) - 1)))
    return tokens


class ThreeTierMemory:
    """Working Memory (async Redis) + Episodic Memory (Qdrant) + User Profile Memory (Qdrant)."""

    EPISODIC_COL = "episodic_memory"
    PROFILE_COL = "user_profiles"

    def __init__(
        self,
        *,
        redis_url: str | None = None,
        qdrant_url: str | None = None,
        working_ttl_seconds: int = 3600,
    ) -> None:
        url = redis_url or os.environ.get("REDIS_URL")
        self.redis_backend = "redis" if url else "fakeredis"
        self.redis: Any = (
            aioredis.from_url(url, decode_responses=True)
            if url
            else fakeredis.aioredis.FakeRedis(decode_responses=True)
        )
        self.working_ttl = working_ttl_seconds

        q_url = qdrant_url or os.environ.get("QDRANT_URL")
        self.qdrant = QdrantClient(url=q_url) if q_url else QdrantClient(":memory:")
        self._ensure_collections()

    def _ensure_collections(self) -> None:
        for col in (self.EPISODIC_COL, self.PROFILE_COL):
            if not self.qdrant.collection_exists(col):
                self.qdrant.create_collection(
                    collection_name=col,
                    vectors_config=VectorParams(size=128, distance=Distance.COSINE),
                )

    async def close(self) -> None:
        await self.redis.aclose()

    # ---------- Tier 1: Async Redis Working Memory ----------

    async def get_working_turns(self, session_id: str, limit: int = 6) -> list[dict[str, Any]]:
        key = f"harness:wm:{session_id}"
        raw_items = await self.redis.lrange(key, -limit, -1)
        return [json.loads(item) for item in raw_items]

    async def append_working_turn(
        self,
        session_id: str,
        *,
        role: str,
        content: str,
        intent: str | None = None,
        entities: dict[str, Any] | None = None,
    ) -> None:
        key = f"harness:wm:{session_id}"
        entry = {
            "role": role,
            "content": content[:1000],
            "intent": intent,
            "entities": entities or {},
            "ts": utc_now_iso(),
        }
        await self.redis.rpush(key, json.dumps(entry, ensure_ascii=False))
        await self.redis.ltrim(key, -20, -1)
        await self.redis.expire(key, self.working_ttl)

    # ---------- Tier 2: Episodic Memory (Qdrant Native Filter + Multi-Signal Rerank) ----------

    def _upsert_episodic_sync(self, user_id: str, session_id: str, summary: str, intent: str) -> None:
        pid = int(uuid.uuid4().hex[:15], 16)
        self.qdrant.upsert(
            collection_name=self.EPISODIC_COL,
            points=[
                PointStruct(
                    id=pid,
                    vector=deterministic_embed(summary),
                    payload={
                        "user_id": user_id,
                        "session_id": session_id,
                        "intent": intent,
                        "summary": summary,
                        "created_at_utc": utc_now_iso(),
                    },
                )
            ],
        )

    def _search_episodic_sync(self, user_id: str, query: str, limit: int = 3) -> list[dict[str, Any]]:
        user_filter = Filter(must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))])
        hits = self.qdrant.query_points(
            collection_name=self.EPISODIC_COL,
            query=deterministic_embed(query),
            query_filter=user_filter,
            limit=max(limit * 2, 6),
        ).points
        q_tokens = _text_tokens(query)
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for pt in hits:
            payload = pt.payload or {}
            summary = str(payload.get("summary") or "")
            s_tokens = _text_tokens(summary)
            overlap = (len(q_tokens & s_tokens) / max(1, len(q_tokens))) if q_tokens else 0.0
            blended = 0.75 * float(pt.score) + 0.25 * overlap
            created_at = str(payload.get("created_at_utc") or "")
            scored.append(
                (
                    blended,
                    created_at,
                    {
                        "session_id": payload.get("session_id"),
                        "intent": payload.get("intent"),
                        "summary": summary,
                        "score": round(blended, 4),
                    },
                )
            )
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [row for _, _, row in scored[:limit]]

    # ---------- Tier 3: User Profile Memory (Qdrant Native Filter + Consolidation) ----------

    def _upsert_profile_sync(self, user_id: str, note: str, tags: list[str]) -> None:
        primary_key = tags[0] if tags else "general"
        pid = int(hashlib.sha256(f"{user_id}:{primary_key}".encode()).hexdigest()[:15], 16)
        existing = self.qdrant.retrieve(collection_name=self.PROFILE_COL, ids=[pid])
        if existing:
            prev_payload = existing[0].payload or {}
            merged_tags = list(dict.fromkeys([*prev_payload.get("tags", []), *tags]))
            mention_count = int(prev_payload.get("mention_count", 1)) + 1
            merged_note = f"关注领域: {', '.join(merged_tags)}"
        else:
            merged_tags = list(dict.fromkeys(tags))
            mention_count = 1
            merged_note = note

        self.qdrant.upsert(
            collection_name=self.PROFILE_COL,
            points=[
                PointStruct(
                    id=pid,
                    vector=deterministic_embed(f"{user_id} {merged_note} {' '.join(merged_tags)}"),
                    payload={
                        "user_id": user_id,
                        "primary_intent": primary_key,
                        "note": merged_note,
                        "tags": merged_tags,
                        "mention_count": mention_count,
                        "updated_at_utc": utc_now_iso(),
                    },
                )
            ],
        )

    def _search_profile_sync(self, user_id: str, query: str, limit: int = 3) -> list[dict[str, Any]]:
        user_filter = Filter(must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))])
        hits = self.qdrant.query_points(
            collection_name=self.PROFILE_COL,
            query=deterministic_embed(f"{user_id} {query}"),
            query_filter=user_filter,
            limit=max(1, limit),
        ).points
        out = []
        for pt in hits:
            payload = pt.payload or {}
            out.append(
                {
                    "note": payload.get("note"),
                    "tags": payload.get("tags", []),
                    "mention_count": int(payload.get("mention_count", 1)),
                    "score": round(float(pt.score), 4),
                }
            )
        return out

    async def load_context(
        self,
        *,
        session_id: str,
        user_id: str,
        query: str,
        max_turns: int = 6,
    ) -> dict[str, Any]:
        """Concurrently load Working Memory (Redis) and Episodic + Profile Memory (Qdrant threadpool)."""
        working_task = self.get_working_turns(session_id, limit=max_turns)
        episodic_task = asyncio.to_thread(self._search_episodic_sync, user_id, query, 3)
        profile_task = asyncio.to_thread(self._search_profile_sync, user_id, query, 3)
        working, episodic, profiles = await asyncio.gather(working_task, episodic_task, profile_task)
        return {
            "redis_backend": self.redis_backend,
            "working_memory": working,
            "episodic_memory": episodic,
            "user_profile": profiles,
        }

    async def record_interaction(
        self,
        *,
        session_id: str,
        user_id: str,
        user_message: str,
        assistant_summary: str,
        intent: str,
        entities: dict[str, list[str]],
    ) -> None:
        await self.append_working_turn(
            session_id, role="user", content=user_message, intent=intent, entities=entities
        )
        await self.append_working_turn(
            session_id, role="assistant", content=assistant_summary, intent=intent, entities=entities
        )
        ep_summary = f"[{intent}] Q: {user_message[:120]} -> A: {assistant_summary[:180]}"
        await asyncio.to_thread(self._upsert_episodic_sync, user_id, session_id, ep_summary, intent)

        tags = [intent, *entities.get("platforms", []), *entities.get("topics", [])]
        if tags:
            prof_note = f"关注领域: {', '.join(dict.fromkeys(tags))}"
            await asyncio.to_thread(self._upsert_profile_sync, user_id, prof_note, tags)
