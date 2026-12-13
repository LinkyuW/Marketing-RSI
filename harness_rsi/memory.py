"""3-Tier Memory Architecture: Async Redis Working Memory + Qdrant Episodic & User Profile Memory."""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from typing import Any

import fakeredis.aioredis
import redis.asyncio as aioredis
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from harness_rsi.intent import deterministic_embed
from harness_rsi.models import utc_now_iso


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

    # ---------- Tier 2: Episodic Memory (Qdrant via threadpool) ----------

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
        hits = self.qdrant.query_points(
            collection_name=self.EPISODIC_COL,
            query=deterministic_embed(query),
            limit=max(1, limit * 2),
        ).points
        out = []
        for pt in hits:
            payload = pt.payload or {}
            if payload.get("user_id") == user_id:
                out.append(
                    {
                        "session_id": payload.get("session_id"),
                        "intent": payload.get("intent"),
                        "summary": payload.get("summary"),
                        "score": round(float(pt.score), 4),
                    }
                )
            if len(out) >= limit:
                break
        return out

    # ---------- Tier 3: User Profile Memory (Qdrant via threadpool + Redis cache) ----------

    def _upsert_profile_sync(self, user_id: str, note: str, tags: list[str]) -> None:
        pid = int(uuid.uuid4().hex[:15], 16)
        self.qdrant.upsert(
            collection_name=self.PROFILE_COL,
            points=[
                PointStruct(
                    id=pid,
                    vector=deterministic_embed(f"{user_id} {note} {' '.join(tags)}"),
                    payload={
                        "user_id": user_id,
                        "note": note,
                        "tags": tags,
                        "updated_at_utc": utc_now_iso(),
                    },
                )
            ],
        )

    def _search_profile_sync(self, user_id: str, query: str, limit: int = 3) -> list[dict[str, Any]]:
        hits = self.qdrant.query_points(
            collection_name=self.PROFILE_COL,
            query=deterministic_embed(f"{user_id} {query}"),
            limit=max(1, limit * 2),
        ).points
        out = []
        for pt in hits:
            payload = pt.payload or {}
            if payload.get("user_id") == user_id:
                out.append(
                    {
                        "note": payload.get("note"),
                        "tags": payload.get("tags", []),
                        "score": round(float(pt.score), 4),
                    }
                )
            if len(out) >= limit:
                break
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
