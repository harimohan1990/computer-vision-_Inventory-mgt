from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any


class RedisClient:
    """Async Redis-like interface with in-memory fallback.

    If redis package/server is unavailable, operations still work in memory,
    which keeps local development functional.
    """

    def __init__(self, redis_url: str) -> None:
        self.redis_url = redis_url
        self._client = None
        self._memory_lists: dict[str, list[str]] = defaultdict(list)
        self._memory_hashes: dict[str, dict[str, str]] = defaultdict(dict)
        self._memory_strings: dict[str, str] = {}
        self._lock = asyncio.Lock()

        try:
            import redis.asyncio as redis  # type: ignore

            self._client = redis.from_url(redis_url, decode_responses=True)
        except Exception:
            self._client = None

    async def get(self, key: str) -> str | None:
        if self._client:
            try:
                return await self._client.get(key)
            except Exception:
                pass
        return self._memory_strings.get(key)

    async def setex(self, key: str, ttl_seconds: int, value: str) -> None:
        if self._client:
            try:
                await self._client.setex(key, ttl_seconds, value)
                return
            except Exception:
                pass
        self._memory_strings[key] = value

    async def rpush(self, key: str, value: str) -> int:
        if self._client:
            try:
                return int(await self._client.rpush(key, value))
            except Exception:
                pass
        async with self._lock:
            self._memory_lists[key].append(value)
            return len(self._memory_lists[key])

    async def lrange(self, key: str, start: int, end: int) -> list[str]:
        if self._client:
            try:
                items = await self._client.lrange(key, start, end)
                return [str(x) for x in items]
            except Exception:
                pass
        items = self._memory_lists.get(key, [])
        if end == -1:
            return items[start:]
        return items[start : end + 1]

    async def ltrim(self, key: str, start: int, end: int) -> None:
        if self._client:
            try:
                await self._client.ltrim(key, start, end)
                return
            except Exception:
                pass
        async with self._lock:
            items = self._memory_lists.get(key, [])
            if end == -1:
                self._memory_lists[key] = items[start:]
            else:
                self._memory_lists[key] = items[start : end + 1]

    async def expire(self, key: str, ttl_seconds: int) -> bool:
        if self._client:
            try:
                return bool(await self._client.expire(key, ttl_seconds))
            except Exception:
                pass
        return True

    async def hset(self, key: str, mapping: dict[str, str]) -> int:
        if self._client:
            try:
                return int(await self._client.hset(key, mapping=mapping))
            except Exception:
                pass
        async with self._lock:
            self._memory_hashes[key].update(mapping)
        return len(mapping)

    async def hgetall(self, key: str) -> dict[str, str]:
        if self._client:
            try:
                data = await self._client.hgetall(key)
                return {str(k): str(v) for k, v in data.items()}
            except Exception:
                pass
        return dict(self._memory_hashes.get(key, {}))

    def pubsub(self) -> Any:
        if self._client:
            try:
                return self._client.pubsub()
            except Exception:
                pass

        class _DummyPubSub:
            async def subscribe(self, *args: Any, **kwargs: Any) -> None:
                return None

            async def unsubscribe(self, *args: Any, **kwargs: Any) -> None:
                return None

            async def listen(self):
                while True:
                    await asyncio.sleep(5)
                    yield {"type": "noop", "data": ""}

        return _DummyPubSub()
