from __future__ import annotations

import math
from typing import Any


class VectorStore:
    """Minimal vector store wrapper with in-memory fallback.

    For production, plug pgvector/managed vector DB here.
    """

    def __init__(self, pg_connection_string: str) -> None:
        self.pg_connection_string = pg_connection_string
        self._memory_docs: list[dict[str, Any]] = []

    async def upsert(self, docs: list[dict[str, Any]]) -> None:
        # Simple replace/update behavior for fallback mode
        for d in docs:
            doc_id = d.get('id')
            if doc_id is None:
                continue
            idx = next((i for i, x in enumerate(self._memory_docs) if x.get('id') == doc_id), None)
            if idx is None:
                self._memory_docs.append(d)
            else:
                self._memory_docs[idx] = d

    async def similarity_search(
        self,
        embedding: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not self._memory_docs:
            return []

        filters = filters or {}
        candidates = [d for d in self._memory_docs if self._matches_filters(d, filters)]

        scored: list[tuple[float, dict[str, Any]]] = []
        for doc in candidates:
            vec = doc.get('embedding')
            if not isinstance(vec, list) or not vec:
                # fallback heuristic if vector missing
                score = 0.0
            else:
                score = self._cosine_similarity(embedding, vec)
            scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        out = []
        for _, doc in scored[:top_k]:
            clean = {k: v for k, v in doc.items() if k != 'embedding'}
            out.append(clean)
        return out

    def _matches_filters(self, doc: dict[str, Any], filters: dict[str, Any]) -> bool:
        for k, v in filters.items():
            if v is None:
                continue
            if doc.get(k) != v:
                return False
        return True

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        n = min(len(a), len(b))
        if n == 0:
            return 0.0
        dot = sum(a[i] * b[i] for i in range(n))
        na = math.sqrt(sum(a[i] * a[i] for i in range(n)))
        nb = math.sqrt(sum(b[i] * b[i] for i in range(n)))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)
