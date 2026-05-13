"""Query interface over the ingested vector store."""

from __future__ import annotations

from typing import Any

from .embedder import Embedder
from .vector_store import VectorStore


class Searcher:
    """Stateful searcher that keeps the embedder and store warm."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
    ) -> None:
        self.embedder = embedder or Embedder()
        self.store = store or VectorStore()

    def search(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        block_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search with optional metadata filters.

        Args:
            query: Natural-language query.
            top_k: How many results to return.
            source: Restrict to a single source document (filename).
            block_type: Restrict to "text" | "table" | "image" | "equation".
        """
        where: dict[str, Any] = {}
        if source:
            where["source"] = source
        if block_type:
            where["block_type"] = block_type
        # Chroma needs `$and` only if there are multiple filters.
        where_clause = None
        if len(where) == 1:
            where_clause = where
        elif len(where) > 1:
            where_clause = {"$and": [{k: v} for k, v in where.items()]}

        query_emb = self.embedder.embed_one(query)
        return self.store.query(query_emb, top_k=top_k, where=where_clause)