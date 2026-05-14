"""Hybrid retrieval: dense + BM25, fused via RRF, then cross-encoder reranked.

Usage:
    retriever = HybridRetriever()
    hits = retriever.retrieve("what is the BLEU score for Deep-Att?", top_k=5)
    for h in hits:
        print(h.score, h.metadata.get("source"), h.text[:80])
"""

from __future__ import annotations

from typing import Any

from ..config import settings
from ..embedder import Embedder
from ..vector_store import VectorStore
from .bm25 import BM25Index, BM25Hit
from .reranker import RankedHit, Reranker, reciprocal_rank_fusion


class HybridRetriever:
    """Two-stage retrieval: hybrid recall + cross-encoder precision."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        bm25: BM25Index | None = None,
        reranker: Reranker | None = None,
        auto_build_bm25: bool = True,
    ) -> None:
        self.embedder = embedder or Embedder()
        self.store = store or VectorStore()
        self.bm25 = bm25 or BM25Index()
        if auto_build_bm25:
            n = self.bm25.load_or_build(self.store)
            print(f"[retriever] BM25 index ready with {n} docs")
        self.reranker = reranker or Reranker()

    # ----- single-query retrieval ---------------------------------------- #

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        dense_k: int | None = None,
        bm25_k: int | None = None,
        where: dict[str, Any] | None = None,
        rerank: bool = True,
    ) -> list[RankedHit]:
        """Single-query retrieval. Returns reranked top_k hits."""
        top_k = top_k or settings.rerank_top_k
        dense_k = dense_k or settings.dense_top_k
        bm25_k = bm25_k or settings.bm25_top_k

        # 1. Dense
        dense_hits = self._dense_retrieve(query, dense_k, where)
        # 2. BM25
        bm25_hits = self.bm25.query(query, top_k=bm25_k, where=where)

        # 3. Fuse via RRF
        fused = reciprocal_rank_fusion(
            {"dense": dense_hits, "bm25": bm25_hits}
        )

        # 4. Rerank
        if rerank and fused:
            return self.reranker.rerank(query, fused, top_k=top_k)
        return fused[:top_k]

    # ----- multi-query retrieval (for query planner output) -------------- #

    def retrieve_multi(
        self,
        queries: list[str],
        top_k: int | None = None,
        dense_k: int | None = None,
        bm25_k: int | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[RankedHit]:
        """Run several queries, fuse all of their results into one ranking.

        Strategy: gather each query's pre-rerank fused list, then RRF across
        all of them. Rerank once at the end against the ORIGINAL drafting
        intent (joined queries) to get final ordering.
        """
        top_k = top_k or settings.rerank_top_k
        dense_k = dense_k or settings.dense_top_k
        bm25_k = bm25_k or settings.bm25_top_k

        per_query_lists: dict[str, list[RankedHit]] = {}
        for i, q in enumerate(queries):
            dense_hits = self._dense_retrieve(q, dense_k, where)
            bm25_hits = self.bm25.query(q, top_k=bm25_k, where=where)
            fused = reciprocal_rank_fusion(
                {"dense": dense_hits, "bm25": bm25_hits}
            )
            per_query_lists[f"q{i}"] = fused

        # Cross-query fusion
        combined = reciprocal_rank_fusion(per_query_lists)

        # Final rerank against a representative query (concat of all)
        rerank_query = " ".join(queries)
        return self.reranker.rerank(rerank_query, combined, top_k=top_k)

    # ----- internals ----------------------------------------------------- #

    def _dense_retrieve(
        self, query: str, top_k: int, where: dict[str, Any] | None
    ) -> list[RankedHit]:
        emb = self.embedder.embed_one(query)
        # Chroma's where clause requires special handling for multi-key filters.
        where_clause = self._compile_where(where)
        raw = self.store.collection.query(
            query_embeddings=[emb],
            n_results=top_k,
            where=where_clause,
        )
        ids = raw["ids"][0]
        docs = raw["documents"][0]
        metas = raw["metadatas"][0]
        dists = raw["distances"][0]
        return [
            RankedHit(
                id=id_,
                text=doc,
                metadata=meta,
                score=1.0 - dist,
                sources={"dense": rank + 1},
            )
            for rank, (id_, doc, meta, dist) in enumerate(
                zip(ids, docs, metas, dists)
            )
        ]

    @staticmethod
    def _compile_where(where: dict[str, Any] | None) -> dict[str, Any] | None:
        if not where:
            return None
        if len(where) == 1:
            return where
        return {"$and": [{k: v} for k, v in where.items()]}