"""Chroma DB interface.

Uses a persistent local Chroma client. We pass our own embeddings rather
than relying on Chroma's built-in embedder, so we control the model and
batching behavior explicitly.
"""

from __future__ import annotations

from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from .chunker import Chunk
from .config import settings


class VectorStore:
    """Wrapper around a persistent Chroma collection."""

    def __init__(
        self,
        collection_name: str | None = None,
        persist_dir: str | None = None,
    ) -> None:
        persist_dir = str(persist_dir or settings.chroma_persist_dir)
        collection_name = collection_name or settings.chroma_collection

        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        # cosine matches sentence-transformers' normalized output.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ----- writes ---------------------------------------------------------- #

    def upsert(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        batch_size: int = 256,
    ) -> int:
        """Upsert chunks + embeddings. Returns count upserted."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatched lengths: {len(chunks)} chunks, "
                f"{len(embeddings)} embeddings"
            )
        if not chunks:
            return 0

        total = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            batch_embs = embeddings[i : i + batch_size]
            self.collection.upsert(
                ids=[c.id for c in batch],
                embeddings=batch_embs,
                documents=[c.raw_text for c in batch],
                metadatas=[c.metadata for c in batch],
            )
            total += len(batch)
        return total

    def delete_by_source(self, source: str) -> None:
        """Remove all chunks belonging to a given source document."""
        self.collection.delete(where={"source": source})

    # ----- reads ----------------------------------------------------------- #

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Nearest-neighbor search. Returns flat list of result dicts."""
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
        )
        # Chroma returns parallel lists wrapped in an outer list per query.
        ids = result["ids"][0]
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result["distances"][0]

        return [
            {
                "id": id_,
                "text": doc,
                "metadata": meta,
                "distance": dist,
                "score": 1.0 - dist,  # cosine distance -> similarity
            }
            for id_, doc, meta, dist in zip(ids, docs, metas, dists)
        ]

    def count(self) -> int:
        return self.collection.count()