"""BM25 keyword retrieval, persisted to disk and kept in sync with Chroma.

Why BM25 alongside dense retrieval:
    Dense embeddings are great at semantics but weak at proper nouns, rare
    terms, model names, numbers — exactly the things drafting tasks often
    hinge on. BM25 (lexical, TF-IDF-derived) is the opposite. Combining
    them via Reciprocal Rank Fusion gives both signals their say.

Design choice: we don't try to incrementally update the BM25 index; we
rebuild it from Chroma's contents. Rebuilding takes ~seconds even for
tens of thousands of chunks, and it's the simplest way to guarantee the
two stores stay in sync.
"""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from ..config import settings
from ..vector_store import VectorStore


# Cheap tokenizer: lowercase, split on non-alphanumeric, drop very short tokens.
# Keeps numbers and underscored terms, drops punctuation noise. Good enough
# for BM25; we explicitly don't lemmatize (proper nouns matter).
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-\.]*")


def tokenize(text: str) -> list[str]:
    """Simple lexical tokenizer for BM25. Lowercases, keeps numbers/dots."""
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


@dataclass
class BM25Hit:
    id: str
    text: str
    metadata: dict[str, Any]
    score: float


class BM25Index:
    """In-memory BM25 index with pickle persistence."""

    INDEX_FILENAME = "bm25_index.pkl"

    def __init__(self, persist_dir: Path | None = None) -> None:
        self.persist_dir = Path(persist_dir or settings.bm25_persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.bm25: BM25Okapi | None = None
        self.ids: list[str] = []
        self.docs: list[str] = []
        self.metas: list[dict[str, Any]] = []

    # ----- build / load -------------------------------------------------- #

    def build_from_chroma(self, store: VectorStore | None = None) -> int:
        """Pull all docs from Chroma and (re)build the BM25 index."""
        store = store or VectorStore()
        # Chroma's collection.get() without ids returns everything (in pages
        # internally, but the API hands you the whole list).
        result = store.collection.get(include=["documents", "metadatas"])
        self.ids = list(result["ids"])
        self.docs = list(result["documents"])
        self.metas = list(result["metadatas"])

        if not self.docs:
            self.bm25 = None
            return 0

        tokenized = [tokenize(d) for d in self.docs]
        self.bm25 = BM25Okapi(tokenized)
        self.save()
        return len(self.docs)

    def save(self) -> None:
        path = self.persist_dir / self.INDEX_FILENAME
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "bm25": self.bm25,
                    "ids": self.ids,
                    "docs": self.docs,
                    "metas": self.metas,
                },
                f,
            )

    def load(self) -> bool:
        path = self.persist_dir / self.INDEX_FILENAME
        if not path.exists():
            return False
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.bm25 = state["bm25"]
        self.ids = state["ids"]
        self.docs = state["docs"]
        self.metas = state["metas"]
        return True

    def load_or_build(self, store: VectorStore | None = None) -> int:
        """Load from disk if present, otherwise build from Chroma."""
        if self.load():
            return len(self.docs)
        return self.build_from_chroma(store)

    # ----- query --------------------------------------------------------- #

    def query(
        self,
        text: str,
        top_k: int = 30,
        where: dict[str, Any] | None = None,
    ) -> list[BM25Hit]:
        """Return top-k BM25 hits, optionally filtered by metadata."""
        if self.bm25 is None or not self.docs:
            return []

        tokens = tokenize(text)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)

        # Filter by metadata if requested (cheap linear scan; small N).
        if where:
            allowed_idx = [
                i for i, m in enumerate(self.metas) if _matches(m, where)
            ]
        else:
            allowed_idx = list(range(len(self.docs)))

        scored = [(i, float(scores[i])) for i in allowed_idx]
        scored.sort(key=lambda t: t[1], reverse=True)
        scored = [t for t in scored if t[1] > 0][:top_k]

        return [
            BM25Hit(
                id=self.ids[i],
                text=self.docs[i],
                metadata=self.metas[i],
                score=s,
            )
            for i, s in scored
        ]


def _matches(metadata: dict[str, Any], where: dict[str, Any]) -> bool:
    """Tiny subset of Chroma's `where` semantics — equality only."""
    for k, v in where.items():
        if metadata.get(k) != v:
            return False
    return True