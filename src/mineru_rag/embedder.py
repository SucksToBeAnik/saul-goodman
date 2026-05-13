"""Embedding model wrapper.

Uses sentence-transformers locally.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from sentence_transformers import SentenceTransformer

from .config import settings


@lru_cache(maxsize=2)
def _load_model(model_name: str) -> SentenceTransformer:
    """Load the embedding model once and cache it."""
    device = _pick_device()
    print(f"[embedder] Loading {model_name} on {device}...")
    return SentenceTransformer(model_name, device=device)


def _pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Embedder:
    """Thin wrapper around sentence-transformers with batched encode."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.embedding_model
        self.model = _load_model(self.model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(
        self,
        texts: list[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> list[list[float]]:
        """Embed a list of texts. Returns list of float vectors."""
        if not texts:
            return []

        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=len(texts) > 50,
            convert_to_numpy=True,
        )
        return vectors.tolist()

    def embed_one(self, text: str, normalize: bool = True) -> list[float]:
        """Embed a single text. Convenience wrapper."""
        return self.embed([text], normalize=normalize)[0]