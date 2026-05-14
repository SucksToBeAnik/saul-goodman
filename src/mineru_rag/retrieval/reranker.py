"""Reciprocal Rank Fusion + cross-encoder reranking.

RRF: combine multiple ranked lists into one by summing 1/(k + rank).
The constant k (default 60) controls how much weight low-ranked items get;
60 is the literature standard.

Reranker: cross-encoders score (query, document) pairs together rather than
embedding each independently. They're slower but vastly more accurate at
distinguishing "actually relevant" from "merely similar." We retrieve top-N
with hybrid, then rerank to top-K.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import torch
from sentence_transformers import CrossEncoder

from ..config import settings


@dataclass
class RankedHit:
    """Unified result format from any retriever or fusion step."""

    id: str
    text: str
    metadata: dict[str, Any]
    score: float
    # Provenance: which retriever(s) returned this, and at what rank
    sources: dict[str, int] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Reciprocal Rank Fusion
# --------------------------------------------------------------------------- #


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[Any]],
    k: int | None = None,
    get_id=lambda h: h.id,
    get_text=lambda h: getattr(h, "text", ""),
    get_metadata=lambda h: getattr(h, "metadata", {}),
) -> list[RankedHit]:
    """Merge multiple ranked lists into one via RRF.

    Args:
        ranked_lists: {retriever_name: [hit, hit, ...]} ordered best-first.
        k: RRF damping constant (default from settings, typically 60).
        get_id / get_text / get_metadata: accessors so this works with any
            hit object shape.

    Returns:
        Single fused list, sorted by RRF score descending.
    """
    k = k or settings.rrf_k
    fused: dict[str, RankedHit] = {}

    for source_name, hits in ranked_lists.items():
        for rank, hit in enumerate(hits, start=1):
            hid = get_id(hit)
            rrf_score = 1.0 / (k + rank)
            if hid in fused:
                fused[hid].score += rrf_score
                fused[hid].sources[source_name] = rank
            else:
                fused[hid] = RankedHit(
                    id=hid,
                    text=get_text(hit),
                    metadata=dict(get_metadata(hit)),
                    score=rrf_score,
                    sources={source_name: rank},
                )

    out = list(fused.values())
    out.sort(key=lambda h: h.score, reverse=True)
    return out


# --------------------------------------------------------------------------- #
# Cross-encoder reranker
# --------------------------------------------------------------------------- #


def _pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str) -> CrossEncoder:
    device = _pick_device()
    print(f"[reranker] Loading {model_name} on {device}...")
    return CrossEncoder(model_name, device=device)


class Reranker:
    """Cross-encoder reranker. Scores (query, doc) pairs and resorts."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.reranker_model
        self.model = _load_cross_encoder(self.model_name)

    def rerank(
        self,
        query: str,
        hits: list[RankedHit],
        top_k: int | None = None,
        trust_deltas: dict[str, float] | None = None,
    ) -> list[RankedHit]:
        """Rerank `hits` for `query`, return top_k by cross-encoder score.

        Args:
            trust_deltas: optional {chunk_id: delta} adjustments from
                operator-edit feedback. Each chunk's score is shifted by
                its delta before final sorting. Deltas should typically
                be in the range [-0.5, +0.5] — the cross-encoder score
                scale is roughly that of a logit, so 0.1 is a meaningful
                nudge but not a steamroll.
        """
        if not hits:
            return []
        top_k = top_k or settings.rerank_top_k
        trust_deltas = trust_deltas or {}

        pairs = [(query, h.text) for h in hits]
        scores = self.model.predict(
            pairs,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        rescored: list[RankedHit] = []
        for h, s in zip(hits, scores):
            adjusted = float(s) + trust_deltas.get(h.id, 0.0)
            rescored.append(
                RankedHit(
                    id=h.id,
                    text=h.text,
                    metadata=h.metadata,
                    score=adjusted,
                    sources={**h.sources, "rerank_prefusion_score": 0},
                )
            )
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored[:top_k]