"""Evidence pack: format retrieved hits as inspectable evidence.

Each retained chunk gets a short stable ID (E1, E2, ...) used in both:
  - The prompt sent to the LLM
  - The structured output the LLM produces

This is the connecting tissue that makes claim-by-claim attribution work.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..retrieval.reranker import RankedHit


@dataclass
class Evidence:
    """A single piece of evidence shown to the drafter."""

    id: str                   # E1, E2, ...
    chunk_id: str             # original chunk id in Chroma
    text: str                 # the chunk's text (what the model sees)
    source: str               # document filename
    page: int | None
    headings: str
    block_type: str           # "text" | "table" | "image" | "equation"
    score: float              # reranker score
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source": self.source,
            "page": self.page,
            "headings": self.headings,
            "block_type": self.block_type,
            "score": self.score,
            "metadata": self.metadata,
        }


@dataclass
class EvidencePack:
    """Collection of Evidence items, addressable by ID."""

    items: list[Evidence]

    @property
    def by_id(self) -> dict[str, Evidence]:
        return {e.id: e for e in self.items}

    def render_for_prompt(self, max_chars_per_evidence: int = 1200) -> str:
        """Format the pack for inclusion in an LLM prompt."""
        blocks = []
        for e in self.items:
            header = (
                f"[{e.id}] source={e.source} page={e.page} "
                f"type={e.block_type}"
            )
            if e.headings:
                header += f" section={e.headings}"
            text = e.text
            if len(text) > max_chars_per_evidence:
                text = text[: max_chars_per_evidence - 3] + "..."
            blocks.append(f"{header}\n{text}")
        return "\n\n---\n\n".join(blocks)

    def to_dict(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.items]


def build_evidence_pack(hits: list[RankedHit]) -> EvidencePack:
    """Convert retriever hits into a numbered EvidencePack."""
    items = []
    for i, h in enumerate(hits, start=1):
        meta = h.metadata or {}
        items.append(
            Evidence(
                id=f"E{i}",
                chunk_id=h.id,
                text=h.text,
                source=str(meta.get("source", "")),
                page=meta.get("page"),
                headings=str(meta.get("headings", "")),
                block_type=str(meta.get("block_type", "text")),
                score=h.score,
                metadata=meta,
            )
        )
    return EvidencePack(items=items)