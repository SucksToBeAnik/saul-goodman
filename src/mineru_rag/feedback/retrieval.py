"""Retrieve relevant lessons for a new drafting task.

How each lesson type flows into the pipeline:

  - STYLE          → all active style lessons go into the drafter system
                     prompt (cheap, small in number).
  - DOMAIN         → embed each domain lesson once; at draft time, retrieve
                     top-N by semantic similarity to the task.
  - FEW_SHOT       → embed each few-shot lesson's task; at draft time,
                     retrieve top-N by task similarity.
  - CITATION_TRUST → not retrieved here — applied directly inside the
                     reranker via a chunk_id → delta lookup.

The first time this is called, it builds an in-memory embedding index of
the lessons (small; even 1000 lessons fit easily in memory). The index is
invalidated and rebuilt whenever the lesson store changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..embedder import Embedder
from .lessons import Lesson, LessonStore, LessonType


@dataclass
class LessonRetrievalResult:
    style: list[Lesson]
    domain: list[Lesson]
    few_shot: list[Lesson]
    citation_trust: dict[str, float]  # chunk_id → cumulative delta


class LessonRetriever:
    """Composes lesson lookups for a new drafting task."""

    def __init__(
        self,
        store: LessonStore | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.store = store or LessonStore()
        self.embedder = embedder or Embedder()
        self._domain_cache: tuple[list[Lesson], np.ndarray] | None = None
        self._few_shot_cache: tuple[list[Lesson], np.ndarray] | None = None
        self._cache_signature: tuple[int, str] | None = None

    def retrieve(
        self,
        task: str,
        source_filter: str | None = None,
        max_domain: int = 5,
        max_few_shot: int = 2,
    ) -> LessonRetrievalResult:
        self._maybe_rebuild_cache()

        # Style: take all active, filter to global or matching source
        style = self._scoped_active(LessonType.STYLE, source_filter)

        # Domain & few-shot: semantic retrieval
        task_vec = np.array(self.embedder.embed_one(task), dtype=np.float32)

        domain = self._semantic_top_k(
            self._domain_cache, task_vec, max_domain, source_filter
        )
        few_shot = self._semantic_top_k(
            self._few_shot_cache, task_vec, max_few_shot, source_filter
        )

        # Citation trust: just collapse all active trust lessons by chunk
        trust: dict[str, float] = {}
        for l in self.store.by_type(LessonType.CITATION_TRUST):
            cid = l.scope_target or l.structured.get("chunk_id")
            delta = float(l.structured.get("delta", 0.0))
            if not cid:
                continue
            # Weight delta by confidence so unconfirmed lessons move the
            # needle less than corroborated ones.
            trust[cid] = trust.get(cid, 0.0) + delta * l.confidence

        return LessonRetrievalResult(
            style=style,
            domain=domain,
            few_shot=few_shot,
            citation_trust=trust,
        )

    # ----- internals --------------------------------------------------- #

    def _scoped_active(
        self, t: LessonType, source_filter: str | None
    ) -> list[Lesson]:
        out: list[Lesson] = []
        for l in self.store.by_type(t):
            if l.scope.value == "global":
                out.append(l)
            elif l.scope.value == "source" and source_filter:
                if l.scope_target == source_filter:
                    out.append(l)
            # chunk-scoped style/domain doesn't make sense; skip
        return out

    def _semantic_top_k(
        self,
        cache: tuple[list[Lesson], np.ndarray] | None,
        task_vec: np.ndarray,
        k: int,
        source_filter: str | None,
    ) -> list[Lesson]:
        if not cache:
            return []
        lessons, matrix = cache
        if matrix.size == 0:
            return []
        scores = matrix @ task_vec  # cosine (vectors are normalized)
        # filter by scope/source
        keep_idx = [
            i for i, l in enumerate(lessons)
            if l.scope.value == "global"
            or (l.scope.value == "source" and l.scope_target == source_filter)
        ]
        if not keep_idx:
            return []
        scored = sorted(
            keep_idx,
            key=lambda i: float(scores[i]) * (0.5 + 0.5 * lessons[i].confidence),
            reverse=True,
        )
        return [lessons[i] for i in scored[:k]]

    def _maybe_rebuild_cache(self) -> None:
        """Rebuild embedding cache if the store changed."""
        all_ls = self.store.all()
        signature = (
            len(all_ls),
            ",".join(sorted(l.id for l in all_ls if l.active))[:200],
        )
        if signature == self._cache_signature:
            return
        self._cache_signature = signature

        domain = [
            l for l in all_ls
            if l.active and l.type == LessonType.DOMAIN
        ]
        few = [
            l for l in all_ls
            if l.active and l.type == LessonType.FEW_SHOT
        ]

        def _build(lessons: list[Lesson], text_fn) -> tuple[list[Lesson], np.ndarray]:
            if not lessons:
                return lessons, np.zeros((0, 0), dtype=np.float32)
            vecs = self.embedder.embed([text_fn(l) for l in lessons])
            return lessons, np.array(vecs, dtype=np.float32)

        self._domain_cache = _build(domain, lambda l: l.natural_language)
        self._few_shot_cache = _build(
            few,
            lambda l: l.structured.get("task", l.natural_language),
        )


# --------------------------------------------------------------------------- #
# Prompt-building helpers (used by the drafter)
# --------------------------------------------------------------------------- #


def format_lessons_for_prompt(result: LessonRetrievalResult) -> str:
    """Render retrieved lessons as a prompt fragment for the drafter."""
    parts: list[str] = []

    if result.style:
        parts.append("Style rules learned from prior operator edits:")
        for l in result.style:
            flag = "" if l.confidence >= 0.6 else " (low-confidence)"
            parts.append(f"- {l.natural_language}{flag}")

    if result.domain:
        parts.append("\nDomain guidance from prior operator edits:")
        for l in result.domain:
            flag = "" if l.confidence >= 0.6 else " (low-confidence)"
            parts.append(f"- {l.natural_language}{flag}")

    if result.few_shot:
        parts.append("\nReference examples of good claims from prior edits:")
        for l in result.few_shot:
            ex_task = l.structured.get("task", "")
            ex_claim = l.structured.get("claim_text", "")
            parts.append(f"- Task: {ex_task[:200]}\n  Good claim: {ex_claim}")

    return "\n".join(parts).strip()