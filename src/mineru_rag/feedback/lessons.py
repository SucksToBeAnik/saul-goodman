"""Lessons: the reusable signals extracted from operator edits.

A Lesson is the atomic unit of learning. We support four types corresponding
to our four feedback channels:

  - STYLE         : phrasing/tone preferences. Apply globally to the drafter prompt.
  - DOMAIN        : "when discussing X, always Y" rules. Retrieved at draft time.
  - FEW_SHOT      : a concrete (task, evidence, edited_claim) example. Retrieved
                    at draft time for similar tasks.
  - CITATION_TRUST: per-chunk trust signal. Applied during reranking.

Each lesson has:
  - structured form (for filtering, aggregation, citation lookup)
  - natural-language form (what gets injected into prompts)
  - confidence (starts low, rises with corroboration)
  - scope (global | source | chunk) so we apply at the right level
  - provenance (which trace_id and edit produced it)

Storage: JSONL, append-only. Simple, auditable, easy to revoke
individual lessons by line removal.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from ..config import settings


class LessonType(str, Enum):
    STYLE = "style"
    DOMAIN = "domain"
    FEW_SHOT = "few_shot"
    CITATION_TRUST = "citation_trust"


class LessonScope(str, Enum):
    GLOBAL = "global"      # applies to every draft
    SOURCE = "source"      # applies only to drafts touching this source doc
    CHUNK = "chunk"        # applies only to this specific chunk (id)


@dataclass
class Lesson:
    """A single reusable lesson extracted from an edit."""

    type: LessonType
    scope: LessonScope
    natural_language: str         # human-readable rule, used in prompts
    structured: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.3       # 0-1; "use immediately but flagged" baseline
    sightings: int = 1            # how many edits corroborate this lesson
    active: bool = True
    # Provenance
    trace_ids: list[str] = field(default_factory=list)
    scope_target: str | None = None   # source filename or chunk id, if applicable
    # Identity / housekeeping
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def fingerprint(self) -> str:
        """Stable hash used to detect corroborating duplicates.

        Two lessons are considered the same if they share type, scope,
        scope_target, and a normalized form of the natural-language rule.
        Few-shot examples are never deduplicated (each is its own data point).
        """
        if self.type == LessonType.FEW_SHOT:
            return self.id  # no merging
        key = "|".join(
            [
                self.type.value,
                self.scope.value,
                str(self.scope_target or ""),
                _normalize(self.natural_language),
            ]
        )
        return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]

    def boost(self, trace_id: str) -> None:
        """Record another sighting; raise confidence with diminishing returns."""
        if trace_id not in self.trace_ids:
            self.trace_ids.append(trace_id)
        self.sightings += 1
        # Conservative concave growth: 1→0.3, 2→0.5, 3→0.65, 5→0.8, 10→0.95
        self.confidence = min(0.95, 1.0 - 0.7 / self.sightings)
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["type"] = self.type.value
        d["scope"] = self.scope.value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Lesson":
        data = dict(data)
        data["type"] = LessonType(data["type"])
        data["scope"] = LessonScope(data["scope"])
        return cls(**data)


def _normalize(s: str) -> str:
    return " ".join((s or "").lower().split())


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #


class LessonStore:
    """JSONL-backed lesson store with deduplication-via-corroboration."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(
            path or (settings.traces_dir.parent / "lessons" / "lessons.jsonl")
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lessons: list[Lesson] = []
        self._load()

    # ----- public API --------------------------------------------------- #

    def add(self, lesson: Lesson) -> Lesson:
        """Add a lesson; if an equivalent exists, boost it instead."""
        if lesson.type != LessonType.FEW_SHOT:
            fp = lesson.fingerprint()
            for existing in self._lessons:
                if existing.fingerprint() == fp:
                    src = lesson.trace_ids[0] if lesson.trace_ids else ""
                    existing.boost(src)
                    self._persist()
                    return existing
        self._lessons.append(lesson)
        self._persist()
        return lesson

    def add_many(self, lessons: list[Lesson]) -> list[Lesson]:
        return [self.add(l) for l in lessons]

    def all(self) -> list[Lesson]:
        return list(self._lessons)

    def active(self) -> list[Lesson]:
        return [l for l in self._lessons if l.active]

    def by_type(self, t: LessonType) -> list[Lesson]:
        return [l for l in self._lessons if l.active and l.type == t]

    def deactivate(self, lesson_id: str) -> bool:
        """Soft-delete a lesson by id."""
        for l in self._lessons:
            if l.id == lesson_id:
                l.active = False
                l.updated_at = datetime.now(timezone.utc).isoformat()
                self._persist()
                return True
        return False

    def stats(self) -> dict[str, Any]:
        active = self.active()
        return {
            "total": len(self._lessons),
            "active": len(active),
            "by_type": {
                t.value: sum(1 for l in active if l.type == t)
                for t in LessonType
            },
        }

    # ----- persistence -------------------------------------------------- #

    def _load(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    self._lessons.append(Lesson.from_dict(json.loads(line)))
                except Exception:
                    continue

    def _persist(self) -> None:
        # Rewrite whole file. Lessons grow slowly; this stays cheap.
        with open(self.path, "w", encoding="utf-8") as f:
            for l in self._lessons:
                f.write(json.dumps(l.to_dict(), ensure_ascii=False) + "\n")