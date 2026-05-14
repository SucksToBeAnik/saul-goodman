"""Persisted, inspectable trace of every drafting run.

A trace captures everything you'd need to answer "why did this draft say
that?": the original task, the queries used, the evidence retrieved with
its source provenance, the structured claims with citations, and (if run)
the faithfulness audit. Stored as JSON, one file per run.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import settings
from ..generation.auditor import AuditReport
from ..generation.drafter import Draft
from ..generation.evidence_pack import EvidencePack


@dataclass
class DraftingTrace:
    task: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    queries_used: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    draft: dict[str, Any] = field(default_factory=dict)
    audit: dict[str, Any] | None = None
    rendered: str = ""

    @classmethod
    def from_run(
        cls,
        task: str,
        queries_used: list[str],
        evidence: EvidencePack,
        draft: Draft,
        audit: AuditReport | None = None,
    ) -> "DraftingTrace":
        return cls(
            task=task,
            queries_used=queries_used,
            evidence=evidence.to_dict(),
            draft=draft.to_dict(),
            audit=audit.to_dict() if audit else None,
            rendered=draft.render_prose(),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, directory: Path | None = None) -> Path:
        directory = Path(directory or settings.traces_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"trace_{self.trace_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, path: Path) -> "DraftingTrace":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)