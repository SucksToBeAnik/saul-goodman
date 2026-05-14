"""Claim-level diff between original draft and edited draft.

We don't want a character-level diff — we want to know which logical claims
were KEPT, MODIFIED, DELETED, or ADDED. That's the only level at which the
edit becomes a useful learning signal.

Matching strategy: each original claim has a stable index (its position).
The edited draft carries those indices forward when a claim is preserved
(possibly modified). New claims have no index; deleted claims simply
disappear from the edited draft. This is enforced by the UI — the operator
can edit text in place, add new rows, or delete rows, but the system
tracks identity via row IDs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from enum import Enum
from typing import Any


class EditOp(str, Enum):
    KEPT = "kept"
    MODIFIED = "modified"
    DELETED = "deleted"
    ADDED = "added"


@dataclass
class ClaimEdit:
    """A single edit operation on one claim."""

    op: EditOp
    # Original claim (None for ADDED)
    original_text: str | None = None
    original_evidence_ids: list[str] = field(default_factory=list)
    original_confidence: str | None = None
    # Edited claim (None for DELETED)
    edited_text: str | None = None
    edited_evidence_ids: list[str] = field(default_factory=list)
    edited_confidence: str | None = None
    # Position in the edited draft (None for DELETED)
    position: int | None = None
    # Bookkeeping
    similarity: float = 1.0  # text similarity for MODIFIED claims

    def text_changed(self) -> bool:
        if self.original_text is None or self.edited_text is None:
            return False
        return self.original_text.strip() != self.edited_text.strip()

    def citations_changed(self) -> bool:
        if self.op in (EditOp.ADDED, EditOp.DELETED):
            return False
        return set(self.original_evidence_ids) != set(self.edited_evidence_ids)

    def citations_added(self) -> list[str]:
        return list(set(self.edited_evidence_ids) - set(self.original_evidence_ids))

    def citations_removed(self) -> list[str]:
        return list(set(self.original_evidence_ids) - set(self.edited_evidence_ids))

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op.value,
            "original_text": self.original_text,
            "original_evidence_ids": self.original_evidence_ids,
            "original_confidence": self.original_confidence,
            "edited_text": self.edited_text,
            "edited_evidence_ids": self.edited_evidence_ids,
            "edited_confidence": self.edited_confidence,
            "position": self.position,
            "similarity": self.similarity,
            "text_changed": self.text_changed(),
            "citations_changed": self.citations_changed(),
            "citations_added": self.citations_added(),
            "citations_removed": self.citations_removed(),
        }


@dataclass
class CapturedEdits:
    """All claim edits from one review session."""

    trace_id: str
    task: str
    edits: list[ClaimEdit] = field(default_factory=list)

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {op.value: 0 for op in EditOp}
        for e in self.edits:
            counts[e.op.value] += 1
        return counts

    def is_no_op(self) -> bool:
        """True if operator made no meaningful changes."""
        for e in self.edits:
            if e.op != EditOp.KEPT:
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "task": self.task,
            "summary": self.summary(),
            "edits": [e.to_dict() for e in self.edits],
        }


def capture_edits(
    trace_id: str,
    task: str,
    original_claims: list[dict[str, Any]],
    edited_claims: list[dict[str, Any]],
) -> CapturedEdits:
    """Diff edited_claims against original_claims at the claim level.

    Each edited claim has an `original_index` field set by the UI:
      - integer: corresponds to that position in original_claims
      - None:    this is a brand-new claim (ADDED)

    Any original claim whose index never appears in `edited_claims` is DELETED.
    """
    edits: list[ClaimEdit] = []
    seen_original_indices: set[int] = set()

    for pos, ec in enumerate(edited_claims):
        orig_idx = ec.get("original_index")
        if orig_idx is None:
            # ADDED
            edits.append(
                ClaimEdit(
                    op=EditOp.ADDED,
                    edited_text=ec.get("text", ""),
                    edited_evidence_ids=list(ec.get("evidence_ids", [])),
                    edited_confidence=ec.get("confidence", "medium"),
                    position=pos,
                )
            )
            continue

        if not (0 <= orig_idx < len(original_claims)):
            # Malformed — treat as ADDED
            edits.append(
                ClaimEdit(
                    op=EditOp.ADDED,
                    edited_text=ec.get("text", ""),
                    edited_evidence_ids=list(ec.get("evidence_ids", [])),
                    edited_confidence=ec.get("confidence", "medium"),
                    position=pos,
                )
            )
            continue

        seen_original_indices.add(orig_idx)
        oc = original_claims[orig_idx]
        sim = _text_similarity(oc.get("text", ""), ec.get("text", ""))
        same_text = oc.get("text", "").strip() == ec.get("text", "").strip()
        same_cites = set(oc.get("valid_citations") or oc.get("evidence_ids", [])) == set(
            ec.get("evidence_ids", [])
        )
        op = EditOp.KEPT if (same_text and same_cites) else EditOp.MODIFIED
        edits.append(
            ClaimEdit(
                op=op,
                original_text=oc.get("text", ""),
                original_evidence_ids=list(
                    oc.get("valid_citations") or oc.get("evidence_ids", [])
                ),
                original_confidence=oc.get("confidence"),
                edited_text=ec.get("text", ""),
                edited_evidence_ids=list(ec.get("evidence_ids", [])),
                edited_confidence=ec.get("confidence", "medium"),
                position=pos,
                similarity=sim,
            )
        )

    # Anything in original not referenced is DELETED
    for i, oc in enumerate(original_claims):
        if i in seen_original_indices:
            continue
        edits.append(
            ClaimEdit(
                op=EditOp.DELETED,
                original_text=oc.get("text", ""),
                original_evidence_ids=list(
                    oc.get("valid_citations") or oc.get("evidence_ids", [])
                ),
                original_confidence=oc.get("confidence"),
            )
        )

    return CapturedEdits(trace_id=trace_id, task=task, edits=edits)


def _text_similarity(a: str, b: str) -> float:
    """Fast ratio for MODIFIED similarity bookkeeping."""
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.strip(), b.strip()).ratio()