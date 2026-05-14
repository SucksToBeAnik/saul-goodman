"""Tie the editor UI, capture, and lesson extraction together.

Used both by:
  - `scripts/edit_trace.py <id>` (post-hoc editing)
  - `scripts/draft.py` (immediately after a draft is produced)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..generation.evidence_pack import Evidence, EvidencePack
from ..inspection.trace import DraftingTrace
from .capture import CapturedEdits, capture_edits
from .extractor import LessonExtractor
from .lessons import Lesson, LessonStore
from .server import serve_editor


@dataclass
class ReviewResult:
    saved: bool
    captured: CapturedEdits | None = None
    lessons: list[Lesson] = None
    edited_trace_path: Path | None = None
    message: str = ""


def _rehydrate_evidence_pack(trace: DraftingTrace) -> EvidencePack:
    """Rebuild EvidencePack from a saved trace for the extractor's use."""
    items = []
    for ev in trace.evidence:
        items.append(
            Evidence(
                id=ev.get("id", ""),
                chunk_id=ev.get("chunk_id", ""),
                text=ev.get("text", ""),
                source=ev.get("source", ""),
                page=ev.get("page"),
                headings=ev.get("headings", ""),
                block_type=ev.get("block_type", "text"),
                score=ev.get("score", 0.0),
                metadata=ev.get("metadata", {}),
            )
        )
    return EvidencePack(items=items)


def review_trace(
    trace: DraftingTrace,
    learn_default: bool = True,
    open_browser: bool = True,
) -> ReviewResult:
    """Open the editor for a trace and process the operator's edits."""
    # Build claims payload — we use what's already on disk.
    claims = trace.draft.get("claims", [])
    evidence = trace.evidence

    state: dict[str, Any] = {}

    def _on_save(payload: dict[str, Any]) -> str:
        # The UI tells us explicit deletions, but capture_edits already
        # derives deletions from absent original_indices. We trust the UI
        # representation: `edited_claims` is the final list, with
        # `original_index` set on preserved claims.
        edited_claims = payload.get("edited_claims", [])
        learn = bool(payload.get("learn", learn_default))

        captured = capture_edits(
            trace_id=trace.trace_id,
            task=trace.task,
            original_claims=claims,
            edited_claims=edited_claims,
        )
        state["captured"] = captured

        lessons: list[Lesson] = []
        if learn and not captured.is_no_op():
            try:
                extractor = LessonExtractor()
                pack = _rehydrate_evidence_pack(trace)
                lessons = extractor.extract(captured, pack)
                store = LessonStore()
                store.add_many(lessons)
                state["lessons"] = lessons
            except Exception as e:
                state["extract_error"] = str(e)

        # Persist the edited draft alongside the original trace.
        edited_path = _save_edited_trace(trace, edited_claims, captured)
        state["edited_trace_path"] = edited_path

        summary = captured.summary()
        lesson_count = len(state.get("lessons", []) or [])
        return (
            f"Captured edits: {summary}. "
            f"Lessons learned: {lesson_count}. "
            f"Saved to {edited_path.name}."
        )

    server_result = serve_editor(
        trace_id=trace.trace_id,
        task=trace.task,
        claims=claims,
        evidence=evidence,
        on_save=_on_save,
        open_browser=open_browser,
    )

    return ReviewResult(
        saved=server_result.saved,
        captured=state.get("captured"),
        lessons=state.get("lessons", []) or [],
        edited_trace_path=state.get("edited_trace_path"),
        message=("Saved" if server_result.saved else "Cancelled"),
    )


def _save_edited_trace(
    trace: DraftingTrace,
    edited_claims: list[dict[str, Any]],
    captured: CapturedEdits,
) -> Path:
    """Write `trace_<id>_edited.json` alongside the original."""
    from ..config import settings

    out_dir = Path(settings.traces_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"trace_{trace.trace_id}_edited.json"
    payload = {
        "trace_id": trace.trace_id,
        "task": trace.task,
        "original_claims": trace.draft.get("claims", []),
        "edited_claims": edited_claims,
        "captured": captured.to_dict(),
        "evidence_pack_size": len(trace.evidence),
    }
    import json as _json
    path.write_text(_json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path