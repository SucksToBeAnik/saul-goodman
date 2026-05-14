"""Extract Lessons from captured edits.

The hard part: deciding *what* kind of signal an edit represents. A
character-level diff isn't enough. We use an LLM to classify each edit
into our four lesson types (or none), with the original evidence in
context so it can tell "fact correction" from "stylistic rewrite."

We also extract some lessons *without* an LLM where the signal is
mechanical (citation added/removed → citation trust adjustment).
"""

from __future__ import annotations

import json
from typing import Any

import ollama
from pydantic import BaseModel, Field, ValidationError

from ..config import settings
from ..generation.evidence_pack import EvidencePack
from .capture import CapturedEdits, ClaimEdit, EditOp
from .lessons import Lesson, LessonScope, LessonType


# --------------------------------------------------------------------------- #
# LLM output schema
# --------------------------------------------------------------------------- #


class _LessonProposal(BaseModel):
    type: str = Field(description="one of: style, domain, none")
    natural_language: str = Field(default="")
    scope: str = Field(default="global", description="global | source")
    rationale: str = Field(default="")


class _LessonProposals(BaseModel):
    proposals: list[_LessonProposal] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Extractor
# --------------------------------------------------------------------------- #


SYSTEM_PROMPT = """You analyze one operator edit to a model-generated claim
and extract REUSABLE LESSONS that should affect future drafts.

A lesson must generalize beyond this single sentence. Good examples:
  - "Always specify the test set when reporting BLEU scores."
  - "Prefer 'uses' over 'utilizes'."
  - "Include training-cost units (FLOPs) when comparing model efficiency."
  - "When citing tables, name the column explicitly."

NOT lessons:
  - "Change 40.4 to 40.5"  (specific fact patch, not reusable)
  - "Remove this sentence"  (specific to this draft)
  - "Make it longer"        (vague)

Lesson types:
  - "style":  phrasing, tone, word choice, voice. Apply globally.
  - "domain": domain-specific knowledge or content rules. Apply when the
              same topic comes up.
  - "none":   the edit doesn't yield a generalizable lesson.

Output STRICT JSON only:
{
  "proposals": [
    {
      "type": "style" | "domain" | "none",
      "natural_language": "<one sentence, imperative voice>",
      "scope": "global" | "source",
      "rationale": "<why this generalizes>"
    }
  ]
}

If the edit yields no reusable lesson, output: {"proposals": [{"type": "none"}]}.
Be conservative: 0 or 1 lesson per edit is typical. Two is rare. Never more.
"""


class LessonExtractor:
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
    ) -> None:
        self.model = model or settings.ollama_drafter_model
        self.client = ollama.Client(host=host or settings.ollama_host)

    def extract(
        self,
        captured: CapturedEdits,
        evidence: EvidencePack | None = None,
    ) -> list[Lesson]:
        """Convert all edits in a session into Lessons."""
        out: list[Lesson] = []
        evidence_by_id = evidence.by_id if evidence else {}

        for edit in captured.edits:
            # Mechanical signals (no LLM needed)
            out.extend(
                self._mechanical_lessons(
                    edit=edit,
                    trace_id=captured.trace_id,
                    evidence_by_id=evidence_by_id,
                )
            )
            # Semantic signals (LLM)
            if edit.op in (EditOp.MODIFIED, EditOp.ADDED):
                out.extend(
                    self._semantic_lessons(
                        edit=edit,
                        task=captured.task,
                        trace_id=captured.trace_id,
                        evidence_by_id=evidence_by_id,
                    )
                )
            # Few-shot: every kept-after-modification or added claim becomes
            # a positive example for future similar tasks.
            if edit.op in (EditOp.MODIFIED, EditOp.ADDED) and edit.edited_text:
                out.append(
                    self._few_shot_lesson(
                        edit=edit, task=captured.task, trace_id=captured.trace_id
                    )
                )

        return out

    # ----- mechanical signals ------------------------------------------ #

    def _mechanical_lessons(
        self,
        edit: ClaimEdit,
        trace_id: str,
        evidence_by_id: dict[str, Any],
    ) -> list[Lesson]:
        """Citation trust adjustments derived from operator behavior.

        Rules (heuristic):
          - DELETED claim with cited evidence: those chunks lose trust.
          - MODIFIED claim with citation REMOVED: that chunk loses trust.
          - KEPT/MODIFIED claim with citation ADDED by operator: chunk
            gains trust.
        """
        out: list[Lesson] = []

        def _trust_lesson(chunk_id: str, delta: float, reason: str) -> Lesson:
            ev = evidence_by_id.get(chunk_id)
            target = getattr(ev, "chunk_id", chunk_id) if ev else chunk_id
            source = getattr(ev, "source", "") if ev else ""
            phrasing = (
                f"Operator {'removed' if delta < 0 else 'added'} citation for "
                f"chunk {target} ({source}): {reason}"
            )
            return Lesson(
                type=LessonType.CITATION_TRUST,
                scope=LessonScope.CHUNK,
                scope_target=target,
                natural_language=phrasing,
                structured={"chunk_id": target, "delta": delta, "reason": reason},
                trace_ids=[trace_id],
            )

        if edit.op == EditOp.DELETED:
            for eid in edit.original_evidence_ids:
                out.append(_trust_lesson(eid, -0.2, "claim deleted by operator"))
        elif edit.op == EditOp.MODIFIED:
            for eid in edit.citations_removed():
                out.append(_trust_lesson(eid, -0.15, "citation removed by operator"))
            for eid in edit.citations_added():
                out.append(_trust_lesson(eid, +0.15, "citation added by operator"))

        return out

    # ----- semantic signals -------------------------------------------- #

    def _semantic_lessons(
        self,
        edit: ClaimEdit,
        task: str,
        trace_id: str,
        evidence_by_id: dict[str, Any],
    ) -> list[Lesson]:
        """Use the LLM to extract style or domain rules from a single edit."""
        cited_text = "\n\n".join(
            f"[{eid}] {getattr(evidence_by_id.get(eid), 'text', '')[:400]}"
            for eid in (
                edit.edited_evidence_ids
                if edit.edited_evidence_ids
                else edit.original_evidence_ids
            )
            if eid in evidence_by_id
        )

        user_prompt = (
            f"Drafting task:\n{task}\n\n"
            f"Original model claim:\n{edit.original_text or '(none — operator added this claim)'}\n\n"
            f"Operator's edited claim:\n{edit.edited_text}\n\n"
            f"Evidence available to the original model:\n{cited_text or '(none)'}\n\n"
            f"Extract 0-2 lessons. Respond with JSON only."
        )

        try:
            resp = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                format="json",
                options={"temperature": 0.2},
            )
        except Exception as e:
            print(f"[extractor] Ollama failed: {e}")
            return []

        raw = resp["message"]["content"]
        try:
            parsed = _LessonProposals.model_validate(json.loads(raw))
        except (json.JSONDecodeError, ValidationError) as e:
            print(f"[extractor] Parse failed: {e}")
            return []

        out: list[Lesson] = []
        for prop in parsed.proposals:
            t = prop.type.strip().lower()
            if t not in ("style", "domain"):
                continue
            nl = prop.natural_language.strip()
            if not nl:
                continue
            ltype = LessonType.STYLE if t == "style" else LessonType.DOMAIN
            scope_str = prop.scope.strip().lower()
            scope = (
                LessonScope.SOURCE if scope_str == "source" else LessonScope.GLOBAL
            )
            scope_target = None
            if scope == LessonScope.SOURCE:
                # Pick the source of the most-cited evidence
                sources = [
                    getattr(evidence_by_id.get(eid), "source", "")
                    for eid in (edit.edited_evidence_ids or edit.original_evidence_ids)
                ]
                sources = [s for s in sources if s]
                if sources:
                    scope_target = max(set(sources), key=sources.count)
                else:
                    scope = LessonScope.GLOBAL
            out.append(
                Lesson(
                    type=ltype,
                    scope=scope,
                    scope_target=scope_target,
                    natural_language=nl,
                    structured={"rationale": prop.rationale},
                    trace_ids=[trace_id],
                )
            )
        return out

    # ----- few-shot examples ------------------------------------------- #

    def _few_shot_lesson(
        self, edit: ClaimEdit, task: str, trace_id: str
    ) -> Lesson:
        """A concrete example pair — useful for retrieval-augmented prompts."""
        return Lesson(
            type=LessonType.FEW_SHOT,
            scope=LessonScope.GLOBAL,
            natural_language=(
                f"For task: {task[:120]}\n"
                f"A good claim is: {edit.edited_text}"
            ),
            structured={
                "task": task,
                "claim_text": edit.edited_text,
                "evidence_ids": edit.edited_evidence_ids,
                "confidence": edit.edited_confidence,
                "op": edit.op.value,
                "original_text": edit.original_text,
            },
            confidence=0.5,  # few-shots are inherently single-sighting
            trace_ids=[trace_id],
        )