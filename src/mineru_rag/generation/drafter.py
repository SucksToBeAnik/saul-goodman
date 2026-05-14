"""Grounded drafter: Ollama produces structured output where every claim
references the evidence that supports it.

Output schema (enforced via format="json" and prompt):
    {
      "claims": [
        {
          "text": "The Transformer (big) achieves 41.0 BLEU on EN-FR.",
          "evidence_ids": ["E3"],
          "confidence": "high"   // "high" | "medium" | "low"
        },
        ...
      ]
    }

After generation we validate every cited evidence_id actually exists in the
evidence pack, drop unsupported claims (or mark them), and render to prose.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

import ollama
from pydantic import BaseModel, Field, ValidationError

from ..config import settings
from .evidence_pack import EvidencePack


# --------------------------------------------------------------------------- #
# Schema for parsing LLM output
# --------------------------------------------------------------------------- #


class ClaimSchema(BaseModel):
    text: str
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"


class DraftSchema(BaseModel):
    claims: list[ClaimSchema] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Internal result types
# --------------------------------------------------------------------------- #


@dataclass
class Claim:
    """One structured claim plus post-validation status."""

    text: str
    evidence_ids: list[str]
    confidence: Literal["high", "medium", "low"]
    valid_citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)

    @property
    def is_grounded(self) -> bool:
        """A claim is grounded if it has at least one valid citation."""
        return len(self.valid_citations) > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "evidence_ids": self.evidence_ids,
            "valid_citations": self.valid_citations,
            "invalid_citations": self.invalid_citations,
            "confidence": self.confidence,
            "is_grounded": self.is_grounded,
        }


@dataclass
class Draft:
    """Full grounded draft + diagnostics."""

    task: str
    claims: list[Claim]
    raw_response: str
    parse_error: str | None = None

    def render_prose(self, citation_format: str = "[{ids}]") -> str:
        """Render as readable prose with inline citation markers."""
        parts = []
        for c in self.claims:
            if c.valid_citations:
                marker = citation_format.format(ids=",".join(c.valid_citations))
                parts.append(f"{c.text.rstrip('.')} {marker}.")
            else:
                # Ungrounded claim: still show, but mark it visibly
                parts.append(f"{c.text.rstrip('.')} [UNGROUNDED].")
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "claims": [c.to_dict() for c in self.claims],
            "rendered": self.render_prose(),
            "parse_error": self.parse_error,
        }


# --------------------------------------------------------------------------- #
# Drafter
# --------------------------------------------------------------------------- #


SYSTEM_PROMPT = """You are a careful research writer. You draft answers
strictly grounded in provided evidence.

Hard rules:
1. Every claim MUST cite at least one evidence ID (E1, E2, ...) that
   directly supports it.
2. If the evidence does not address part of the task, say so honestly with
   confidence "low" and no evidence_ids — do NOT invent facts.
3. Quote numbers, names, and technical terms exactly as they appear in the
   evidence. Do not paraphrase numbers.
4. Prefer multiple claims with focused citations over one long claim with
   many citations.
5. Output ONLY valid JSON matching the requested schema. No prose outside
   the JSON.
"""


def _build_user_prompt(task: str, evidence_text: str) -> str:
    return f"""Drafting task:
{task}

Evidence (each item begins with [E#] followed by source metadata):

{evidence_text}

Produce a JSON object with this exact schema:
{{
  "claims": [
    {{
      "text": "<one factual sentence>",
      "evidence_ids": ["E1", "E3"],
      "confidence": "high" | "medium" | "low"
    }}
  ]
}}

Remember:
- Cite ONLY evidence IDs that appear above.
- Each claim is one sentence.
- Numbers must be copied verbatim from evidence.
- If you cannot fully address the task with the given evidence, include a
  claim with empty evidence_ids and confidence "low" stating what is
  missing.
"""


class GroundedDrafter:
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
    ) -> None:
        self.model = model or settings.ollama_drafter_model
        self.client = ollama.Client(host=host or settings.ollama_host)

    def draft(
        self,
        task: str,
        evidence: EvidencePack,
        lessons_prompt: str = "",
        temperature: float = 0.1,
    ) -> Draft:
        """Generate a structured grounded draft for the task.

        Args:
            task: drafting task.
            evidence: numbered evidence pack.
            lessons_prompt: optional formatted lessons string to inject
                (style rules + domain guidance + few-shot examples).
                Pass "" when no lessons are available.
        """
        if not evidence.items:
            return Draft(
                task=task,
                claims=[
                    Claim(
                        text="No evidence was retrieved for this task.",
                        evidence_ids=[],
                        confidence="low",
                    )
                ],
                raw_response="",
            )

        system_prompt = SYSTEM_PROMPT
        if lessons_prompt.strip():
            system_prompt = (
                SYSTEM_PROMPT
                + "\n\nAdditional guidance learned from prior operator edits:\n"
                + lessons_prompt.strip()
            )

        user_prompt = _build_user_prompt(task, evidence.render_for_prompt())

        try:
            resp = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                format="json",
                options={"temperature": temperature},
            )
        except Exception as e:
            return Draft(
                task=task,
                claims=[],
                raw_response="",
                parse_error=f"Ollama call failed: {e}",
            )

        raw = resp["message"]["content"]
        return self._parse_and_validate(task, raw, evidence)

    # ----- parse + validate ---------------------------------------------- #

    def _parse_and_validate(
        self, task: str, raw: str, evidence: EvidencePack
    ) -> Draft:
        """Parse JSON, validate schema, validate that cited IDs exist."""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            return Draft(
                task=task,
                claims=[],
                raw_response=raw,
                parse_error=f"JSON decode error: {e}",
            )

        try:
            parsed = DraftSchema.model_validate(data)
        except ValidationError as e:
            return Draft(
                task=task,
                claims=[],
                raw_response=raw,
                parse_error=f"Schema error: {e}",
            )

        valid_ids = set(evidence.by_id.keys())
        claims: list[Claim] = []
        for c in parsed.claims:
            cited = [cid.strip() for cid in c.evidence_ids if cid.strip()]
            valid = [cid for cid in cited if cid in valid_ids]
            invalid = [cid for cid in cited if cid not in valid_ids]
            claims.append(
                Claim(
                    text=c.text.strip(),
                    evidence_ids=cited,
                    confidence=c.confidence,
                    valid_citations=valid,
                    invalid_citations=invalid,
                )
            )

        return Draft(task=task, claims=claims, raw_response=raw)