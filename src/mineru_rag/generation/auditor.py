"""Faithfulness auditor: independently verify each claim against its evidence.

After drafting, we run a second pass: for each (claim, cited evidence),
ask a separate LLM call "does this evidence fully support this claim?"
This catches the most embarrassing failure mode (LLM cites evidence but
states something the evidence doesn't actually say).

The auditor is intentionally a separate prompt and ideally a separate
model — if the same model both writes and self-audits, the audit is much
weaker.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

import ollama
from pydantic import BaseModel, ValidationError

from ..config import settings
from .drafter import Claim, Draft
from .evidence_pack import EvidencePack


Verdict = Literal["supported", "partial", "unsupported", "no_evidence"]


class VerdictSchema(BaseModel):
    verdict: Literal["supported", "partial", "unsupported"]
    rationale: str = ""


@dataclass
class AuditedClaim:
    claim: Claim
    verdict: Verdict
    rationale: str = ""

    def to_dict(self) -> dict:
        return {
            "claim": self.claim.to_dict(),
            "verdict": self.verdict,
            "rationale": self.rationale,
        }


@dataclass
class AuditReport:
    audited: list[AuditedClaim]

    @property
    def faithfulness_score(self) -> float:
        """Fraction of claims that are fully supported. 0.0 - 1.0."""
        if not self.audited:
            return 0.0
        supported = sum(1 for a in self.audited if a.verdict == "supported")
        return supported / len(self.audited)

    def summary(self) -> dict[str, int | float]:
        counts: dict[str, int] = {
            "supported": 0,
            "partial": 0,
            "unsupported": 0,
            "no_evidence": 0,
        }
        for a in self.audited:
            counts[a.verdict] = counts.get(a.verdict, 0) + 1
        return {
            **counts,
            "total": len(self.audited),
            "faithfulness_score": round(self.faithfulness_score, 3),
        }

    def to_dict(self) -> dict:
        return {
            "audited": [a.to_dict() for a in self.audited],
            "summary": self.summary(),
        }


SYSTEM_PROMPT = """You are a strict fact-checker. Given a claim and the
evidence cited for it, decide whether the evidence supports the claim.

Verdicts:
- "supported": the evidence directly and fully states the claim.
- "partial": the evidence relates to the claim but doesn't fully state it,
  OR the claim adds details not in the evidence.
- "unsupported": the evidence does not support the claim, or contradicts it.

Be strict on numbers and proper nouns — if a number in the claim differs
from the evidence, the verdict is unsupported.

Output ONLY valid JSON: {"verdict": "...", "rationale": "<one sentence>"}.
"""


class FaithfulnessAuditor:
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
    ) -> None:
        self.model = model or settings.ollama_auditor_model
        self.client = ollama.Client(host=host or settings.ollama_host)

    def audit(self, draft: Draft, evidence: EvidencePack) -> AuditReport:
        audited = []
        by_id = evidence.by_id
        for claim in draft.claims:
            if not claim.valid_citations:
                audited.append(
                    AuditedClaim(
                        claim=claim,
                        verdict="no_evidence",
                        rationale="Claim has no valid evidence citations.",
                    )
                )
                continue

            cited_text = "\n\n".join(
                f"[{cid}] {by_id[cid].text}"
                for cid in claim.valid_citations
                if cid in by_id
            )
            verdict, rationale = self._verify_one(claim.text, cited_text)
            audited.append(
                AuditedClaim(claim=claim, verdict=verdict, rationale=rationale)
            )
        return AuditReport(audited=audited)

    def _verify_one(self, claim_text: str, cited_text: str) -> tuple[Verdict, str]:
        user_prompt = (
            f"Claim:\n{claim_text}\n\nEvidence:\n{cited_text}\n\n"
            "Respond with JSON only."
        )
        try:
            resp = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                format="json",
                options={"temperature": 0.0},
            )
        except Exception as e:
            return "unsupported", f"Auditor error: {e}"

        try:
            data = json.loads(resp["message"]["content"])
            parsed = VerdictSchema.model_validate(data)
            return parsed.verdict, parsed.rationale
        except (json.JSONDecodeError, ValidationError) as e:
            return "unsupported", f"Could not parse auditor output: {e}"