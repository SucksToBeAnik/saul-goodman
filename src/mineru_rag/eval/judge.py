"""LLM judge for support evaluation.

Three jobs, each with its own prompt:
  1. claim_support: given a claim + cited evidence, return supported/partial/unsupported
  2. claim_in_corpus: if the cited evidence doesn't support the claim, did ANY
     retrieved evidence in the document set support it? (Distinguishes
     "wrong citation" from "made it up.")
  3. fact_present: given an expected fact + the full draft, is the fact present?

We use the auditor's existing prompt style (strict JSON, low temperature) but
with a *bigger* model than the drafter — typically qwen2.5:14b. Self-judging
is the weakest setup and inflates scores noticeably; we explicitly warn if
the judge and drafter models match.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from typing import Literal

import ollama
from pydantic import BaseModel, ValidationError

from ..config import settings


Verdict = Literal["supported", "partial", "unsupported"]


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


class _VerdictOut(BaseModel):
    verdict: Verdict
    rationale: str = ""


class _CorpusOut(BaseModel):
    found: bool
    rationale: str = ""


class _FactOut(BaseModel):
    present: bool
    matching_claim_index: int = -1
    rationale: str = ""


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #


@dataclass
class ClaimSupportResult:
    verdict: Verdict
    rationale: str
    in_corpus: bool | None = None        # only set when verdict != supported
    corpus_rationale: str = ""


@dataclass
class FactRecallResult:
    fact: str
    present: bool
    matching_claim_index: int = -1
    rationale: str = ""


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #


_VERDICT_SYSTEM = """You are a strict factual fact-checker.

Given a CLAIM and the EVIDENCE the drafter cited for it, decide whether the
evidence supports the claim.

Verdicts:
- "supported": evidence directly and fully states the claim.
- "partial": evidence relates but doesn't fully state the claim, OR claim adds
  details (qualifications, modal verbs, certainty) the evidence doesn't justify.
- "unsupported": evidence does not support the claim, or contradicts it.

Be strict on numbers, dates, and proper nouns. If the claim says "$1.5M" and
evidence says "$1.2M", the verdict is unsupported. If the claim says "the court
held" and evidence says "the court considered", the verdict is partial.

Output ONLY: {"verdict": "...", "rationale": "<one short sentence>"}.
"""


_CORPUS_SYSTEM = """You are checking whether a CLAIM is supported by ANY of
several SOURCE PASSAGES from the same document set (the drafter may have cited
the wrong passage).

Decide: does any passage support the claim?
- found=true: at least one passage states the claim.
- found=false: no passage supports the claim. The claim was likely fabricated.

Be strict on numbers, dates, and proper nouns.

Output ONLY: {"found": true|false, "rationale": "<one short sentence>"}.
"""


_FACT_SYSTEM = """You are checking whether an EXPECTED FACT appears anywhere
in a DRAFT consisting of numbered claims.

Decide:
- present=true: at least one claim in the draft states the expected fact
  (allow paraphrase, but numbers and proper nouns must match).
- present=false: the fact is not stated by any claim.

If present, set matching_claim_index to the 1-based index of the best-matching
claim. Otherwise -1.

Output ONLY: {"present": true|false, "matching_claim_index": N, "rationale": "<one sentence>"}.
"""


# --------------------------------------------------------------------------- #
# Judge
# --------------------------------------------------------------------------- #


class SupportJudge:
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        warn_self_judging: bool = True,
    ) -> None:
        self.model = model or settings.ollama_judge_model
        self.client = ollama.Client(host=host or settings.ollama_host)
        if warn_self_judging and self.model == settings.ollama_drafter_model:
            warnings.warn(
                f"Eval judge model ({self.model}) is the same as the drafter. "
                f"Self-judging inflates support scores. Set OLLAMA_JUDGE_MODEL "
                f"to a different, ideally larger model (e.g. qwen2.5:14b).",
                RuntimeWarning,
                stacklevel=2,
            )

    # ----- claim → verdict against cited evidence ---------------------- #

    def claim_support(self, claim: str, cited_evidence: str) -> ClaimSupportResult:
        if not cited_evidence.strip():
            return ClaimSupportResult(
                verdict="unsupported",
                rationale="No evidence cited.",
            )
        user = f"CLAIM:\n{claim}\n\nEVIDENCE:\n{cited_evidence}\n\nRespond with JSON only."
        data = self._chat(_VERDICT_SYSTEM, user)
        try:
            parsed = _VerdictOut.model_validate(data)
            return ClaimSupportResult(verdict=parsed.verdict, rationale=parsed.rationale)
        except ValidationError as e:
            return ClaimSupportResult(verdict="unsupported", rationale=f"Judge parse failed: {e}")

    # ----- claim → exists anywhere in corpus? -------------------------- #

    def claim_in_corpus(self, claim: str, passages: list[str]) -> tuple[bool, str]:
        if not passages:
            return False, "No passages provided to search."
        body = "\n\n---\n\n".join(f"[P{i+1}]\n{p}" for i, p in enumerate(passages))
        user = f"CLAIM:\n{claim}\n\nSOURCE PASSAGES:\n{body}\n\nRespond with JSON only."
        data = self._chat(_CORPUS_SYSTEM, user)
        try:
            parsed = _CorpusOut.model_validate(data)
            return parsed.found, parsed.rationale
        except ValidationError as e:
            return False, f"Judge parse failed: {e}"

    # ----- expected fact → present in draft? --------------------------- #

    def fact_in_draft(self, fact: str, claims: list[str]) -> FactRecallResult:
        if not claims:
            return FactRecallResult(fact=fact, present=False, rationale="Draft is empty.")
        body = "\n".join(f"[{i+1}] {c}" for i, c in enumerate(claims))
        user = f"EXPECTED FACT:\n{fact}\n\nDRAFT CLAIMS:\n{body}\n\nRespond with JSON only."
        data = self._chat(_FACT_SYSTEM, user)
        try:
            parsed = _FactOut.model_validate(data)
            return FactRecallResult(
                fact=fact,
                present=parsed.present,
                matching_claim_index=parsed.matching_claim_index,
                rationale=parsed.rationale,
            )
        except ValidationError as e:
            return FactRecallResult(fact=fact, present=False, rationale=f"Judge parse failed: {e}")

    # ----- low-level ollama call --------------------------------------- #

    def _chat(self, system: str, user: str) -> dict:
        try:
            resp = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                format="json",
                options={"temperature": 0.0},
            )
            return json.loads(resp["message"]["content"])
        except Exception as e:
            print(f"[judge] Ollama call failed: {e}")
            return {}