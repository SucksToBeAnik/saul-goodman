"""Deterministic numeric and date exact-match check.

LLM judges often miss tiny digit-level errors ('$1.2M' vs '$1.5M'). This
module gives us a separate, non-LLM pass: extract every number and date
from each claim, then verify it appears in the cited evidence.

Caveat: we only flag a number/date as 'mismatched' when we have evidence
to check it against. Uncited claims are handled separately by the support
judge.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .dataset import extract_dates, extract_numbers


@dataclass
class ExactnessCheck:
    claim_text: str
    numbers: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    numbers_matched: list[str] = field(default_factory=list)
    numbers_mismatched: list[str] = field(default_factory=list)
    dates_matched: list[str] = field(default_factory=list)
    dates_mismatched: list[str] = field(default_factory=list)

    @property
    def has_mismatch(self) -> bool:
        return bool(self.numbers_mismatched or self.dates_mismatched)

    def to_dict(self) -> dict:
        return {
            "numbers": self.numbers,
            "dates": self.dates,
            "numbers_matched": self.numbers_matched,
            "numbers_mismatched": self.numbers_mismatched,
            "dates_matched": self.dates_matched,
            "dates_mismatched": self.dates_mismatched,
            "has_mismatch": self.has_mismatch,
        }


def check_exactness(claim_text: str, cited_evidence_text: str) -> ExactnessCheck:
    """Return per-claim numeric/date matching report.

    `cited_evidence_text` should be the concatenation of all chunks cited
    by the claim. We normalize both sides before comparing.
    """
    claim_nums = extract_numbers(claim_text)
    claim_dates = extract_dates(claim_text)
    ev_nums = set(extract_numbers(cited_evidence_text))
    ev_dates = set(extract_dates(cited_evidence_text))

    nums_matched = [n for n in claim_nums if n in ev_nums]
    nums_mismatched = [n for n in claim_nums if n not in ev_nums]
    dates_matched = [d for d in claim_dates if d in ev_dates]
    dates_mismatched = [d for d in claim_dates if d not in ev_dates]

    return ExactnessCheck(
        claim_text=claim_text,
        numbers=claim_nums,
        dates=claim_dates,
        numbers_matched=nums_matched,
        numbers_mismatched=nums_mismatched,
        dates_matched=dates_matched,
        dates_mismatched=dates_mismatched,
    )