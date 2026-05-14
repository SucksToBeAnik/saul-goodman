"""Run a support-eval over a dataset.

For each question:
  1. Generate a draft via the existing pipeline (with options to disable lessons,
     audit, etc., so the same dataset can A/B test configurations).
  2. For each claim in the draft:
       a. If cited: judge support against the cited evidence (3-way).
       b. If unsupported/partial: ask the judge whether the claim exists
          anywhere in the retrieved evidence pack (misattribution vs hallucination).
       c. Run deterministic numeric/date exactness check.
  3. Optionally run per-fact recall against the dataset's expected_facts.
  4. For answerable=false questions, flag any non-trivial claims as
     "should have refused".
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import settings
from ..generation.evidence_pack import EvidencePack
from ..pipeline import DraftingPipeline, DraftingResult
from .dataset import EvalDataset, EvalQuestion
from .exactness import ExactnessCheck, check_exactness
from .judge import ClaimSupportResult, FactRecallResult, SupportJudge


# --------------------------------------------------------------------------- #
# Per-claim and per-question result types
# --------------------------------------------------------------------------- #


@dataclass
class ClaimEvalRecord:
    claim_index: int                          # 1-based
    claim_text: str
    cited_evidence_ids: list[str]
    has_citations: bool
    support: dict[str, Any]                   # ClaimSupportResult as dict
    exactness: dict[str, Any]                 # ExactnessCheck as dict
    # Final categorization for reporting
    category: str                             # supported | partial | unsupported | uncited | refused

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QuestionEvalRecord:
    question_id: str
    question: str
    answerable: bool
    draft_rendered: str
    trace_path: str
    n_claims: int
    claims: list[ClaimEvalRecord] = field(default_factory=list)
    expected_facts: list[str] = field(default_factory=list)
    fact_recall: list[dict[str, Any]] = field(default_factory=list)
    # negative-question handling
    should_have_refused: bool = False
    refused: bool = False                     # True if draft cleanly says "not stated"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "answerable": self.answerable,
            "draft_rendered": self.draft_rendered,
            "trace_path": self.trace_path,
            "n_claims": self.n_claims,
            "claims": [c.to_dict() for c in self.claims],
            "expected_facts": self.expected_facts,
            "fact_recall": self.fact_recall,
            "should_have_refused": self.should_have_refused,
            "refused": self.refused,
            "error": self.error,
        }


@dataclass
class EvalRun:
    run_id: str
    dataset_name: str
    started_at: str
    finished_at: str = ""
    drafter_model: str = ""
    judge_model: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    questions: list[QuestionEvalRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "dataset_name": self.dataset_name,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "drafter_model": self.drafter_model,
            "judge_model": self.judge_model,
            "config": self.config,
            "questions": [q.to_dict() for q in self.questions],
            "aggregate": self.aggregate(),
        }

    # ----- aggregate metrics ------------------------------------------- #

    def aggregate(self) -> dict[str, Any]:
        all_claims = [c for q in self.questions for c in q.claims]
        n = len(all_claims)
        cats: dict[str, int] = {}
        for c in all_claims:
            cats[c.category] = cats.get(c.category, 0) + 1

        # support score: fraction of claims with "supported" verdict
        supported_n = cats.get("supported", 0)
        # strict score: of claims with citations, fraction supported
        cited = [c for c in all_claims if c.has_citations]
        strict_supported = sum(1 for c in cited if c.category == "supported")

        # numeric/date exactness rollup
        n_nums = sum(len(c.exactness.get("numbers", [])) for c in all_claims)
        nums_mismatched = sum(
            len(c.exactness.get("numbers_mismatched", [])) for c in all_claims
        )
        n_dates = sum(len(c.exactness.get("dates", [])) for c in all_claims)
        dates_mismatched = sum(
            len(c.exactness.get("dates_mismatched", [])) for c in all_claims
        )

        # fact recall
        total_facts = 0
        facts_present = 0
        for q in self.questions:
            for fr in q.fact_recall:
                total_facts += 1
                if fr.get("present"):
                    facts_present += 1

        # refusal correctness on negative questions
        negatives = [q for q in self.questions if q.should_have_refused]
        refused_n = sum(1 for q in negatives if q.refused)

        def _frac(num: int, den: int) -> float:
            return round(num / den, 3) if den else 0.0

        return {
            "n_questions": len(self.questions),
            "n_claims": n,
            "categories": cats,
            "support_score": _frac(supported_n, n),
            "strict_support_score": _frac(strict_supported, len(cited)),
            "uncited_rate": _frac(cats.get("uncited", 0), n),
            "numeric_exact_match": {
                "checked": n_nums,
                "mismatched": nums_mismatched,
                "rate": _frac(n_nums - nums_mismatched, n_nums),
            },
            "date_exact_match": {
                "checked": n_dates,
                "mismatched": dates_mismatched,
                "rate": _frac(n_dates - dates_mismatched, n_dates),
            },
            "fact_recall": {
                "expected": total_facts,
                "present": facts_present,
                "rate": _frac(facts_present, total_facts),
            },
            "refusal_correctness": {
                "negative_questions": len(negatives),
                "correctly_refused": refused_n,
                "rate": _frac(refused_n, len(negatives)),
            },
        }


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #


@dataclass
class EvalConfig:
    use_lessons: bool = True
    use_planner: bool = True
    run_audit: bool = False           # we have our own judge; don't double-pay
    top_k: int = 8
    fact_recall: bool = True
    judge_model: str | None = None


class SupportEvaluator:
    """Runs one EvalDataset against the full pipeline and grades it."""

    def __init__(
        self,
        pipeline: DraftingPipeline | None = None,
        judge: SupportJudge | None = None,
        config: EvalConfig | None = None,
    ) -> None:
        self.config = config or EvalConfig()
        self.pipeline = pipeline or DraftingPipeline(
            use_planner=self.config.use_planner,
            run_audit=self.config.run_audit,
            use_lessons=self.config.use_lessons,
        )
        self.judge = judge or SupportJudge(model=self.config.judge_model)

    def evaluate(self, dataset: EvalDataset) -> EvalRun:
        settings.ensure_dirs()
        started = datetime.now(timezone.utc).isoformat()
        run = EvalRun(
            run_id=uuid.uuid4().hex[:12],
            dataset_name=dataset.name,
            started_at=started,
            drafter_model=settings.ollama_drafter_model,
            judge_model=self.judge.model,
            config=asdict(self.config),
        )

        # source filter: if the dataset names a single document, restrict
        # retrieval to it. (Multi-doc datasets retrieve from the whole corpus.)
        where = {"source": dataset.documents[0]} if len(dataset.documents) == 1 else None

        for i, q in enumerate(dataset.questions, start=1):
            print(f"\n[eval] ({i}/{len(dataset.questions)}) {q.id}: {q.question[:80]}")
            t0 = time.time()
            try:
                record = self._evaluate_question(q, where)
            except Exception as e:
                record = QuestionEvalRecord(
                    question_id=q.id,
                    question=q.question,
                    answerable=q.answerable,
                    draft_rendered="",
                    trace_path="",
                    n_claims=0,
                    error=str(e),
                )
            print(f"[eval] {q.id} done in {time.time() - t0:.1f}s")
            run.questions.append(record)

        run.finished_at = datetime.now(timezone.utc).isoformat()
        return run

    # ----- per-question evaluation ------------------------------------- #

    def _evaluate_question(
        self,
        q: EvalQuestion,
        where: dict[str, Any] | None,
    ) -> QuestionEvalRecord:
        result: DraftingResult = self.pipeline.run(
            task=q.question, top_k=self.config.top_k, where=where
        )
        rendered = result.render_prose()
        evidence: EvidencePack = result.evidence
        evidence_by_id = evidence.by_id

        record = QuestionEvalRecord(
            question_id=q.id,
            question=q.question,
            answerable=q.answerable,
            draft_rendered=rendered,
            trace_path=result.trace_path,
            n_claims=len(result.draft.claims),
            expected_facts=list(q.expected_facts),
            should_have_refused=not q.answerable,
        )

        # Per-claim eval
        for idx, claim in enumerate(result.draft.claims, start=1):
            has_cites = bool(claim.valid_citations)
            cited_text = "\n\n".join(
                f"[{cid}] {evidence_by_id[cid].text}"
                for cid in claim.valid_citations
                if cid in evidence_by_id
            )

            if has_cites:
                support = self.judge.claim_support(claim.text, cited_text)
                exactness = check_exactness(claim.text, cited_text)
            else:
                support = ClaimSupportResult(
                    verdict="unsupported",
                    rationale="Claim has no valid citations.",
                )
                exactness = check_exactness(claim.text, "")

            # If the cited evidence didn't support the claim, check whether
            # the claim exists *anywhere* in the retrieved pack (corpus check).
            if support.verdict != "supported" and has_cites:
                passages = [e.text for e in evidence.items]
                found, why = self.judge.claim_in_corpus(claim.text, passages)
                support.in_corpus = found
                support.corpus_rationale = why

            category = _categorize_claim(claim, support)
            record.claims.append(
                ClaimEvalRecord(
                    claim_index=idx,
                    claim_text=claim.text,
                    cited_evidence_ids=list(claim.valid_citations),
                    has_citations=has_cites,
                    support=asdict(support),
                    exactness=exactness.to_dict(),
                    category=category,
                )
            )

        # Refusal check for negative (unanswerable) questions
        if not q.answerable:
            record.refused = _looks_like_refusal(result.draft.claims, rendered)

        # Per-fact recall (optional)
        if self.config.fact_recall and q.expected_facts:
            claim_texts = [c.text for c in result.draft.claims]
            for fact in q.expected_facts:
                fr = self.judge.fact_in_draft(fact, claim_texts)
                record.fact_recall.append({
                    "fact": fact,
                    "present": fr.present,
                    "matching_claim_index": fr.matching_claim_index,
                    "rationale": fr.rationale,
                })

        return record


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _categorize_claim(claim, support: ClaimSupportResult) -> str:
    """Map (claim, support) → reporting category."""
    if not claim.valid_citations:
        return "uncited"
    return support.verdict


def _looks_like_refusal(claims, rendered: str) -> bool:
    """Heuristic: drafter refused if the only claim explicitly disclaims info,
    or the rendered prose contains a clear "not stated" marker.
    """
    if not claims:
        return True
    # Look for honest "no evidence" type phrasing in any claim
    refusal_markers = (
        "no evidence", "not stated", "not mentioned", "does not address",
        "not addressed", "no information", "the document does not",
        "evidence does not", "no claim", "is not discussed",
    )
    if all(any(m in c.text.lower() for m in refusal_markers) for c in claims):
        return True
    # Single short claim that is a refusal
    if len(claims) == 1 and any(m in claims[0].text.lower() for m in refusal_markers):
        return True
    return False