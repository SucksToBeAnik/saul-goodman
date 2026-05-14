"""End-to-end grounded drafting pipeline (lesson-aware).

    DraftingPipeline.run(task)
        ↓
    plan queries → retrieve lessons → hybrid retrieve (with trust deltas)
        → rerank → build evidence pack
        ↓
    structured draft (with lesson-shaped prompt) → audit → save trace
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import settings
from .feedback.lessons import LessonStore
from .feedback.retrieval import (
    LessonRetrievalResult,
    LessonRetriever,
    format_lessons_for_prompt,
)
from .generation.auditor import AuditReport, FaithfulnessAuditor
from .generation.drafter import Draft, GroundedDrafter
from .generation.evidence_pack import EvidencePack, build_evidence_pack
from .inspection.trace import DraftingTrace
from .retrieval.query_planner import QueryPlanner
from .retrieval.retriever import HybridRetriever


@dataclass
class DraftingResult:
    task: str
    queries_used: list[str]
    evidence: EvidencePack
    draft: Draft
    audit: AuditReport | None
    trace: DraftingTrace
    trace_path: str
    lessons_applied: LessonRetrievalResult | None = None

    def render_prose(self) -> str:
        return self.draft.render_prose()


class DraftingPipeline:
    """Composes retrieval + generation + audit + persistence + lessons."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        planner: QueryPlanner | None = None,
        drafter: GroundedDrafter | None = None,
        auditor: FaithfulnessAuditor | None = None,
        lesson_retriever: LessonRetriever | None = None,
        use_planner: bool = True,
        run_audit: bool = True,
        use_lessons: bool = True,
    ) -> None:
        self.retriever = retriever or HybridRetriever()
        self.planner = planner or QueryPlanner() if use_planner else None
        self.drafter = drafter or GroundedDrafter()
        self.auditor = auditor or FaithfulnessAuditor() if run_audit else None
        self.lesson_retriever = (
            lesson_retriever or LessonRetriever()
            if use_lessons
            else None
        )
        self.use_planner = use_planner
        self.run_audit = run_audit
        self.use_lessons = use_lessons

    def run(
        self,
        task: str,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
        save_trace: bool = True,
    ) -> DraftingResult:
        settings.ensure_dirs()
        top_k = top_k or settings.rerank_top_k

        # 1. Plan queries
        if self.use_planner and self.planner is not None:
            print("[pipeline] Planning queries...")
            queries = self.planner.plan(task)
        else:
            queries = [task]
        print(f"[pipeline] Queries: {queries}")

        # 2. Retrieve lessons relevant to this task
        lessons_result: LessonRetrievalResult | None = None
        trust_deltas: dict[str, float] = {}
        lessons_prompt = ""
        if self.use_lessons and self.lesson_retriever is not None:
            source_filter = where.get("source") if where else None
            lessons_result = self.lesson_retriever.retrieve(
                task, source_filter=source_filter
            )
            trust_deltas = lessons_result.citation_trust
            lessons_prompt = format_lessons_for_prompt(lessons_result)
            print(
                f"[pipeline] Lessons applied: "
                f"style={len(lessons_result.style)} "
                f"domain={len(lessons_result.domain)} "
                f"few_shot={len(lessons_result.few_shot)} "
                f"trust_deltas={len(trust_deltas)}"
            )

        # 3. Hybrid retrieval + rerank (with trust deltas)
        print("[pipeline] Retrieving evidence...")
        hits = self.retriever.retrieve_multi(
            queries, top_k=top_k, where=where, trust_deltas=trust_deltas
        )
        evidence = build_evidence_pack(hits)
        print(f"[pipeline] Evidence pack: {len(evidence.items)} items")

        # 4. Grounded draft (with lesson-shaped prompt)
        print("[pipeline] Drafting...")
        draft = self.drafter.draft(task, evidence, lessons_prompt=lessons_prompt)
        print(f"[pipeline] Draft: {len(draft.claims)} claims")

        # 5. Faithfulness audit
        audit = None
        if self.run_audit and self.auditor is not None and draft.claims:
            print("[pipeline] Auditing claims...")
            audit = self.auditor.audit(draft, evidence)
            print(f"[pipeline] Audit: {audit.summary()}")

        # 6. Trace
        trace = DraftingTrace.from_run(
            task=task,
            queries_used=queries,
            evidence=evidence,
            draft=draft,
            audit=audit,
        )
        trace_path = ""
        if save_trace:
            saved = trace.save()
            trace_path = str(saved)
            print(f"[pipeline] Trace saved: {trace_path}")

        return DraftingResult(
            task=task,
            queries_used=queries,
            evidence=evidence,
            draft=draft,
            audit=audit,
            trace=trace,
            trace_path=trace_path,
            lessons_applied=lessons_result,
        )