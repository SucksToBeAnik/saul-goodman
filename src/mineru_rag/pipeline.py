"""End-to-end grounded drafting pipeline.

    DraftingPipeline.run(task)
        ↓
    plan queries → hybrid retrieve → rerank → build evidence pack
        ↓
    structured draft → faithfulness audit → save trace → return everything
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import settings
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

    def render_prose(self) -> str:
        return self.draft.render_prose()


class DraftingPipeline:
    """Composes retrieval + generation + audit + persistence."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        planner: QueryPlanner | None = None,
        drafter: GroundedDrafter | None = None,
        auditor: FaithfulnessAuditor | None = None,
        use_planner: bool = True,
        run_audit: bool = True,
    ) -> None:
        self.retriever = retriever or HybridRetriever()
        self.planner = planner or QueryPlanner() if use_planner else None
        self.drafter = drafter or GroundedDrafter()
        self.auditor = auditor or FaithfulnessAuditor() if run_audit else None
        self.use_planner = use_planner
        self.run_audit = run_audit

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

        # 2. Hybrid retrieval + rerank
        print("[pipeline] Retrieving evidence...")
        hits = self.retriever.retrieve_multi(
            queries, top_k=top_k, where=where
        )
        evidence = build_evidence_pack(hits)
        print(f"[pipeline] Built evidence pack with {len(evidence.items)} items")

        # 3. Structured grounded draft
        print("[pipeline] Drafting...")
        draft = self.drafter.draft(task, evidence)
        print(f"[pipeline] Draft has {len(draft.claims)} claims")

        # 4. Faithfulness audit
        audit = None
        if self.run_audit and self.auditor is not None and draft.claims:
            print("[pipeline] Auditing claims...")
            audit = self.auditor.audit(draft, evidence)
            print(f"[pipeline] Audit summary: {audit.summary()}")

        # 5. Build & save trace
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
        )