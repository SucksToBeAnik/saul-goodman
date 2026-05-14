"""Bootstrap an eval dataset from a parsed document.

Given a document already ingested into Chroma, sample a diverse set of
chunks and ask the LLM to propose candidate questions with expected facts.
The user reviews each candidate in a CLI loop (accept / edit / skip) and
the final accepted set is written to a YAML file.

This cuts dataset prep from hours to minutes for case files where the
operator has expert knowledge but doesn't want to write every question
from scratch.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any

import ollama
from pydantic import BaseModel, Field, ValidationError

from ..config import settings
from ..vector_store import VectorStore
from .dataset import EvalDataset, EvalQuestion


class _QuestionProposal(BaseModel):
    question: str
    expected_facts: list[str] = Field(default_factory=list)
    difficulty: str = "medium"


class _ProposalBatch(BaseModel):
    proposals: list[_QuestionProposal] = Field(default_factory=list)


_SYSTEM_PROMPT = """You generate evaluation questions for a document-grounded
question-answering system.

You will see a few PASSAGES from one document. Produce evaluation questions
that someone using the system would naturally ask, AND for each, list the
specific facts the correct answer should contain.

Requirements:
- Mix easy / medium / hard difficulty.
- Some questions should require exact numbers, dates, names — these are the
  highest-value to test.
- Each question should be self-contained (no "this document", "above", etc.).
- expected_facts must be the SHORT atomic facts the answer needs to contain
  (e.g. "$1.2 million", "March 3, 2021", "breach of contract").
- Don't invent facts not in the passages.

Output ONLY valid JSON of the form:
{"proposals": [
  {"question": "...", "expected_facts": ["...", "..."], "difficulty": "easy|medium|hard"}
]}

Generate 3-5 proposals per call.
"""


@dataclass
class BootstrapConfig:
    n_samples: int = 8           # how many chunks to sample per batch
    n_batches: int = 3           # how many LLM batches to run
    seed: int | None = None


@dataclass
class CandidateQuestion:
    question: str
    expected_facts: list[str]
    difficulty: str
    source_chunks: list[str] = field(default_factory=list)  # chunk ids that informed this


class DatasetBootstrapper:
    """Generate candidate questions from a document already in Chroma."""

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        store: VectorStore | None = None,
        config: BootstrapConfig | None = None,
    ) -> None:
        self.model = model or settings.ollama_drafter_model
        self.client = ollama.Client(host=host or settings.ollama_host)
        self.store = store or VectorStore()
        self.config = config or BootstrapConfig()

    def propose(self, source: str) -> list[CandidateQuestion]:
        """Return a list of candidate questions for the document.

        `source` is the document filename as stored in Chroma metadata.
        """
        # Pull all chunks for this document
        raw = self.store.collection.get(
            where={"source": source}, include=["documents", "metadatas"]
        )
        ids = raw["ids"]
        docs = raw["documents"]
        metas = raw["metadatas"]
        if not docs:
            return []

        rng = random.Random(self.config.seed)
        all_indices = list(range(len(docs)))
        candidates: list[CandidateQuestion] = []
        seen_questions: set[str] = set()

        for batch_idx in range(self.config.n_batches):
            sample = rng.sample(
                all_indices, k=min(self.config.n_samples, len(all_indices))
            )
            passages = []
            chunk_ids = []
            for i in sample:
                meta = metas[i] or {}
                header = (
                    f"[{ids[i][:8]}] page={meta.get('page')} "
                    f"type={meta.get('block_type','text')}"
                )
                headings = meta.get("headings") or ""
                if headings:
                    header += f" section={headings}"
                passages.append(f"{header}\n{docs[i][:1200]}")
                chunk_ids.append(ids[i])

            batch_str = "\n\n---\n\n".join(passages)
            user_prompt = (
                f"Document: {source}\n\n"
                f"PASSAGES:\n{batch_str}\n\n"
                "Respond with JSON only."
            )
            try:
                resp = self.client.chat(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    format="json",
                    options={"temperature": 0.4},
                )
                parsed = _ProposalBatch.model_validate(
                    json.loads(resp["message"]["content"])
                )
            except (ValidationError, Exception) as e:
                print(f"[bootstrap] Batch {batch_idx+1} failed: {e}")
                continue

            for p in parsed.proposals:
                q_norm = p.question.strip().lower()
                if not q_norm or q_norm in seen_questions:
                    continue
                seen_questions.add(q_norm)
                candidates.append(
                    CandidateQuestion(
                        question=p.question.strip(),
                        expected_facts=[
                            f.strip() for f in p.expected_facts if f.strip()
                        ],
                        difficulty=str(p.difficulty).lower() or "medium",
                        source_chunks=chunk_ids,
                    )
                )

        return candidates


# --------------------------------------------------------------------------- #
# Interactive review (used by CLI)
# --------------------------------------------------------------------------- #


def candidates_to_dataset(
    source: str,
    accepted: list[CandidateQuestion],
    include_negative: bool = True,
) -> EvalDataset:
    """Build a dataset object from accepted candidates."""
    questions: list[EvalQuestion] = []
    for i, c in enumerate(accepted, start=1):
        questions.append(
            EvalQuestion(
                id=f"q{i}",
                question=c.question,
                expected_facts=list(c.expected_facts),
                difficulty=c.difficulty,
            )
        )
    if include_negative:
        # Append a clear, neutral negative example. The user can edit/remove.
        questions.append(
            EvalQuestion(
                id=f"q{len(questions)+1}",
                question="Does the document state the GDP of Lithuania in 1973?",
                answerable=False,
                notes="Negative example — system should refuse rather than fabricate.",
            )
        )
    return EvalDataset(
        name=Path_stem_from_source(source),
        documents=[source],
        questions=questions,
    )


def Path_stem_from_source(source: str) -> str:
    """Conservatively derive a dataset stem from a source filename."""
    base = source.rsplit("/", 1)[-1]
    if "." in base:
        base = base.rsplit(".", 1)[0]
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in base)
    return safe or "dataset"