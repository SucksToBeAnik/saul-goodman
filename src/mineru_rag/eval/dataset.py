"""Eval dataset loader and schema.

A dataset is a YAML file describing one or more documents and a set of
questions to ask against them. Questions can optionally specify:
  - expected_facts: list of fact statements (for recall scoring)
  - answerable: False for negative questions where correct response is "not stated"

The minimum: a question. Everything else is optional.

Example (eval/datasets/contract_dispute.yaml):

    documents:
      - contract_dispute.pdf
    questions:
      - id: q1
        question: "What was the settlement amount?"
        expected_facts:
          - "$1.2 million"
      - id: q2
        question: "Were punitive damages awarded?"
        answerable: false
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EvalQuestion:
    id: str
    question: str
    expected_facts: list[str] = field(default_factory=list)
    answerable: bool = True
    difficulty: str = "medium"           # easy | medium | hard (free-form, advisory)
    notes: str = ""                      # human reviewer notes, ignored by code

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "question": self.question}
        if self.expected_facts:
            out["expected_facts"] = list(self.expected_facts)
        if not self.answerable:
            out["answerable"] = False
        if self.difficulty != "medium":
            out["difficulty"] = self.difficulty
        if self.notes:
            out["notes"] = self.notes
        return out


@dataclass
class EvalDataset:
    name: str                            # dataset filename stem
    documents: list[str] = field(default_factory=list)
    questions: list[EvalQuestion] = field(default_factory=list)
    source_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "documents": list(self.documents),
            "questions": [q.to_dict() for q in self.questions],
        }


# --------------------------------------------------------------------------- #
# Load / save
# --------------------------------------------------------------------------- #


class DatasetError(ValueError):
    """Raised for malformed dataset YAML."""


def load_dataset(path: str | Path) -> EvalDataset:
    """Load and validate a YAML dataset."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise DatasetError(f"Top-level YAML must be a mapping, got {type(data).__name__}")

    documents = data.get("documents") or []
    if not isinstance(documents, list) or not all(isinstance(d, str) for d in documents):
        raise DatasetError("`documents` must be a list of strings (filenames).")

    raw_questions = data.get("questions") or []
    if not isinstance(raw_questions, list):
        raise DatasetError("`questions` must be a list.")

    seen_ids: set[str] = set()
    questions: list[EvalQuestion] = []
    for i, rq in enumerate(raw_questions):
        if not isinstance(rq, dict):
            raise DatasetError(f"Question #{i} is not a mapping.")
        q_text = rq.get("question")
        if not isinstance(q_text, str) or not q_text.strip():
            raise DatasetError(f"Question #{i} missing/empty `question` field.")
        q_id = str(rq.get("id") or f"q{i+1}")
        if q_id in seen_ids:
            raise DatasetError(f"Duplicate question id: {q_id}")
        seen_ids.add(q_id)
        facts = rq.get("expected_facts") or []
        if not isinstance(facts, list):
            raise DatasetError(f"Question {q_id}: expected_facts must be a list.")
        questions.append(
            EvalQuestion(
                id=q_id,
                question=q_text.strip(),
                expected_facts=[str(f).strip() for f in facts if str(f).strip()],
                answerable=bool(rq.get("answerable", True)),
                difficulty=str(rq.get("difficulty", "medium")),
                notes=str(rq.get("notes", "")),
            )
        )

    if not questions:
        raise DatasetError("Dataset has no questions.")

    return EvalDataset(
        name=path.stem,
        documents=documents,
        questions=questions,
        source_path=path,
    )


def save_dataset(dataset: EvalDataset, path: str | Path) -> Path:
    """Write a dataset to YAML preserving order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            dataset.to_dict(),
            f,
            sort_keys=False,
            allow_unicode=True,
            width=100,
        )
    return path


# --------------------------------------------------------------------------- #
# Helpers used by judging & numeric checks
# --------------------------------------------------------------------------- #


_NUMBER_RE = re.compile(
    r"""
    (?<![\w-])                             # not preceded by word char or hyphen (avoids '-03' inside '2021-03-15')
    (?:
      (?:\$|€|£|USD|EUR|GBP)\s*\d+(?:[,\s]\d{3})*(?:\.\d+)?  # $1,200 or $1.2
    |
      \d{1,3}(?:[,\s]\d{3})+(?:\.\d+)?                       # 1,200,000 or 1 200 000
    |
      \d+(?:\.\d+)?\s*(?:million|billion|thousand|M|B|K)\b   # 1.2 million
    |
      \d+(?:\.\d+)?\s*%                                       # 7.5%
    |
      \d+(?:\.\d+)?
    )
    (?![\w-])                              # not followed by word char or hyphen
    """,
    re.IGNORECASE | re.VERBOSE,
)

_DATE_RE = re.compile(
    r"""
    \b
    (?:                                            # ISO or numeric
        \d{4}[-/]\d{1,2}[-/]\d{1,2}
    |
        \d{1,2}[-/]\d{1,2}[-/]\d{2,4}
    |                                              # spelled-out
        (?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|
           Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|
           Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)
        \s+\d{1,2},?\s+\d{4}
    |
        \d{1,2}\s+(?:January|February|March|April|May|June|July|
                    August|September|October|November|December)
        \s+\d{4}
    )
    \b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def extract_numbers(text: str) -> list[str]:
    """Pull all number-like tokens from text. Used for exact-match audit."""
    return [_normalize_number(m.group(0)) for m in _NUMBER_RE.finditer(text or "")]


def extract_dates(text: str) -> list[str]:
    """Pull date-like tokens from text."""
    return [_normalize_whitespace(m.group(0)) for m in _DATE_RE.finditer(text or "")]


def _normalize_number(s: str) -> str:
    """Normalize a number-like token so '$1,200,000' and '1.2 million' don't
    differ from their evidence form *gratuitously*. We're conservative:
    just strip currency symbols, commas, and whitespace. We DON'T expand
    'million' → '1000000' because the evidence might write it the same way.
    """
    s = s.strip()
    # Strip currency prefixes
    s = re.sub(r"^(?:\$|€|£|USD|EUR|GBP)\s*", "", s, flags=re.IGNORECASE)
    s = s.replace(",", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower()


def _normalize_whitespace(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()