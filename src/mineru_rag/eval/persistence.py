"""Persist and load EvalRun artifacts.

Same pattern as DraftingTrace: every eval run gets a JSON file you can
revisit, diff, or feed into reporting.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import settings
from .support_eval import EvalRun


def save_run(run: EvalRun, directory: Path | None = None) -> Path:
    directory = Path(directory or settings.eval_runs_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"eval_{run.dataset_name}_{run.run_id}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(run.to_dict(), f, indent=2, ensure_ascii=False)
    return path


def load_run(path: str | Path) -> dict:
    """Load an eval run JSON. Returned as a plain dict (the on-disk shape).
    The runner type is dataclass-heavy; for inspection/reporting raw dict
    access is simpler.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def find_run(run_id: str, directory: Path | None = None) -> Path | None:
    """Find an eval run JSON by short ID (or dataset name)."""
    directory = Path(directory or settings.eval_runs_dir)
    if not directory.exists():
        return None
    candidates = list(directory.glob(f"*{run_id}*.json"))
    if len(candidates) == 1:
        return candidates[0]
    return None