"""CLI: open the editor for an existing trace.

Usage:
    uv run python scripts/edit_trace.py <trace_id>
    uv run python scripts/edit_trace.py output/traces/trace_abc123.json
    uv run python scripts/edit_trace.py <id> --no-learn   # capture edits but don't extract lessons
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from mineru_rag.config import settings
from mineru_rag.feedback.review import review_trace
from mineru_rag.inspection.trace import DraftingTrace

app = typer.Typer(add_completion=False)
console = Console()


def _find_trace(trace_arg: str) -> Path:
    """Accept either a trace_id, a filename, or a full path."""
    p = Path(trace_arg)
    if p.exists():
        return p
    # bare id → search in settings.traces_dir
    candidates = list(Path(settings.traces_dir).glob(f"trace_{trace_arg}*.json"))
    # ignore *_edited.json suffix variants when matching by raw id
    candidates = [c for c in candidates if not c.stem.endswith("_edited")]
    if not candidates:
        raise typer.BadParameter(f"No trace found for {trace_arg!r}")
    if len(candidates) > 1:
        raise typer.BadParameter(
            f"Ambiguous id {trace_arg!r}: matched {[c.name for c in candidates]}"
        )
    return candidates[0]


@app.command()
def main(
    trace: str = typer.Argument(..., help="Trace ID or path to trace_<id>.json"),
    no_learn: bool = typer.Option(False, "--no-learn", help="Capture edits but skip lesson extraction"),
    no_open: bool = typer.Option(False, "--no-open", help="Print URL instead of opening browser"),
) -> None:
    path = _find_trace(trace)
    console.print(f"[bold]Editing trace[/bold] {path.name}")
    loaded = DraftingTrace.load(path)

    result = review_trace(
        trace=loaded,
        learn_default=not no_learn,
        open_browser=not no_open,
    )

    if not result.saved:
        console.print("[yellow]No save — discarded edits.[/yellow]")
        raise typer.Exit(0)

    console.rule("Edit summary")
    if result.captured:
        console.print(result.captured.summary())
    if result.lessons:
        console.rule(f"Lessons learned ({len(result.lessons)})")
        for l in result.lessons:
            console.print(
                f"  • [{l.type.value:<14}] [{l.scope.value:<6}] "
                f"conf={l.confidence:.2f}  {l.natural_language[:160]}"
            )
    if result.edited_trace_path:
        console.print(f"\n[green]Edited trace saved:[/green] {result.edited_trace_path}")


if __name__ == "__main__":
    app()