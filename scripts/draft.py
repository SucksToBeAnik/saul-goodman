"""CLI: end-to-end grounded drafting (lesson-aware).

After the draft finishes you'll be asked whether to edit it. If yes,
the browser editor opens; your edits become captured edits + lessons,
and future drafts will be shaped by them.

Usage:
    uv run python scripts/draft.py "Compare the Transformer's training cost..."
    uv run python scripts/draft.py "..." --no-planner --no-audit
    uv run python scripts/draft.py "..." --source attention.pdf --html
    uv run python scripts/draft.py "..." --no-prompt-edit   # skip the "edit?" prompt
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm

from mineru_rag.feedback.review import review_trace
from mineru_rag.inspection.render import render_trace_to_html
from mineru_rag.pipeline import DraftingPipeline

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    task: str = typer.Argument(..., help="The drafting task / question"),
    top_k: int = typer.Option(8, "--top-k", "-k"),
    source: str | None = typer.Option(
        None, help="Restrict evidence to a specific source filename"
    ),
    no_planner: bool = typer.Option(False, "--no-planner"),
    no_audit: bool = typer.Option(False, "--no-audit"),
    no_lessons: bool = typer.Option(False, "--no-lessons", help="Disable lesson injection"),
    no_prompt_edit: bool = typer.Option(False, "--no-prompt-edit", help="Skip the post-draft edit prompt"),
    html: bool = typer.Option(False, "--html", help="Render a clickable HTML trace viewer"),
) -> None:
    pipeline = DraftingPipeline(
        use_planner=not no_planner,
        run_audit=not no_audit,
        use_lessons=not no_lessons,
    )
    where = {"source": source} if source else None
    result = pipeline.run(task=task, top_k=top_k, where=where)

    console.rule("Rendered draft")
    console.print(Panel(result.render_prose(), border_style="cyan"))

    console.rule("Per-claim breakdown")
    for i, c in enumerate(result.draft.claims, 1):
        cites = ",".join(c.valid_citations) or "—"
        confidence = c.confidence
        verdict = ""
        if result.audit:
            verdict = f"  [audit={result.audit.audited[i-1].verdict}]"
        invalid = (
            f" [INVALID: {','.join(c.invalid_citations)}]"
            if c.invalid_citations
            else ""
        )
        console.print(
            f"[bold]{i}.[/bold] {c.text}\n"
            f"   citations=[{cites}]  confidence={confidence}{verdict}{invalid}"
        )

    if result.audit:
        console.rule("Audit summary")
        console.print(result.audit.summary())

    if result.lessons_applied:
        la = result.lessons_applied
        console.rule("Lessons applied to this draft")
        console.print(
            f"style={len(la.style)}  domain={len(la.domain)}  "
            f"few_shot={len(la.few_shot)}  trust_deltas={len(la.citation_trust)}"
        )

    console.rule("Trace")
    console.print(f"JSON: {result.trace_path}")

    if html and result.trace_path:
        html_path = Path(result.trace_path).with_suffix(".html")
        render_trace_to_html(result.trace, html_path)
        console.print(f"HTML: {html_path}")

    # Offer the edit flow
    if no_prompt_edit or not sys.stdin.isatty():
        return

    console.rule()
    if Confirm.ask("\nReview and edit this draft now?", default=False):
        edit_result = review_trace(result.trace, learn_default=True)
        if edit_result.saved:
            console.rule("Edit summary")
            if edit_result.captured:
                console.print(edit_result.captured.summary())
            if edit_result.lessons:
                console.rule(f"Lessons learned ({len(edit_result.lessons)})")
                for l in edit_result.lessons:
                    console.print(
                        f"  • [{l.type.value:<14}] [{l.scope.value:<6}] "
                        f"conf={l.confidence:.2f}  {l.natural_language[:160]}"
                    )
            if edit_result.edited_trace_path:
                console.print(
                    f"\n[green]Edited trace saved:[/green] "
                    f"{edit_result.edited_trace_path}"
                )
        else:
            console.print("[yellow]Edits discarded.[/yellow]")


if __name__ == "__main__":
    app()