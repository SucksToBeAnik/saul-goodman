"""CLI: end-to-end grounded drafting.

Usage:
    uv run python scripts/draft.py "Compare the Transformer's training cost..."
    uv run python scripts/draft.py "..." --no-planner --no-audit
    uv run python scripts/draft.py "..." --source attention.pdf --html
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel

from mineru_rag.config import settings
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
    html: bool = typer.Option(
        False, "--html", help="Also render a clickable HTML trace viewer"
    ),
) -> None:
    pipeline = DraftingPipeline(
        use_planner=not no_planner,
        run_audit=not no_audit,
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

    console.rule("Trace")
    console.print(f"JSON: {result.trace_path}")

    if html and result.trace_path:
        html_path = Path(result.trace_path).with_suffix(".html")
        render_trace_to_html(result.trace, html_path)
        console.print(f"HTML: {html_path}")


if __name__ == "__main__":
    app()