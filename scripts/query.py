"""CLI: query the Chroma index.

Usage:
    uv run python scripts/query.py "what does the paper say about X?"
    uv run python scripts/query.py "..." --top-k 10 --source paper.pdf
    uv run python scripts/query.py "..." --block-type table
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel

from mineru_rag.search import Searcher

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    query: str = typer.Argument(..., help="Natural-language query"),
    top_k: int = typer.Option(5, "--top-k", "-k"),
    source: str | None = typer.Option(None, help="Restrict to one PDF filename"),
    block_type: str | None = typer.Option(
        None, help="Filter: text | table | image | equation"
    ),
) -> None:
    searcher = Searcher()
    results = searcher.search(
        query=query, top_k=top_k, source=source, block_type=block_type
    )

    if not results:
        console.print("[yellow]No results.[/yellow]")
        return

    console.print(f"[bold]Query:[/bold] {query}\n")
    for i, r in enumerate(results, 1):
        meta = r["metadata"]
        header = (
            f"[{i}] score={r['score']:.3f}  "
            f"source={meta.get('source')}  "
            f"page={meta.get('page')}  "
            f"type={meta.get('block_type')}"
        )
        headings = meta.get("headings") or ""
        body = (headings + "\n\n" if headings else "") + r["text"][:600]
        console.print(Panel(body, title=header, border_style="cyan"))


if __name__ == "__main__":
    app()