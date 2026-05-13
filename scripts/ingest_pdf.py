"""CLI: ingest one or more PDFs into Chroma.

Usage:
    uv run python scripts/ingest_pdf.py path/to/file.pdf
    uv run python scripts/ingest_pdf.py path/to/dir/   # all PDFs in dir
    uv run python scripts/ingest_pdf.py path/to/file.pdf --force-reparse
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from mineru_rag.ingest import ingest_pdfs

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    paths: list[Path] = typer.Argument(..., help="PDF file(s) or directory"),
    lang: str = typer.Option("en", help="Document language hint"),
    force_reparse: bool = typer.Option(
        False, "--force-reparse", help="Ignore parsed-output cache"
    ),
) -> None:
    pdf_paths: list[Path] = []
    for p in paths:
        if p.is_dir():
            pdf_paths.extend(sorted(p.glob("*.pdf")))
        elif p.suffix.lower() == ".pdf":
            pdf_paths.append(p)

    if not pdf_paths:
        console.print("[red]No PDFs found.[/red]")
        raise typer.Exit(1)

    console.print(f"[bold]Ingesting {len(pdf_paths)} PDF(s)...[/bold]\n")
    stats = ingest_pdfs(pdf_paths, lang=lang, force_reparse=force_reparse)

    table = Table(title="Ingestion summary")
    table.add_column("Source")
    table.add_column("Blocks", justify="right")
    table.add_column("Chunks", justify="right")
    for s in stats:
        table.add_row(s["source"], str(s["num_blocks"]), str(s["num_chunks"]))
    console.print(table)


if __name__ == "__main__":
    app()