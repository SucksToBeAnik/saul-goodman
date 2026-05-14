"""CLI: rebuild the BM25 index from the current Chroma contents.

Run this after `ingest_pdf.py` so dense and BM25 stay in sync.
"""

from __future__ import annotations

import typer
from rich.console import Console

from mineru_rag.retrieval.bm25 import BM25Index

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main() -> None:
    idx = BM25Index()
    n = idx.build_from_chroma()
    console.print(f"[green]BM25 index rebuilt with {n} documents.[/green]")


if __name__ == "__main__":
    app()