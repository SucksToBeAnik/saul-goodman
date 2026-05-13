"""End-to-end ingestion pipeline."""

from __future__ import annotations

from pathlib import Path

from .chunker import chunk_content
from .config import settings
from .embedder import Embedder
from .parser import parse_pdf
from .vector_store import VectorStore


def ingest_pdf(
    pdf_path: str | Path,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    replace_existing: bool = True,
    lang: str = "en",
    force_reparse: bool = False,
) -> dict:
    """Run the full pipeline for one PDF.

    Args:
        pdf_path: Path to the PDF.
        embedder: Reuse an Embedder across calls to avoid reloading the model.
        store: Reuse a VectorStore similarly.
        replace_existing: If True, delete previous chunks for this source first.
        lang: Document language for MinerU.
        force_reparse: Skip the parsed-output cache and re-run MinerU.

    Returns:
        Stats dict: {source, num_chunks, num_blocks}.
    """
    settings.ensure_dirs()

    pdf_path = Path(pdf_path)
    source = pdf_path.name  # use filename as source identifier

    # 1. Parse
    content_list = parse_pdf(pdf_path, lang=lang, force=force_reparse)

    # 2. Chunk
    chunks = chunk_content(content_list, source=source)
    print(f"[ingest] Produced {len(chunks)} chunks from {len(content_list)} blocks")

    if not chunks:
        return {"source": source, "num_chunks": 0, "num_blocks": len(content_list)}

    # 3. Embed
    embedder = embedder or Embedder()
    embeddings = embedder.embed([c.text for c in chunks])

    # 4. Store
    store = store or VectorStore()
    if replace_existing:
        store.delete_by_source(source)
    n = store.upsert(chunks, embeddings)
    print(f"[ingest] Upserted {n} chunks into Chroma")

    return {
        "source": source,
        "num_chunks": len(chunks),
        "num_blocks": len(content_list),
    }


def ingest_pdfs(
    pdf_paths: list[str | Path],
    lang: str = "en",
    force_reparse: bool = False,
) -> list[dict]:
    """Ingest many PDFs, reusing the embedder and store across calls."""
    settings.ensure_dirs()
    embedder = Embedder()
    store = VectorStore()

    stats = []
    for p in pdf_paths:
        stats.append(
            ingest_pdf(
                p,
                embedder=embedder,
                store=store,
                lang=lang,
                force_reparse=force_reparse,
            )
        )
    return stats