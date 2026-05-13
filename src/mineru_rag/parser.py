"""MinerU PDF parser using the `pipeline` backend.

The pipeline backend works well on CPU/MPS and is the right default for
local development on Mac. The schema of the produced `content_list.json`
is identical to the VLM backend's output, so you can swap backends later
without changing downstream code.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from mineru.cli.common import do_parse, read_fn

from .config import settings


class ParseError(RuntimeError):
    """Raised when MinerU fails to parse a PDF."""


def parse_pdf(
    pdf_path: str | Path,
    output_dir: Path | None = None,
    lang: str = "en",
    force: bool = False,
) -> list[dict[str, Any]]:
    """Parse a single PDF using MinerU's pipeline backend.

    Args:
        pdf_path: Path to the PDF file.
        output_dir: Where MinerU writes its artifacts. Defaults to settings.
        lang: Document language hint (e.g. "en", "ch"). Affects OCR.
        force: If False (default), reuse cached output when present.

    Returns:
        The parsed `content_list.json` as a list of block dicts.
        Each block has at minimum:
            - type: "text" | "title" | "table" | "image" | "equation"
            - page_idx: int
            - text / table_body / img_path / etc., depending on type
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    output_dir = Path(output_dir) if output_dir else settings.parsed_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    name = pdf_path.stem
    content_list_path = output_dir / name / "auto" / f"{name}_content_list.json"

    # Cache check — parsing is expensive, never repeat it unless asked.
    if content_list_path.exists() and not force:
        print(f"[parser] Using cached parse for {name}")
        return _load_content_list(content_list_path)

    print(f"[parser] Parsing {pdf_path.name} (pipeline backend)...")
    t0 = time.time()
    pdf_bytes = read_fn(pdf_path)

    try:
        do_parse(
            output_dir=str(output_dir),
            pdf_file_names=[name],
            pdf_bytes_list=[pdf_bytes],
            p_lang_list=[lang],
            backend="pipeline",
            parse_method="auto",
            formula_enable=True,
            table_enable=True,
        )
    except Exception as e:
        raise ParseError(f"MinerU failed on {pdf_path}: {e}") from e

    elapsed = time.time() - t0
    print(f"[parser] Done in {elapsed:.1f}s")

    if not content_list_path.exists():
        raise ParseError(
            f"Parser ran but content_list.json missing at {content_list_path}"
        )

    return _load_content_list(content_list_path)


def parse_pdfs(
    pdf_paths: list[str | Path],
    output_dir: Path | None = None,
    lang: str = "en",
    force: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Parse multiple PDFs. Returns {pdf_stem: content_list}."""
    results: dict[str, list[dict[str, Any]]] = {}
    for p in pdf_paths:
        p = Path(p)
        results[p.stem] = parse_pdf(p, output_dir=output_dir, lang=lang, force=force)
    return results


def _load_content_list(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)