"""Structure-aware chunking of MinerU's `content_list.json`.

Key principles:
1. Track heading hierarchy so each chunk knows its section path.
2. Group text under its heading until token budget is hit.
3. Tables and images become their own chunks (don't split them).
4. Embed heading context with text so retrieval has section awareness.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

import tiktoken

from .config import settings
from .table_text import html_table_to_text


# Encoder for token counting. cl100k_base is OpenAI's standard tokenizer;
# it's a good rough proxy for most modern embedding models.
_encoder = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Approximate token count using cl100k_base."""
    return len(_encoder.encode(text))


@dataclass
class Chunk:
    """A single retrievable unit destined for the vector DB."""

    id: str
    text: str               # Final text used for embedding (with heading context).
    raw_text: str           # Original content without heading prefix.
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "raw_text": self.raw_text,
            "metadata": self.metadata,
        }


def chunk_content(
    content_list: list[dict[str, Any]],
    source: str,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> list[Chunk]:
    """Convert MinerU's content list into chunks ready for embedding.

    Args:
        content_list: Output of `parser.parse_pdf`.
        source: Source identifier (e.g. PDF filename) — stored in metadata.
        max_tokens: Soft cap per text chunk. Defaults to settings.
        overlap_tokens: Token overlap between consecutive text chunks.

    Returns:
        List of `Chunk` objects.
    """
    max_tokens = max_tokens or settings.max_chunk_tokens
    overlap_tokens = overlap_tokens or settings.chunk_overlap_tokens

    chunker = _StructureAwareChunker(
        source=source,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )
    return chunker.process(content_list)


# --------------------------------------------------------------------------- #
# Internal implementation
# --------------------------------------------------------------------------- #


class _StructureAwareChunker:
    """Stateful walker over MinerU blocks that emits Chunk objects."""

    def __init__(self, source: str, max_tokens: int, overlap_tokens: int) -> None:
        self.source = source
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens

        # State accumulated as we walk blocks
        self.heading_stack: list[str] = []
        self.text_buffer: list[str] = []
        self.text_pages: set[int] = set()
        self.chunks: list[Chunk] = []

    def process(self, content_list: list[dict[str, Any]]) -> list[Chunk]:
        for block in content_list:
            block_type = block.get("type")
            handler = getattr(self, f"_handle_{block_type}", None)
            if handler is None:
                continue  # Unknown / unsupported block type
            handler(block)

        # Flush whatever text is left at the end
        self._flush_text_buffer()
        return self.chunks

    # ----- block handlers -------------------------------------------------- #

    def _handle_title(self, block: dict[str, Any]) -> None:
        """Heading: update the heading stack and flush any pending text."""
        self._flush_text_buffer()

        text = (block.get("text") or "").strip()
        if not text:
            return

        level = max(1, int(block.get("text_level", 1)))
        # Truncate the stack to one level above this heading, then append.
        self.heading_stack = self.heading_stack[: level - 1]
        # Pad if we skipped levels (e.g. doc jumps from h1 to h3)
        while len(self.heading_stack) < level - 1:
            self.heading_stack.append("")
        self.heading_stack.append(text)

    def _handle_text(self, block: dict[str, Any]) -> None:
        """Body text: append to buffer, flush when over budget."""
        text = (block.get("text") or "").strip()
        if not text:
            return

        page = block.get("page_idx", 0)
        self.text_pages.add(page)

        # If adding this block would overflow, flush first.
        prospective = " ".join(self.text_buffer + [text])
        if count_tokens(prospective) > self.max_tokens and self.text_buffer:
            self._flush_text_buffer()
            self.text_pages.add(page)

        self.text_buffer.append(text)

    def _handle_table(self, block: dict[str, Any]) -> None:
        """Tables get their own chunk — never split a table.

        Embeds a row-per-line text representation (each cell paired with its
        column header) so semantic search can hit specific row+column lookups.
        The original HTML is preserved in metadata for display/rendering.
        """
        self._flush_text_buffer()

        table_html = block.get("table_body") or ""
        caption = _normalize_list(block.get("table_caption"))
        footnote = _normalize_list(block.get("table_footnote"))

        if not table_html and not caption:
            return

        page = block.get("page_idx", 0)
        flat = html_table_to_text(table_html) if table_html else ""

        parts: list[str] = []
        if caption:
            parts.append(f"Table: {caption}")
        if flat:
            parts.append(flat)
        if footnote:
            parts.append(f"Note: {footnote}")
        raw_text = "\n".join(parts)

        self._emit_chunk(
            raw_text=raw_text,
            block_type="table",
            page=page,
            extra={
                "table_html": table_html,         # original HTML for rendering
                "table_caption": caption,
                "table_footnote": footnote,
            },
        )

    def _handle_image(self, block: dict[str, Any]) -> None:
        """Figure: caption + footnote become a small chunk pointing to the image."""
        self._flush_text_buffer()

        caption = _normalize_list(block.get("img_caption"))
        footnote = _normalize_list(block.get("img_footnote"))
        img_path = block.get("img_path") or ""

        # If there's no textual context at all, skip — embedding empty text
        # is useless. The image is still on disk and can be referenced later.
        if not caption and not footnote:
            return

        page = block.get("page_idx", 0)
        raw_text = "\n".join(p for p in [caption, footnote] if p)

        self._emit_chunk(
            raw_text=raw_text,
            block_type="image",
            page=page,
            extra={"img_path": img_path, "img_caption": caption},
        )

    def _handle_equation(self, block: dict[str, Any]) -> None:
        """Display equations: emit as a small standalone chunk."""
        text = (block.get("text") or "").strip()
        if not text:
            return

        page = block.get("page_idx", 0)
        # Keep inline equations with surrounding text by buffering them.
        # Display equations (text_format == "latex" typically) stand alone.
        if block.get("text_format") == "latex" and len(text) > 30:
            self._flush_text_buffer()
            self._emit_chunk(raw_text=text, block_type="equation", page=page)
        else:
            self.text_buffer.append(text)
            self.text_pages.add(page)

    # ----- chunk emission -------------------------------------------------- #

    def _flush_text_buffer(self) -> None:
        """Turn the accumulated text buffer into a chunk."""
        if not self.text_buffer:
            return

        raw_text = " ".join(self.text_buffer).strip()
        if not raw_text:
            self.text_buffer = []
            self.text_pages = set()
            return

        page = min(self.text_pages) if self.text_pages else 0
        self._emit_chunk(raw_text=raw_text, block_type="text", page=page)

        # Apply overlap: keep tail tokens for context continuity
        if self.overlap_tokens > 0:
            tail = _tail_tokens(raw_text, self.overlap_tokens)
            self.text_buffer = [tail] if tail else []
        else:
            self.text_buffer = []
        self.text_pages = set()

    def _emit_chunk(
        self,
        raw_text: str,
        block_type: str,
        page: int,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Build a Chunk with heading-prefixed text and rich metadata."""
        heading_path = [h for h in self.heading_stack if h]
        prefix = " > ".join(heading_path)
        embed_text = f"[{prefix}]\n{raw_text}" if prefix else raw_text

        # Stable, content-addressed id: same content → same id (good for dedupe).
        digest = hashlib.sha1(
            f"{self.source}|{page}|{block_type}|{raw_text}".encode("utf-8")
        ).hexdigest()[:16]

        metadata: dict[str, Any] = {
            "source": self.source,
            "page": int(page),
            "block_type": block_type,
            "headings": " > ".join(heading_path),  # Chroma needs scalar metadata
            "heading_depth": len(heading_path),
        }
        if extra:
            # Chroma allows str/int/float/bool — coerce lists to strings.
            for k, v in extra.items():
                if isinstance(v, list):
                    metadata[k] = " | ".join(map(str, v))
                elif v is None:
                    continue
                else:
                    metadata[k] = v

        self.chunks.append(
            Chunk(
                id=f"{self.source}::{digest}",
                text=embed_text,
                raw_text=raw_text,
                metadata=metadata,
            )
        )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _normalize_list(value: Any) -> str:
    """MinerU sometimes gives strings, sometimes lists. Normalize to a string."""
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(v).strip() for v in value if v).strip()
    return str(value).strip()


def _tail_tokens(text: str, n_tokens: int) -> str:
    """Return roughly the last n_tokens of text for chunk overlap."""
    tokens = _encoder.encode(text)
    if len(tokens) <= n_tokens:
        return text
    tail = _encoder.decode(tokens[-n_tokens:])
    # Clip to a sentence-ish boundary so overlap doesn't start mid-word.
    m = re.search(r"[.!?]\s", tail)
    return tail[m.end():] if m else tail