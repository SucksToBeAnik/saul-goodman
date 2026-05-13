"""Centralized configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Application settings. Override via environment variables or .env file."""

    # Paths
    parsed_output_dir: Path = Path(
        os.getenv("PARSED_OUTPUT_DIR", "./output/parsed")
    )
    chroma_persist_dir: Path = Path(
        os.getenv("CHROMA_PERSIST_DIR", "./output/chroma")
    )

    # Embedding
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
    )

    # Chunking
    max_chunk_tokens: int = int(os.getenv("MAX_CHUNK_TOKENS", "512"))
    chunk_overlap_tokens: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "50"))

    # Chroma
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "documents")

    def ensure_dirs(self) -> None:
        """Create persistence directories if they don't exist."""
        self.parsed_output_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()