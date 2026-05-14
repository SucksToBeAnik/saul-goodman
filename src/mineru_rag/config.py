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
    bm25_persist_dir: Path = Path(
        os.getenv("BM25_PERSIST_DIR", "./output/bm25")
    )
    traces_dir: Path = Path(os.getenv("TRACES_DIR", "./output/traces"))

    # Embedding
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
    )

    # Reranker
    reranker_model: str = os.getenv(
        "RERANKER_MODEL", "BAAI/bge-reranker-base"
    )

    # Chunking
    max_chunk_tokens: int = int(os.getenv("MAX_CHUNK_TOKENS", "512"))
    chunk_overlap_tokens: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "50"))

    # Chroma
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "documents")

    # Retrieval defaults
    dense_top_k: int = int(os.getenv("DENSE_TOP_K", "30"))
    bm25_top_k: int = int(os.getenv("BM25_TOP_K", "30"))
    rerank_top_k: int = int(os.getenv("RERANK_TOP_K", "8"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))

    # Ollama
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    ollama_drafter_model: str = os.getenv("OLLAMA_DRAFTER_MODEL", "gemma4:latest")
    ollama_auditor_model: str = os.getenv("OLLAMA_AUDITOR_MODEL", "qwen3:8b")
    ollama_planner_model: str = os.getenv("OLLAMA_PLANNER_MODEL", "gemma4:latest")
    ollama_judge_model: str = os.getenv("OLLAMA_JUDGE_MODEL", "qwen3.5:9b")
    eval_runs_dir: Path = Path(os.getenv("EVAL_RUNS_DIR", "./output/eval"))

    def ensure_dirs(self) -> None:
        """Create persistence directories if they don't exist."""
        self.parsed_output_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.bm25_persist_dir.mkdir(parents=True, exist_ok=True)
        self.traces_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()