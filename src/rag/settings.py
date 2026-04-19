"""Configuration from environment variables; values are loaded from `.env` (see `.env.example`)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_env() -> None:
    here = Path(__file__).resolve().parent
    for directory in [here, *here.parents]:
        candidate = directory / ".env"
        if candidate.is_file():
            load_dotenv(candidate)
            return
    load_dotenv()


_load_env()


def _int_from_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _str_from_env(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


def _float_from_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _path_from_env(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    p = Path(raw.strip())
    if p.is_absolute():
        return p.resolve()
    return (PROJECT_ROOT / p).resolve()


OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY") or ""

# Generator (OpenAI API)
OPENAI_MODEL = _str_from_env("OPENAI_MODEL", "gpt-4o-mini")

# Generator (Hugging Face — local / HF Hub, for end-to-end testing without OpenAI)
HF_GENERATOR_MODEL = _str_from_env(
    "HF_GENERATOR_MODEL",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
)
HF_GENERATOR_MAX_NEW_TOKENS = _int_from_env("HF_GENERATOR_MAX_NEW_TOKENS", 512)
# auto | cpu | cuda
HF_GENERATOR_DEVICE = _str_from_env("HF_GENERATOR_DEVICE", "auto")
HF_GENERATOR_TEMPERATURE = _float_from_env("HF_GENERATOR_TEMPERATURE", 0.2)

# Embeddings (sentence-transformers; PLANNING.md baseline)
EMBEDDING_MODEL      = _str_from_env("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_BATCH_SIZE = _int_from_env("EMBEDDING_BATCH_SIZE", 32)

# Chunking (PLANNING.md baseline)
CHUNK_SIZE_TOKENS    = _int_from_env("CHUNK_SIZE_TOKENS", 512)
CHUNK_OVERLAP_TOKENS = _int_from_env("CHUNK_OVERLAP_TOKENS", 50)

# Retriever
RETRIEVAL_TOP_K = _int_from_env("RETRIEVAL_TOP_K", 5)

# Context assembly (PLANNING §3)
CONTEXT_CHUNK_SEPARATOR = _str_from_env("CONTEXT_CHUNK_SEPARATOR", "\n\n---\n\n")

# ChromaDB
CHROMA_PERSIST_DIR     = _path_from_env("CHROMA_PERSIST_DIR", PROJECT_ROOT / "data" / "chroma")
CHROMA_COLLECTION_NAME = _str_from_env("CHROMA_COLLECTION_NAME", "rag_documents")

# Ingest: raw documents root
DATA_RAW_DIR = _path_from_env("DATA_RAW_DIR", PROJECT_ROOT / "data" / "raw")
