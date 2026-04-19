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

# Tokenizer id for chunk sizing (MiniLM family; align with Cortex embed model if you change it)
EMBEDDING_MODEL = _str_from_env("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Chunking (PLANNING.md baseline)
CHUNK_SIZE_TOKENS    = _int_from_env("CHUNK_SIZE_TOKENS", 512)
CHUNK_OVERLAP_TOKENS = _int_from_env("CHUNK_OVERLAP_TOKENS", 50)

# Retriever
RETRIEVAL_TOP_K = _int_from_env("RETRIEVAL_TOP_K", 5)

# Context assembly (PLANNING §3)
CONTEXT_CHUNK_SEPARATOR = _str_from_env("CONTEXT_CHUNK_SEPARATOR", "\n\n---\n\n")

# Ingest: raw documents root
DATA_RAW_DIR = _path_from_env("DATA_RAW_DIR", PROJECT_ROOT / "data" / "raw")

# Snowflake (Snowpark / stage upload — see scripts/upload_raw_to_snowflake_stage.py)
SNOWFLAKE_ACCOUNT = _str_from_env("SNOWFLAKE_ACCOUNT", "")
SNOWFLAKE_USER = _str_from_env("SNOWFLAKE_USER", "")
SNOWFLAKE_PASSWORD = os.environ.get("SNOWFLAKE_PASSWORD") or ""
SNOWFLAKE_WAREHOUSE = _str_from_env("SNOWFLAKE_WAREHOUSE", "")
SNOWFLAKE_DATABASE = _str_from_env("SNOWFLAKE_DATABASE", "")
SNOWFLAKE_SCHEMA = _str_from_env("SNOWFLAKE_SCHEMA", "PUBLIC")
SNOWFLAKE_ROLE = _str_from_env("SNOWFLAKE_ROLE", "")
SNOWFLAKE_RAW_STAGE = _str_from_env("SNOWFLAKE_RAW_STAGE", "RAG_RAW_STAGE")
# Cleaned text output stage (see scripts/cleaner.py)
SNOWFLAKE_PROCESSED_STAGE = _str_from_env("SNOWFLAKE_PROCESSED_STAGE", "RAG_PROCESSED_STAGE")
# Chunk + embedding table (see scripts/upload_chunks.py) and vector retrieval
SNOWFLAKE_RAG_CHUNKS_TABLE = _str_from_env("SNOWFLAKE_RAG_CHUNKS_TABLE", "RAG_DOCUMENT_CHUNKS")
# Cortex AI_EMBED model (must match ingest / upload_chunks)
CORTEX_EMBEDDING_MODEL = _str_from_env("CORTEX_EMBEDDING_MODEL", "snowflake-arctic-embed-l-v2.0")

# Cortex AI_COMPLETE (generation — see rag/generation/cortex_generator.py)
CORTEX_COMPLETE_MODEL = _str_from_env("CORTEX_COMPLETE_MODEL", "snowflake-arctic")
CORTEX_COMPLETE_TEMPERATURE = _float_from_env("CORTEX_COMPLETE_TEMPERATURE", 0.2)
CORTEX_COMPLETE_MAX_TOKENS = _int_from_env("CORTEX_COMPLETE_MAX_TOKENS", 1024)
