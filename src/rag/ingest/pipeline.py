"""Ingest pipeline: read → clean → chunk → Chroma (embeddings via Chroma)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from rag.ingest.chunker import TextChunk, chunk_documents
from rag.ingest.reader import RawDocument, iter_documents
from rag.settings import DATA_RAW_DIR

if TYPE_CHECKING:
    from rag.embedding.chunks import EmbeddedChunk


def load_cleaned_documents(raw_dir: Path | None = None) -> list[RawDocument]:
    """Read all documents under the raw directory and return cleaned text per file."""
    return iter_documents(raw_dir or DATA_RAW_DIR)


def load_chunked_documents(raw_dir: Path | None = None) -> list[TextChunk]:
    """Read, clean, and chunk all documents under the raw directory."""
    return chunk_documents(load_cleaned_documents(raw_dir))


def load_embedded_chunks(raw_dir: Path | None = None) -> list[EmbeddedChunk]:
    """Read, clean, chunk, and embed all documents under the raw directory."""
    from rag.embedding.chunks import embed_chunks

    return embed_chunks(load_chunked_documents(raw_dir))


def ingest_to_chroma(
    raw_dir: Path | None = None,
    *,
    replace: bool = False,
) -> int:
    """
    Chunk all documents from ``raw_dir`` and upsert into Chroma (vectors computed by Chroma).

    With ``replace=True``, the collection is recreated before upsert (full re-ingest).
    """
    from rag.vectorstore.chroma import upsert_text_chunks

    chunks = load_chunked_documents(raw_dir)
    return upsert_text_chunks(chunks, replace=replace)
