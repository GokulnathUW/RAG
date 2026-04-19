"""Size-based chunking: tokenize → fixed windows with overlap → detokenize."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag.ingest.reader import RawDocument
from rag.ingest.tokenizer import decode, encode
from rag.settings import CHUNK_OVERLAP_TOKENS, CHUNK_SIZE_TOKENS
from rag.types import Text


@dataclass(frozen=True)
class TextChunk:
    """One detokenized segment from a source document."""

    source_path: Path
    chunk_index: int
    text: Text


def chunk_token_ids(
    token_ids: list[int],
    *,
    chunk_size: int,
    overlap: int,
) -> list[list[int]]:
    """Split token ids into overlapping windows of at most ``chunk_size`` tokens."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")
    if not token_ids:
        return []

    stride = chunk_size - overlap
    chunks: list[list[int]] = []
    start = 0
    n = len(token_ids)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(token_ids[start:end])
        if end >= n:
            break
        start += stride
    return chunks


def chunk_document(
    doc: RawDocument,
    *,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[TextChunk]:
    """Tokenize cleaned text, chunk by token count, detokenize each chunk."""
    size = chunk_size if chunk_size is not None else CHUNK_SIZE_TOKENS
    ov = overlap if overlap is not None else CHUNK_OVERLAP_TOKENS
    ids = encode(doc.text)
    windows = chunk_token_ids(ids, chunk_size=size, overlap=ov)
    out: list[TextChunk] = []
    for window in windows:
        text = decode(window).strip()
        if not text:
            continue
        out.append(
            TextChunk(
                source_path=doc.source_path,
                chunk_index=len(out),
                text=text,
            )
        )
    return out


def chunk_documents(
    documents: list[RawDocument],
    *,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[TextChunk]:
    """Chunk each document; ``chunk_index`` is per source file (0-based)."""
    result: list[TextChunk] = []
    for doc in documents:
        result.extend(chunk_document(doc, chunk_size=chunk_size, overlap=overlap))
    return result
