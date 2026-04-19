"""Recursive text splitting (LangChain) with token-length limits matching ingest settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter  # pyright: ignore[reportMissingImports]

from rag.ingest.tokenizer import encode
from rag.settings import CHUNK_OVERLAP_TOKENS, CHUNK_SIZE_TOKENS
from rag.types import Text


@dataclass(frozen=True)
class RawDocument:
    """Source path + cleaned text (for chunking; paths may be stage-relative Paths)."""

    source_path: Path
    text: str


@dataclass(frozen=True)
class TextChunk:
    """One segment from a source document."""

    source_path: Path
    chunk_index: int
    text: Text


def _token_length(text: str) -> int:
    return len(encode(text))


def _recursive_splitter(*, chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=_token_length,
    )


def chunk_document(
    doc: RawDocument,
    *,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[TextChunk]:
    """Split cleaned text with recursive separators; chunk size/overlap are in **tokens**."""
    size = chunk_size if chunk_size is not None else CHUNK_SIZE_TOKENS
    ov = overlap if overlap is not None else CHUNK_OVERLAP_TOKENS
    if size <= 0:
        raise ValueError("chunk_size must be positive")
    if ov < 0:
        raise ValueError("overlap must be non-negative")
    if ov >= size:
        raise ValueError("overlap must be less than chunk_size")

    if not doc.text.strip():
        return []

    splitter = _recursive_splitter(chunk_size=size, chunk_overlap=ov)
    pieces = splitter.split_text(doc.text)
    out: list[TextChunk] = []
    for piece in pieces:
        t = piece.strip()
        if not t:
            continue
        out.append(
            TextChunk(
                source_path=doc.source_path,
                chunk_index=len(out),
                text=t,
            )
        )
    return out


def chunk_documents(
    documents: list[RawDocument],
    *,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[TextChunk]:
    """Chunk each document; chunk_index is per source file (0-based)."""
    result: list[TextChunk] = []
    for doc in documents:
        result.extend(chunk_document(doc, chunk_size=chunk_size, overlap=overlap))
    return result
