"""Attach embedding vectors to chunked text."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from rag.embedding.model import embed_texts
from rag.ingest.chunker import TextChunk


@dataclass(frozen=True)
class EmbeddedChunk:
    """Chunk text plus its dense embedding vector."""

    source_path: Path
    chunk_index: int
    text: str
    embedding: NDArray[np.float32]


def embed_chunks(
    chunks: list[TextChunk],
    *,
    batch_size: int | None = None,
    normalize_embeddings: bool = True,
) -> list[EmbeddedChunk]:
    """Compute embeddings for each chunk (batched)."""
    if not chunks:
        return []
    texts = [c.text for c in chunks]
    vectors = embed_texts(
        texts,
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
    )
    if vectors.shape[0] != len(chunks):
        raise RuntimeError("embedding count does not match chunk count")
    return [
        EmbeddedChunk(
            source_path=c.source_path,
            chunk_index=c.chunk_index,
            text=c.text,
            embedding=vectors[i].copy(),
        )
        for i, c in enumerate(chunks)
    ]
