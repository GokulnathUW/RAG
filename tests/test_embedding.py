from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rag.embedding.chunks import EmbeddedChunk, embed_chunks
from rag.embedding.model import embed_texts
from rag.ingest.chunker import TextChunk


def test_embed_chunks_empty() -> None:
    assert embed_chunks([]) == []


def test_embed_chunks_aligns_with_vectors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fake_embed_texts(
        texts: list[str],
        *,
        batch_size: int | None = None,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        n = len(texts)
        return np.arange(n * 3, dtype=np.float32).reshape(n, 3)

    monkeypatch.setattr("rag.embedding.chunks.embed_texts", fake_embed_texts)

    chunks = [
        TextChunk(tmp_path / "a.txt", 0, "hello"),
        TextChunk(tmp_path / "a.txt", 1, "world"),
    ]
    out = embed_chunks(chunks)
    assert len(out) == 2
    assert isinstance(out[0], EmbeddedChunk)
    assert out[0].embedding.shape == (3,)
    assert out[0].text == "hello"
    assert np.array_equal(out[1].embedding, np.array([3.0, 4.0, 5.0], dtype=np.float32))


def test_embed_texts_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Stub:
        def get_sentence_embedding_dimension(self) -> int:
            return 384

    monkeypatch.setattr(
        "rag.embedding.model.get_sentence_transformer",
        lambda: _Stub(),
    )
    out = embed_texts([])
    assert out.shape == (0, 384)
