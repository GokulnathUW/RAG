from __future__ import annotations

from pathlib import Path

import pytest
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from rag.ingest.chunker import TextChunk
from rag.vectorstore.chroma import get_collection, upsert_text_chunks


@pytest.fixture(scope="module")
def st_embedding_function() -> SentenceTransformerEmbeddingFunction:
    """Same shape as production: MiniLM + L2 norm (Chroma computes vectors on upsert/query)."""
    return SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2",
        device="cpu",
        normalize_embeddings=True,
    )


def test_upsert_text_chunks_roundtrip(
    tmp_path: Path, st_embedding_function: SentenceTransformerEmbeddingFunction
) -> None:
    persist = tmp_path / "chroma_data"
    name = "test_rag"
    chunks = [
        TextChunk(tmp_path / "doc" / "a.txt", 0, "hello world"),
        TextChunk(tmp_path / "doc" / "a.txt", 1, "second chunk"),
    ]
    n = upsert_text_chunks(
        chunks,
        persist_directory=persist,
        collection_name=name,
        replace=True,
        embedding_function=st_embedding_function,
    )
    assert n == 2

    col = get_collection(
        persist_directory=persist,
        collection_name=name,
        reset=False,
        embedding_function=st_embedding_function,
    )
    assert col.count() == 2
    out = col.get(include=["embeddings", "documents", "metadatas"])
    assert len(out["ids"]) == 2
    texts = set(out["documents"])
    assert "hello world" in texts and "second chunk" in texts


def test_upsert_empty_chunks_with_replace(
    tmp_path: Path, st_embedding_function: SentenceTransformerEmbeddingFunction
) -> None:
    persist = tmp_path / "chroma_data"
    name = "empty_test"
    upsert_text_chunks(
        [],
        persist_directory=persist,
        collection_name=name,
        replace=True,
        embedding_function=st_embedding_function,
    )
    col = get_collection(
        persist_directory=persist,
        collection_name=name,
        reset=False,
        embedding_function=st_embedding_function,
    )
    assert col.count() == 0
