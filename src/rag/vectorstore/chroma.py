"""Persist chunk text in a local ChromaDB collection (Chroma default embedding: ONNX MiniLM L6 v2)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import chromadb  # pyright: ignore[reportMissingImports]
from chromadb.api import ClientAPI  # pyright: ignore[reportMissingImports]
from chromadb.errors import NotFoundError  # pyright: ignore[reportMissingImports]
from chromadb.api.models.Collection import Collection  # pyright: ignore[reportMissingImports]

from rag.ingest.chunker import TextChunk
from rag.settings import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR
from rag.types import Document

# Chroma upsert payload size (avoid huge single requests)
_DEFAULT_UPSERT_BATCH = 128


def _chunk_id(source_path: Path, chunk_index: int) -> str:
    key = f"{source_path.resolve()}::{chunk_index}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def get_chroma_client(*, persist_directory: Path | None = None) -> ClientAPI:
    path = persist_directory or CHROMA_PERSIST_DIR
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def get_collection(
    *,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
    reset: bool = False,
) -> Collection:
    """
    Return the RAG collection, optionally recreating it when ``reset`` is True.

    Uses Chroma's **default** embedding function (``DefaultEmbeddingFunction`` → ONNX
    MiniLM L6 v2). Do not pass a custom ``embedding_function`` here: opening with a
    mismatched function conflicts with the persisted collection configuration.
    """
    name = collection_name or CHROMA_COLLECTION_NAME
    client = get_chroma_client(persist_directory=persist_directory)

    if reset:
        try:
            client.delete_collection(name=name)
        except Exception:
            pass
        return client.create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    try:
        return client.get_collection(name=name)
    except NotFoundError:
        return client.create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )


def upsert_text_chunks(
    chunks: list[TextChunk],
    *,
    replace: bool = False,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
    batch_size: int = _DEFAULT_UPSERT_BATCH,
) -> int:
    """
    Store or update chunk **text** in Chroma; vectors use the collection default embedder.

    Each record id is stable from (source path, chunk index). With ``replace=True``,
    the collection is cleared first so a full re-ingest does not leave stale rows.
    """
    if not chunks:
        if replace:
            get_collection(
                persist_directory=persist_directory,
                collection_name=collection_name,
                reset=True,
            )
        return 0

    collection = get_collection(
        persist_directory=persist_directory,
        collection_name=collection_name,
        reset=replace,
    )

    ids: list[str] = []
    documents: list[Document] = []
    metadatas: list[dict[str, str | int]] = []

    for ch in chunks:
        ids.append(_chunk_id(ch.source_path, ch.chunk_index))
        documents.append(ch.text)
        metadatas.append(
            {
                "source_path": str(ch.source_path.resolve()),
                "source_file": ch.source_path.name,
                "chunk_index": ch.chunk_index,
            }
        )

    for i in range(0, len(ids), batch_size):
        batch = slice(i, i + batch_size)
        collection.upsert(
            ids=ids[batch],
            documents=documents[batch],
            metadatas=metadatas[batch],
        )

    return len(ids)
