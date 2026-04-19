"""Persist chunk text in a local ChromaDB collection (embeddings via Chroma embedding function)."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb  # pyright: ignore[reportMissingImports]
import torch
from chromadb.api import ClientAPI  # pyright: ignore[reportMissingImports]
from chromadb.api.models.Collection import Collection  # pyright: ignore[reportMissingImports]
from chromadb.utils.embedding_functions import (  # pyright: ignore[reportMissingImports]
    SentenceTransformerEmbeddingFunction,
)

from rag.ingest.chunker import TextChunk
from rag.settings import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR, EMBEDDING_MODEL

# Chroma upsert payload size (avoid huge single requests)
_DEFAULT_UPSERT_BATCH = 128


def _chunk_id(source_path: Path, chunk_index: int) -> str:
    key = f"{source_path.resolve()}::{chunk_index}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@lru_cache(maxsize=4)
def _sentence_transformer_ef(model_name: str, device: str) -> SentenceTransformerEmbeddingFunction:
    """One SentenceTransformerEmbeddingFunction per (model, device); matches ``embed_texts`` defaults."""
    return SentenceTransformerEmbeddingFunction(
        model_name=model_name,
        device=device,
        normalize_embeddings=True,
    )


def get_chroma_embedding_function() -> SentenceTransformerEmbeddingFunction:
    """
    Chroma embedding function aligned with ``rag.embedding.model.embed_texts``:

    same ``EMBEDDING_MODEL``, L2-normalized vectors, cosine-friendly search with ``hnsw:space``.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return _sentence_transformer_ef(EMBEDDING_MODEL.strip(), device)


def get_chroma_client(*, persist_directory: Path | None = None) -> ClientAPI:
    path = persist_directory or CHROMA_PERSIST_DIR
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def get_collection(
    *,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
    reset: bool = False,
    embedding_function: Any | None = None,
) -> Collection:
    """Return the RAG collection, optionally recreating it when ``reset`` is True."""
    name = collection_name or CHROMA_COLLECTION_NAME
    client = get_chroma_client(persist_directory=persist_directory)
    if reset:
        try:
            client.delete_collection(name=name)
        except Exception:
            pass
    ef = embedding_function if embedding_function is not None else get_chroma_embedding_function()
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=ef,
    )


def upsert_text_chunks(
    chunks: list[TextChunk],
    *,
    replace: bool = False,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
    batch_size: int = _DEFAULT_UPSERT_BATCH,
    embedding_function: Any | None = None,
) -> int:
    """
    Store or update chunk text in Chroma; embeddings are computed by the collection's
    embedding function (SentenceTransformer + L2 norm, same as former ``embed_texts`` path).

    Each record id is stable from (source path, chunk index). With ``replace=True``,
    the collection is cleared first so a full re-ingest does not leave stale rows.
    """
    if not chunks:
        if replace:
            get_collection(
                persist_directory=persist_directory,
                collection_name=collection_name,
                reset=True,
                embedding_function=embedding_function,
            )
        return 0

    collection = get_collection(
        persist_directory=persist_directory,
        collection_name=collection_name,
        reset=replace,
        embedding_function=embedding_function,
    )

    ids: list[str] = []
    documents: list[str] = []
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
