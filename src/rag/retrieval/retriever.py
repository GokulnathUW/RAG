"""Retrieve relevant chunks for a user query (PLANNING §2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag.settings import RETRIEVAL_TOP_K
from rag.types import Text
from rag.vectorstore.chroma import get_collection


@dataclass(frozen=True)
class RetrievedChunk:
    """One raw chunk returned from the vector store (PLANNING 2.3)."""

    record_id: str
    """Stable Chroma row id (same value used at upsert)."""

    text: Text
    source_path: Path
    chunk_index: int
    distance: float | None


def retrieve(
    query: Text,
    *,
    top_k: int | None = None,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
) -> list[RetrievedChunk]:
    """
    Retrieval pipeline for PLANNING steps 2.1–2.3.

    2.1 — Take the user ``query`` as input (non-empty after stripping).
    2.2 — Run vector search for the top-``k`` neighbors (Chroma embeds the query).
    2.3 — Return the stored raw chunk text (and metadata) for those hits.
    """
    q = query.strip()
    if not q:
        raise ValueError("query must be non-empty")

    k = top_k if top_k is not None else RETRIEVAL_TOP_K
    if k < 1:
        raise ValueError("top_k must be at least 1")

    collection = get_collection(
        persist_directory=persist_directory,
        collection_name=collection_name,
        reset=False,
    )

    raw = collection.query(
        query_texts=[q],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    ids = raw.get("ids") or []
    if not ids or not ids[0]:
        return []

    out: list[RetrievedChunk] = []
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]

    for i in range(len(ids[0])):
        rid = str(ids[0][i])
        text = docs[i] if i < len(docs) else ""
        meta = metas[i] if i < len(metas) else None
        dist = dists[i] if i < len(dists) else None
        sp = (meta or {}).get("source_path", "")
        ci = (meta or {}).get("chunk_index", 0)
        try:
            chunk_index = int(ci)
        except (TypeError, ValueError):
            chunk_index = 0
        out.append(
            RetrievedChunk(
                record_id=rid,
                text=text or "",
                source_path=Path(sp) if sp else Path(),
                chunk_index=chunk_index,
                distance=float(dist) if dist is not None else None,
            )
        )
    return out
