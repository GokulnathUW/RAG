"""Retrieve relevant chunks for a user query via Snowflake vector search."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from snowflake.snowpark import Session

from rag.settings import (
    CORTEX_EMBEDDING_MODEL,
    RETRIEVAL_TOP_K,
    SNOWFLAKE_DATABASE,
    SNOWFLAKE_RAG_CHUNKS_TABLE,
    SNOWFLAKE_SCHEMA,
)
from rag.snowflake_session import ensure_session_context, get_snowflake_session_parameters
from rag.types import Text


@dataclass(frozen=True)
class RetrievedChunk:
    """One chunk row from the Snowflake RAG table."""

    record_id: str
    """Stable id: {SOURCE_PATH}#{CHUNK_INDEX}."""

    text: Text
    source_path: Path
    chunk_index: int
    distance: float | None
    """1 - cosine_similarity so smaller values mean closer matches (similar to distance metrics)."""


def _sql_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _chunks_table_fqn(table: str) -> str:
    def q(x: str) -> str:
        t = x.strip()
        return '"' + t.replace('"', '""') + '"'

    return ".".join(
        q(x) for x in (SNOWFLAKE_DATABASE.strip(), SNOWFLAKE_SCHEMA.strip(), table.strip())
    )


def _run_retrieval_sql(
    session: Session,
    query_text: str,
    top_k: int,
    table: str,
    embed_model: str,
) -> list[RetrievedChunk]:
    """Execute VECTOR_COSINE_SIMILARITY + AI_EMBED against the chunks table."""
    fqn = _chunks_table_fqn(table)
    model_sql = _sql_str(embed_model)
    query_sql = _sql_str(query_text)
    sql = f"""
    SELECT
      CHUNK_INDEX,
      SOURCE_PATH,
      TEXT,
      VECTOR_COSINE_SIMILARITY(EMBEDDING, AI_EMBED({model_sql}, {query_sql})) AS SIMILARITY
    FROM {fqn}
    ORDER BY SIMILARITY DESC
    LIMIT {int(top_k)}
    """
    rows = session.sql(sql).collect() or []
    out: list[RetrievedChunk] = []
    for row in rows:
        chunk_index = int(row[0])
        source_path = str(row[1] or "")
        text = str(row[2] or "")
        similarity = float(row[3])
        distance = max(0.0, 1.0 - similarity)
        rid = f"{source_path}#{chunk_index}"
        out.append(
            RetrievedChunk(
                record_id=rid,
                text=text,
                source_path=Path(source_path) if source_path else Path(),
                chunk_index=chunk_index,
                distance=distance,
            )
        )
    return out


def retrieve(
    query: Text,
    *,
    top_k: int | None = None,
    table: str | None = None,
    embed_model: str | None = None,
) -> list[RetrievedChunk]:
    """
    Embed query with Cortex AI_EMBED and return the top-k rows by VECTOR_COSINE_SIMILARITY
    to EMBEDDING in the chunks table.
    """
    q = query.strip()
    if not q:
        raise ValueError("query must be non-empty")

    k = top_k if top_k is not None else RETRIEVAL_TOP_K
    if k < 1:
        raise ValueError("top_k must be at least 1")

    tbl = (table or SNOWFLAKE_RAG_CHUNKS_TABLE).strip()
    model = (embed_model or CORTEX_EMBEDDING_MODEL).strip()

    session = Session.builder.configs(get_snowflake_session_parameters()).create()
    try:
        ensure_session_context(session)
        return _run_retrieval_sql(session, q, k, tbl, model)
    finally:
        session.close()
