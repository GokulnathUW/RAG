#!/usr/bin/env python3
"""
Chunk cleaned text on SNOWFLAKE_PROCESSED_STAGE (processed/...) and append rows to a Snowflake table.

Use --replace to TRUNCATE the table first when you are re-ingesting or refreshing data; otherwise
new runs append (and can duplicate rows for the same sources).

Usage::

  PYTHONPATH=src python scripts/upload_chunks.py
  PYTHONPATH=src python scripts/upload_chunks.py --replace
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from snowflake.snowpark import Session  # noqa: E402
from snowflake.snowpark.types import (  # noqa: E402
    IntegerType,
    StringType,
    StructField,
    StructType,
    VectorType,
)

from rag.ingest.chunker import RawDocument, chunk_document  # noqa: E402
from rag.settings import (  # noqa: E402
    SNOWFLAKE_DATABASE,
    SNOWFLAKE_PROCESSED_STAGE,
    SNOWFLAKE_SCHEMA,
)
from rag.snowflake_session import ensure_session_context, get_snowflake_session_parameters  # noqa: E402

_SUFFIXES = (".pdf", ".txt", ".md", ".markdown")
_DEFAULT_PREFIX = "processed/"
_DEFAULT_TABLE = "RAG_DOCUMENT_CHUNKS"
_BATCH = 128
# VALUES + AI_EMBED per SQL statement (query size / Cortex limits)
_EMBED_MODEL     = "snowflake-arctic-embed-l-v2.0"
_EMBED_DIMS      = 1024
_EMBED_SQL_BATCH = 32


def _path_inside_stage(list_name: str, stage_name: str) -> str:
    rel = str(list_name).replace("\\", "/")
    parts = rel.split("/")
    sn = stage_name.strip()
    if parts and parts[0].lower() == sn.lower():
        return "/".join(parts[1:])
    return rel


def _list_processed_files(session: Session, stage_name: str, prefix: str) -> list[str]:
    rows = session.sql(f"LIST @{stage_name}").collect() or []
    root = prefix.strip().strip("/")
    check = f"{root}/" if root else ""
    out: list[str] = []
    for row in rows:
        d = row.as_dict()
        name = d.get("name") or d.get("NAME") or row[0]
        if name is None:
            continue
        rel = _path_inside_stage(str(name), stage_name)
        if check and not rel.startswith(check):
            continue
        if not rel.lower().endswith(_SUFFIXES):
            continue
        out.append(rel)
    return sorted(set(out))


def _read_stage_file(session: Session, stage_at: str, relative_path: str) -> str:
    rel = relative_path.replace("\\", "/").lstrip("/")
    remote = f"{stage_at.strip().rstrip('/')}/{rel}"
    tmp = Path(tempfile.mkdtemp(prefix="sf_get_"))
    try:
        session.file.get(remote, str(tmp))

        files = [p for p in tmp.rglob("*") if p.is_file()]
        if not files:
            raise FileNotFoundError(f"Empty GET from {remote}")

        base = Path(rel).name
        match = next((p for p in files if p.name == base), files[0])
        return match.read_text(encoding="utf-8", errors="replace")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _chunks_table_fqn(table: str) -> str:
    def q(x: str) -> str:
        s = x.strip()
        return '"' + s.replace('"', '""') + '"'

    return ".".join(q(x) for x in (SNOWFLAKE_DATABASE.strip(), SNOWFLAKE_SCHEMA.strip(), table.strip()))


def _ensure_table(session: Session, table: str, dim: int) -> None:
    fqn = _chunks_table_fqn(table)
    session.sql(
        f"""
        CREATE TABLE IF NOT EXISTS {fqn} (
          CHUNK_INDEX INTEGER NOT NULL,
          SOURCE_PATH VARCHAR(16777216) NOT NULL,
          TEXT VARCHAR(16777216) NOT NULL,
          EMBEDDING VECTOR(FLOAT, {dim}) NOT NULL
        )
        """
    ).collect()


def _sql_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _embed_texts(session: Session, model: str, texts: list[str]) -> list[list[float]]:
    """Call AI_EMBED in Snowflake for each batch of texts (same order as input)."""
    if not texts:
        return []
    model_sql = _sql_str(model)
    out: list[list[float]] = []
    for start in range(0, len(texts), _EMBED_SQL_BATCH):
        batch = texts[start : start + _EMBED_SQL_BATCH]
        values_sql = ", ".join(
            f"({start + i}, {_sql_str(t)})" for i, t in enumerate(batch)
        )
        q = f"""
        SELECT t.idx, AI_EMBED({model_sql}, t.txt) AS emb
        FROM VALUES {values_sql} AS t (idx, txt)
        ORDER BY t.idx
        """
        rows = session.sql(q).collect()
        for row in rows:
            # AI_EMBED returns a VECTOR; normalize to Python floats for Snowpark VectorType.
            out.append([float(x) for x in row[1]])
    if len(out) != len(texts):
        raise RuntimeError(
            f"AI_EMBED returned {len(out)} vector(s), expected {len(texts)}"
        )
    return out


def _append_rows(
    session: Session,
    table: str,
    rows: list[tuple[int, str, str, list[float]]],
    dim: int,
) -> int:
    if not rows:
        return 0
    schema = StructType(
        [
            StructField("CHUNK_INDEX", IntegerType()),
            StructField("SOURCE_PATH", StringType()),
            StructField("TEXT", StringType()),
            StructField("EMBEDDING", VectorType(float, dim)),
        ]
    )
    df = session.create_dataframe(rows, schema)
    df.write.mode("append").save_as_table(
        [SNOWFLAKE_DATABASE.strip(), SNOWFLAKE_SCHEMA.strip(), table.strip()]
    )
    return len(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prefix", default=_DEFAULT_PREFIX, help="LIST filter on processed stage.")
    p.add_argument("--table", default=_DEFAULT_TABLE, help="Table name in current schema.")
    p.add_argument(
        "--replace",
        action="store_true",
        help="TRUNCATE the table before loading (use for refresh / re-ingest; avoids duplicate chunks).",
    )
    p.add_argument(
        "--file",
        default=None,
        help="Single path on the processed stage (e.g. processed/raw/x.pdf).",
    )
    args = p.parse_args()

    proc = (SNOWFLAKE_PROCESSED_STAGE.strip() or "RAG_PROCESSED_STAGE").strip()
    stage_at = f"@{proc}"
    table = args.table.strip()
    embed_model = (
        os.environ.get("CORTEX_EMBEDDING_MODEL", "").strip()
        or _EMBED_MODEL
    )
    dim = _EMBED_DIMS

    session = Session.builder.configs(get_snowflake_session_parameters()).create()
    try:
        ensure_session_context(session)
        _ensure_table(session, table, dim)
        if args.replace:
            session.sql(f"TRUNCATE TABLE {_chunks_table_fqn(table)}").collect()

        if args.file:
            rels = [args.file.replace("\\", "/").lstrip("/")]
        else:
            rels = _list_processed_files(session, proc, args.prefix)
        if not rels:
            raise SystemExit(f"No files under {stage_at} with prefix {args.prefix!r}. Run cleaner.py first.")

        all_chunks: list = []
        for rel in rels:
            text = _read_stage_file(session, stage_at, rel)
            doc = RawDocument(Path(rel), text)
            all_chunks.extend(chunk_document(doc))

        if not all_chunks:
            print("No chunks produced.", flush=True)
            return

        texts = [c.text for c in all_chunks]
        vectors = _embed_texts(session, embed_model, texts)
        paths = [str(c.source_path).replace("\\", "/") for c in all_chunks]

        rows: list[tuple[int, str, str, list[float]]] = []
        for ch, vec, sp in zip(all_chunks, vectors, paths):
            rows.append((ch.chunk_index, sp, ch.text, vec))

        n = 0
        for i in range(0, len(rows), _BATCH):
            n += _append_rows(session, table, rows[i : i + _BATCH], dim)

        print(f"Loaded {n} row(s) into {_chunks_table_fqn(table)}.", flush=True)
    finally:
        session.close()


if __name__ == "__main__":
    main()
