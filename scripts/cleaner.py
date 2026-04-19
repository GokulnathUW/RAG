#!/usr/bin/env python3
"""
Read each file under @SNOWFLAKE_RAW_STAGE/raw using SNOWFLAKE.CORTEX.PARSE_DOCUMENT
then clean the text, and PUT UTF-8 text to @SNOWFLAKE_PROCESSED_STAGE/processed/ with the **same path and filename**
as under raw/ (e.g. raw/a.pdf → processed/a.pdf).

Usage::

  PYTHONPATH=src python scripts/cleaner.py
  PYTHONPATH=src python scripts/cleaner.py --file raw/one.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from snowflake.snowpark import Session  # noqa: E402

from rag.ingest.cleaner import clean_text  # noqa: E402
from rag.settings import SNOWFLAKE_PROCESSED_STAGE, SNOWFLAKE_RAW_STAGE  # noqa: E402
from rag.snowflake_session import (  # noqa: E402
    ensure_internal_stage_sse,
    ensure_session_context,
    get_snowflake_session_parameters,
)

_SUFFIXES = (".pdf", ".txt", ".md", ".markdown")


def _path_relative_to_stage(list_name: str, stage_name: str) -> str:
    """
    LIST returns name like <stage>/raw/file.pdf; PARSE_DOCUMENT expects raw/file.pdf.
    Strip a leading <stage>/ (case-insensitive) when present.
    """
    rel = str(list_name).replace("\\", "/")
    parts = rel.split("/")
    sn = stage_name.strip()
    if parts and parts[0].lower() == sn.lower():
        return "/".join(parts[1:])
    return rel


def _sql_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _text_from_parse_document_json(json_str: str | None) -> str:
    """PARSE_DOCUMENT JSON: content, metadata, errorInformation (no pages in our usage)."""
    if not json_str or not str(json_str).strip():
        return ""
    data = json.loads(json_str)
    err = data.get("errorInformation")
    if err:
        raise RuntimeError(f"PARSE_DOCUMENT error: {err}")
    c = data.get("content")
    return "" if c is None else str(c)


def _list_stage_files(session: Session, *, stage_name: str, prefix: str) -> list[str]:
    rows = session.sql(f"LIST @{stage_name}").collect()
    if not rows:
        return []

    out: list[str] = []
    for row in rows:
        d = row.as_dict()
        name = d.get("name") or d.get("NAME") or row[0]
        if name is None:
            continue
        rel = _path_relative_to_stage(str(name), stage_name)
        if prefix and not rel.startswith(prefix):
            continue
        if not rel.lower().endswith(_SUFFIXES):
            continue
        out.append(rel)
    return sorted(set(out))


def _read_cortex(session: Session, *, stage_at: str, relative_path: str) -> str:
    rel = relative_path.replace("\\", "/")
    q = f"""
    SELECT TO_VARCHAR(
      SNOWFLAKE.CORTEX.PARSE_DOCUMENT(
        {_sql_str(stage_at.strip())},
        {_sql_str(rel)},
        OBJECT_CONSTRUCT('mode', 'LAYOUT')
      )
    )
    """
    rows = session.sql(q).collect()
    if not rows:
        return ""
    cell = rows[0][0]
    return _text_from_parse_document_json(str(cell) if cell is not None else "")


def _processed_key(raw_relative: str) -> str:
    """raw/foo.pdf → processed/foo.pdf; raw/sub/a.md → processed/sub/a.md."""
    r = raw_relative.replace("\\", "/")
    if r.startswith("raw/"):
        return "processed/" + r[4:]
    return "processed/" + Path(r).name


def _put_parent_on_stage(processed_stage: str, processed_relative: str) -> str:
    """@STAGE/processed/sub/ for processed/sub/file.pdf"""
    parent = Path(processed_relative).parent.as_posix()
    if parent in ("", "."):
        return f"@{processed_stage}/"
    return f"@{processed_stage}/{parent}/"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prefix",
        default="raw/",
        help="List only files under this path on the raw stage (default: raw/).",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Single path relative to raw stage (e.g. raw/doc.pdf).",
    )
    args = parser.parse_args()

    raw_stage = (SNOWFLAKE_RAW_STAGE.strip() or "RAG_RAW_STAGE").strip()
    proc_stage = (SNOWFLAKE_PROCESSED_STAGE.strip() or "RAG_PROCESSED_STAGE").strip()
    raw_at = f"@{raw_stage}"

    params = get_snowflake_session_parameters()
    session = Session.builder.configs(params).create()
    try:
        ensure_session_context(session)
        ensure_internal_stage_sse(session, proc_stage)
        print(f"{raw_at} → @{proc_stage}/processed/ (same names)", flush=True)

        if args.file:
            rels = [args.file.replace("\\", "/").lstrip("/")]
        else:
            rels = _list_stage_files(session, stage_name=raw_stage, prefix=args.prefix)
        if not rels:
            raise SystemExit(
                f"No files under {raw_at} with prefix {args.prefix!r}. Upload raw files first."
            )

        for rel in rels:
            body = _read_cortex(session, stage_at=raw_at, relative_path=rel)
            cleaned = clean_text(body)
            out_rel = _processed_key(rel)
            dest = _put_parent_on_stage(proc_stage, out_rel)
            fname = Path(out_rel).name

            with tempfile.TemporaryDirectory(prefix="sf_clean_") as td:
                local = Path(td) / fname
                local.write_text(cleaned, encoding="utf-8", newline="\n")
                results = session.file.put(
                    local.as_posix(),
                    dest,
                    auto_compress=False,
                    overwrite=True,
                )
                r0 = results[0] if results else None
                status = r0.status if r0 else "?"
                msg = (r0.message or "") if r0 else ""
                print(f"{rel} → {out_rel}: {status} {msg}".strip(), flush=True)
    finally:
        session.close()


if __name__ == "__main__":
    main()
