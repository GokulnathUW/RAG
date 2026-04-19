#!/usr/bin/env python3
"""
Upload local raw document(s) to a Snowflake internal stage (for later ingest / Cortex / parsing in Snowflake).

Usage (from repo root)::

  PYTHONPATH=src python scripts/upload_raw_to_snowflake_stage.py
  PYTHONPATH=src python scripts/upload_raw_to_snowflake_stage.py --file /path/to/guide.pdf

Default: uploads all regular files under DATA_RAW_DIR (e.g. data/raw).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from snowflake.snowpark import Session  # noqa: E402

from rag.settings import DATA_RAW_DIR, SNOWFLAKE_RAW_STAGE  # noqa: E402
from rag.snowflake_session import (  # noqa: E402
    ensure_internal_stage_sse,
    ensure_session_context,
    get_snowflake_session_parameters,
)


def _iter_files(raw_dir: Path, patterns: tuple[str, ...]) -> list[Path]:
    if not raw_dir.is_dir():
        return []
    out: list[Path] = []
    for p in sorted(raw_dir.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        if p.suffix.lower() in patterns:
            out.append(p)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file",
        type=Path,
        help="Upload a single file instead of scanning DATA_RAW_DIR.",
    )
    parser.add_argument(
        "--prefix",
        default="raw/",
        help="Prefix inside the stage (default: raw/).",
    )
    args = parser.parse_args()

    params = get_snowflake_session_parameters()
    stage_name = SNOWFLAKE_RAW_STAGE.strip() or "RAG_RAW_STAGE"
    pfx = args.prefix.strip("/") + "/" if args.prefix.strip() else ""
    stage_put_path = f"@{stage_name}/{pfx}"

    supported = (".pdf", ".txt", ".md", ".markdown")

    if args.file:
        files = [args.file.resolve()]
        for f in files:
            if not f.is_file():
                raise SystemExit(f"Not a file: {f}")
            if f.suffix.lower() not in supported:
                raise SystemExit(f"Unsupported type {f.suffix!r}; allowed: {supported}")
    else:
        files = _iter_files(DATA_RAW_DIR, supported)
        if not files:
            raise SystemExit(
                f"No files matching {supported} under {DATA_RAW_DIR}. "
                "Add documents or pass --file /path/to/doc.pdf"
            )

    session = Session.builder.configs(params).create()
    try:
        ensure_session_context(session)
        ensure_internal_stage_sse(session, stage_name)
        print(f"Using stage @{stage_name} → prefix {args.prefix!r}", flush=True)

        for local in files:
            # Snowpark PUT accepts absolute paths; use forward slashes for consistency
            local_str = local.as_posix()
            results = session.file.put(
                local_str,
                stage_put_path,
                auto_compress=False,
                overwrite=True,
            )
            for r in results:
                # `target` is the path inside the stage (e.g. raw/yourfile.pdf) — use this if the UI looks "empty"
                print(
                    f"{local.name}: {r.status} → stage path {r.target!r} {r.message or ''}".strip(),
                    flush=True,
                )
    finally:
        session.close()


if __name__ == "__main__":
    main()
