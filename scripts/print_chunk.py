#!/usr/bin/env python3
"""Print the full text of one chunk from the ingest pipeline (read → clean → chunk).

Uses ``DATA_RAW_DIR`` from ``.env``. ``chunk_no`` is the **0-based index** in the ordered
chunk list (same order as ingest: sorted source files, then chunk_index within each file).

Run from repo root::

    PYTHONPATH=src python scripts/print_chunk.py 0
    PYTHONPATH=src python scripts/print_chunk.py 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rag.ingest import load_chunked_documents  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Print one chunk by list index.")
    parser.add_argument(
        "chunk_no",
        type=int,
        help="0-based index into the chunk list (0 = first chunk, -1 = last).",
    )
    args = parser.parse_args()

    chunks = load_chunked_documents()
    if not chunks:
        print("No chunks (is data/raw empty or unsupported files?)", file=sys.stderr)
        sys.exit(1)

    try:
        chunk = chunks[args.chunk_no]
    except IndexError:
        n = len(chunks)
        print(
            f"chunk_no {args.chunk_no} is out of range (valid: -{n} .. {n - 1}).",
            file=sys.stderr,
        )
        sys.exit(1)

    rel: Path | str = chunk.source_path
    try:
        rel = chunk.source_path.relative_to(_ROOT)
    except ValueError:
        pass
    print(f"source: {rel}")
    print(f"chunk_index (per file): {chunk.chunk_index}")
    print(f"list_index: {args.chunk_no if args.chunk_no >= 0 else len(chunks) + args.chunk_no}")
    print()
    print(chunk.text)


if __name__ == "__main__":
    main()
