#!/usr/bin/env python3
"""Validate retrieval: run a query against the Snowflake chunks table and print top-k rows.

Run from repo root::

    PYTHONPATH=src python scripts/retrieve.py "What is the take-home assignment?" -k 3

Uses SNOWFLAKE_* and SNOWFLAKE_RAG_CHUNKS_TABLE from .env (see .env.example).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rag.retrieval import retrieve  # noqa: E402
from rag.settings import RETRIEVAL_TOP_K  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrieve and print the top-k chunks for a query.",
    )
    parser.add_argument(
        "query",
        help="Search query (quote if it contains spaces).",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=None,
        metavar="K",
        help=f"Number of chunks to retrieve (default: {RETRIEVAL_TOP_K} from .env).",
    )
    args = parser.parse_args()

    try:
        chunks = retrieve(args.query, top_k=args.top_k)
    except ValueError as e:
        print(e, file=sys.stderr)
        sys.exit(1)

    k_eff = args.top_k if args.top_k is not None else RETRIEVAL_TOP_K
    print(f"query: {args.query.strip()!r}")
    print(f"top_k: {k_eff}")
    print(f"retrieved: {len(chunks)} chunk(s)\n")

    if not chunks:
        print("(no results — is the table empty? run scripts/upload_chunks.py first.)")
        return

    for i, ch in enumerate(chunks):
        rel = ch.source_path
        try:
            rel = ch.source_path.relative_to(_ROOT)
        except ValueError:
            pass
        dist = f"{ch.distance:.6f}" if ch.distance is not None else "n/a"
        print(
            f"--- [{i}] id={ch.record_id} | distance={dist} | {rel} | chunk_index={ch.chunk_index} ---"
        )
        print(ch.text)
        print()


if __name__ == "__main__":
    main()
