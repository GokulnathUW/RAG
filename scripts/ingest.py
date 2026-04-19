#!/usr/bin/env python3
"""Ingest ``data/raw`` into Chroma: read → clean → chunk → upsert (embed via Chroma). Run from repo root."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rag.ingest import ingest_to_chroma  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB.")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Drop and recreate the collection before upserting (full re-ingest).",
    )
    args = parser.parse_args()

    n = ingest_to_chroma(replace=args.replace)
    print(f"Upserted {n} chunk(s) into Chroma collection.")


if __name__ == "__main__":
    main()
