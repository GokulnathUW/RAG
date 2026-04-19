#!/usr/bin/env python3
"""Run RAG + Cortex ``AI_COMPLETE`` for each non-empty line in a UTF-8 file.

For each line: retrieve → ``build_generation_prompt`` → ``generate_completion``.

Prints **query**, **chunk_index** (retrieved chunks, in order), and **response** to stdout.

::

    PYTHONPATH=src python scripts/batch_answer.py queries.txt
    PYTHONPATH=src python scripts/batch_answer.py queries.txt -k 4 -o results.txt

Lines that are empty or start with ``#`` (after strip) are skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rag.context import build_generation_prompt  # noqa: E402
from rag.generation import generate_completion  # noqa: E402
from rag.retrieval import retrieve  # noqa: E402
from rag.settings import RETRIEVAL_TOP_K  # noqa: E402


def run_one(query: str, *, top_k: int | None) -> tuple[str, list[int]]:
    """Return (answer text, chunk_index values for retrieved chunks in order)."""
    chunks = retrieve(query, top_k=top_k)
    indices = [c.chunk_index for c in chunks]
    prompt = build_generation_prompt(query, chunks)
    answer = generate_completion(prompt)
    return answer, indices


def format_block(line_num: int, query: str, indices: list[int], answer: str) -> str:
    idx_line = ", ".join(str(i) for i in indices) if indices else "(none)"
    return (
        f"--- line {line_num} ---\n"
        f"query: {query}\n"
        f"chunk_index: {idx_line}\n"
        f"response:\n{answer}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch RAG: one query per line → retrieve → Cortex generation.",
    )
    parser.add_argument(
        "queries_file",
        type=Path,
        help="UTF-8 text file with one query per line.",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=None,
        metavar="K",
        help=f"Chunks to retrieve per query (default: {RETRIEVAL_TOP_K} from .env).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write the same report as stdout to this file.",
    )
    args = parser.parse_args()

    if not args.queries_file.is_file():
        print(f"Not a file: {args.queries_file}", file=sys.stderr)
        sys.exit(1)

    raw_lines = args.queries_file.read_text(encoding="utf-8", errors="replace").splitlines()
    work: list[tuple[int, str]] = []
    for line_num, raw in enumerate(raw_lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        work.append((line_num, line))

    blocks: list[str] = []
    for line_num, query in work:
        try:
            answer, indices = run_one(query, top_k=args.top_k)
        except Exception as e:
            blocks.append(
                f"--- line {line_num} ---\n"
                f"query: {query}\n"
                f"chunk_index: (error)\n"
                f"response:\nError ({type(e).__name__}): {e}\n"
            )
            continue
        blocks.append(format_block(line_num, query, indices, answer))

    report = "\n".join(blocks).rstrip() + ("\n" if blocks else "")
    sys.stdout.write(report)
    if args.output is not None:
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
