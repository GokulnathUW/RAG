#!/usr/bin/env python3
"""Run RAG + Hugging Face generator for each line in a query file.

For every non-empty line: retrieve → ``build_chat_messages`` → ``generate_completion``.
Prints the model answer and the ordered list of Chroma **record IDs** (no chunk body).

Progress (tqdm + step lines) goes to **stderr**; the final report goes to **stdout**.

Run from repo root::

    PYTHONPATH=src python scripts/batch_answer.py queries.txt
    PYTHONPATH=src python scripts/batch_answer.py queries.txt -k 4 -o results.txt

Lines starting with ``#`` (after strip) are skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tqdm import tqdm  # noqa: E402

from rag.context import build_chat_messages  # noqa: E402
from rag.generation import generate_completion  # noqa: E402
from rag.retrieval import retrieve  # noqa: E402
from rag.settings import RETRIEVAL_TOP_K  # noqa: E402


def _log(msg: str) -> None:
    """Progress lines on stderr so stdout stays clean for the report."""
    print(msg, file=sys.stderr, flush=True)


def _run_one_verbose(query: str, top_k: int | None) -> tuple[str, list[str]]:
    """Retrieve → prompt → generate with stderr progress."""
    _log("  … retrieval (vector search + chunk texts)")
    chunks = retrieve(query, top_k=top_k)
    n = len(chunks)
    _log(f"  ✓ retrieval done — {n} chunk(s)")

    _log("  … building chat prompt (context + query)")
    messages = build_chat_messages(query, chunks)
    _log("  ✓ prompt built")

    _log("  … LLM generation (this may take a while)")
    answer = generate_completion(messages)
    _log("  ✓ generation done")

    ids_in_order = [ch.record_id for ch in chunks]
    return answer, ids_in_order


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch RAG answers from a file (one query per line).",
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
        help="Write the same text that would go to stdout (default: print only).",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress tqdm bar and step logs (errors still print).",
    )
    args = parser.parse_args()

    if not args.queries_file.is_file():
        print(f"Not a file: {args.queries_file}", file=sys.stderr)
        sys.exit(1)

    text = args.queries_file.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    work: list[tuple[int, str]] = []
    for line_num, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        work.append((line_num, line))

    out_lines: list[str] = []
    k_eff = args.top_k if args.top_k is not None else RETRIEVAL_TOP_K

    iterator: list[tuple[int, str]] | tqdm = work
    if not args.quiet:
        iterator = tqdm(
            work,
            desc="batch_answer",
            unit="query",
            file=sys.stderr,
            leave=True,
        )

    for line_num, line in iterator:
        if not args.quiet:
            tqdm.write("", file=sys.stderr)
            tqdm.write(f"── Query line {line_num}: {line[:80]}{'…' if len(line) > 80 else ''}", file=sys.stderr)

        block: list[str] = []
        block.append("=" * 72)
        block.append(f"Line {line_num} | query: {line!r}")
        block.append("-" * 72)

        try:
            if args.quiet:
                chunks = retrieve(line, top_k=args.top_k)
                ids_in_order = [ch.record_id for ch in chunks]
                messages = build_chat_messages(line, chunks)
                answer = generate_completion(messages)
            else:
                answer, ids_in_order = _run_one_verbose(line, args.top_k)
        except ValueError as e:
            block.append(f"Error: {e}")
            block.append("")
            out_lines.extend(block)
            if not args.quiet:
                tqdm.write(f"  ✗ {e}", file=sys.stderr)
            continue
        except Exception as e:
            block.append(f"Error ({type(e).__name__}): {e}")
            block.append("")
            out_lines.extend(block)
            if not args.quiet:
                tqdm.write(f"  ✗ {type(e).__name__}: {e}", file=sys.stderr)
            continue

        block.append("Answer:")
        block.append(answer)
        block.append("")
        block.append(f"Chunk record IDs (retrieval order, 1 = most relevant; top_k={k_eff}):")
        if not ids_in_order:
            block.append("  (none — empty retrieval; ingest data or widen query.)")
        else:
            for rank, rid in enumerate(ids_in_order, start=1):
                block.append(f"  {rank}. {rid}")
        block.append("")
        out_lines.extend(block)

    report = "\n".join(out_lines).rstrip() + "\n"

    sys.stdout.write(report)
    if args.output is not None:
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
