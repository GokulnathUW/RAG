"""Assemble one text prompt for Cortex AI_COMPLETE from retrieved chunks + user query."""

from __future__ import annotations

from collections.abc import Sequence

from rag.retrieval.retriever import RetrievedChunk
from rag.settings import CONTEXT_CHUNK_SEPARATOR

DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant answering questions using retrieved document excerpts.

Rules:
- Ground answers in the excerpts when they are relevant; prefer quoting or paraphrasing them.
- If the excerpts do not contain enough information, say so clearly.
- When helpful, refer to sources by file name (shown in excerpt headers).
- Be concise unless the user asks for detail."""

DEFAULT_RESPONSE_INSTRUCTION = """Answer the user's question using the retrieved excerpts above when applicable."""

DEFAULT_QUERY_PREFIX = "User question"


def format_retrieved_context(
    chunks: Sequence[RetrievedChunk],
    *,
    separator: str | None = None,
    include_source_headers: bool = True,
) -> str:
    """Join chunk texts with a separator; optional source labels."""
    sep = separator if separator is not None else CONTEXT_CHUNK_SEPARATOR
    if not chunks:
        return "(No relevant excerpts were retrieved.)"
    blocks: list[str] = []
    for i, ch in enumerate(chunks, start=1):
        body = ch.text.strip()
        if include_source_headers:
            src = ch.source_path.name or str(ch.source_path)
            header = f"[{i}] source={src!s} chunk_index={ch.chunk_index}"
            blocks.append(f"{header}\n{body}")
        else:
            blocks.append(body)
    return sep.join(blocks)


def build_generation_prompt(
    query: str,
    chunks: Sequence[RetrievedChunk],
    *,
    system_prompt: str | None = None,
    chunk_separator: str | None = None,
    query_prefix: str | None = None,
    response_instruction: str | None = None,
    include_source_headers: bool = True,
) -> str:
    """
    Single string prompt for AI_COMPLETE: instructions, retrieved excerpts, then the user question.
    """
    q = query.strip()
    if not q:
        raise ValueError("query must be non-empty")

    sys_p = system_prompt if system_prompt is not None else DEFAULT_SYSTEM_PROMPT
    qp = query_prefix if query_prefix is not None else DEFAULT_QUERY_PREFIX
    ri = response_instruction if response_instruction is not None else DEFAULT_RESPONSE_INSTRUCTION

    context_block = format_retrieved_context(
        chunks,
        separator=chunk_separator,
        include_source_headers=include_source_headers,
    )

    return (
        f"{sys_p}\n\n"
        f"---\n\n"
        f"Retrieved excerpts:\n\n{context_block}\n\n"
        f"{qp}:\n{q}\n\n"
        f"{ri}"
    )
