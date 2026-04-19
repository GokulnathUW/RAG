"""Assemble system + retrieved context + user query for the generator (PLANNING §3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rag.retrieval.retriever import RetrievedChunk
from rag.settings import CONTEXT_CHUNK_SEPARATOR

# --- Defaults (override per call or wire from env later if needed) ---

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
    """PLANNING 3.1 — join chunk texts with a separator; optional source labels."""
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


@dataclass(frozen=True)
class RAGPrompt:
    """Chat-shaped prompt: system instructions + user message (context + query + instruction)."""

    system: str
    user: str


def build_rag_prompt(
    query: str,
    chunks: Sequence[RetrievedChunk],
    *,
    system_prompt: str | None = None,
    chunk_separator: str | None = None,
    query_prefix: str | None = None,
    response_instruction: str | None = None,
    include_source_headers: bool = True,
) -> RAGPrompt:
    """
    PLANNING 3.1–3.3: concatenate chunks, add query prefix, add response instruction.

    Layout of ``user``:
    1. Retrieved context (chunks separated by ``CONTEXT_CHUNK_SEPARATOR``)
    2. Query section: ``query_prefix`` + user query
    3. Closing instruction for the model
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

    user_content = (
        f"Retrieved excerpts:\n\n{context_block}\n\n"
        f"{qp}:\n{q}\n\n"
        f"{ri}"
    )
    return RAGPrompt(system=sys_p, user=user_content)


def build_chat_messages(
    query: str,
    chunks: Sequence[RetrievedChunk],
    *,
    system_prompt: str | None = None,
    chunk_separator: str | None = None,
    query_prefix: str | None = None,
    response_instruction: str | None = None,
    include_source_headers: bool = True,
) -> list[dict[str, str]]:
    """Return OpenAI Chat Completions-style messages: system + user."""
    p = build_rag_prompt(
        query,
        chunks,
        system_prompt=system_prompt,
        chunk_separator=chunk_separator,
        query_prefix=query_prefix,
        response_instruction=response_instruction,
        include_source_headers=include_source_headers,
    )
    return [
        {"role": "system", "content": p.system},
        {"role": "user", "content": p.user},
    ]
