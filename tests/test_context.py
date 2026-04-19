from __future__ import annotations

from pathlib import Path

import pytest

from rag.context.assembler import (
    build_chat_messages,
    build_rag_prompt,
    format_retrieved_context,
)
from rag.retrieval.retriever import RetrievedChunk


def _chunk(text: str, idx: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        record_id=f"id-{idx}",
        text=text,
        source_path=Path("/docs/a.txt"),
        chunk_index=idx,
        distance=0.1,
    )


def test_format_retrieved_context_empty() -> None:
    assert "No relevant" in format_retrieved_context([], separator="\n")


def test_build_rag_prompt_structure() -> None:
    p = build_rag_prompt("What is stage 2?", [_chunk("Stage 2 is the take-home.")])
    assert "stage 2" in p.user.lower()
    assert "take-home" in p.user
    assert "Retrieved excerpts" in p.user
    assert "User question" in p.user
    assert len(p.system) > 10


def test_build_chat_messages_roles() -> None:
    msgs = build_chat_messages("Hi?", [_chunk("ctx")])
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == build_rag_prompt("Hi?", [_chunk("ctx")]).system


def test_build_rag_prompt_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        build_rag_prompt("   ", [_chunk("x")])
