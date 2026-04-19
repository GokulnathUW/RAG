from __future__ import annotations

from pathlib import Path

import pytest

from rag.context.assembler import (
    DEFAULT_SYSTEM_PROMPT,
    build_generation_prompt,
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


def test_build_generation_prompt_structure() -> None:
    p = build_generation_prompt("What is stage 2?", [_chunk("Stage 2 is the take-home.")])
    assert "stage 2" in p.lower()
    assert "take-home" in p
    assert "Retrieved excerpts" in p
    assert "User question" in p
    assert DEFAULT_SYSTEM_PROMPT.splitlines()[0] in p


def test_build_generation_prompt_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        build_generation_prompt("   ", [_chunk("x")])
