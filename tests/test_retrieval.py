from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from rag.retrieval.retriever import RetrievedChunk, retrieve


def _patch_session_and_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid real Snowflake: fake Session chain and stub credential params."""
    fake_session = MagicMock()
    fake_session.close = MagicMock()
    mock_builder = MagicMock()
    mock_builder.configs.return_value.create.return_value = fake_session
    mock_session_cls = MagicMock()
    mock_session_cls.builder = mock_builder
    monkeypatch.setattr("rag.retrieval.retriever.Session", mock_session_cls)
    monkeypatch.setattr(
        "rag.retrieval.retriever.get_snowflake_session_parameters",
        lambda: {
            "account": "acct",
            "user": "user",
            "password": "pw",
            "warehouse": "wh",
            "database": "db",
            "schema": "sc",
        },
    )


def test_retrieve_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        retrieve("   ")


def test_retrieve_rejects_bad_top_k() -> None:
    with pytest.raises(ValueError, match="top_k"):
        retrieve("hello", top_k=0)


def test_retrieve_returns_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_session_and_retrieval(monkeypatch)

    def fake_run(
        session: object,
        query_text: str,
        top_k: int,
        table: str,
        embed_model: str,
    ) -> list[RetrievedChunk]:
        assert query_text == "what is the process?"
        assert top_k == 3
        return [
            RetrievedChunk(
                record_id="/tmp/x.txt#0",
                text="doc one",
                source_path=Path("/tmp/x.txt"),
                chunk_index=0,
                distance=0.1,
            ),
            RetrievedChunk(
                record_id="/tmp/x.txt#1",
                text="doc two",
                source_path=Path("/tmp/x.txt"),
                chunk_index=1,
                distance=0.2,
            ),
        ]

    monkeypatch.setattr("rag.retrieval.retriever._run_retrieval_sql", fake_run)

    out = retrieve("what is the process?", top_k=3)
    assert len(out) == 2
    assert out[0] == RetrievedChunk(
        record_id="/tmp/x.txt#0",
        text="doc one",
        source_path=Path("/tmp/x.txt"),
        chunk_index=0,
        distance=0.1,
    )
    assert out[1].text == "doc two"
    assert out[1].chunk_index == 1


def test_retrieve_empty_table(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_session_and_retrieval(monkeypatch)
    monkeypatch.setattr("rag.retrieval.retriever._run_retrieval_sql", lambda *a, **k: [])
    assert retrieve("anything") == []
