from __future__ import annotations

from pathlib import Path

import pytest

from rag.retrieval.retriever import RetrievedChunk, retrieve


def test_retrieve_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        retrieve("   ")


def test_retrieve_rejects_bad_top_k() -> None:
    with pytest.raises(ValueError, match="top_k"):
        retrieve("hello", top_k=0)


def test_retrieve_returns_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeCollection:
        def query(self, **kwargs: object) -> dict:
            assert kwargs["n_results"] == 3
            assert kwargs["query_texts"] == ["what is the process?"]
            return {
                "ids": [["a", "b"]],
                "documents": [["doc one", "doc two"]],
                "metadatas": [
                    [
                        {"source_path": "/tmp/x.txt", "chunk_index": 0},
                        {"source_path": "/tmp/x.txt", "chunk_index": 1},
                    ]
                ],
                "distances": [[0.1, 0.2]],
            }

    monkeypatch.setattr("rag.retrieval.retriever.get_collection", lambda **kw: FakeCollection())

    out = retrieve("what is the process?", top_k=3)
    assert len(out) == 2
    assert out[0] == RetrievedChunk(
        record_id="a",
        text="doc one",
        source_path=Path("/tmp/x.txt"),
        chunk_index=0,
        distance=0.1,
    )
    assert out[1].text == "doc two"
    assert out[1].chunk_index == 1


def test_retrieve_empty_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeCollection:
        def query(self, **kwargs: object) -> dict:
            return {"ids": [[]]}

    monkeypatch.setattr("rag.retrieval.retriever.get_collection", lambda **kw: FakeCollection())
    assert retrieve("anything") == []
