from pathlib import Path

import pytest

from rag.ingest import chunker as chunker_mod
from rag.ingest.chunker import RawDocument, chunk_document
from rag.ingest.cleaner import clean_text, strip_repeated_page_header_footer


def test_clean_text_normalizes_whitespace() -> None:
    raw = "  hello   world  \n\n\n  foo  \r\n  bar  "
    assert clean_text(raw) == "hello world\n\nfoo\nbar"


def test_clean_text_empty() -> None:
    assert clean_text("") == ""


def test_strip_repeated_page_header_footer() -> None:
    pages = [
        "Company Inc\nPage 1 body here.",
        "Company Inc\nPage 2 body here.",
    ]
    out = strip_repeated_page_header_footer(pages)
    assert "Company Inc" not in "\n".join(out)
    assert "Page 1 body" in out[0] and "Page 2 body" in out[1]


def test_chunk_document_splits_long_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid downloading the HF tokenizer in CI/sandbox by stubbing token length."""

    def fake_encode(text: str) -> list[int]:
        return list(range(len(text)))

    monkeypatch.setattr(chunker_mod, "encode", fake_encode)

    doc = RawDocument(
        source_path=tmp_path / "x.txt",
        text="word " * 2000,
    )
    chunks = chunk_document(doc, chunk_size=512, overlap=50)
    assert len(chunks) >= 2
    assert all(c.source_path == doc.source_path for c in chunks)
    assert all(c.chunk_index == i for i, c in enumerate(chunks))
    assert all(len(fake_encode(c.text)) <= 512 for c in chunks)


def test_chunk_document_overlap_too_large(tmp_path: Path) -> None:
    doc = RawDocument(source_path=tmp_path / "x.txt", text="hello")
    with pytest.raises(ValueError, match="overlap"):
        chunk_document(doc, chunk_size=100, overlap=100)


def test_chunk_document_empty_text(tmp_path: Path) -> None:
    doc = RawDocument(source_path=tmp_path / "x.txt", text="   \n  ")
    assert chunk_document(doc) == []
