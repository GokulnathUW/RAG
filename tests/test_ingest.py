from pathlib import Path

import pytest

from rag.ingest import chunker as chunker_mod
from rag.ingest.chunker import chunk_document, chunk_token_ids
from rag.ingest.cleaner import clean_text, strip_repeated_page_header_footer
from rag.ingest.reader import RawDocument, iter_documents, read_document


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


def test_read_text_file(tmp_path: Path) -> None:
    f = tmp_path / "note.txt"
    f.write_text("  line  one  \n\n  two  \n", encoding="utf-8")
    doc = read_document(f)
    assert isinstance(doc, RawDocument)
    assert doc.text == "line one\n\ntwo"


def test_iter_documents_skips_unsupported(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "b.bin").write_bytes(b"\x00")
    docs = iter_documents(tmp_path)
    assert len(docs) == 1
    assert docs[0].text == "a"


def test_iter_documents_missing_dir(tmp_path: Path) -> None:
    missing = tmp_path / "nope"
    assert iter_documents(missing) == []


def test_chunk_token_ids_sliding_window() -> None:
    # 600 ids → windows [0:512], [462:600] with size=512, overlap=50, stride=462
    ids = list(range(600))
    windows = chunk_token_ids(ids, chunk_size=512, overlap=50)
    assert len(windows) == 2
    assert windows[0] == list(range(512))
    assert windows[1] == list(range(462, 600))


def test_chunk_token_ids_empty() -> None:
    assert chunk_token_ids([], chunk_size=512, overlap=50) == []


def test_chunk_document_splits_long_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid downloading the HF tokenizer in CI/sandbox by stubbing encode/decode."""

    def fake_encode(text: str) -> list[int]:
        return list(range(len(text)))

    def fake_decode(ids: list[int]) -> str:
        return "x" * len(ids)

    monkeypatch.setattr(chunker_mod, "encode", fake_encode)
    monkeypatch.setattr(chunker_mod, "decode", fake_decode)

    doc = RawDocument(
        source_path=tmp_path / "x.txt",
        text="word " * 2000,
    )
    ids = fake_encode(doc.text)
    windows = chunk_token_ids(ids, chunk_size=512, overlap=50)
    assert all(len(w) <= 512 for w in windows)
    chunks = chunk_document(doc, chunk_size=512, overlap=50)
    assert len(chunks) >= 2
    assert all(c.source_path == doc.source_path for c in chunks)
    assert all(c.chunk_index == i for i, c in enumerate(chunks))
