"""Load documents from ``data/raw`` via LangChain loaders; apply existing clean/strip steps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader  # pyright: ignore[reportMissingImports]

from rag.ingest.cleaner import clean_text, strip_repeated_page_header_footer
from rag.settings import DATA_RAW_DIR

_TEXT_EXTENSIONS = {".txt", ".md", ".markdown"}
_PDF_EXTENSION = ".pdf"


@dataclass(frozen=True)
class RawDocument:
    """One file after read + clean."""

    source_path: Path
    text: str


def read_document(path: Path) -> RawDocument:
    """Read a single file with LangChain loaders and return cleaned text."""
    resolved = path.resolve()
    suffix = resolved.suffix.lower()
    if suffix in _TEXT_EXTENSIONS:
        loader = TextLoader(str(resolved), autodetect_encoding=True)
        docs = loader.load()
        raw = "\n\n".join(d.page_content for d in docs) if docs else ""
        return RawDocument(resolved, clean_text(raw))
    if suffix == _PDF_EXTENSION:
        loader = PyMuPDFLoader(str(resolved))
        page_docs = loader.load()
        pages = [d.page_content for d in page_docs]
        pages = strip_repeated_page_header_footer(pages)
        joined = "\n\n".join(pages)
        return RawDocument(resolved, clean_text(joined))
    raise ValueError(f"Unsupported document type: {path}")


def iter_documents(raw_dir: Path | None = None) -> list[RawDocument]:
    """Load and clean all supported files under ``raw_dir`` (default: ``DATA_RAW_DIR``)."""
    root = (raw_dir or DATA_RAW_DIR).resolve()
    if not root.is_dir():
        return []

    paths: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.name.startswith("."):
            continue
        if path.suffix.lower() in _TEXT_EXTENSIONS | {_PDF_EXTENSION}:
            paths.append(path)

    return [read_document(p) for p in paths]
