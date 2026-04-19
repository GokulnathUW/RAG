"""Typing aliases for plain text passed into Chroma (embeddable *document* text, not vectors)."""

from __future__ import annotations

from chromadb.api.types import Document, Documents  # pyright: ignore[reportMissingImports]

# Chroma ``Document`` is ``str``; we use the name ``Text`` in RAG code where values are
# *body text* for ``documents`` / ``query_texts``, not arbitrary strings or token ids.
Text = Document

__all__ = ["Document", "Documents", "Text"]
