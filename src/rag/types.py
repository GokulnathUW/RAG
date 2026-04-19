"""Typing aliases for plain document / query text in the RAG pipeline."""

from __future__ import annotations

# Body text for chunks, prompts, and queries (not token ids or vectors).
Document = str
Documents = list[str]
Text = str

__all__ = ["Document", "Documents", "Text"]
