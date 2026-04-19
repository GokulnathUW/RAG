"""Tokenization aligned with the embedding model (Hugging Face tokenizer)."""

from __future__ import annotations

from functools import lru_cache

from rag.settings import EMBEDDING_MODEL


def _hf_model_id() -> str:
    m = EMBEDDING_MODEL.strip()
    if "/" in m:
        return m
    return f"sentence-transformers/{m}"


@lru_cache(maxsize=1)
def _tokenizer():
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]

    return AutoTokenizer.from_pretrained(_hf_model_id())


def encode(text: str) -> list[int]:
    """Map text to token ids (no special tokens — for size-based chunking)."""
    if not text:
        return []
    return _tokenizer().encode(text, add_special_tokens=False)


def decode(token_ids: list[int]) -> str:
    """Map token ids back to text (chunk surface form for storage / embedding)."""
    if not token_ids:
        return ""
    return _tokenizer().decode(token_ids, skip_special_tokens=True)
