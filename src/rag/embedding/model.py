"""Sentence-transformers embedding model (lazy singleton)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

from rag.settings import EMBEDDING_BATCH_SIZE, EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_sentence_transformer() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_texts(
    texts: list[str],
    *,
    batch_size: int | None = None,
    normalize_embeddings: bool = True,
) -> NDArray[np.float32]:
    """
    Encode texts to dense vectors (one row per text).

    Embeddings are L2-normalized by default so cosine similarity matches
    typical semantic-search usage with Chroma.
    """
    if not texts:
        dim = get_sentence_transformer().get_sentence_embedding_dimension()
        return np.zeros((0, dim), dtype=np.float32)
    bs = batch_size if batch_size is not None else EMBEDDING_BATCH_SIZE
    model = get_sentence_transformer()
    out = model.encode(
        texts,
        batch_size=bs,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
    )
    return np.asarray(out, dtype=np.float32)
