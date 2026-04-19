# Import ingest submodules only. Do not import `rag.embedding` here — it imports
# `rag.ingest.chunker` and would recurse while `rag.ingest` is loading.
from rag.ingest.chunker import TextChunk, chunk_document, chunk_documents, chunk_token_ids
from rag.ingest.cleaner import clean_text, strip_repeated_page_header_footer
from rag.ingest.reader import RawDocument, iter_documents, read_document
from rag.ingest.tokenizer import decode, encode
from rag.ingest.pipeline import (
    ingest_to_chroma,
    load_chunked_documents,
    load_cleaned_documents,
    load_embedded_chunks,
)

__all__ = [
    "RawDocument",
    "TextChunk",
    "chunk_document",
    "chunk_documents",
    "chunk_token_ids",
    "clean_text",
    "decode",
    "encode",
    "ingest_to_chroma",
    "iter_documents",
    "load_chunked_documents",
    "load_cleaned_documents",
    "load_embedded_chunks",
    "read_document",
    "strip_repeated_page_header_footer",
]
