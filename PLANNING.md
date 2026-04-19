# Basic RAG Implementation

## Project Description

Basic RAG implementation. The components are:

- VectorDB: ChromaDB (stores the document and its embeddings)
- Embedding Model: all-MiniLM-L6-v2 (sentence-transformers) (converts sentences to embeddings)
- Generator: OpenAI API

## Goal

The goal of the project is to implement a RAG. The series of steps are as follows:

1. For each document D:
    1.1. Read D
    1.2. Clean text (remove header/footer, excess whitespace)
    1.2. Tokenize D to D_t
    1.3. Chunk D_t based on chunking strategy
    1.4. Detokenize chunk to raw text. This chunk of raw text is C
    1.4. Create embeddings (C_e) of each chunk C of document D_t using the embedding model
    1.5. Store chunk embedding C_e along with the chunk (raw text) in ChromaDB
2. Establish Retriever
    2.1. Get query as input
    2.2. Do vector search to find the closest matching TopK embeddings
    2.3. Retrieve corresponding raw chunks
3. Context Assembly
    3.1. Concatenate retrieved chunks with a seperator
    3.2. Concatenate the chunks, a query preifx and the user query
    3.3. Concatenate response instruction. This is the final constructed prompt
4. Generator
    4.1. Pass the constructed prompt to the generator via the OpenAI API
    4.2. Return output

## Constraint

1. Use Python only
2. Use only mentioned tools
3. Keep it production-minded
4. Use .env using python-dotenv, not a config file for privacy

## Architecture Decisions

1. ChromaDB is used for prototyping. We do not expect more than 1000s of documents
2. Reranking will not be implemented until basic RAG works as expected
3. Unnecessary OpenAI API calls must be avoided to limit cost
4. Baseline chunk size of 512 tokens and overlap with 50 tokens
