"""Rebuild the vector index from scratch.

    uv run python -m project_six.index docs_corpus --size 1000 --overlap 200
"""
from __future__ import annotations

import argparse

from project_six.chunking import chunk_corpus
from project_six.embeddings import OpenAIEmbedder
from project_six.loader import load_documents
from project_six.store import ChunkStore


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("corpus", nargs="?", default="docs_corpus")
    p.add_argument("--db", default="chroma_db")
    p.add_argument("--size", type=int, default=1000)
    p.add_argument("--overlap", type=int, default=200)
    args = p.parse_args()

    docs = load_documents(args.corpus)
    chunks = chunk_corpus(docs, args.size, args.overlap)
    approx_tokens = sum(len(c.text) for c in chunks) // 4  # rough: ~4 characters per token
    print(f"{len(docs)} documents -> {len(chunks)} chunks (about {approx_tokens:,} tokens to embed)")

    embedder = OpenAIEmbedder()
    store = ChunkStore(args.db)
    store.reset()
    store.add(chunks, embedder)
    print(f"stored {store.count()} chunks in {args.db}/ using {embedder.model}")
    if store.count() != len(chunks):
        raise SystemExit("count mismatch: the store and the chunker disagree")


if __name__ == "__main__":
    main()
