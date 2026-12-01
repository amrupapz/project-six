from __future__ import annotations

from dataclasses import replace
from typing import Callable

from project_six.bm25 import BM25Index
from project_six.embeddings import Embedder
from project_six.models import RetrievedChunk
from project_six.rerank import Reranker
from project_six.store import ChunkStore

Retriever = Callable[[str, int], list[RetrievedChunk]]


def dense_retrieve(
    question: str, store: ChunkStore, embedder: Embedder, k: int = 5
) -> list[RetrievedChunk]:
    """Embed the question and return the k most similar chunks."""
    vector = embedder.embed([question])[0]
    return store.query(vector, k)


def rrf_fuse(
    dense: list[RetrievedChunk],
    sparse: list[RetrievedChunk],
    k: int,
    w_dense: float = 0.5,
    w_sparse: float = 0.5,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion: each list gives a chunk w / (rrf_k + rank). Only ranks matter, so the
    cosine and BM25 scores (different scales) never need to be compared. The returned score is the fused score."""
    fused: dict[str, float] = {}
    by_id: dict[str, RetrievedChunk] = {}
    for weight, ranked in ((w_dense, dense), (w_sparse, sparse)):
        for rank, chunk in enumerate(ranked, 1):
            fused[chunk.id] = fused.get(chunk.id, 0.0) + weight / (rrf_k + rank)
            by_id.setdefault(chunk.id, chunk)
    order = sorted(fused, key=lambda cid: (-fused[cid], cid))[:k]
    return [replace(by_id[cid], score=fused[cid]) for cid in order]


def hybrid_retrieve(
    question: str,
    store: ChunkStore,
    embedder: Embedder,
    bm25: BM25Index,
    k: int = 5,
    w_dense: float = 0.5,
    depth: int = 20,
) -> list[RetrievedChunk]:
    """Dense + BM25, fused with RRF. Each retriever contributes its top `depth` chunks."""
    dense = dense_retrieve(question, store, embedder, depth)
    sparse = bm25.search(question, depth)
    return rrf_fuse(dense, sparse, k, w_dense=w_dense, w_sparse=1.0 - w_dense)


def make_retriever(
    mode: str,
    store: ChunkStore,
    embedder: Embedder,
    w_dense: float = 0.5,
    depth: int = 20,
    reranker: Reranker | None = None,
    candidates: int = 20,
) -> Retriever:
    """A function (question, k) -> chunks for the chosen mode: "dense", "hybrid" or "hybrid+rerank".

    hybrid+rerank fetches `candidates` chunks with hybrid search, has the reranker order them, then keeps k.
    It never returns more than `candidates` chunks.
    """
    if mode == "dense":
        return lambda question, k: dense_retrieve(question, store, embedder, k)
    if mode in ("hybrid", "hybrid+rerank"):
        bm25 = BM25Index(store.all_chunks())
        if mode == "hybrid":
            return lambda question, k: hybrid_retrieve(question, store, embedder, bm25, k, w_dense, depth)
        if reranker is None:
            raise ValueError("hybrid+rerank needs a reranker")

        def retrieve(question: str, k: int) -> list[RetrievedChunk]:
            pool = hybrid_retrieve(question, store, embedder, bm25, candidates, w_dense, depth)
            return reranker.rerank(question, pool)[:k]

        return retrieve
    raise ValueError(f"unknown retrieval mode: {mode}")
