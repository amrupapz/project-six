"""Where do the evidence chunks rank? Retrieval only: no answers, no judge, almost free.

    uv run python -m project_six.rankdiag --split dev --depth 30
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from project_six.embeddings import OpenAIEmbedder
from project_six.evalrun import _norm
from project_six.retrieve import make_retriever
from project_six.store import ChunkStore


def phrase_rank(phrase: str, chunks) -> int | None:
    """1-based rank of the first chunk containing the phrase, or None if absent."""
    needle = _norm(phrase)
    for rank, c in enumerate(chunks, 1):
        if needle in _norm(c.text):
            return rank
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="evals/uv_docs_eval.json")
    p.add_argument("--evidence", default="evals/uv_docs_evidence.json")
    p.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    p.add_argument("--depth", type=int, default=30, help="how many ranked results to inspect")
    p.add_argument("--fusion-depth", type=int, default=20, help="hybrid only: results each retriever feeds into fusion")
    p.add_argument("--db", default="chroma_db")
    p.add_argument("--retrieval", choices=["dense", "hybrid", "hybrid+rerank"], default="dense")
    p.add_argument("--rerank-model", default="gpt-4o-mini", help="hybrid+rerank only")
    p.add_argument("--w-dense", type=float, default=0.5, help="hybrid only: weight of the dense list")
    args = p.parse_args()

    questions = json.loads(Path(args.dataset).read_text())["questions"]
    evidence = json.loads(Path(args.evidence).read_text())["evidence"]
    if args.split != "all":
        questions = [q for q in questions if q["split"] == args.split]

    store, embedder = ChunkStore(args.db), OpenAIEmbedder()
    reranker = None
    if args.retrieval == "hybrid+rerank":
        from project_six.rerank import LLMReranker

        reranker = LLMReranker(args.rerank_model)
    retrieve = make_retriever(args.retrieval, store, embedder, args.w_dense, depth=args.fusion_depth, reranker=reranker)
    worst_ranks: list[int | None] = []
    print(f"retrieval={args.retrieval}" + (f" w_dense={args.w_dense} fusion_depth={args.fusion_depth}" if args.retrieval != "dense" else ""))
    print(f"{'id':5} {'worst':>6}  ranks per phrase (None = not in top {args.depth})")
    for q in questions:
        phrases = evidence.get(q["id"])
        if not phrases:
            continue
        chunks = retrieve(q["question"], args.depth)
        ranks = [phrase_rank(ph, chunks) for ph in phrases]
        worst = None if None in ranks else max(ranks)
        worst_ranks.append(worst)
        print(f"{q['id']:5} {str(worst):>6}  {ranks}")

    n = len(worst_ranks)
    print(f"\n{n} questions with evidence. Share with ALL phrases found within the top k:")
    for k in (3, 5, 8, 10, 15, 20, args.depth):
        if k <= args.depth:
            hit = sum(1 for r in worst_ranks if r is not None and r <= k)
            print(f"  k={k:<3} {hit}/{n} = {hit / n * 100:5.1f}%")


if __name__ == "__main__":
    main()
