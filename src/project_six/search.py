"""Look at what dense retrieval returns for a question.

    uv run python -m project_six.search "How do I turn off the dev group?" -k 5
"""
from __future__ import annotations

import argparse

from project_six.embeddings import OpenAIEmbedder
from project_six.retrieve import dense_retrieve
from project_six.store import ChunkStore


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--db", default="chroma_db")
    p.add_argument("--full", action="store_true", help="print whole chunks, not a 300-char preview")
    args = p.parse_args()

    results = dense_retrieve(args.question, ChunkStore(args.db), OpenAIEmbedder(), args.k)
    for rank, r in enumerate(results, 1):
        print(f"\n[{rank}] score {r.score:.3f} | {r.id} | {r.section_heading or '(no heading)'}")
        text = r.text if args.full else r.text.replace("\n", " ")[:300] + "..."
        print(text)


if __name__ == "__main__":
    main()
