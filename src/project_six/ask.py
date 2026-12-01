"""Ask a question and get a cited answer.

    uv run python -m project_six.ask "How do I publish a package?" -k 5
"""
from __future__ import annotations

import argparse

from project_six.embeddings import OpenAIEmbedder
from project_six.generate import OpenAIChat, answer_question
from project_six.retrieve import dense_retrieve
from project_six.store import ChunkStore


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--db", default="chroma_db")
    p.add_argument("--model", default="gpt-4o-mini")
    args = p.parse_args()

    chunks = dense_retrieve(args.question, ChunkStore(args.db), OpenAIEmbedder(), args.k)
    answer = answer_question(args.question, chunks, OpenAIChat(args.model))

    print(answer.text)
    print("\nSources cited:")
    for n in answer.cited:
        c = answer.chunks[n - 1]
        print(f"  [{n}] {c.id} | {c.section_heading or '(no heading)'} | score {c.score:.3f}")
    if answer.invalid_citations:
        print(f"WARNING: cited blocks that don't exist: {answer.invalid_citations}")
    if not answer.cited and not answer.declined:
        print("WARNING: the answer has no citations")


if __name__ == "__main__":
    main()
