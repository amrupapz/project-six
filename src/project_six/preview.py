"""Print chunk stats and a few samples so you can read them yourself.

    uv run python -m project_six.preview docs_corpus --size 1000 --overlap 200
"""
from __future__ import annotations

import argparse
import random

from project_six.chunking import chunk_corpus
from project_six.loader import load_documents


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("corpus", nargs="?", default="docs_corpus")
    p.add_argument("--size", type=int, default=1000)
    p.add_argument("--overlap", type=int, default=200)
    p.add_argument("--samples", type=int, default=5)
    args = p.parse_args()

    docs = load_documents(args.corpus)
    chunks = chunk_corpus(docs, args.size, args.overlap)
    sizes = sorted(c.char_count for c in chunks)
    print(f"{len(docs)} documents -> {len(chunks)} chunks (size={args.size}, overlap={args.overlap})")
    print(f"chars per chunk: min {sizes[0]}, median {sizes[len(sizes) // 2]}, max {sizes[-1]}")
    print(f"chunks with no heading: {sum(1 for c in chunks if not c.section_heading)}")
    for c in random.Random(0).sample(chunks, min(args.samples, len(chunks))):
        print("\n" + "=" * 70)
        print(f"{c.id} | heading: {c.section_heading or '(none)'} | {c.start_char}-{c.end_char}")
        print("-" * 70)
        print(c.text)


if __name__ == "__main__":
    main()
