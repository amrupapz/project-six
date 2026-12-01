from __future__ import annotations

import re

from project_six.models import Chunk, Document

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def heading_positions(text: str) -> list[tuple[int, str]]:
    """(char offset, heading text) for every markdown heading.

    Lines inside ``` fenced code blocks are skipped: shell comments like
    "# install uv" would otherwise look like headings.
    """
    positions = []
    in_fence = False
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
        elif not in_fence:
            m = _HEADING.match(line.rstrip("\n"))
            if m:
                positions.append((offset, m.group(2)))
        offset += len(line)
    return positions


def heading_at(positions: list[tuple[int, str]], offset: int) -> str:
    """The nearest heading at or before offset ("" if the offset is before any heading)."""
    current = ""
    for pos, title in positions:
        if pos > offset:
            break
        current = title
    return current


def chunk_fixed(doc: Document, chunk_size: int = 1000, overlap: int = 200) -> list[Chunk]:
    """Fixed-size character windows with overlap (the baseline strategy)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = doc.text
    positions = heading_positions(text)
    step = chunk_size - overlap
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end]
        if piece.strip():
            index = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{doc.source}::{index}",
                    source=doc.source,
                    chunk_index=index,
                    section_heading=heading_at(positions, start),
                    text=piece,
                    strategy="fixed",
                    start_char=start,
                    end_char=end,
                )
            )
        if end == len(text):
            break
        start += step
    return chunks


def chunk_corpus(docs: list[Document], chunk_size: int = 1000, overlap: int = 200) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_fixed(doc, chunk_size, overlap))
    return chunks
