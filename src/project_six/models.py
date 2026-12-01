from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    source: str  # path relative to the corpus root, e.g. "concepts/cache.md"
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str  # "<source>::<chunk_index>", stable as long as the config and file don't change
    source: str
    chunk_index: int
    section_heading: str  # nearest heading above the chunk start, "" if none
    text: str
    strategy: str  # "fixed" for now; later "structure" and "semantic"
    start_char: int
    end_char: int

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    source: str
    section_heading: str
    text: str
    score: float  # cosine similarity: higher is more relevant (1 - cosine distance)
