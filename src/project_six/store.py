from __future__ import annotations

from pathlib import Path

import chromadb

from project_six.embeddings import Embedder
from project_six.models import Chunk, RetrievedChunk

COLLECTION = "chunks"
_UPSERT_BATCH = 500


class ChunkStore:
    """ChromaDB collection of chunks (cosine distance) saved on disk."""

    def __init__(self, path: str | Path = "chroma_db"):
        self._client = chromadb.PersistentClient(path=str(path))
        self._collection = self._client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        """Drop and recreate the collection so a re-index never leaves stale chunks behind."""
        self._client.delete_collection(COLLECTION)
        self._collection = self._client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Chunk], embedder: Embedder) -> None:
        for i in range(0, len(chunks), _UPSERT_BATCH):
            batch = chunks[i : i + _UPSERT_BATCH]
            vectors = embedder.embed([c.text for c in batch])
            self._collection.upsert(
                ids=[c.id for c in batch],
                embeddings=vectors,
                documents=[c.text for c in batch],
                metadatas=[
                    {
                        "source": c.source,
                        "chunk_index": c.chunk_index,
                        "section_heading": c.section_heading,
                        "strategy": c.strategy,
                        "char_count": c.char_count,
                    }
                    for c in batch
                ],
            )

    def query(self, vector: list[float], k: int = 5) -> list[RetrievedChunk]:
        """The k chunks closest to the vector, most similar first."""
        k = min(k, self.count())
        if k == 0:
            return []
        result = self._collection.query(
            query_embeddings=[vector],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        return [
            RetrievedChunk(
                id=id_,
                source=meta["source"],
                section_heading=meta["section_heading"],
                text=doc,
                score=1.0 - dist,
            )
            for id_, doc, meta, dist in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]

    def all_chunks(self) -> list[RetrievedChunk]:
        """Every stored chunk (score 0), in a fixed order, e.g. to build the BM25 index from the same data."""
        result = self._collection.get(include=["documents", "metadatas"])
        chunks = [
            RetrievedChunk(
                id=id_, source=meta["source"], section_heading=meta["section_heading"], text=doc, score=0.0
            )
            for id_, doc, meta in zip(result["ids"], result["documents"], result["metadatas"])
        ]
        return sorted(chunks, key=lambda c: (c.source, int(c.id.rsplit("::", 1)[1])))
