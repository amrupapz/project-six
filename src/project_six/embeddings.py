from __future__ import annotations

import os
from typing import Protocol

from dotenv import load_dotenv


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    """Embeds text with OpenAI. The key comes from OPENAI_API_KEY (env or .env), never from code."""

    def __init__(self, model: str = "text-embedding-3-small", batch_size: int = 100):
        from openai import OpenAI

        load_dotenv()
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set. Put it in .env (see .env.example).")
        self.model = model
        self.batch_size = batch_size
        self._client = OpenAI()

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = self._client.embeddings.create(model=self.model, input=batch)
            # The API returns one item per input, in order; sort by index to be safe.
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        return vectors
