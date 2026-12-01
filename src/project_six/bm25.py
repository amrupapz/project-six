from __future__ import annotations

import math
import re
from dataclasses import replace

from rank_bm25 import BM25Okapi

from project_six.models import RetrievedChunk

_COMPOUND = re.compile(r"[a-z0-9_]+(?:[-.][a-z0-9_]+)+")
_WORD = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase words plus whole hyphenated/dotted terms.

    "--no-install-project" gives the words no, install, project AND the exact term
    "no-install-project", so a query that names the exact flag matches it strongly.
    """
    low = text.lower()
    return _WORD.findall(low) + _COMPOUND.findall(low)


class _BM25(BM25Okapi):
    """BM25Okapi with Lucene's IDF: log(1 + (N - n + 0.5) / (n + 0.5)).

    rank_bm25's default IDF is exactly 0 for a term in half the documents (and only
    floors *negative* values), so such a term contributes nothing. Lucene's form is
    always positive and decreases monotonically with document frequency.
    """

    def _calc_idf(self, nd):
        for word, freq in nd.items():
            self.idf[word] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
        self.average_idf = sum(self.idf.values()) / len(self.idf) if self.idf else 0.0


class BM25Index:
    """Keyword index over the same chunks that are in the vector store."""

    def __init__(self, chunks: list[RetrievedChunk]):
        self._chunks = chunks
        tokenized = [tokenize(c.text) for c in chunks]
        self._token_sets = [set(t) for t in tokenized]
        self._bm25 = BM25Okapi(tokenized) if chunks else None

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        """Top-k chunks by BM25 score (score field = BM25 score).

        Chunks sharing no token with the query are dropped. The check is on shared tokens, not on
        score > 0: BM25 gives a term that appears in exactly half the chunks an idf of 0, so a real
        match can score 0.
        """
        if self._bm25 is None:
            return []
        query_tokens = tokenize(query)
        query_set = set(query_tokens)
        scores = self._bm25.get_scores(query_tokens)
        order = sorted(range(len(self._chunks)), key=lambda i: (-scores[i], i))
        matching = [i for i in order if self._token_sets[i] & query_set][:k]
        return [replace(self._chunks[i], score=float(scores[i])) for i in matching]
