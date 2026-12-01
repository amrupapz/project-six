from project_six.models import Document
from project_six.chunking import chunk_corpus
from project_six.retrieve import dense_retrieve
from project_six.store import ChunkStore


class KeywordEmbedder:
    """Tiny fake: one dimension per keyword, so similar topics get similar vectors."""

    model = "keywords"
    WORDS = ["cache", "docker", "lock"]

    def embed(self, texts):
        vecs = []
        for t in texts:
            low = t.lower()
            v = [low.count(w) + 0.01 for w in self.WORDS]
            vecs.append(v)
        return vecs


def build(tmp_path):
    docs = [
        Document("cache.md", "# Cache\n" + "The cache stores wheels. " * 10),
        Document("docker.md", "# Docker\n" + "Docker images copy the lockfile. " * 10),
    ]
    chunks = chunk_corpus(docs, chunk_size=300, overlap=0)
    store = ChunkStore(tmp_path / "db")
    store.add(chunks, KeywordEmbedder())
    return store


def test_most_relevant_chunk_comes_first(tmp_path):
    store = build(tmp_path)
    results = dense_retrieve("where is the cache?", store, KeywordEmbedder(), k=3)
    assert results[0].source == "cache.md"
    assert results[0].score >= results[-1].score


def test_k_larger_than_store_is_capped(tmp_path):
    store = build(tmp_path)
    results = dense_retrieve("docker", store, KeywordEmbedder(), k=100)
    assert len(results) == store.count()


def test_empty_store_returns_nothing(tmp_path):
    store = ChunkStore(tmp_path / "empty")
    assert dense_retrieve("anything", store, KeywordEmbedder()) == []
