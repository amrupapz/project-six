import hashlib

from project_six.chunking import chunk_corpus
from project_six.models import Document
from project_six.store import ChunkStore


class FakeEmbedder:
    """Deterministic 8-number vectors from a hash, so tests need no API key."""

    model = "fake"

    def embed(self, texts):
        out = []
        for t in texts:
            digest = hashlib.sha256(t.encode()).digest()
            out.append([b / 255 + 0.01 for b in digest[:8]])
        return out


def make_chunks():
    docs = [
        Document("a.md", "# A\n" + "alpha " * 400),
        Document("b.md", "# B\n" + "beta " * 300),
    ]
    return chunk_corpus(docs, chunk_size=500, overlap=50)


def test_store_count_matches_chunks(tmp_path):
    chunks = make_chunks()
    store = ChunkStore(tmp_path / "db")
    store.add(chunks, FakeEmbedder())
    assert store.count() == len(chunks)


def test_adding_twice_does_not_duplicate(tmp_path):
    chunks = make_chunks()
    store = ChunkStore(tmp_path / "db")
    store.add(chunks, FakeEmbedder())
    store.add(chunks, FakeEmbedder())
    assert store.count() == len(chunks)


def test_reset_empties_the_store(tmp_path):
    store = ChunkStore(tmp_path / "db")
    store.add(make_chunks(), FakeEmbedder())
    store.reset()
    assert store.count() == 0


def test_index_persists_on_disk(tmp_path):
    chunks = make_chunks()
    ChunkStore(tmp_path / "db").add(chunks, FakeEmbedder())
    assert ChunkStore(tmp_path / "db").count() == len(chunks)
