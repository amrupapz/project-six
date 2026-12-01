from project_six.bm25 import BM25Index, tokenize
from project_six.models import Chunk, RetrievedChunk
from project_six.retrieve import make_retriever, rrf_fuse
from project_six.store import ChunkStore


def rc(id_, text="t", source="a.md"):
    return RetrievedChunk(id=id_, source=source, section_heading="H", text=text, score=0.0)


def test_tokenize_keeps_exact_flag_and_its_parts():
    toks = tokenize("Use --no-install-project here")
    assert "no-install-project" in toks
    assert {"no", "install", "project"} <= set(toks)


def test_bm25_finds_exact_term_first():
    chunks = [rc("a::0", "about caching wheels"), rc("a::1", "the --no-install-project flag"), rc("a::2", "other")]
    results = BM25Index(chunks).search("what does --no-install-project do", 3)
    assert results[0].id == "a::1"


def test_bm25_drops_chunks_with_no_matching_term():
    chunks = [rc("a::0", "alpha"), rc("a::1", "beta")]
    assert [c.id for c in BM25Index(chunks).search("alpha", 5)] == ["a::0"]


def test_bm25_empty_index():
    assert BM25Index([]).search("anything", 3) == []


def test_rrf_chunk_in_both_lists_beats_chunk_in_one():
    dense = [rc("x"), rc("shared")]
    sparse = [rc("y"), rc("shared")]
    fused = rrf_fuse(dense, sparse, k=3)
    assert fused[0].id == "shared"


def test_rrf_weights_change_the_order():
    dense = [rc("d1"), rc("d2")]
    sparse = [rc("s1"), rc("s2")]
    assert rrf_fuse(dense, sparse, k=1, w_dense=0.9, w_sparse=0.1)[0].id == "d1"
    assert rrf_fuse(dense, sparse, k=1, w_dense=0.1, w_sparse=0.9)[0].id == "s1"


def test_rrf_respects_k_and_has_no_duplicates():
    dense = [rc("a"), rc("b"), rc("c")]
    sparse = [rc("c"), rc("b"), rc("d")]
    fused = rrf_fuse(dense, sparse, k=3)
    assert len(fused) == 3
    assert len({c.id for c in fused}) == 3


class KeywordEmbedder:
    model = "kw"

    def embed(self, texts):
        return [[t.lower().count("cache") + 0.01, t.lower().count("docker") + 0.01] for t in texts]


def test_store_all_chunks_and_hybrid_retriever(tmp_path):
    chunks = [
        Chunk("c.md::0", "c.md", 0, "Cache", "the cache stores wheels", "fixed", 0, 23),
        Chunk("d.md::0", "d.md", 0, "Docker", "docker images use --frozen sync", "fixed", 0, 31),
    ]
    store = ChunkStore(tmp_path / "db")
    store.add(chunks, KeywordEmbedder())
    assert [c.id for c in store.all_chunks()] == ["c.md::0", "d.md::0"]
    retrieve = make_retriever("hybrid", store, KeywordEmbedder())
    assert retrieve("what is --frozen", 1)[0].id == "d.md::0"
    assert make_retriever("dense", store, KeywordEmbedder())("cache", 1)[0].id == "c.md::0"


def test_unknown_mode_rejected(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        make_retriever("magic", ChunkStore(tmp_path / "db"), KeywordEmbedder())


def test_bm25_keeps_a_match_whose_idf_is_zero():
    # "alpha" is in exactly half the chunks, so its idf is 0 and its score is 0; it must still be returned.
    chunks = [rc("a::0", "alpha"), rc("a::1", "beta")]
    results = BM25Index(chunks).search("alpha", 5)
    assert [c.id for c in results] == ["a::0"]
