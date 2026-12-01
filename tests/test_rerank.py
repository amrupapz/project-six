import pytest

from project_six.models import Chunk, RetrievedChunk
from project_six.rerank import apply_ranking, parse_ranking
from project_six.retrieve import make_retriever
from project_six.store import ChunkStore


def rc(id_):
    return RetrievedChunk(id=id_, source="a.md", section_heading="H", text=id_, score=0.0)


def test_parse_ranking_valid():
    assert parse_ranking('{"ranking": [2, 0, 1]}', 3) == [2, 0, 1]


def test_parse_ranking_skips_invalid_and_repeated_ids_and_appends_missing():
    assert parse_ranking('{"ranking": [2, 2, 9, -1]}', 4) == [2, 0, 1, 3]
    assert parse_ranking('{"ranking": [3, "x", null, 1]}', 4) == [3, 1, 0, 2]


def test_parse_ranking_garbage_keeps_input_order():
    assert parse_ranking("not json", 3) == [0, 1, 2]
    assert parse_ranking('{"other": 1}', 3) == [0, 1, 2]
    assert parse_ranking('{"ranking": "oops"}', 3) == [0, 1, 2]
    assert parse_ranking('{"ranking": 5}', 3) == [0, 1, 2]


def test_apply_ranking_reorders_and_scores_descend():
    out = apply_ranking([rc("a"), rc("b"), rc("c")], [2, 0, 1])
    assert [c.id for c in out] == ["c", "a", "b"]
    assert out[0].score > out[1].score > out[2].score


class ReverseReranker:
    model = "reverse"

    def rerank(self, question, chunks):
        return list(reversed(chunks))


class KeywordEmbedder:
    model = "kw"

    def embed(self, texts):
        return [[t.lower().count("cache") + 0.01, t.lower().count("docker") + 0.01] for t in texts]


def test_hybrid_rerank_uses_reranker_and_keeps_k(tmp_path):
    chunks = [
        Chunk(f"d{i}.md::0", f"d{i}.md", 0, "H", f"docker note {i}", "fixed", 0, 10) for i in range(4)
    ]
    store = ChunkStore(tmp_path / "db")
    store.add(chunks, KeywordEmbedder())
    plain = make_retriever("hybrid", store, KeywordEmbedder(), candidates=4)("docker", 4)
    reranked = make_retriever(
        "hybrid+rerank", store, KeywordEmbedder(), reranker=ReverseReranker(), candidates=4
    )("docker", 2)
    assert len(reranked) == 2
    assert [c.id for c in reranked] == [c.id for c in reversed(plain)][:2]


def test_rerank_mode_requires_a_reranker(tmp_path):
    with pytest.raises(ValueError):
        make_retriever("hybrid+rerank", ChunkStore(tmp_path / "db"), KeywordEmbedder())
