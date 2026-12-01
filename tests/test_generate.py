from project_six.generate import (
    NO_ANSWER,
    Answer,
    answer_question,
    build_user_prompt,
    parse_citations,
)
from project_six.models import RetrievedChunk


def chunk(i: int) -> RetrievedChunk:
    return RetrievedChunk(
        id=f"f.md::{i}", source="f.md", section_heading=f"H{i}", text=f"text {i}", score=0.5
    )


class FakeLLM:
    model = "fake"

    def __init__(self, reply: str):
        self.reply = reply
        self.last_user = ""

    def complete(self, system: str, user: str) -> str:
        self.last_user = user
        return self.reply


def test_prompt_numbers_blocks_from_one():
    prompt = build_user_prompt("why?", [chunk(0), chunk(1)])
    assert "[1] (source: f.md > H0)" in prompt
    assert "[2] (source: f.md > H1)" in prompt
    assert prompt.endswith("Question: why?")


def test_parse_citations_dedupes_and_flags_invalid():
    valid, invalid = parse_citations("A [1][2]. B [2] and [7]. C [0].", n_blocks=3)
    assert valid == [1, 2]
    assert invalid == [7, 0]


def test_answer_collects_citations():
    llm = FakeLLM("Use `uv publish` [2].")
    a = answer_question("how?", [chunk(0), chunk(1)], llm)
    assert a.cited == [2]
    assert not a.declined
    assert a.invalid_citations == []


def test_declined_answer_is_detected():
    a = answer_question("?", [chunk(0)], FakeLLM(NO_ANSWER + " Related info [1]."))
    assert a.declined
    assert a.cited == [1]


def test_hallucinated_citation_number_is_flagged():
    a = answer_question("?", [chunk(0)], FakeLLM("Claim [5]."))
    assert a.cited == []
    assert a.invalid_citations == [5]


def test_answer_type():
    assert isinstance(answer_question("?", [], FakeLLM("x")), Answer)
