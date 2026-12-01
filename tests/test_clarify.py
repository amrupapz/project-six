import json
from pathlib import Path

import pytest

from project_six.clarify import CLARIFY_SYSTEM, ClarifyDecision, needs_clarification, parse_clarify
from project_six.generate import answer_question
from project_six.models import RetrievedChunk


def chunk(i: int) -> RetrievedChunk:
    return RetrievedChunk(id=f"f.md::{i}", source="f.md", section_heading=f"H{i}", text=f"text {i}", score=0.5)


class ScriptedLLM:
    """Returns a fixed reply and records every call."""

    model = "fake"

    def __init__(self, reply: str):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


def clarify_reply(flag, question=""):
    return json.dumps({"needs_clarification": flag, "question": question})


ASK = "What error message do you see?"


# --- parsing -----------------------------------------------------------------

def test_parse_valid_replies():
    assert parse_clarify(clarify_reply(True, f"  {ASK} ")) == ClarifyDecision(True, ASK)
    assert parse_clarify(clarify_reply(False)) == ClarifyDecision(False, "")
    # a question alongside "false" is ignored: nothing will be asked
    assert parse_clarify(clarify_reply(False, "ignored?")) == ClarifyDecision(False, "")


@pytest.mark.parametrize("raw", [
    "",
    "not json",
    "```json\n{\"needs_clarification\": true, \"question\": \"x?\"}\n```",  # fenced, not strict JSON
    "[true]",
    "null",
    '{"question": "x?"}',  # flag missing
    '{"needs_clarification": true}',  # question missing
    '{"needs_clarification": "true", "question": "x?"}',  # flag not a bool
    '{"needs_clarification": 1, "question": "x?"}',
    '{"needs_clarification": true, "question": 5}',
    '{"needs_clarification": true, "question": "   "}',  # nothing to ask
])
def test_malformed_reply_means_no_clarification(raw):
    assert parse_clarify(raw) == ClarifyDecision(False, "")


def test_needs_clarification_sends_question_as_json_data():
    llm = ScriptedLLM(clarify_reply(True, ASK))
    assert needs_clarification('it "broke"', llm) == ClarifyDecision(True, ASK)
    system, user = llm.calls[0]
    assert system == CLARIFY_SYSTEM
    assert json.loads(user) == {"question": 'it "broke"'}


def test_prompt_does_not_contain_eval_questions():
    dataset = Path(__file__).parent.parent / "evals" / "uv_docs_eval.json"
    questions = [q["question"].lower() for q in json.loads(dataset.read_text())["questions"]]
    prompt = CLARIFY_SYSTEM.lower()
    assert questions and not [q for q in questions if q in prompt]


# --- answer_question ---------------------------------------------------------

def test_clarify_path_skips_generation():
    gen, checker = ScriptedLLM("Answer [1]."), ScriptedLLM(clarify_reply(True, ASK))
    a = answer_question("it fails", [chunk(0)], gen, clarify=True, clarify_llm=checker)
    assert a.clarified and a.text == ASK
    assert a.cited == [] and a.invalid_citations == [] and not a.declined
    assert gen.calls == [] and len(checker.calls) == 1


def test_clarify_uses_answer_llm_when_no_clarify_llm_given():
    llm = ScriptedLLM(clarify_reply(True, ASK))
    a = answer_question("it fails", [chunk(0)], llm, clarify=True)
    assert a.clarified and llm.calls[0][0] == CLARIFY_SYSTEM and len(llm.calls) == 1


def test_clarify_off_is_the_normal_path():
    gen, checker = ScriptedLLM("Use it [1]."), ScriptedLLM(clarify_reply(True, ASK))
    off = answer_question("q", [chunk(0)], gen, clarify_llm=checker)  # default: clarify=False
    assert checker.calls == []
    assert not off.clarified and off.text == "Use it [1]." and off.cited == [1]
    # identical to a call that never mentions clarify
    plain = answer_question("q", [chunk(0)], ScriptedLLM("Use it [1]."))
    assert off == plain


def test_clarify_on_but_not_needed_answers_normally():
    gen, checker = ScriptedLLM("Use it [1]."), ScriptedLLM(clarify_reply(False))
    a = answer_question("q", [chunk(0)], gen, clarify=True, clarify_llm=checker)
    assert not a.clarified and a.text == "Use it [1]." and a.cited == [1] and len(gen.calls) == 1


def test_malformed_clarify_reply_answers_normally():
    gen, checker = ScriptedLLM("Use it [1]."), ScriptedLLM("sure, I think it's vague")
    a = answer_question("q", [chunk(0)], gen, clarify=True, clarify_llm=checker)
    assert not a.clarified and a.text == "Use it [1]." and len(gen.calls) == 1
