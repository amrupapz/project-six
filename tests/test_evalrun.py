from project_six.evalrun import QResult, evidence_hits, parse_judge, retrieval_hits, run_question, summarize
from project_six.models import RetrievedChunk
from project_six.store import ChunkStore


def rc(source, heading="H", id_=None):
    return RetrievedChunk(id=id_ or f"{source}::0", source=source, section_heading=heading, text="t", score=0.5)


def test_hits_with_no_gold_sources_are_none():
    assert retrieval_hits([], [rc("a.md")]) == (None, None, None)


def test_file_hit_and_heading_hit():
    gold = [{"file": "a.md", "heading": "Intro"}]
    assert retrieval_hits(gold, [rc("a.md", "Intro")]) == (True, True, True)
    assert retrieval_hits(gold, [rc("a.md", "Other")]) == (True, True, False)
    assert retrieval_hits(gold, [rc("b.md", "Intro")]) == (False, False, False)


def test_multi_document_needs_all_files():
    gold = [{"file": "a.md", "heading": "X"}, {"file": "b.md", "heading": "Y"}]
    hit, all_hit, _ = retrieval_hits(gold, [rc("a.md", "X")])
    assert hit is True and all_hit is False


def test_parse_judge():
    assert parse_judge('{"reason": "ok", "score": 4}') == (4, "ok")
    assert parse_judge('{"score": 9}')[0] is None
    assert parse_judge("not json")[0] is None


def test_parse_judge_caps_score_when_a_key_fact_is_missing():
    raw = ('{"key_facts": [{"fact": "lockfile is not outdated", "present": true},'
           ' {"fact": "uv lock --upgrade", "present": false}], "reason": "ok", "score": 5}')
    score, reason = parse_judge(raw, require_facts=True)
    assert score == 3 and "uv lock --upgrade" in reason
    all_present = '{"key_facts": [{"fact": "f", "present": true}], "reason": "ok", "score": 5}'
    assert parse_judge(all_present, require_facts=True) == (5, "ok")
    assert parse_judge('{"key_facts": [{"fact": "f", "present": false}], "score": 2}', require_facts=True)[0] == 2


def test_parse_judge_requires_key_facts_for_answerable():
    assert parse_judge('{"reason": "ok", "score": 5}', require_facts=True)[0] is None
    assert parse_judge('{"key_facts": [], "score": 5}', require_facts=True)[0] is None
    assert parse_judge('{"key_facts": [{"fact": "f", "present": "yes"}], "score": 5}', require_facts=True)[0] is None


def qr(**kw):
    base = dict(id="q", type="single", split="dev", question="?", gold_files=[], retrieved=[], hit_file=None,
                all_files_hit=None, hit_heading=None, evidence_any=None, evidence_all=None, answer="a", declined=False, cited=[1], invalid_citations=[],
                judge_score=None, judge_reason="", passed=None)
    base.update(kw)
    return QResult(**base)


def test_summarize_rates():
    rows = [
        qr(hit_file=True, judge_score=5, passed=True),
        qr(hit_file=False, judge_score=2, passed=False),
        qr(declined=True, judge_score=5, passed=True, cited=[]),
    ]
    s = summarize(rows)
    assert s["n"] == 3
    assert s["hit_file"] == 0.5
    assert s["pass_rate"] == 2 / 3
    assert s["decline_rate"] == 1 / 3


def test_summarize_empty_has_no_division_errors():
    s = summarize([])
    assert s["n"] == 0 and s["hit_file"] is None and s["mean_judge"] is None


class BoomEmbedder:
    model = "boom"

    def embed(self, texts):
        raise RuntimeError("api down")


class NoJudge:
    def grade(self, *a):
        return 5, ""


def test_one_failing_question_is_recorded_not_raised(tmp_path):
    q = {"id": "q1", "type": "single", "split": "dev", "question": "?", "answer": "a", "sources": []}
    r = run_question(q, ChunkStore(tmp_path / "db"), BoomEmbedder(), None, NoJudge(), 5)
    assert "api down" in r.error and r.passed is None


class RecordingJudge:
    def __init__(self):
        self.calls = []

    def grade(self, mode, question, reference, system_answer):
        self.calls.append((mode, reference))
        return 5, ""


class FakeChat:
    model = "fake"

    def complete(self, system, user):
        return "ok [1]"


class OneVecEmbedder:
    model = "one"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


def test_questions_without_sources_are_graded_on_behavior(tmp_path):
    judge = RecordingJudge()
    store = ChunkStore(tmp_path / "db")
    vague = {"id": "v3", "type": "vague", "split": "dev", "question": "?", "sources": [],
             "answer": "Should ask for details.", "notes": "n"}
    run_question(vague, store, OneVecEmbedder(), FakeChat(), judge, 5)
    unans = {"id": "t1", "type": "unanswerable", "split": "dev", "question": "?",
             "expected_behavior": "Say the docs don't cover it.", "notes": "n"}
    run_question(unans, store, OneVecEmbedder(), FakeChat(), judge, 5)
    assert judge.calls == [("behavior", "Should ask for details."), ("behavior", "Say the docs don't cover it.")]


def rt(text):
    return RetrievedChunk(id="a.md::0", source="a.md", section_heading="H", text=text, score=0.5)


def test_evidence_ignores_case_and_line_wraps():
    chunks = [rt("The cache is\nrefreshed with `--refresh` only")]
    assert evidence_hits(["IS refreshed with `--refresh`"], chunks) == (True, True)


def test_evidence_any_vs_all():
    chunks = [rt("alpha fact here"), rt("nothing else")]
    assert evidence_hits(["alpha fact", "beta fact"], chunks) == (True, False)
    assert evidence_hits(["gamma"], chunks) == (False, False)


def test_no_evidence_listed_gives_none():
    assert evidence_hits(None, [rt("x")]) == (None, None)
    assert evidence_hits([], [rt("x")]) == (None, None)


def test_false_decline_rate_counts_only_questions_with_gold_files():
    rows = [
        qr(gold_files=["a.md"], declined=True),
        qr(gold_files=["a.md"], declined=False),
        qr(gold_files=[], declined=True),  # a correct decline on an unanswerable question
    ]
    assert summarize(rows)["false_decline_rate"] == 0.5


class DecliningChat:
    model = "fake"

    def complete(self, system, user):
        from project_six.generate import NO_ANSWER

        return f"{NO_ANSWER} However, it says something [1]."


def test_declined_answerable_question_fails_even_with_top_judge_score(tmp_path):
    store = ChunkStore(tmp_path / "db")
    q = {"id": "q1", "type": "single", "split": "dev", "question": "?", "answer": "a",
         "sources": [{"file": "a.md", "heading": "H"}]}
    r = run_question(q, store, OneVecEmbedder(), DecliningChat(), NoJudge(), 5)
    assert r.declined and r.judge_score == 5 and r.passed is False


def test_declined_unanswerable_question_can_pass(tmp_path):
    store = ChunkStore(tmp_path / "db")
    q = {"id": "t1", "type": "unanswerable", "split": "dev", "question": "?", "sources": [],
         "expected_behavior": "Say the docs don't cover it."}
    r = run_question(q, store, OneVecEmbedder(), DecliningChat(), NoJudge(), 5)
    assert r.declined and r.passed is True
