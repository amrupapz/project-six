import json
from dataclasses import asdict

from project_six.evalrun import (
    PASS_SCORE,
    QResult,
    evidence_hits,
    parse_judge,
    retrieval_hits,
    run_question,
    summarize,
)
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
    assert parse_judge('{"reason": "ok", "score": 4}') == (4, "ok", None)
    assert parse_judge('{"score": 9}')[0] is None
    assert parse_judge("not json")[0] is None


def facts_reply(score, *facts):
    """Judge reply with key_facts given as (fact, present, essential) tuples."""
    return json.dumps({"key_facts": [{"fact": f, "present": p, "essential": e} for f, p, e in facts],
                       "reason": "ok", "score": score})


def test_missing_essential_fact_caps_at_3():
    raw = facts_reply(4, ("not outdated", True, True), ("uv lock --upgrade", False, True))
    score, reason, coverage = parse_judge(raw, require_facts=True)
    assert score == 3 and reason == "ok [missing: uv lock --upgrade]" and coverage == 0.5


def test_only_extra_fact_missing_caps_at_4_and_still_passes():
    raw = facts_reply(5, ("use --system", True, True), ("UV_SYSTEM_PYTHON=1", False, False))
    score, reason, _ = parse_judge(raw, require_facts=True)
    assert score == 4 and score >= PASS_SCORE
    assert reason == "ok [extra: UV_SYSTEM_PYTHON=1]"


def test_cap_holds_when_judge_gives_5():
    both = facts_reply(5, ("a", False, True), ("b", False, False), ("c", True, True))
    score, reason, _ = parse_judge(both, require_facts=True)
    assert score == 3 and reason == "ok [missing: a; extra: b]"


def test_cap_never_raises_a_low_score():
    assert parse_judge(facts_reply(2, ("a", False, False)), require_facts=True)[0] == 2


def test_all_facts_present_keeps_score():
    assert parse_judge(facts_reply(5, ("a", True, True), ("b", True, False)), require_facts=True) == (5, "ok", 1.0)


def test_fact_coverage_is_present_over_total():
    raw = facts_reply(3, ("a", True, True), ("b", True, False), ("c", True, True), ("d", False, False))
    assert parse_judge(raw, require_facts=True)[2] == 0.75


def test_parse_judge_requires_valid_key_facts_for_answerable():
    assert parse_judge('{"reason": "ok", "score": 5}', require_facts=True)[0] is None
    assert parse_judge('{"key_facts": [], "score": 5}', require_facts=True)[0] is None
    bad_present = '{"key_facts": [{"fact": "f", "present": "yes", "essential": true}], "score": 5}'
    assert parse_judge(bad_present, require_facts=True)[0] is None


def test_essential_absent_or_not_bool_is_invalid():
    absent = '{"key_facts": [{"fact": "f", "present": true}], "score": 5}'
    not_bool = '{"key_facts": [{"fact": "f", "present": true, "essential": "yes"}], "score": 5}'
    as_int = '{"key_facts": [{"fact": "f", "present": true, "essential": 1}], "score": 5}'
    for raw in (absent, not_bool, as_int):
        score, reason, coverage = parse_judge(raw, require_facts=True)
        assert score is None and coverage is None and "key_facts" in reason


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
        return 5, "", None


def test_one_failing_question_is_recorded_not_raised(tmp_path):
    q = {"id": "q1", "type": "single", "split": "dev", "question": "?", "answer": "a", "sources": []}
    r = run_question(q, ChunkStore(tmp_path / "db"), BoomEmbedder(), None, NoJudge(), 5)
    assert "api down" in r.error and r.passed is None


class RecordingJudge:
    def __init__(self):
        self.calls = []

    def grade(self, mode, question, reference, system_answer):
        self.calls.append((mode, reference))
        return 5, "", None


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


class FactJudge:
    """Grades answerable questions through parse_judge with a fixed key_facts reply."""

    def __init__(self, raw):
        self.raw = raw

    def grade(self, mode, question, reference, system_answer):
        return parse_judge(self.raw, require_facts=mode == "answerable")


def answerable(id_="q8"):
    return {"id": id_, "type": "single", "split": "dev", "question": "?", "answer": "a",
            "sources": [{"file": "a.md", "heading": "H"}]}


def test_fact_coverage_reaches_result_and_summary(tmp_path):
    store = ChunkStore(tmp_path / "db")
    judge = FactJudge(facts_reply(5, ("use --system", True, True), ("UV_SYSTEM_PYTHON=1", False, False)))
    r = run_question(answerable(), store, OneVecEmbedder(), FakeChat(), judge, 5)
    assert r.fact_coverage == 0.5 and r.judge_score == 4 and r.passed is True
    rows = [qr(fact_coverage=0.5), qr(fact_coverage=1.0), qr(fact_coverage=None)]  # None = behavior question
    assert summarize(rows)["mean_fact_coverage"] == 0.75
    assert summarize([qr()])["mean_fact_coverage"] is None


def test_declined_answerable_still_fails_with_full_coverage(tmp_path):
    store = ChunkStore(tmp_path / "db")
    judge = FactJudge(facts_reply(5, ("a", True, True)))
    r = run_question(answerable(), store, OneVecEmbedder(), DecliningChat(), judge, 5)
    assert r.declined and r.judge_score == 5 and r.fact_coverage == 1.0 and r.passed is False


# --- clarify -----------------------------------------------------------------

class ClarifyingChat:
    """Says every question needs clarification."""

    model = "fake-clarify"

    def complete(self, system, user):
        return json.dumps({"needs_clarification": True, "question": "Which error do you see?"})


class ScoreJudge:
    def __init__(self, score):
        self.score, self.answers = score, []

    def grade(self, mode, question, reference, system_answer):
        self.answers.append((mode, system_answer))
        return self.score, "r", None


def test_clarified_answer_is_recorded_and_judged(tmp_path):
    store = ChunkStore(tmp_path / "db")
    judge = ScoreJudge(4)
    vague = {"id": "v9", "type": "vague", "split": "dev", "question": "?", "sources": [],
             "expected_behavior": "Ask for details."}
    r = run_question(vague, store, OneVecEmbedder(), FakeChat(), judge, 5, clarify=True, clarify_llm=ClarifyingChat())
    assert r.clarified and r.answer == "Which error do you see?" and not r.declined and r.cited == []
    assert judge.answers == [("behavior", "Which error do you see?")] and r.passed is True


def test_clarified_answerable_question_does_not_pass_automatically(tmp_path):
    store = ChunkStore(tmp_path / "db")
    judge = ScoreJudge(2)
    r = run_question(answerable(), store, OneVecEmbedder(), FakeChat(), judge, 5, clarify=True,
                     clarify_llm=ClarifyingChat())
    assert r.clarified and judge.answers == [("answerable", "Which error do you see?")]
    assert r.judge_score == 2 and r.passed is False


def test_clarify_off_by_default_in_run_question(tmp_path):
    store = ChunkStore(tmp_path / "db")
    r = run_question(answerable(), store, OneVecEmbedder(), FakeChat(), NoJudge(), 5, clarify_llm=ClarifyingChat())
    assert not r.clarified and r.answer == "ok [1]"


def test_clarify_counts_and_false_clarification_rate():
    rows = [
        qr(gold_files=["a.md"], clarified=True, cited=[]),  # false clarification
        qr(gold_files=["a.md"]),
        qr(gold_files=["a.md"]),
        qr(gold_files=["a.md"], clarified=True, error="boom"),  # errors are excluded
        qr(gold_files=[], clarified=True, cited=[]),  # clarifying a question with no gold sources is fine
    ]
    s = summarize(rows)
    assert s["clarified"] == 3
    assert s["false_clarification_rate"] == 1 / 3
    assert s["clarify_rate"] == 2 / 4
    assert s["uncited_rate"] == 0  # clarifying questions carry no citations by design
    assert summarize([])["false_clarification_rate"] is None


def config_for(argv, tmp_path):
    from project_six.evalrun import build_config, build_parser

    dataset = tmp_path / "d.json"
    dataset.write_text("{}")
    args = build_parser().parse_args(argv)
    return build_config(args, embedding_model="e", answer_model="a", judge_model="j", index_chunks=1,
                        rerank_model=None, clarify_model=args.clarify_model if args.clarify else None,
                        dataset_path=dataset, evidence_path=tmp_path / "missing.json")


def test_clarify_flag_is_recorded_in_run_config(tmp_path):
    on = config_for(["--clarify"], tmp_path)
    assert on["clarify"] is True and on["clarify_model"] == "gpt-4o-mini" and on["clarify_prompt_sha256"]
    off = config_for([], tmp_path)
    assert off["clarify"] is False and off["clarify_model"] is None and off["clarify_prompt_sha256"] is None
    assert off["prompt_sha256"] == on["prompt_sha256"]  # the answer prompt is unchanged by --clarify


def test_scorecard_prints_clarify_line(tmp_path, capsys):
    from project_six.evalrun import print_scorecard, summarize_groups

    rows = [qr(gold_files=["a.md"], clarified=True, cited=[], passed=False, judge_score=2), qr(gold_files=["a.md"])]
    run = {"run_id": "x", "notes": "", "config": config_for(["--clarify"], tmp_path),
           "summary": summarize(rows), "by_type": summarize_groups(rows, "type"),
           "results": [asdict(r) for r in rows]}
    print_scorecard(run)
    out = capsys.readouterr().out
    assert "clarified 1" in out and "false clarifications  50.0%" in out and "(clarified)" in out
