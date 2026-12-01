import pytest

from project_six.chunking import chunk_fixed, heading_positions
from project_six.loader import load_documents
from project_six.models import Document


def doc(text: str, source: str = "a.md") -> Document:
    return Document(source=source, text=text)


def test_short_document_is_one_chunk():
    chunks = chunk_fixed(doc("hello world"), chunk_size=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].text == "hello world"
    assert chunks[0].id == "a.md::0"


def test_overlap_between_consecutive_chunks():
    text = "".join(str(i % 10) for i in range(250))
    chunks = chunk_fixed(doc(text), chunk_size=100, overlap=20)
    assert chunks[0].text[-20:] == chunks[1].text[:20]
    assert all(c.char_count <= 100 for c in chunks)


def test_chunks_cover_the_whole_text():
    text = "abcdefghij" * 37
    chunks = chunk_fixed(doc(text), chunk_size=50, overlap=10)
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(text)
    for c in chunks:
        assert c.text == text[c.start_char : c.end_char]


def test_ids_and_indexes_are_sequential():
    chunks = chunk_fixed(doc("x" * 500), chunk_size=100, overlap=0)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[3].id == "a.md::3"


def test_whitespace_only_text_gives_no_chunks():
    assert chunk_fixed(doc("   \n\n  ")) == []


def test_invalid_settings_rejected():
    with pytest.raises(ValueError):
        chunk_fixed(doc("x"), chunk_size=0)
    with pytest.raises(ValueError):
        chunk_fixed(doc("x"), chunk_size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_fixed(doc("x"), chunk_size=10, overlap=-1)


def test_heading_positions_ignore_code_fences():
    text = "# Title\n\n```sh\n# a comment, not a heading\n```\n\n## Real section\n"
    assert [h for _, h in heading_positions(text)] == ["Title", "Real section"]


def test_chunk_gets_nearest_heading_above_its_start():
    text = "# Intro\n" + "a" * 60 + "\n## Caching\n" + "b" * 60
    chunks = chunk_fixed(doc(text), chunk_size=40, overlap=0)
    assert chunks[0].section_heading == "Intro"
    assert chunks[-1].section_heading == "Caching"


def test_chunk_before_any_heading_has_empty_heading():
    chunks = chunk_fixed(doc("no headings here"), chunk_size=100, overlap=0)
    assert chunks[0].section_heading == ""


def test_loader_reads_md_and_txt_sorted(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "b.md").write_text("b")
    (tmp_path / "sub" / "a.txt").write_text("a")
    (tmp_path / "skip.png").write_bytes(b"\x89PNG")
    docs = load_documents(tmp_path)
    assert [d.source for d in docs] == ["b.md", "sub/a.txt"]


def test_loader_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nope")
