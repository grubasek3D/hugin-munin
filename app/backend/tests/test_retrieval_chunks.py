"""Package 1.6: the procedure parser and both chunkers, on the real ten files and on broken ones."""

import re
from itertools import pairwise
from pathlib import Path

import pytest

from hugin.retrieval import (
    ChunkError,
    ProcedureError,
    WhitespaceCounter,
    clause_chunks,
    fixed_chunks,
    load_procedures,
    parse_procedure,
)

pytestmark = pytest.mark.unit

PROCEDURES = Path(__file__).resolve().parents[3] / "testdata" / "procedures"
CLAUSE_COUNTS = {
    "ST-PR-01": 24,
    "ST-PR-02": 14,
    "ST-PR-03": 11,
    "ST-PR-04": 8,
    "ST-PR-05": 12,
    "ST-PR-06": 12,
    "ST-PR-07": 8,
    "ST-PR-08": 12,
    "ST-PR-09": 11,
    "ST-RO-01": 13,
}

MINIMAL = """---
code: ST-PR-77
title: Próba
clause_id_rule: "<code>.<number>: the clause printed 3.3. has the id ST-PR-77.3.3"
---

# ST-PR-77 Próba

## 1. Cel

1.1. Pierwsza klauzula tej próby.

1.2. Druga klauzula tej próby.

## 2. Zakres

2.1. Trzecia klauzula próby.
"""


@pytest.fixture(scope="module")
def procedures() -> list:
    return load_procedures(PROCEDURES)


def minimal(**changes: str) -> str:
    text = MINIMAL
    for old, new in changes.items():
        text = text.replace(old.replace("__", " "), new)
    return text


def test_ten_files_125_clauses(procedures: list) -> None:
    assert {p.code: len(p.clauses) for p in procedures} == CLAUSE_COUNTS
    assert sum(len(p.clauses) for p in procedures) == 125


def test_clause_ids_match_printed_numbers(procedures: list) -> None:
    for p in procedures:
        for c in p.clauses:
            printed = re.match(r"(\d+)\.(\d+)\. ", c.text)
            assert printed is not None
            assert c.id == f"{p.code}.{printed[1]}.{printed[2]}"
            assert p.text[c.char_start : c.char_end] == c.text
            assert c.body == c.text[printed.end() :]
    assert "ST-PR-02.3.3" in {c.id for p in procedures for c in p.clauses}


def test_ids_are_unique_across_the_corpus(procedures: list) -> None:
    ids = [c.id for p in procedures for c in p.clauses]
    assert len(set(ids)) == len(ids)


def test_only_st_files_are_read(tmp_path: Path) -> None:
    (tmp_path / "hospital-setup.yaml").write_text("not: a procedure\n")
    (tmp_path / "ST-PR-77-proba.md").write_text(MINIMAL)
    assert [p.code for p in load_procedures(tmp_path)] == ["ST-PR-77"]


def test_no_files_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ProcedureError):
        load_procedures(tmp_path)


def test_minimal_parse() -> None:
    p = parse_procedure(MINIMAL, "ST-PR-77-proba.md")
    assert [c.id for c in p.clauses] == ["ST-PR-77.1.1", "ST-PR-77.1.2", "ST-PR-77.2.1"]
    assert [s.heading for s in p.sections] == ["Cel", "Zakres"]
    assert p.text[p.body_start :].startswith("# ST-PR-77 Próba")
    assert p.text[p.body_start : p.body_end].endswith("Trzecia klauzula próby.")


def test_line_endings_are_normalised() -> None:
    p = parse_procedure(MINIMAL.replace("\n", "\r\n"))
    assert "\r" not in p.text
    assert len(p.clauses) == 3


@pytest.mark.parametrize(
    ("text", "filename"),
    [
        (minimal(**{"1.2.__Druga": "1.1. Druga"}), None),  # duplicate id
        (minimal(**{"2.1.__Trzecia": "1.3. Trzecia"}), None),  # clause number of section 1 in 2
        (minimal(**{"## 2.": "## 3."}), None),  # section gap
        (minimal(**{"1.2.__Druga klauzula tej próby.": "Druga klauzula tej próby."}), None),
        (minimal(**{"# ST-PR-77": "# ST-PR-78"}), None),  # heading code
        (minimal(**{"code: ST-PR-77": "code: ST-PR-78"}), None),  # id breaks the rule
        (MINIMAL, "ST-PR-78-proba.md"),  # code is not the file's
        (
            MINIMAL.replace(
                "1.1. Pierwsza klauzula tej próby.\n\n1.2. Druga klauzula tej próby.\n\n", ""
            ),
            None,
        ),
        (
            MINIMAL.replace("# ST-PR-77 Próba\n", "# ST-PR-77 Próba\n\n- punkt\n"),
            None,
        ),  # stray line
        (MINIMAL.replace("title: Próba\n", ""), None),
        (MINIMAL.replace("---\n\n# ST", "\n# ST", 1), None),  # front matter not closed
        (MINIMAL.replace("1.1. Pierwsza klauzula tej próby.", "1.1. Pierwsza  "), None),
        ("# ST-PR-77 Próba\n", None),
    ],
)
def test_broken_input_is_refused(text: str, filename: str | None) -> None:
    with pytest.raises(ProcedureError):
        parse_procedure(text, filename)


def test_clause_chunker_covers_each_clause_once(procedures: list) -> None:
    counter = WhitespaceCounter()
    for p in procedures:
        chunks = clause_chunks(p, counter)
        assert [c.clause_ids for c in chunks] == [(c.id,) for c in p.clauses]
        assert [c.chunk_no for c in chunks] == list(range(len(p.clauses)))
        for ch in chunks:
            assert p.text[ch.char_start : ch.char_end] == ch.text
            assert ch.n_tokens == len(ch.embed_text.split())


def test_clause_embed_text_variants() -> None:
    p = parse_procedure(MINIMAL)
    ctx = clause_chunks(p, WhitespaceCounter())
    assert ctx[0].embed_text == "Próba\nCel\nPierwsza klauzula tej próby."
    assert ctx[0].text == "1.1. Pierwsza klauzula tej próby."
    bare = clause_chunks(p, WhitespaceCounter(), context="none")
    assert bare[0].embed_text == "Pierwsza klauzula tej próby."
    assert bare[0].text == ctx[0].text


def test_clause_chunk_over_the_limit_is_an_error() -> None:
    p = parse_procedure(MINIMAL)
    with pytest.raises(ChunkError):
        clause_chunks(p, WhitespaceCounter(), max_input_tokens=5, special_tokens=1)
    clause_chunks(p, WhitespaceCounter(), max_input_tokens=None)


def test_real_clauses_fit_with_a_word_counter(procedures: list) -> None:
    # 57 words at most plus the header; even at 5 tokens a word the limit of 512 holds.
    counter = WhitespaceCounter(per_word=5)
    for p in procedures:
        assert max(c.n_tokens for c in clause_chunks(p, counter)) < 511


@pytest.mark.parametrize(("size", "overlap"), [(64, 16), (128, 32), (10, 0), (7, 3)])
def test_fixed_chunker_covers_the_body(procedures: list, size: int, overlap: int) -> None:
    counter = WhitespaceCounter()
    for p in procedures:
        chunks = fixed_chunks(p, counter, size=size, overlap=overlap)
        covered = [False] * len(p.text)
        for ch in chunks:
            assert p.text[ch.char_start : ch.char_end] == ch.text == ch.embed_text
            assert ch.n_tokens == len(ch.text.split()) <= size
            for i in range(ch.char_start, ch.char_end):
                covered[i] = True
        for i in range(p.body_start, p.body_end):
            if not p.text[i].isspace():
                assert covered[i], (p.code, i)
        assert chunks[0].char_start == p.body_start
        assert chunks[-1].char_end == p.body_end
        assert not any(covered[: p.body_start])  # never the front matter


def test_fixed_windows_overlap_and_the_last_is_right_aligned(procedures: list) -> None:
    counter = WhitespaceCounter()
    p = procedures[0]
    chunks = fixed_chunks(p, counter, size=64, overlap=16)
    assert len(chunks) > 2
    for prev, nxt in pairwise(chunks):
        assert nxt.char_start > prev.char_start
        assert nxt.char_end > prev.char_end
    for prev, nxt in pairwise(chunks[:-1]):  # the last one may overlap more: it is right-aligned
        assert len(p.text[nxt.char_start : prev.char_end].split()) <= 16
    assert all(c.n_tokens == 64 for c in chunks[:-1]) or all(c.n_tokens <= 64 for c in chunks[:-1])
    assert chunks[-1].n_tokens == 64  # right-aligned: a full window, no stub


def test_fixed_window_arithmetic() -> None:
    # 10 one-token words after the heading's 3 atoms; size 5, overlap 2.
    body = " ".join(f"w{i}" for i in range(10))
    rule = "x printed 1.1. has the id ST-PR-77.1.1"
    head = f'---\ncode: ST-PR-77\ntitle: T\nclause_id_rule: "{rule}"\n---\n\n'
    text = f"{head}# ST-PR-77 T\n\n## 1. H\n\n1.1. {body}\n"
    p = parse_procedure(text)
    chunks = fixed_chunks(p, WhitespaceCounter(), size=5, overlap=2)
    words = [c.text.split() for c in chunks]
    assert words[0] == ["#", "ST-PR-77", "T", "##", "1."]
    assert all(len(w) == 5 for w in words)
    assert words[-1][-1] == "w9"
    assert words[1][:2] == words[0][-2:]


def test_fixed_clause_ids_are_those_overlapped() -> None:
    p = parse_procedure(MINIMAL)
    chunks = fixed_chunks(p, WhitespaceCounter(), size=6, overlap=2)
    assert chunks[0].clause_ids == ()  # heading lines map to no clause
    all_ids = (
        {i for c in chunks for i in c.clauses_ids}
        if False
        else {i for c in chunks for i in c.clause_ids}
    )
    assert all_ids == {c.id for c in p.clauses}
    for ch in chunks:
        want = tuple(
            c.id for c in p.clauses if c.char_start < ch.char_end and ch.char_start < c.char_end
        )
        assert ch.clause_ids == want


def test_fixed_chunker_refuses_bad_parameters_and_overlong_windows() -> None:
    p = parse_procedure(MINIMAL)
    counter = WhitespaceCounter()
    for size, overlap in [(0, 0), (5, 5), (5, -1)]:
        with pytest.raises(ValueError, match="size"):
            fixed_chunks(p, counter, size=size, overlap=overlap)
    with pytest.raises(ValueError, match="limit"):
        fixed_chunks(p, counter, size=600, overlap=0)
    with pytest.raises(ChunkError):  # one word costs more than the window
        fixed_chunks(p, WhitespaceCounter(per_word=4), size=3, overlap=0)
    with pytest.raises(ValueError, match="limit"):  # the special tokens count against the limit
        fixed_chunks(p, counter, size=4, overlap=0, max_input_tokens=4, special_tokens=1)


class _WholeTextDearer:
    """A tokenizer whose whole-text count exceeds the sum over words (a word costs 1 with a
    leading space, the text as a whole costs one more): the finished window is the check."""

    def count(self, texts: list[str]) -> list[int]:
        return [len(t.split()) + (0 if t.startswith(" ") else 1) for t in texts]


def test_window_over_the_limit_after_whole_counting_is_an_error() -> None:
    p = parse_procedure(MINIMAL)
    with pytest.raises(ChunkError, match="window"):
        fixed_chunks(p, _WholeTextDearer(), size=5, overlap=1, max_input_tokens=5, special_tokens=0)


def test_batches_of_atoms_are_counted_in_few_calls(procedures: list) -> None:
    counter = WhitespaceCounter()
    fixed_chunks(procedures[0], counter, size=64, overlap=16)
    assert counter.calls < 12


def test_real_chunk_counts(procedures: list) -> None:
    counter = WhitespaceCounter()
    n64 = sum(len(fixed_chunks(p, counter, size=64, overlap=16)) for p in procedures)
    n128 = sum(len(fixed_chunks(p, counter, size=128, overlap=32)) for p in procedures)
    assert n128 < n64
    assert n64 > 125 // 2
