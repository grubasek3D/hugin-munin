"""Package 1.7, step A2: the real clause typing, ``testdata/procedures/clause-typing.yaml``.

The typing loads against the real corpus with no refusal and leaves no clause untyped, a word
the typing interprets has one number across the corpus, and the review table committed in the
step's log is the table a fresh render gives. A change of the typing or of a clause therefore
cannot leave the reviewed table behind (that test is skipped where ``.ai/`` is absent, as in
the public export). Every limit that comes from a clause is a quantity of time in the clause.
The typing's own tests (format, loader, table) are in ``test_deviations_typing.py`` and use a
synthetic procedure only.
"""

import copy
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from hugin.deviations import (
    TYPING_FILENAME,
    ClauseTyping,
    Refusal,
    TypingError,
    load_typing,
    parse_typing,
    render_review_table,
)
from hugin.deviations.statements import entry_wording
from hugin.deviations.typing_loader import clause_minutes
from hugin.retrieval import Procedure, load_procedures

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
PROCEDURES = REPO_ROOT / "testdata" / "procedures"
REVIEW_TABLE = (
    REPO_ROOT / ".ai" / "logs" / "poc" / "night-2026-12-13" / "01-a2-typing-review-table.md"
)


@pytest.fixture(scope="module")
def corpus() -> list[Procedure]:
    return load_procedures(PROCEDURES)


@pytest.fixture(scope="module")
def typing(corpus: list[Procedure]) -> ClauseTyping:
    # A refusal raises TypingError, whose message lists the codes and ids of every problem.
    return load_typing(PROCEDURES / TYPING_FILENAME, corpus)


def test_the_real_typing_types_every_clause_of_the_corpus(
    corpus: list[Procedure], typing: ClauseTyping
) -> None:
    clause_ids = [clause.id for procedure in corpus for clause in procedure.clauses]
    assert dict(typing.untyped) == {}
    assert list(typing.clause_ids) == clause_ids
    assert list(typing.entries) == clause_ids


def test_an_interpreted_word_has_one_number_across_the_corpus(typing: ClauseTyping) -> None:
    numbers: dict[str, set[int | None]] = {}
    for entry in typing.entries.values():
        word = entry.interpretation_word()
        if word is not None:
            numbers.setdefault(word, set()).add(getattr(entry, "within_minutes", None))
    assert numbers, "the typing interprets no word"
    assert {word: len(minutes) for word, minutes in numbers.items()} == dict.fromkeys(numbers, 1)


def test_the_words_a_statement_prints_pass_the_first_run_screen(typing: ClauseTyping) -> None:
    # The labels, the not_checked conditions and the limit words of every entry, screened as
    # the run screens them (role words allowed in labels for the first run, A3 rework).
    refused = {
        clause_id: wording
        for clause_id, entry in typing.entries.items()
        if (wording := entry_wording(entry, typing.events))
    }
    assert refused == {}


@pytest.mark.skipif(not REVIEW_TABLE.is_file(), reason="the public export carries no .ai/")
def test_the_committed_review_table_is_a_fresh_render(
    corpus: list[Procedure], typing: ClauseTyping
) -> None:
    assert REVIEW_TABLE.read_text(encoding="utf-8") == render_review_table(typing, corpus)


def _set_limit(data: dict[str, Any], clause_id: str, field: str, minutes: int) -> None:
    entry = data["clauses"][clause_id]
    band = re.fullmatch(r"bands\.(\d+)\.within_minutes", field)
    if band:
        entry["bands"][int(band[1])]["within_minutes"] = minutes
    else:
        assert field == "within_minutes"
        entry[field] = minutes


def test_every_limit_from_a_clause_is_refused_when_changed_by_seven_minutes(
    corpus: list[Procedure], typing: ClauseTyping
) -> None:
    original = yaml.safe_load((PROCEDURES / TYPING_FILENAME).read_text(encoding="utf-8"))
    tried = 0
    for clause_id, entry in typing.entries.items():
        for field, minutes in entry.clause_limits():
            data = copy.deepcopy(original)
            _set_limit(data, clause_id, field, minutes + 7)
            raw = yaml.safe_dump(data, allow_unicode=True, sort_keys=False).encode("utf-8")
            with pytest.raises(TypingError) as caught:
                parse_typing(raw, corpus)
            assert caught.value.refusals == (
                Refusal("limit_not_in_clause", clause_id=clause_id, field=field),
            ), (clause_id, field)
            tried += 1
    # 11 clauses, one of them (the NEWS2 frequency) with two bands.
    assert tried == 12


def test_the_parser_reads_the_corpus_clauses_it_should_and_not_the_others(
    corpus: list[Procedure],
) -> None:
    stated = {c.id: clause_minutes(c.body) for p in corpus for c in p.clauses}
    assert stated["ST-PR-04.5.1"] == set()  # "w pierwszej dobie": no limit
    assert stated["ST-PR-01.4.2"] == {60, 240}
    assert stated["ST-PR-01.4.4"] == {60, 30}
