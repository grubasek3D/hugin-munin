"""The closing check of package 1.4, from the outside (``hugin/ingest/closing.py``): what makes
it fail, that it never deletes, that it takes only the record of its own run, and that the
table it prints says what the record says.

No model is called and no store is reached; the commands are those of
``tests/test_ingest_closing.py`` (the real ingest on a fake model and the real
``check-citations``, on one memory store).
"""

import io
from collections.abc import Sequence

import pytest

from hugin.ingest.closing import COLUMNS, closing_check, record_names
from hugin.ingest.record import read_record
from tests.test_cite_stored import CASE_ID
from tests.test_ingest_closing import Commands, commands  # noqa: F401

pytestmark = pytest.mark.unit


class Counting:
    """A runner that wraps the commands, and notes every command line it is given."""

    def __init__(self, wrapped: Commands, answers: dict[str, int] | None = None) -> None:
        self.commands = wrapped
        self.answers = answers or {}
        self.lines: list[list[str]] = []

    def __call__(self, arguments: Sequence[str]) -> int:
        self.lines.append(list(arguments))
        command = arguments[2]
        if command in self.answers:
            return self.answers[command]
        return self.commands(arguments)

    def check(self) -> tuple[int, str]:
        wrapped = self.commands
        out = io.StringIO()
        status = closing_check(
            str(wrapped.case_dir), CASE_ID, wrapped.runs_dir, wrapped.store.census, self, out
        )
        return status, out.getvalue()


@pytest.fixture
def never_deletes(commands):  # noqa: F811
    def refuse(case_id: str) -> int:
        raise AssertionError(f"the check deleted {case_id}")

    commands.store.delete = refuse
    return commands


def test_a_citation_check_that_exits_non_zero_fails_the_check_and_keeps_the_case(never_deletes):
    runner = Counting(never_deletes, {"check-citations": 1})
    status, out = runner.check()
    assert status == 1
    assert [line[2] for line in runner.lines] == ["ingest", "check-citations"]
    nodes = sum(never_deletes.store.census(CASE_ID).values())
    (name,) = record_names(never_deletes.runs_dir, CASE_ID)
    assert out.splitlines()[-6:] == [
        "check     ingest exit 0: yes",
        f"check     {CASE_ID} in the store: yes ({nodes} nodes)",
        f"check     run record: {never_deletes.runs_dir / CASE_ID / name}",
        "check     facts kept: 7 (at least 1): yes",
        "check     citations 100% (check-citations exit 0): no",
        "closing   FAILED",
    ]
    assert CASE_ID in never_deletes.store.cases


@pytest.mark.parametrize("status", [1, 2, 130])
def test_any_non_zero_exit_of_check_citations_fails_the_check(never_deletes, status):
    assert Counting(never_deletes, {"check-citations": status}).check()[0] == 1


def test_exit_codes_alone_do_not_pass_the_check(never_deletes):
    """Both commands say 0, but nothing was stored and no record was written."""
    runner = Counting(never_deletes, {"ingest": 0, "check-citations": 0})
    status, out = runner.check()
    assert status == 1
    assert "check     run record: none written" in out
    assert f"check     {CASE_ID} in the store: no" in out
    assert out.endswith("closing   FAILED\n")


def test_a_record_of_an_earlier_run_is_not_this_runs_record(never_deletes):
    assert Counting(never_deletes).check()[0] == 0  # a first run leaves a record
    (old,) = record_names(never_deletes.runs_dir, CASE_ID)
    never_deletes.store.cases.clear()  # the case is gone from the store, the record stays
    runner = Counting(never_deletes, {"ingest": 1})
    status, out = runner.check()
    assert status == 1
    assert old not in out
    assert "check     run record: none written" in out
    assert [line[2] for line in runner.lines] == ["ingest"]


def test_a_stored_case_is_refused_without_a_command_and_without_a_deletion(never_deletes):
    assert Counting(never_deletes).check()[0] == 0
    runner = Counting(never_deletes)
    status, out = runner.check()
    assert status == 1
    assert runner.lines == []
    assert "case-delete" in out  # the commands are named, for the user to run
    assert CASE_ID in never_deletes.store.cases


def test_the_table_says_what_the_record_says(never_deletes):
    status, out = Counting(never_deletes).check()
    assert status == 0
    (name,) = record_names(never_deletes.runs_dir, CASE_ID)
    record = read_record(never_deletes.runs_dir / CASE_ID / name)
    rows = [
        dict(zip(COLUMNS, (cell.strip() for cell in line.strip("| ").split(" | ")), strict=True))
        for line in out.splitlines()
        if line.startswith("| ") and not line.startswith("| source")
    ]
    assert [row["source"] for row in rows] == [*(s.source_id for s in record.sources), "total"]
    for row, source in zip(rows, record.sources, strict=False):
        assert row["rendering"] == (source.rendering or "-")
        assert row["parts"] == str(len(source.parts))
        assert row["facts"] == str(source.facts)
        assert row["kept"] == str(source.facts_kept)
        assert row["facts dropped"] == str(sum(source.facts_dropped.values()))
        assert row["refs dropped"] == str(sum(source.references_dropped.values()))
        assert row["times dropped"] == str(sum(source.times_dropped.values()))
        assert row["tokens counted"] == str(source.tokens_counted)
        assert row["prompt tokens"] == str(source.prompt_tokens)
        assert row["completion tokens"] == str(source.completion_tokens)
        assert row["calls"] == str(len(source.call_ids))
    total = rows[-1]
    assert total["facts"] == str(sum(s.facts for s in record.sources))
    assert total["kept"] == str(sum(s.facts_kept for s in record.sources))
    assert total["calls"] == str(sum(len(s.call_ids) for s in record.sources))
