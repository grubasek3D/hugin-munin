"""Ingest step 8, the failure paths and what a run may write (design note ``tech/ingest-v1.md`` §9,
§10; user decisions P6, P9, P10), tested from the decision, not from the code.

No model is called: the real provider adapter on the fake model server, an in-memory store.
Complements ``tests/test_ingest_run.py`` (same synthetic case and harness).
"""

import json
import logging
import re
import stat
from pathlib import Path
from typing import Any

import httpx
import pytest

from hugin import __main__ as cli
from hugin.case import load_case
from hugin.ingest.document import SCHEMA_RETRIES
from hugin.ingest.record import RunRecord, read_record
from tests.test_ingest_run import (  # noqa: F401 (fixtures)
    CASE_ID,
    GRID,
    GRID_ANSWER,
    INVALID,
    MERGE_ANSWER,
    ORDER,
    PAIN,
    PROSE,
    PROSE_ANSWER,
    Harness,
    MemoryStore,
    case,
    command,
    record_call_ids,
    write_case,
)

# ruff: noqa: F811 (the imported fixtures are used as arguments)
pytestmark = pytest.mark.unit

ATTEMPTS = SCHEMA_RETRIES + 1
# Case text a model might echo in a bad answer (a quote, a statement).
ECHO = "kłujący ból brzucha, tętno 112/min"


# --- P10: every call id, in order ----------------------------------------------------------------


async def test_a_retried_answer_has_every_attempt_in_the_record_in_order(tmp_path, case):
    """The first attempt is not valid JSON, the second is the answer: both attempts are calls
    of the run and both ids are in the record, in the order the call log has them."""
    h = Harness(tmp_path, INVALID, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    result = await h.run(case)
    assert result.stored, result.detail
    assert len(h.model.chats) == 4  # two attempts for the prose, the grid, the merge
    named = record_call_ids(result.record)
    assert named == h.logged_call_ids()
    assert len(named) == len(set(named))


async def test_the_second_document_failing_keeps_the_first_ones_calls(tmp_path, case):
    """P6/§17: the run stops at the failed grid; the prose before it was read and its calls are
    in the record; the merge is never called; nothing is stored."""
    h = Harness(tmp_path, PROSE_ANSWER, *[INVALID] * ATTEMPTS)
    result = await h.run(case)
    record = result.record
    assert not result.stored
    assert h.store.cases == {}
    assert result.exit_status == 1
    assert [s.status for s in record.sources] == ["read", "failed"]
    assert record.failures == ("document_failed",)
    assert record.merge is None
    assert record.case_model is None
    assert record.sources[1].failure is not None
    assert record.sources[1].failure.call_id == record.sources[1].call_ids[-1]
    assert record_call_ids(record) == h.logged_call_ids()


async def test_a_merge_call_the_server_refuses_fails_the_case(tmp_path, case):
    """P6 for a transport failure (HTTP 500 on every attempt), not only an invalid answer: the
    run does not raise, stores nothing, and names the merge and its calls."""
    server_error = httpx.Response(500, json={"error": {"message": "boom"}})
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, *[server_error] * 10)
    result = await h.run(case)
    assert not result.stored
    assert h.store.cases == {}
    assert result.record.failures == ("merge_failed",)
    assert result.record.merge is not None
    assert result.record.merge.status == "failed"
    assert result.record.merge.failure_call_id is not None
    assert record_call_ids(result.record) == h.logged_call_ids()


async def test_the_record_run_id_is_the_run_id_of_the_stored_facts(tmp_path, case):
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    result = await h.run(case)
    stored = h.store.cases[CASE_ID]
    assert {fact.produced_by.run_id for fact in stored.facts} == {result.record.run_id}
    # Provenance is in extraction order, the stored list in time order: same facts.
    assert sorted(p.fact_id for p in result.record.provenance) == sorted(
        f.fact_id for f in stored.facts
    )


# --- §9: the record holds ids, counts and codes, and no sentence ----------------------------------

TOP_LEVEL = {
    "format", "run_id", "case_id", "started", "ended", "exit_status", "stored", "failures",
    "error", "versions", "model", "sources", "merge", "case_model", "validation", "citations",
    "provenance",
}  # fmt: skip


def strings(value: Any, path: str = "") -> list[tuple[str, str]]:
    """Every string in a JSON value, with its path."""
    if isinstance(value, str):
        return [(path, value)]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in strings(v, f"{path}.{k}")]
    if isinstance(value, list):
        return [s for v in value for s in strings(v, f"{path}[]")]
    return []


async def test_the_record_has_the_listed_top_level_fields_and_no_string_with_a_space(
    tmp_path, case
):
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    result = await h.run(case)
    data = json.loads(result.path.read_text(encoding="utf-8"))
    assert set(data) == TOP_LEVEL
    # A sentence has spaces; ids, codes, hashes, UTC stamps and the model id have none.
    spaced = [(p, s) for p, s in strings(data) if " " in s]
    assert spaced == []


async def test_a_failed_runs_record_has_no_string_with_a_space_either(tmp_path, case):
    h = Harness(tmp_path, PROSE_ANSWER, *[ECHO] * ATTEMPTS)
    result = await h.run(case)
    assert not result.stored
    data = json.loads(result.path.read_text(encoding="utf-8"))
    assert [(p, s) for p, s in strings(data) if " " in s] == []
    assert ECHO not in result.path.read_text(encoding="utf-8")


def time_texts() -> set[str]:
    """Every time the case writes or the model gives, as written: the needle scan of
    ``test_ingest_run`` skips them (no letter in them)."""
    texts = {PAIN["when"]["as_written"], PAIN["when"]["local"], "11.02.2026 22:20", "22:20"}  # type: ignore[index]
    texts |= set(re.findall(r"\d{1,2}[.:]\d{1,2}[.:]?\d{0,4}(?: \d{1,2}:\d{2})?", PROSE + GRID))
    # The run's own clock (03:04:05) is not case text.
    return {t for t in texts if t and t not in {"03:04", "03:04:05"} and len(t) >= 4}


def test_no_time_of_the_case_in_the_record_the_output_or_the_log(command, tmp_path, capsys, caplog):
    case_dir = write_case(tmp_path / "cases")
    command(PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    with caplog.at_level(logging.DEBUG):
        assert cli.main(["ingest", str(case_dir)]) == 0
    captured = capsys.readouterr()
    (record_file,) = (tmp_path / "ingest" / CASE_ID).iterdir()
    written = record_file.read_text(encoding="utf-8") + captured.out + captured.err + caplog.text
    needles = time_texts()
    assert "22:20" in needles
    assert {n for n in needles if n in written} == set()


# --- §10 on the failure paths: a bad answer that echoes case text --------------------------------


def run_cli(command, tmp_path, capsys, caplog, *answers):
    case_dir = write_case(tmp_path / "cases")
    _, store = command(*answers)
    with caplog.at_level(logging.DEBUG):
        status = cli.main(["ingest", str(case_dir)])
    captured = capsys.readouterr()
    files = [p.read_text(encoding="utf-8") for p in (tmp_path / "ingest").rglob("*.json")]
    return status, store, "".join(files) + captured.out + captured.err + caplog.text, captured


@pytest.mark.parametrize(
    "bad",
    [
        ECHO,  # not JSON, echoes the document
        {"facts": [{"kind": "observation", "statement": ECHO, "evidence": "x"}]},  # wrong shape
        {"facts": [{**ORDER, "kind": ECHO}]},  # a bad enum holding case text
        {"facts": [{**PAIN, "when": {"as_written": ECHO, "local": ECHO}}]},  # a bad time
    ],
    ids=["text", "shape", "enum", "time"],
)
def test_a_failed_document_that_echoes_case_text_leaks_it_nowhere(
    command, tmp_path, capsys, caplog, bad
):
    status, store, written, _ = run_cli(command, tmp_path, capsys, caplog, *[bad] * ATTEMPTS)
    assert status == 1
    assert store.cases == {}
    assert "kłujący" not in written
    assert "112/min" not in written


@pytest.mark.parametrize("bad", [ECHO, {"groups": [{"facts": [ECHO]}]}, {"groups": ECHO}])
def test_a_failed_merge_that_echoes_case_text_leaks_it_nowhere(
    command, tmp_path, capsys, caplog, bad
):
    answers = [PROSE_ANSWER, GRID_ANSWER, *[bad] * ATTEMPTS]
    status, store, written, captured = run_cli(command, tmp_path, capsys, caplog, *answers)
    assert store.cases == {}
    assert status == 1
    assert "kłujący" not in written
    assert "112/min" not in written
    assert "merge" in captured.out
    assert "FAILED" in captured.out


def test_an_unparsed_grid_through_the_cli_names_the_source_and_exits_1(
    command, tmp_path, capsys, caplog, monkeypatch
):
    from hugin.grid import parser as parser_module  # noqa: PLC0415

    def overflow(self):
        raise OverflowError(ECHO)

    monkeypatch.setattr(parser_module._Parse, "run", overflow)
    status, store, written, captured = run_cli(command, tmp_path, capsys, caplog)
    assert status == 1
    assert store.cases == {}
    assert "g1        grid unparsed at line 1: nothing read" in captured.out
    assert "FAILED    unparsed: case not stored" in captured.out
    assert "kłujący" not in written


# --- Exit codes (§9: 2 on configuration errors) ---------------------------------------------------


def test_a_record_directory_open_to_others_exits_2_before_any_call(command, tmp_path, capsys):
    case_dir = write_case(tmp_path / "cases")
    model, store = command(PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    runs = tmp_path / "ingest"
    runs.mkdir(mode=0o755)
    runs.chmod(0o755)
    assert cli.main(["ingest", str(case_dir)]) == 2
    assert "open to other users" in capsys.readouterr().err
    assert (model.chats, model.counted) == ([], [])
    assert store.cases == {}


def test_a_stored_case_exits_1_not_0_and_the_record_says_case_exists(command, tmp_path, capsys):
    case_dir = write_case(tmp_path / "cases")
    from hugin.case import CaseModel  # noqa: PLC0415
    from hugin.ingest import run as run_module  # noqa: PLC0415

    stored = CaseModel(
        schema_version=1, case_id=CASE_ID, sources=run_module.source_stamps(load_case(case_dir))
    )
    command(store=MemoryStore(stored))
    assert cli.main(["ingest", str(case_dir)]) == 1
    (record_file,) = (tmp_path / "ingest" / CASE_ID).iterdir()
    record = read_record(record_file)
    assert (record.failures, record.exit_status, record.stored) == (("case_exists",), 1, False)
    assert stat.S_IMODE(record_file.stat().st_mode) == 0o600
    assert isinstance(record, RunRecord)
    assert Path(record_file).parent.name == CASE_ID
