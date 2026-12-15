"""The value echo measure (``hugin/eval/echo.py``; research note B4, question 2; ingest-v1
build step 10).

No model is called. The provider is the real adapter (validate-or-retry, the call log) on the
fake model server of ``tests/test_ingest_budget.py``, answering with scripted references to
case 1's grid cells, built here from the rendering's id table and the answer key.
"""

import asyncio
import io
import json
import os
import re
import stat
from typing import Any

import httpx
import pytest

from hugin.case import CaseInput, load_case
from hugin.core.config import REPO_ROOT, Settings
from hugin.eval import CaseKey, read_key
from hugin.eval import echo as echo_module
from hugin.eval.echo import (
    ECHO_MAX_TOKENS,
    EchoAnswers,
    EchoReport,
    ReportError,
    asked_facts,
    compare,
    measure,
    normalise,
    report_path,
    write_report,
)
from hugin.grid import GridResult, parse_case, render_grid
from hugin.grid.render import GridRendering, IdTable
from hugin.ingest.prompts import DocumentText
from tests.test_ingest_budget import FakeModel, RecordingCallLog, make_provider

pytestmark = pytest.mark.unit

CASES = REPO_ROOT / "testdata" / "cases"
GRID_SOURCES = ("s05", "s06", "s07", "s15", "s17")
# Ids, codes, counts, hashes, times: what the report and the console may hold.
SAFE = re.compile(r"[A-Za-z0-9_.:+-]*")


@pytest.fixture(scope="module")
def case() -> CaseInput:
    return load_case(CASES / "case-01")


@pytest.fixture(scope="module")
def key() -> CaseKey:
    return read_key(CASES, "case-01")


@pytest.fixture(scope="module")
def renderings(case) -> dict[str, GridRendering]:
    sources = {s.source_id: s for s in case.sources}
    results: dict[str, GridResult] = {r.source_id: r for r in parse_case(case)}
    return {sid: render_grid(sources[sid], results[sid], case.timezone) for sid in results}


def reference_of(table: IdTable, observation_id: str) -> dict[str, Any]:
    """The reference ``{line, label, entry}`` that names an observation's cell."""
    for line_id, line in table.lines.items():
        for label, slot in line.slots.items():
            for number, found in slot.entries.items():
                if found == observation_id:
                    entry = number if slot.several else None
                    return {"line": line_id, "label": label, "entry": entry}
    raise AssertionError(f"{observation_id}: no reference")


def target_of(table: IdTable, key: CaseKey, fact_id: str) -> str | None:
    """The first cell the key cites for the fact on this table's source."""
    fact = next(f for f in key.facts if f.id == fact_id)
    spans = {(c.char_start, c.char_end): oid for oid, c in table.cells.items()}
    for citation in fact.citations:
        if citation.source_id == table.source_id:
            found = spans.get((citation.char_start, citation.char_end))
            if found is not None:
                return found
    return None


def cell(table: IdTable, observation_id: str, value: str | None) -> dict[str, Any]:
    return {**reference_of(table, observation_id), "value": value}


def scripted(renderings: dict[str, GridRendering], key: CaseKey) -> dict[str, dict[str, Any]]:
    """Answers for s05 and s06 that meet every outcome; the other sources answer nothing."""
    s05 = renderings["s05"].table
    first, second = (f.id for f in asked_facts(key, "s05", 2))
    a, b = target_of(s05, key, first), target_of(s05, key, second)
    assert a is not None
    assert b is not None
    targets = {target_of(s05, key, first)}
    other = next(oid for oid in s05.cells if oid not in targets and oid != b)
    printed_a, printed_b = s05.printed[a], s05.printed[b]
    s06 = renderings["s06"].table
    c = target_of(s06, key, asked_facts(key, "s06", 2)[1].id)
    assert c is not None
    head = {"line": reference_of(s06, c)["line"], "label": None, "entry": None, "value": "x"}
    return {
        "s05": {
            "answers": [
                {
                    "number": 1,
                    "refs": [
                        cell(s05, a, printed_a),  # equal, on target
                        cell(s05, a, f" {printed_a}"),  # normalised
                        cell(s05, a, printed_a[:-1]),  # part of the printed words
                        cell(s05, other, s05.printed[other]),  # equal, off target
                        {"line": "zz.t9.c9", "label": None, "entry": None, "value": "1"},
                    ],
                },
                {
                    "number": 2,
                    "refs": [
                        cell(s05, b, None),  # missing
                        cell(s05, b, f"{printed_b} i więcej"),  # holds the printed words
                        cell(s05, b, "zzz qqq"),  # other
                    ],
                },
                {"number": 2, "refs": []},  # a repeat: ignored
                {"number": 7, "refs": []},  # not on the list: ignored
            ]
        },
        "s06": {
            "answers": [
                {"number": 1, "refs": [head]},  # a column head: no value compared
                {"number": 2, "refs": [cell(s06, c, s06.printed[c])]},
            ]
        },
    }


def model_for(answers: dict[str, dict[str, Any]], fail: str | None = None) -> FakeModel:
    def answer(body: dict[str, Any]) -> Any:
        source_id = re.search(r"ŹRÓDŁO (\S+) \|", body["messages"][1]["content"]).group(1)
        if source_id == fail:
            return httpx.Response(500, json={"error": {"type": "server_error"}})
        return answers.get(source_id, {"answers": []})

    return FakeModel(*[answer] * len(GRID_SOURCES))


async def measured(case, key, renderings, *, fail=None, calllog=None) -> EchoReport:
    provider = make_provider(model_for(scripted(renderings, key), fail), calllog=calllog)
    try:
        return await measure(case, key, provider, limit=2)
    finally:
        await provider.aclose()


# --- The comparison ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "printed", "outcome", "kind"),
    [
        ("38,9 *C", "38,9 *C", "equal", None),
        ("38,9  *c ", "38,9 *C", "normalised", None),
        ("Piel. ${P1}", "piel. ${p1}", "normalised", None),
        ("38,9", "38,9 *C", "different", "part_of_printed"),
        ("temp. 38,9 *C", "38,9 *C", "different", "holds_printed"),
        ("38,8 *C", "38,9 *C", "different", "other"),
        ("38.9 *C", "38,9 *C", "different", "other"),  # no folding of punctuation
        ("ból", "bol", "different", "other"),  # nor of diacritics
        (None, "38,9 *C", "missing", None),
        ("  ", "38,9 *C", "missing", None),
    ],
)
def test_compare(value, printed, outcome, kind):
    assert compare(value, printed) == (outcome, kind)


def test_normalise_is_nfc_case_folded_and_whitespace_collapsed():
    assert normalise("  Zażó́ł \t A\n") == normalise("zażó́ł a")
    assert normalise("Ó") == normalise("ó")


# --- The measure on a fake model ---------------------------------------------------------------


async def test_every_outcome_is_counted_per_source_and_in_total(case, key, renderings):
    calllog = RecordingCallLog()
    report = await measured(case, key, renderings, calllog=calllog)

    assert [s.source_id for s in report.sources] == list(GRID_SOURCES)
    s05, s06 = report.sources[0].counts, report.sources[1].counts
    assert s05.model_dump() == {
        "facts_asked": 2,
        "facts_answered": 2,
        "answers_ignored": 2,
        "references": 8,
        "unresolved": {"unknown_line": 1},
        "other_lines": {},
        "asked": 7,
        "given": 6,
        "equal": 2,
        "normalised": 1,
        "different": 3,
        "missing": 1,
        "differences": {"holds_printed": 1, "other": 1, "part_of_printed": 1},
        "on_target": {"different": 3, "equal": 1, "missing": 1, "normalised": 1},
        "off_target": {"equal": 1},
    }
    assert (s06.references, s06.other_lines, s06.asked, s06.equal) == (2, {"head": 1}, 1, 1)
    assert s06.on_target == {"equal": 1}
    for source in report.sources[2:]:
        assert source.counts.facts_answered == 0
        assert source.counts.references == 0
    totals = report.totals
    assert totals.facts_asked == sum(len(asked_facts(key, s, 2)) for s in GRID_SOURCES) == 9
    assert (totals.references, totals.asked, totals.equal) == (10, 8, 3)
    assert totals.other_lines == {"head": 1}
    # One call per grid source, each in the call log, named by the report.
    chats = [call for call in calllog.calls if call.request.operation == "chat"]
    assert len(chats) == len(GRID_SOURCES)
    assert [c.call_id for c in chats] == [cid for s in report.sources for cid in s.call_ids]
    assert {row.call_id for row in report.references} <= {c.call_id for c in chats}


async def test_the_model_reads_the_rendering_as_ingest_shows_it_and_the_facts(
    case, key, renderings
):
    model = model_for({})
    provider = make_provider(model)
    try:
        await measure(case, key, provider, limit=3)
    finally:
        await provider.aclose()
    sources = {s.source_id: s for s in case.sources}
    for body, source_id in zip(model.chats, GRID_SOURCES, strict=True):
        system, user = body["messages"]
        assert system["role"] == "system"
        block = DocumentText.grid_of(sources[source_id], renderings[source_id]).whole()
        assert user["content"].startswith(f"{block}\n\nPolecenie:")
        for number, fact in enumerate(asked_facts(key, source_id, 3), start=1):
            assert f"\n{number}. {' '.join(fact.statement_pl.split())}\n" in user["content"]
        assert body["max_tokens"] == ECHO_MAX_TOKENS
        assert body["response_format"]["json_schema"]["name"] == EchoAnswers.__name__


async def test_a_failed_call_is_counted_and_the_run_goes_on(case, key, renderings):
    report = await measured(case, key, renderings, fail="s05")
    failed = report.sources[0]
    assert (failed.source_id, failed.failure, len(failed.call_ids)) == ("s05", "http_status", 1)
    assert failed.counts.facts_asked == 2
    assert failed.counts.references == 0
    assert report.sources[1].counts.equal == 1
    assert [s.source_id for s in report.failed] == ["s05"]


def test_the_facts_asked_are_those_the_key_cites_on_the_source_in_key_order(key):
    for source_id in GRID_SOURCES:
        facts = asked_facts(key, source_id)
        assert facts
        assert all(any(c.source_id == source_id for c in f.citations) for f in facts)
        ids = [f.id for f in key.facts]
        assert sorted(facts, key=lambda f: ids.index(f.id)) == list(facts)
        assert asked_facts(key, source_id, 1) == facts[:1]
    assert asked_facts(key, "s01") != ()  # a prose source is cited too, but not asked
    # 27 until CF1 (2026-11-16) added case 1's f.060, whose citation is on s05 (the Z-14 cell).
    assert sum(len(asked_facts(key, s)) for s in GRID_SOURCES) == 28


# --- The command: no case text in the report or on the console --------------------------------


def strings(data: Any) -> list[str]:
    if isinstance(data, str):
        return [data]
    if isinstance(data, dict):
        return [s for k, v in data.items() for s in (k, *strings(v))]
    if isinstance(data, list):
        return [s for item in data for s in strings(item)]
    return []


@pytest.fixture
def command(monkeypatch, tmp_path, key, renderings):
    calllog = RecordingCallLog()
    settings = Settings(
        _env_file=None, calllog_dir=tmp_path / "calllog", echo_runs_dir=tmp_path / "echo"
    )
    answers = scripted(renderings, key)

    def run(*, fail: str | None = None) -> tuple[int, str]:
        provider = make_provider(model_for(answers, fail), calllog=calllog)
        monkeypatch.setattr(echo_module, "open_provider", lambda *_: provider)
        out = io.StringIO()
        status = asyncio.run(echo_module.run(settings, "case-01", 2, None, out))
        return status, out.getvalue()

    return settings, run


def test_the_report_and_the_console_hold_ids_and_counts_only(command, key, renderings, capsys):
    settings, run = command
    status, out = run()
    assert status == 0
    (path,) = (settings.echo_runs_dir / "case-01").iterdir()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == "echo-report-v1"
    assert [s for s in strings(data) if not SAFE.fullmatch(s)] == []
    # The console: ASCII ids, codes and numbers; no statement, value or label.
    assert out.isascii()
    case_text = [f.statement_pl for f in key.facts]
    case_text += [p for r in renderings.values() for p in r.table.printed.values() if len(p) > 8]
    labels = [label for r in renderings.values() for line in r.table.lines.values()
              for label in line.slots]  # fmt: skip
    case_text += [label for label in labels if len(label) > 8]
    shown = out + capsys.readouterr().err + path.read_text(encoding="utf-8")
    assert [text for text in case_text if text in shown] == []
    lines = out.splitlines()
    assert lines[0].startswith("echo      case-01: at most 2 facts per grid source, model ")
    assert [line.split()[0] for line in lines[1:6]] == list(GRID_SOURCES)
    assert "equal 2 (33.3% of given)" in lines[1]
    assert any(line.startswith("example   f.") for line in lines)
    assert lines[-1] == f"report    {path}"


def test_a_failed_source_makes_the_command_exit_1_with_a_report(command, capsys):
    settings, run = command
    status, out = run(fail="s05")
    assert status == 1
    assert "s05       FAILED http_status (calls " in out
    assert "error: the call failed for s05" in capsys.readouterr().err
    assert len(list((settings.echo_runs_dir / "case-01").iterdir())) == 1


@pytest.mark.parametrize("argv", [["--limit", "0"], ["--case", "../case-01"], ["--limit", "x"]])
def test_the_command_refuses_a_bad_argument(argv, capsys):
    with pytest.raises(SystemExit) as stopped:
        echo_module.main(argv)
    assert stopped.value.code == 2


# --- The report file ----------------------------------------------------------------------------


async def test_the_report_is_private_and_never_overwritten(case, key, renderings, tmp_path):
    report = await measured(case, key, renderings)
    path = write_report(tmp_path / "echo", report)
    assert path == report_path(tmp_path / "echo", "case-01", report.run_id)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    for directory in (path.parent, path.parent.parent):
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert EchoReport.model_validate_json(path.read_bytes()) == report
    with pytest.raises(ReportError, match="exists"):
        write_report(tmp_path / "echo", report)
    path.parent.chmod(0o750)
    with pytest.raises(ReportError, match="open to other users"):
        write_report(tmp_path / "echo", report)
    with pytest.raises(ValueError, match="not an id"):
        report_path(tmp_path, "../x", report.run_id)


# --- The entry script ---------------------------------------------------------------------------


def test_the_entry_script_runs_the_measure_in_the_jail():
    script = REPO_ROOT / "scripts" / "echo-probe.sh"
    assert os.access(script, os.X_OK)
    text = script.read_text(encoding="utf-8")
    assert '/hugin-jail python -m hugin.eval.echo "$@"' in text
