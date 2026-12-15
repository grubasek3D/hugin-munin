"""Package 1.1: case 2 (``testdata/cases/case-02``, profile "late and gappy").

The case loads into the input schema with its canary markers, and the marked case keeps
every identity inside ``content`` (V13); the loader needs nothing from ``key/`` (V14); the
manifest holds none of the case's admission, transfer or death times (D13). The grid parser
finds the three planted missed rounds of the observation chart (s04) and the planted marks
of the two paper charts (s05, s11), and maps every observation to its cell. Every citation
of the key passes span checks 1 to 5 of the citation checker (``hugin.cite``); the eval
harness's control catches its planted errors on this key; and the key's citations are what
``key/citations.yaml`` gives. Clause and vocabulary references of every key are checked in
``test_case_key_refs.py``; this file checks the key's references into the case itself.

Case 2 stays offline (D118): it is never ingested, retrieved or measured. This test reads
``key/``. That is allowed here: V14 binds the loader, not the tests, and nothing in
``hugin/`` reads ``key/``.
"""

import importlib
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from types import ModuleType

import pytest
import yaml
from pydantic import ValidationError

from hugin.case import CaseInput, load_case
from hugin.case.canary import fresh_markers, substitute_markers
from hugin.case.manifest import oversized_sources
from hugin.case.text import identity_problem, sha256_text
from hugin.case.values import TextSpan
from hugin.cite import OwnedSpan, check_spans
from hugin.core.config import REPO_ROOT
from hugin.grid import GridResult, MissedRound, parse_case

pytestmark = pytest.mark.unit

CASE = REPO_ROOT / "testdata" / "cases" / "case-02"
CASEBUILD = REPO_ROOT / "scripts" / "casebuild"
CET = timezone(timedelta(hours=1))  # the case lies before the clock change of 29.03.2026
GRID_SOURCES = ["s03", "s04", "s05", "s11"]
# The parts of the key whose items cite the sources.
CITING = ("facts", "deviations", "defects", "time_disagreements", "traps")
# The key's triage, admission, transfer and death clocks (D13): SOR arrival and end of
# triage, admission, arrival on the ward, to the theatre, leaving the theatre, the register's
# "Wyjazd z bloku", OAiIT admission, asystole, death declared, the death section's field.
D13_CLOCKS = (
    "19:52",
    "20:01",
    "22:40",
    "23:25",
    "13:40",
    "15:45",
    "16:35",
    "16:20",
    "15:35",
    "15:40",
    "15:42",
)


@pytest.fixture(scope="module")
def case() -> CaseInput:
    return load_case(CASE)


@pytest.fixture(scope="module")
def grids(case) -> dict[str, GridResult]:
    return {result.source_id: result for result in parse_case(case)}


@pytest.fixture(scope="module")
def key() -> dict:
    return yaml.safe_load((CASE / "key" / "key.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def harness() -> ModuleType:
    """``scripts/casebuild/check_citations.py``, the eval harness's check of the key."""
    sys.path.insert(0, str(CASEBUILD))
    try:
        return importlib.import_module("check_citations")
    finally:
        sys.path.remove(str(CASEBUILD))


def key_spans(key: dict) -> tuple[list[OwnedSpan], set[tuple[str, int]]]:
    """The key's citations as owned spans (the item's id, the citation's 1-based index), and
    the places of those that are not a TextSpan."""
    spans, invalid = [], set()
    for part in CITING:
        for item in key[part]:
            for n, citation in enumerate(item.get("citations") or [], 1):
                try:
                    span = TextSpan.model_validate(citation)
                except ValidationError:
                    invalid.add((item["id"], n))
                    continue
                spans.append(OwnedSpan(owner=item["id"], index=n, span=span, role="key_citation"))
    return spans, invalid


def strings(value, path: str = "case"):
    """Every string in a dumped model, with its path."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from strings(v, f"{path}.{k}")
    elif isinstance(value, list | tuple):
        for i, v in enumerate(value):
            yield from strings(v, f"{path}[{i}]")


def cell(result: GridResult, row: str, column: str):
    (found,) = [
        o for o in result.observations if o.parameter == row and o.time.as_written == column
    ]
    return found


def test_case_02_loads_with_its_canary_placeholders(case):
    assert case.case_id == "case-02"
    assert len(case.sources) == 22  # s22, the HIS audit trail, since step C2g (D131)
    assert all(sha256_text(case.content_of(s.source_id)) == s.content_sha256 for s in case.sources)
    # The loader has checked that the placeholders used are exactly these.
    assert len(case.canary_placeholders) == 50
    assert oversized_sources(case) == ()
    marked = substitute_markers(case, markers := fresh_markers(case))
    text = "".join(marked.content_of(s.source_id) for s in marked.sources)
    assert "${" not in text
    assert all(marker in text for marker in markers.values())
    # V13: no placeholder, marker or PESEL-like run in any field but the text itself.
    outside = marked.model_dump(exclude={"sources": {"__all__": {"content", "content_sha256"}}})
    found = list(strings(outside))
    assert found
    assert [path for path, value in found if identity_problem(value)] == []


def test_case_02_loads_the_same_without_its_key(case, tmp_path):
    target = tmp_path / "case-02"
    target.mkdir()
    shutil.copy(CASE / "manifest.yaml", target)
    shutil.copytree(CASE / "sources", target / "sources")
    assert load_case(target) == case


def test_case_02_manifest_holds_no_admission_transfer_or_death_time(case):
    text = (CASE / "manifest.yaml").read_text(encoding="utf-8")
    for clock in D13_CLOCKS:
        assert f" {clock}" not in text, clock
        assert f"T{clock.zfill(5)}" not in text, clock
    assert "known_frame" not in text
    assert not any(s.written_at for s in case.sources if s.source_kind == "record")


def test_case_02_planted_missed_rounds_in_s04(grids):
    result = grids["s04"]
    assert result.errors == ()
    assert not result.gaps_withheld
    missed = [g for g in result.gaps if isinstance(g, MissedRound)]
    assert len(missed) == len(result.gaps) == 3
    found = [
        (g.subtype, g.due, g.before.time.as_written, g.after.time.as_written)
        for g in missed
        if g.before is not None and g.after is not None
    ]
    assert found == [
        ("no_column", datetime(2026, 3, 7, 14, tzinfo=CET), "07.03.2026 10:00", "07.03.2026 18:00"),
        ("no_column", datetime(2026, 3, 8, 2, tzinfo=CET), "07.03.2026 22:00", "08.03.2026 6:00"),
        ("no_column", datetime(2026, 3, 9, 7, tzinfo=CET), "09.03.2026 6:00", "09.03.2026 8:15"),
    ]


def test_case_02_planted_marks_of_the_paper_charts(grids):
    """s05: one illegible cell (dft.18), a correct correction, and three unsigned columns that
    lie outside the stay (trap.08). s11: a correction with no date and no person (dft.28)."""
    s05, s11 = grids["s05"], grids["s11"]
    assert [r.code for r in s05.report].count("illegible") == 1
    assert cell(s05, "temp.", "08.03.2026 wieczór").cell.quote == "[nieczytelne]"
    assert [r.code for r in s05.report].count("unsigned") == 3
    for column in ("06.03.2026 rano", "06.03.2026 wieczór", "09.03.2026 wieczór"):
        assert cell(s05, "Podpis", column).cell.quote == "—"
    (dated,) = cell(s05, "temp.", "08.03.2026 rano").corrections
    assert dated.corrected_at is not None
    (bare,) = cell(s11, "płyn: PWE", "09.03.2026 13:40").corrections
    assert (bare.corrected_at, bare.corrected_by) == (None, None)


def test_case_02_grids_parse_without_errors_and_every_observation_is_its_cell(case, grids):
    assert sorted(grids) == GRID_SOURCES
    for source_id, result in grids.items():
        text = case.content_of(source_id)
        assert result.errors == (), source_id
        assert result.observations, source_id
        for o in result.observations:
            assert text[o.cell.char_start : o.cell.char_end] == o.cell.quote, o.observation_id
            assert o.cell.quote == o.cell.quote.strip(), o.observation_id
            assert "|" not in o.cell.quote, o.observation_id


def test_case_02_key_names_only_sources_and_events_of_the_case(case, key):
    sources = {s.source_id for s in case.sources}
    skeleton = yaml.safe_load((CASE / "key" / "skeleton.yaml").read_text(encoding="utf-8"))
    events = {e["id"] for e in skeleton["events"]}
    named = [(f["id"], s) for f in key["facts"] for s in f["sources"]]
    named += [(d["id"], s) for d in key["deviations"] for s in d["sources"]]
    named += [(d["id"], d["source"]) for d in key["defects"]]
    named += [
        (t["id"], r["source"])
        for t in key["time_disagreements"]
        for r in t["readings"]
        if not r["source"].startswith("all")
    ]
    named += [(t["id"], s) for t in key["traps"] for s in t["sources"]]
    assert [(item, s) for item, s in named if s not in sources] == []
    assert {s for _, s in named} == sources
    used = [(f["id"], e) for f in key["facts"] for e in f["event_ids"]]
    assert used
    assert [(item, e) for item, e in used if e not in events] == []


def test_case_02_every_key_citation_passes_the_citation_checker(case, key):
    for part in CITING:
        for item in key[part]:
            assert item.get("citations"), f"{item['id']} has no citation"
    spans, invalid = key_spans(key)
    assert invalid == set()
    result = check_spans(case, spans)
    assert result.failures == ()
    assert result.spans == sum(len(item["citations"]) for part in CITING for item in key[part])


def test_case_02_citation_check_catches_a_moved_span(case, key):
    """The check above is not vacuous: a span moved by one code point fails it."""
    citation = key["facts"][0]["citations"][0]
    span = TextSpan.model_validate(
        citation | {"char_start": citation["char_start"] + 1, "char_end": citation["char_end"] + 1}
    )
    moved = OwnedSpan(owner=key["facts"][0]["id"], index=1, span=span, role="key_citation")
    (failure,) = check_spans(case, [moved]).failures
    assert failure.code == "not_at_offsets"


def test_case_02_harness_finds_no_problem_and_catches_its_planted_errors(case, key, harness):
    """The harness's full check (spans and coverage) passes on the key, and its control,
    seven planted errors in a copy of the key, is reported in full."""
    printouts = harness.caselib.printouts(harness.caselib.manifest(CASE))
    assert harness.check(key, case, printouts) == []
    broken, expect = harness.plant_errors(key, {s.source_id: s.content for s in case.sources})
    problems = harness.check(broken, case, printouts)
    assert len(expect) == 7
    assert [e for e in expect if not any(p.startswith(e) for p in problems)] == []


def test_case_02_key_citations_are_generated_from_citations_yaml():
    """key.yaml's citations are exactly what key/citations.yaml, their one source of truth,
    gives on the current sources (scripts/casebuild/fill_citations.py --check)."""
    run = subprocess.run(  # noqa: S603 (our script, fixed argv)
        [sys.executable, str(CASEBUILD / "fill_citations.py"), "case-02", "--check"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "key.yaml citations: up to date" in run.stdout
