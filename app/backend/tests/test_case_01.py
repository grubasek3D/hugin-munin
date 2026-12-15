"""Package 1.1: case 1 (``testdata/cases/case-01``, profile "average").

The case loads into the input schema with its canary markers; the loader needs nothing from
``key/``; the grid parser finds the planted missed round in the observation chart (s06) and
maps every observation to its cell; and every citation of the key passes span checks 1 to 5
of the citation checker (``hugin.cite``, package 1.5) on the loaded text (D6: the text of
``render_source``). The span check this test ran before step C2 is kept for a parity test
until it is removed.

This test reads ``key/key.yaml``. That is allowed here: V14 binds the loader, not the tests,
and nothing in ``hugin/`` reads ``key/``.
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
from hugin.case.text import sha256_text
from hugin.case.values import TextSpan
from hugin.cite import OwnedSpan, check_spans
from hugin.core.config import REPO_ROOT
from hugin.grid import GridResult, MissedRound, parse_case

pytestmark = pytest.mark.unit

CASE = REPO_ROOT / "testdata" / "cases" / "case-01"
CASEBUILD = REPO_ROOT / "scripts" / "casebuild"
CET = timezone(timedelta(hours=1))
GRID_SOURCES = ["s05", "s06", "s07", "s15", "s17"]
# The parts of the key whose items cite the sources.
CITING = ("facts", "deviations", "defects", "time_disagreements", "traps")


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


def new_span_check(case: CaseInput, key: dict) -> set[tuple[str, int]]:
    """The places of the key's citations that fail: not a TextSpan, or ``hugin.cite``."""
    spans, invalid = key_spans(key)
    return invalid | {(f.owner, f.index) for f in check_spans(case, spans).failures}


def old_span_check(case: CaseInput, key: dict) -> set[tuple[str, int]]:
    """The span check of this test before step C2, kept for the parity test until it is
    removed: a TextSpan, of a source of the case, whose quote stands at its offsets."""
    sources = {s.source_id for s in case.sources}
    wrong = set()
    for part in CITING:
        for item in key[part]:
            for n, citation in enumerate(item.get("citations") or [], 1):
                try:
                    span = TextSpan.model_validate(citation)
                except ValidationError:
                    wrong.add((item["id"], n))
                    continue
                text = case.content_of(span.source_id) if span.source_id in sources else ""
                if text[span.char_start : span.char_end] != span.quote:
                    wrong.add((item["id"], n))
    return wrong


def test_case_01_loads_with_its_canary_placeholders(case):
    assert case.case_id == "case-01"
    assert len(case.sources) == 26
    assert all(sha256_text(case.content_of(s.source_id)) == s.content_sha256 for s in case.sources)
    # The loader has checked that the placeholders used are exactly these.
    assert len(case.canary_placeholders) == 50
    assert oversized_sources(case) == ()
    marked = substitute_markers(case, markers := fresh_markers(case))
    text = "".join(marked.content_of(s.source_id) for s in marked.sources)
    assert "${" not in text
    assert all(marker in text for marker in markers.values())


def test_case_01_loads_the_same_without_its_key(case, tmp_path):
    target = tmp_path / "case-01"
    target.mkdir()
    shutil.copy(CASE / "manifest.yaml", target)
    shutil.copytree(CASE / "sources", target / "sources")
    assert load_case(target) == case


def test_case_01_manifest_holds_no_admission_or_death_time(case):
    text = (CASE / "manifest.yaml").read_text(encoding="utf-8")
    for clock in ("18:47", "18:51", "22:10", "22:35", "22:50", "3:45", "6:52", "6:55", "7:10"):
        assert f" {clock}" not in text
        assert f"T{clock.zfill(5)}" not in text
    assert not any(s.written_at for s in case.sources if s.source_kind == "record")


def test_case_01_planted_missed_round_in_s06(grids):
    result = grids["s06"]
    assert result.errors == ()
    assert not result.gaps_withheld
    (missed,) = [g for g in result.gaps if isinstance(g, MissedRound)]
    assert (missed.subtype, missed.due) == ("no_column", datetime(2026, 2, 11, 18, tzinfo=CET))
    assert missed.before is not None
    assert missed.after is not None
    assert missed.before.time.as_written == "11.02.2026 14:00"
    assert missed.after.time.as_written == "11.02.2026 22:20"


def test_case_01_grids_parse_without_errors_and_every_observation_is_its_cell(case, grids):
    assert sorted(grids) == GRID_SOURCES
    for source_id, result in grids.items():
        text = case.content_of(source_id)
        assert result.errors == (), source_id
        assert result.observations, source_id
        for o in result.observations:
            assert text[o.cell.char_start : o.cell.char_end] == o.cell.quote, o.observation_id
            assert o.cell.quote == o.cell.quote.strip(), o.observation_id
            assert "|" not in o.cell.quote, o.observation_id


def test_case_01_every_key_citation_passes_the_citation_checker(case, key):
    for part in CITING:
        for item in key[part]:
            assert item.get("citations"), f"{item['id']} has no citation"
    spans, invalid = key_spans(key)
    assert invalid == set()
    result = check_spans(case, spans)
    assert result.failures == ()
    assert result.spans == sum(len(item["citations"]) for part in CITING for item in key[part])


def test_case_01_citation_check_catches_a_moved_span(case, key):
    """The check above is not vacuous: a span moved by one code point fails it."""
    citation = key["facts"][0]["citations"][0]
    span = TextSpan.model_validate(
        citation | {"char_start": citation["char_start"] + 1, "char_end": citation["char_end"] + 1}
    )
    moved = OwnedSpan(owner=key["facts"][0]["id"], index=1, span=span, role="key_citation")
    (failure,) = check_spans(case, [moved]).failures
    assert failure.code == "not_at_offsets"


@pytest.mark.parametrize("planted", [False, True], ids=["the key", "the planted-error control"])
def test_case_01_old_and_new_span_checks_agree(case, key, harness, planted):
    """Parity (step C2): the span check this test ran before and ``hugin.cite`` flag the same
    citations of the key and of the harness's control, its seven planted errors (five of
    them in a span, two in coverage); and so does the harness, which now calls hugin.cite."""
    expect: list[str] = []
    if planted:
        key, expect = harness.plant_errors(key, {s.source_id: s.content for s in case.sources})
    old, new = old_span_check(case, key), new_span_check(case, key)
    _, failed = harness.span_failures(key, case)
    assert old == new == set(failed)
    in_spans = {
        (e.split(" #")[0], int(e.split(" #")[1].split(":")[0])) for e in expect if " #" in e
    }
    assert new == in_spans
    assert len(in_spans) == (5 if planted else 0)


def test_case_01_key_citations_are_generated_from_citations_yaml():
    """key.yaml's citations are exactly what key/citations.yaml, their one source of truth,
    gives on the current sources (scripts/casebuild/fill_citations.py --check)."""
    run = subprocess.run(  # noqa: S603 (our script, fixed argv)
        [sys.executable, str(CASEBUILD / "fill_citations.py"), "case-01", "--check"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "key.yaml citations: up to date" in run.stdout
