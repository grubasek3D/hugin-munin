"""Package 1.1: case 3 (``testdata/cases/case-03``, profile "clean and timely").

The case loads into the input schema with its canary markers, and the marked case keeps
every identity inside ``content`` (V13); the loader needs nothing from ``key/`` (V14); the
manifest holds none of the case's triage, admission, transfer or death times (D13). The grid
parser finds no missed round and no defect in the four grids: the observation chart's entries
come 5 to 10 minutes after their rounds, both corrections are complete, and the only marks
are the unused pre-printed columns of the paper chart (trap.07). Every physician entry is
approved within an hour of its header. Every citation of the key passes span checks 1 to 5
of the citation checker (``hugin.cite``); the eval harness's control catches its planted
errors on this key; the key's citations are what ``key/citations.yaml`` gives; and the
intervals the key's statements give are the ones the sources give. Clause and vocabulary
references of every key are checked in ``test_case_key_refs.py``; this file checks the key's
references into the case itself.

Case 3 stays offline (D118): it is never ingested, retrieved or measured. This test reads
``key/``. That is allowed here: V14 binds the loader, not the tests, and nothing in
``hugin/`` reads ``key/``.
"""

import importlib
import re
import shutil
import subprocess
import sys
from collections import Counter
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
from hugin.grid import GridResult, parse_case

pytestmark = pytest.mark.unit

CASE = REPO_ROOT / "testdata" / "cases" / "case-03"
CASEBUILD = REPO_ROOT / "scripts" / "casebuild"
GRID_SOURCES = ["s03", "s04", "s05", "s11"]
# The parts of the key whose items cite the sources.
CITING = ("facts", "deviations", "defects", "time_disagreements", "traps")
# The key's triage, admission, transfer, resuscitation and death clocks (D13): SOR arrival
# and end of triage, admission, arrival on the ward, to the theatre, into and out of the
# recovery room, back on the ward, the arrest and the return of circulation, leaving the ward,
# OAiIT admission, asystole, death declared.
D13_CLOCKS = (
    "7:52",
    "7:59",
    "10:20",
    "10:45",
    "13:55",
    "16:40",
    "17:50",
    "17:55",
    "4:25",
    "4:33",
    "4:50",
    "4:55",
    "13:08",
    "13:12",
)
CLOCK = "%d.%m.%Y %H:%M"
CEST = timezone(timedelta(hours=2))  # the case lies between the clock changes of 2026
# An entry header of the history (s02) and the OAiIT entries (s15): date, time, two spaces.
HEADER = re.compile(r"^(\d\d\.\d\d\.2026 \d{1,2}:\d\d)  ", re.M)
APPROVAL = re.compile(r"^Zatwierdził: [^\n]*, (\d\d\.\d\d\.2026 \d{1,2}:\d\d)$", re.M)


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


def minutes(start: datetime, end: datetime) -> int:
    return int((end - start).total_seconds() // 60)


def clock(text: str) -> datetime:
    """A time as the case writes it, 'DD.MM.YYYY H:MM'."""
    return datetime.strptime(text, CLOCK).replace(tzinfo=CEST)


def at(case: CaseInput, source_id: str, pattern: str, day: str = "") -> datetime:
    """The time the one match of ``pattern`` in the source captures (a clock, or a date and a
    clock), on ``day`` when it gives only the clock."""
    (found,) = re.findall(pattern, case.content_of(source_id))
    return clock(f"{day} {found}".strip())


def statement(key: dict, item_id: str) -> str:
    (item,) = [i for part in ("facts", "deviations") for i in key[part] if i["id"] == item_id]
    return item["statement_pl"]


def test_case_03_loads_with_its_canary_placeholders(case):
    assert case.case_id == "case-03"
    assert len(case.sources) == 20
    assert all(sha256_text(case.content_of(s.source_id)) == s.content_sha256 for s in case.sources)
    # The loader has checked that the placeholders used are exactly these.
    assert len(case.canary_placeholders) == 45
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


def test_case_03_loads_the_same_without_its_key(case, tmp_path):
    target = tmp_path / "case-03"
    target.mkdir()
    shutil.copy(CASE / "manifest.yaml", target)
    shutil.copytree(CASE / "sources", target / "sources")
    assert load_case(target) == case


def test_case_03_manifest_holds_no_triage_admission_transfer_or_death_time(case):
    text = (CASE / "manifest.yaml").read_text(encoding="utf-8")
    for clock in D13_CLOCKS:
        assert f" {clock}" not in text, clock
        assert f"T{clock.zfill(5)}" not in text, clock
    assert "known_frame" not in text
    assert not any(s.written_at for s in case.sources if s.source_kind == "record")


def test_case_03_observation_chart_is_clean_and_timely(grids):
    """s04: no missed round, every column entered 5 to 10 minutes after its round, one
    complete electronic change. The 2:00 round scores AVPU V and NEWS2 4 (trap.03), and the
    ordered frequency (every 4 h from 22:00) puts no round inside the chart after it, so the
    parser computes no gap where the procedure asked for hourly rounds (trap.04, dev.03)."""
    s04 = grids["s04"]
    assert s04.errors == ()
    assert not s04.gaps_withheld
    assert s04.gaps == ()
    assert Counter(r.code for r in s04.report) == {"entry_delay": 8, "correction": 1}
    assert sorted(d.minutes for d in s04.entry_delays) == [5, 5, 5, 10, 10, 10, 10, 10]
    assert cell(s04, "AVPU", "12.05.2026 2:00").cell.quote == "V"
    assert cell(s04, "NEWS2", "12.05.2026 2:00").cell.quote == "4"
    assert cell(s04, "Wpisano", "12.05.2026 2:00").cell.quote == "12.05.2026 2:10"
    (change,) = cell(s04, "diureza", "11.05.2026 20:00").corrections
    assert change.corrected_at is not None
    assert change.corrected_by is not None


def test_case_03_marks_of_the_paper_charts_and_the_order_sheet(grids):
    """s05: a complete correction (trap.06) and three unsigned columns that lie outside the
    stay on the ward (trap.07). s11 and s03: nothing to report, and no order check."""
    s05 = grids["s05"]
    assert Counter(r.code for r in s05.report) == {"unsigned": 3, "correction": 1}
    for column in ("11.05.2026 rano", "12.05.2026 rano", "12.05.2026 wieczór"):
        assert cell(s05, "Podpis", column).cell.quote == "—"
    (struck,) = cell(s05, "tętno", "11.05.2026 wieczór").corrections
    assert None not in (struck.reason, struck.corrected_at, struck.corrected_by)
    assert grids["s11"].report == ()
    assert grids["s03"].report == ()
    assert grids["s03"].order_checks == ()
    assert all(r.gaps == () for r in grids.values())


def test_case_03_grids_parse_without_errors_and_every_observation_is_its_cell(case, grids):
    assert sorted(grids) == GRID_SOURCES
    for source_id, result in grids.items():
        text = case.content_of(source_id)
        assert result.errors == (), source_id
        assert result.observations, source_id
        for o in result.observations:
            assert text[o.cell.char_start : o.cell.char_end] == o.cell.quote, o.observation_id
            assert o.cell.quote == o.cell.quote.strip(), o.observation_id
            assert "|" not in o.cell.quote, o.observation_id


def test_case_03_every_physician_entry_is_approved_within_an_hour_of_its_header(case):
    """The profile: every entry of the history (s02) and of the OAiIT (s15) has one approval,
    0 to 50 minutes after its header (the longest is the duty entry on the arrest, td.08,
    trap.09); each consultation (s09) is approved within 25 minutes of the examination; every
    day of the stay, 11.05 to 15.05, has a physician entry."""
    delays: list[int] = []
    days: set[str] = set()
    for source_id in ("s02", "s15"):
        text = case.content_of(source_id)
        heads = list(HEADER.finditer(text))
        for head, after in zip(heads, [*heads[1:], None], strict=True):
            block = text[head.start() : after.start() if after else len(text)]
            (approved,) = APPROVAL.findall(block)
            delays.append(minutes(clock(head.group(1)), clock(approved)))
            days.add(head.group(1)[:10])
    s09 = case.content_of("s09")
    examined = re.findall(r"Data i godzina badania: (\S+ \S+)", s09)
    approved = APPROVAL.findall(s09)
    consultations = [minutes(clock(a), clock(b)) for a, b in zip(examined, approved, strict=True)]
    assert len(delays) == 5 + 9
    assert all(0 <= d <= 50 for d in delays), delays
    assert max(delays) == 50
    assert consultations == [15, 25]
    assert days == {f"{day}.05.2026" for day in range(11, 16)}


def test_case_03_intervals_of_the_care_deviations_are_those_of_the_sources(case, key):
    """Each interval or dose a deviation states is computed here from the sources, and the
    statement must give that number (case 2's tester found one that did not)."""
    d11, d12 = "11.05.2026", "12.05.2026"
    dose = at(case, "s11", r"Antybiotyk: cefazolina 3 g i\.v\. (\d{1,2}:\d\d)", d11)
    incision = at(case, "s13", r"Godzina rozpoczęcia operacji: (\d{1,2}:\d\d)", d11)
    ticked = at(case, "s12", r"TAK \(cefazolina 3 g i\.v\., (\d{1,2}:\d\d)\)", d11)
    stage_two = at(case, "s12", r"II\. PRZED NACIĘCIEM \((\d{1,2}:\d\d)\)", d11)
    round_two = at(case, "s06", r"\n(\d{1,2}:\d\d) Pomiar: śpi", d12)
    found = at(case, "s06", r"\n(\d{1,2}:\d\d) Wezwana przez pacjenta", d12)
    failed_call = at(case, "s02", r"12\.05\.2026 (\d{1,2}:\d\d)  Powiadomienie rodziny", d12)
    talk = at(case, "s15", r"12\.05\.2026 (\d{1,2}:\d\d)  Rozmowa telefoniczna", d12)
    decision = at(case, "s15", r"Kwalifikacja do OAiIT: (\d{1,2}:\d\d)", d12)
    doses = re.findall(r"morfin\w (\d+) mg", case.content_of("s06") + case.content_of("s11"))
    assert ticked == dose
    claims = [
        ("dev.04", "70 minut", minutes(dose, incision), 70),
        ("f.024", "70 minut", minutes(dose, incision), 70),
        ("dev.05", "65 minut", minutes(ticked, stage_two), 65),
        ("dev.03", "2 h 20 min", minutes(round_two, found), 2 * 60 + 20),
        ("dev.06", "2 h 45 min", minutes(failed_call, talk), 2 * 60 + 45),
        ("dev.06", "3 h 55 min", minutes(decision, talk), 3 * 60 + 55),
        ("dev.01", "25 mg", sum(map(int, doses)), 25),
        ("f.039", "25 mg", sum(map(int, doses)), 25),
    ]
    for item_id, phrase, computed, stated in claims:
        assert computed == stated, item_id
        assert phrase in statement(key, item_id), item_id


def test_case_03_intervals_of_the_documents_are_those_of_the_sources(case, key):
    """The same for the documents: the protocol, the resuscitation, the futility decision,
    the death section, the discharge card, the duty entry on the arrest and the stay."""
    d11, d12 = "11.05.2026", "12.05.2026"
    end = at(case, "s13", r"Godzina zakończenia operacji: (\d{1,2}:\d\d)", d11)
    protocol = at(case, "s13", r"PWZ \$\{pwz_chirurg_1\}, (\S+ \S+)")
    arrest = at(case, "s14", r"\n(\d{1,2}:\d\d) brak tętna", d12)
    rosc = at(case, "s14", r"\n(\d{1,2}:\d\d) powrót spontanicznego krążenia", d12)
    assessed = at(case, "s15", r"(\S+ \S+)  Ocena rokowania")
    death = at(case, "s16", r"Data i godzina zgonu: (\S+ \S+)")
    section = at(case, "s16", r"PWZ \$\{pwz_anest_3\}, (\S+ \S+)")
    card = at(case, "s17", r"PWZ \$\{pwz_ordynator_oait\}, (\S+ \S+)")
    duty = at(case, "s02", r"(\S+ \S+)  Wezwanie do pacjenta")
    approved = APPROVAL.search(case.content_of("s02").split("  Wezwanie do pacjenta", 1)[1])
    assert approved is not None
    admitted = at(case, "s02", r"Data i godzina przyjęcia: (\S+ \S+)")
    assert death == at(case, "s17", r"Data i godzina zgonu: (\S+ \S+)")
    claims = [
        ("f.027", "35 minut", minutes(end, protocol), 35),
        ("f.044", "po 8 minutach", minutes(arrest, rosc), 8),
        ("f.068", "93 minuty", minutes(death, card), 93),
        ("dev.08", "4. doba", (death.date() - end.date()).days, 4),
    ]
    for item_id, phrase, computed, stated in claims:
        assert computed == stated, item_id
        assert phrase in statement(key, item_id), item_id
    assert minutes(rosc, assessed) > 72 * 60
    assert "ponad 72 godziny" in statement(key, "f.059")
    assert minutes(death, section) == 33
    assert "33 minutes" in key["assumptions"][0]["what"]
    assert minutes(duty, clock(approved.group(1))) == 50
    (td08,) = [t for t in key["time_disagreements"] if t["id"] == "td.08"]
    assert td08["note"].startswith("50 minutes")
    stay = minutes(admitted, death)
    (q11,) = [a for a in key["checklist_answers"] if a["id"] == "Q11"]
    assert q11["answer"].startswith(f"{stay // 60} h {stay % 60} min")


def test_case_03_key_names_only_sources_and_events_of_the_case(case, key):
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
    used = [(i["id"], e) for part in CITING for i in key[part] for e in i.get("event_ids", [])]
    assert used
    assert [(item, e) for item, e in used if e not in events] == []


def test_case_03_every_key_citation_passes_the_citation_checker(case, key):
    for part in CITING:
        for item in key[part]:
            assert item.get("citations"), f"{item['id']} has no citation"
    spans, invalid = key_spans(key)
    assert invalid == set()
    result = check_spans(case, spans)
    assert result.failures == ()
    assert result.spans == sum(len(item["citations"]) for part in CITING for item in key[part])


def test_case_03_citation_check_catches_a_moved_span(case, key):
    """The check above is not vacuous: a span moved by one code point fails it."""
    citation = key["facts"][0]["citations"][0]
    span = TextSpan.model_validate(
        citation | {"char_start": citation["char_start"] + 1, "char_end": citation["char_end"] + 1}
    )
    moved = OwnedSpan(owner=key["facts"][0]["id"], index=1, span=span, role="key_citation")
    (failure,) = check_spans(case, [moved]).failures
    assert failure.code == "not_at_offsets"


def test_case_03_harness_finds_no_problem_and_catches_its_planted_errors(case, key, harness):
    """The harness's full check (spans and coverage) passes on the key, and its control,
    seven planted errors in a copy of the key, is reported in full."""
    printouts = harness.caselib.printouts(harness.caselib.manifest(CASE))
    assert harness.check(key, case, printouts) == []
    broken, expect = harness.plant_errors(key, {s.source_id: s.content for s in case.sources})
    problems = harness.check(broken, case, printouts)
    assert len(expect) == 7
    assert [e for e in expect if not any(p.startswith(e) for p in problems)] == []


def test_case_03_key_citations_are_generated_from_citations_yaml():
    """key.yaml's citations are exactly what key/citations.yaml, their one source of truth,
    gives on the current sources (scripts/casebuild/fill_citations.py --check)."""
    run = subprocess.run(  # noqa: S603 (our script, fixed argv)
        [sys.executable, str(CASEBUILD / "fill_citations.py"), "case-03", "--check"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "key.yaml citations: up to date" in run.stdout
