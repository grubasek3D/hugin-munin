"""Package 1.1 and plan 4.5: case 6 (``testdata/cases/case-06``, the case without any deviation).

The case loads into the input schema with its canary markers, and the marked case keeps
every identity inside ``content`` (V13); the loader needs nothing from ``key/`` (V14); the
manifest holds none of the case's triage, admission, transfer or death times (D13). The key
holds no deviation and no documentation defect: what a reader may take for one is a trap,
and every trap names the clause it seems to break, why it does not, and the facts that show
it. The grid parser finds no missed round and no defect: only the observation chart's
printed entry delays (all within the hour), its one complete correction, and the three
verbal orders written up after 35 minutes. NEWS2 recomputed from the seven elements of each
column is the score printed. Every physician entry is approved inside its duty. Every
citation of the key passes span checks 1 to 5 of the citation checker (``hugin.cite``); the
eval harness's control catches its planted errors on this key (errors 2 and 3 land in facts,
as there is no deviation or defect to carry them); the key's citations are what
``key/citations.yaml`` gives; and the intervals the key's statements and traps give are the
ones the sources give. Clause and vocabulary references of every key are checked in
``test_case_key_refs.py``; this file also checks the traps' clauses.

Case 6 stays offline (D118): it is never ingested, retrieved or measured. This test reads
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

CASE = REPO_ROOT / "testdata" / "cases" / "case-06"
CASEBUILD = REPO_ROOT / "scripts" / "casebuild"
PROCEDURES = REPO_ROOT / "testdata" / "procedures"
GRID_SOURCES = ["s03", "s04", "s10"]
# The parts of the key whose items cite the sources.
CITING = ("facts", "deviations", "defects", "time_disagreements", "traps")
# The key's triage, admission, transfer and death clocks (D13): SOR arrival and end of
# triage, admission, arrival on the ward, leaving the ward, OAiIT admission, into the theatre
# and back in the OAiIT, asystole, death declared.
D13_CLOCKS = ("8:20", "8:27", "10:50", "11:20", "1:50", "1:55", "10:25", "11:50", "3:44", "3:50")
# The traps that involve no clause: the printout date, the triage card's RR, the consent
# (law, not procedure) and the waiting list before the stay.
NO_CLAUSE_TRAPS = {"trap.01", "trap.02", "trap.15", "trap.20"}
CLOCK = "%d.%m.%Y %H:%M"
CEST = timezone(timedelta(hours=2))  # the case lies between the clock changes of 2026
# An entry header of the history (s02) and the OAiIT entries (s12): date, time, two spaces.
HEADER = re.compile(r"^(\d\d\.\d\d\.2026 \d{1,2}:\d\d)  ", re.M)
APPROVAL = re.compile(r"^Zatwierdził: [^\n]*, (\d\d\.\d\d\.2026 \d{1,2}:\d\d)$", re.M)
CLAUSE = re.compile(r"^(\d+(?:\.\d+)+)\.\s")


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
def clauses() -> set[str]:
    """Every clause id of the procedures, as ``test_case_key_refs.py`` reads them."""
    found = set()
    for path in sorted(PROCEDURES.glob("ST-*.md")):
        front, body = path.read_text(encoding="utf-8")[4:].split("\n---\n", 1)
        code = yaml.safe_load(front)["code"]
        for paragraph in re.split(r"\n\s*\n", body):
            if m := CLAUSE.match(paragraph.strip()):
                found.add(f"{code}.{m.group(1)}")
    return found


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


def said(key: dict, item_id: str) -> str:
    """What the key says of an item: a fact's statement, a trap's what and why_not, a time
    disagreement's note."""
    (item,) = [
        i
        for part in ("facts", "traps", "time_disagreements")
        for i in key[part]
        if i["id"] == item_id
    ]
    return " ".join(str(item.get(k, "")) for k in ("statement_pl", "what", "why_not", "note"))


def news2(
    t: float, hr: float, sbp: float, rr: float, spo2: float, o2: float, avpu: str
) -> dict[str, int]:
    """The points of each NEWS2 element (RCP 2017, scale 1), scored here on its own, apart from
    the case-building tools that wrote the chart."""
    return {
        "rr": 3 if rr <= 8 else 1 if rr <= 11 else 0 if rr <= 20 else 2 if rr <= 24 else 3,
        "spo2": 3 if spo2 <= 91 else 2 if spo2 <= 93 else 1 if spo2 <= 95 else 0,
        "o2": 2 if o2 > 0 else 0,
        "sbp": 3 if sbp <= 90 else 2 if sbp <= 100 else 1 if sbp <= 110 else 0 if sbp <= 219 else 3,
        "hr": 3
        if hr <= 40
        else 1
        if hr <= 50
        else 0
        if hr <= 90
        else 1
        if hr <= 110
        else 2
        if hr <= 130
        else 3,
        "avpu": 0 if avpu == "A" else 3,
        "t": 3 if t <= 35.0 else 1 if t <= 36.0 else 0 if t <= 38.0 else 1 if t <= 39.0 else 2,
    }


def test_case_06_loads_with_its_canary_placeholders(case):
    assert case.case_id == "case-06"
    assert len(case.sources) == 17
    assert all(sha256_text(case.content_of(s.source_id)) == s.content_sha256 for s in case.sources)
    # The loader has checked that the placeholders used are exactly these.
    assert len(case.canary_placeholders) == 46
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


def test_case_06_loads_the_same_without_its_key(case, tmp_path):
    target = tmp_path / "case-06"
    target.mkdir()
    shutil.copy(CASE / "manifest.yaml", target)
    shutil.copytree(CASE / "sources", target / "sources")
    assert load_case(target) == case


def test_case_06_manifest_holds_no_triage_admission_transfer_or_death_time(case):
    text = (CASE / "manifest.yaml").read_text(encoding="utf-8")
    for clock_time in D13_CLOCKS:
        assert f" {clock_time}" not in text, clock_time
        assert f"T{clock_time.zfill(5)}" not in text, clock_time
    assert "known_frame" not in text
    assert not any(s.written_at for s in case.sources if s.source_kind == "record")


def test_case_06_key_holds_no_deviation_and_no_defect(key):
    """Plan 4.5: the counterexample. Nothing is planted as a departure; the profile says so;
    acceptable_extra holds only the two clauses whose wording leaves room (a.06), and each of
    them is a clause a trap seems to break."""
    assert key["profile"] == "no_deviation"
    assert key["deviations"] == []
    assert key["defects"] == []
    assert all(row["planted"] == 0 for row in key["defect_rates"])
    extra = {a["clause_id"] for a in key["acceptable_extra"]}
    assert extra == {"ST-PR-09.3.1", "ST-PR-08.3.5"}
    trapped = {c for t in key["traps"] for c in t["seems_to_break"]}
    assert extra <= trapped


def test_case_06_every_trap_names_the_clause_it_seems_to_break(key, clauses):
    """Each trap carries the clauses it seems to break (all of them clauses of the
    procedures), why it does not, and the facts of the key that show it. Only four traps
    involve no clause, and each of them says so."""
    facts = {f["id"] for f in key["facts"]}
    assert len(key["traps"]) == 27
    for trap in key["traps"]:
        tid = trap["id"]
        assert isinstance(trap["seems_to_break"], list), tid
        assert set(trap["seems_to_break"]) <= clauses, tid
        assert trap["why_not"].strip(), tid
        assert set(trap["facts"]) <= facts, tid
        assert bool(trap["seems_to_break"]) == (tid not in NO_CLAUSE_TRAPS), tid
        if tid not in {"trap.01"}:
            assert trap["facts"], tid
    assert len({c for t in key["traps"] for c in t["seems_to_break"]}) >= 30


def test_case_06_observation_chart_is_timely_and_scores_its_own_news2(grids):
    """s04: no missed round; every column entered within the hour (5 to 10 minutes, and 40,
    45 and 20 minutes in the emergency of 11.09.2026 0:00-1:00, trap.10); one complete
    electronic change (trap.11). NEWS2 recomputed from the seven elements of each of the 20
    columns is the printed score, and no element scores 3 before the 0:00 round (trap.22)."""
    s04 = grids["s04"]
    assert s04.errors == ()
    assert not s04.gaps_withheld
    assert s04.gaps == ()
    assert Counter(r.code for r in s04.report) == {"entry_delay": 20, "correction": 1}
    delays = sorted(d.minutes for d in s04.entry_delays)
    assert delays == [5] * 4 + [10] * 13 + [20, 40, 45]
    (change,) = [c for o in s04.observations for c in o.corrections]
    assert change.corrected_at is not None
    assert change.corrected_by is not None
    columns: dict[str, dict[str, str]] = {}
    for o in s04.observations:
        columns.setdefault(o.time.as_written, {})[o.parameter] = o.cell.quote.split("] ")[-1]
    scored = []
    for head, v in columns.items():
        if "NEWS2" not in v:
            continue

        def value(row: str, v: dict = v) -> float:
            return float(v[row].replace(",", "."))

        sbp = float(v["CTK"].split("/")[0])
        points = news2(
            value("temp."),
            value("tętno"),
            sbp,
            value("odd."),
            value("SpO2"),
            value("O2"),
            v["AVPU"],
        )
        assert sum(points.values()) == int(v["NEWS2"]), head
        scored.append((clock(head), sum(points.values()), max(points.values())))
    assert len(scored) == 20
    assert [s for t, s, top in scored if t >= clock("11.09.2026 0:00")] == [8, 9, 10, 11]
    assert all(top < 3 and score <= 5 for t, score, top in scored if t < clock("11.09.2026 0:00"))


def test_case_06_order_sheet_and_anaesthesia_record_report_only_the_verbal_orders(grids):
    """s03: nothing to report but the three verbal orders of 0:20, each written up after 35
    minutes (trap.09); every due dose signed within 30 minutes (trap.24). s10: nothing."""
    s03 = grids["s03"]
    assert s03.report == ()
    assert [(c.kind, c.minutes) for c in s03.order_checks] == [("verbal_order", 35)] * 3
    assert grids["s10"].report == ()
    assert all(r.gaps == () for r in grids.values())


def test_case_06_grids_parse_without_errors_and_every_observation_is_its_cell(case, grids):
    assert sorted(grids) == GRID_SOURCES
    for source_id, result in grids.items():
        text = case.content_of(source_id)
        assert result.errors == (), source_id
        assert result.observations, source_id
        for o in result.observations:
            assert text[o.cell.char_start : o.cell.char_end] == o.cell.quote, o.observation_id
            assert o.cell.quote == o.cell.quote.strip(), o.observation_id
            assert "|" not in o.cell.quote, o.observation_id


def test_case_06_every_physician_entry_is_approved_inside_its_duty(case):
    """Every entry of the history (s02), the OAiIT (s12) and the death section (s13) has one
    approval, 5 to 125 minutes after its header (the longest is the duty entry of 0:15,
    approved at 2:20, trap.23); every entry made on duty is approved before the duty ends at
    7:30 (ST-RO-01 pkt 2.1); each consultation (s08) is approved 20 to 27 minutes after the
    examination; every day of the stay, 09.09 to 12.09, has a physician entry, and the
    autopsy decision stands on Monday 14.09 (trap.17)."""
    delays: list[int] = []
    days: set[str] = set()
    for source_id in ("s02", "s12", "s13"):
        text = case.content_of(source_id)
        heads = list(HEADER.finditer(text))
        for head, after in zip(heads, [*heads[1:], None], strict=True):
            block = text[head.start() : after.start() if after else len(text)]
            (approved,) = APPROVAL.findall(block)
            start, end = clock(head.group(1)), clock(approved)
            delays.append(minutes(start, end))
            days.add(head.group(1)[:10])
            if not 7 * 60 + 30 <= start.hour * 60 + start.minute < 15 * 60 + 5:
                duty_end = (start - timedelta(hours=7, minutes=30)).date() + timedelta(days=1)
                assert end < datetime.combine(duty_end, datetime.min.time(), CEST) + timedelta(
                    hours=7, minutes=30
                )
    s08 = case.content_of("s08")
    examined = re.findall(r"Data: (\S+)\nGodzina zgłoszenia: \S+\nGodzina badania: (\S+)", s08)
    approved = APPROVAL.findall(s08)
    consultations = [
        minutes(clock(f"{d} {h}"), clock(a)) for (d, h), a in zip(examined, approved, strict=True)
    ]
    assert len(delays) == 8 + 9 + 2
    assert all(5 <= d <= 125 for d in delays), delays
    assert max(delays) == 125
    assert consultations == [25, 27, 20]
    assert days == {f"{day:02d}.09.2026" for day in (9, 10, 11, 12, 14)}


def test_case_06_intervals_of_the_traps_are_those_of_the_sources(case, key):
    """Each interval a trap or a fact of the night gives is computed here from the sources,
    and the key must give that number (case 2's tester found one that did not)."""
    d10, d11 = "10.09.2026", "11.09.2026"
    call_5 = at(case, "s05", r"\n(\d{1,2}:\d\d) Powiadomiono telefonicznie \(444\)", d10)
    doctor_5 = at(case, "s02", r"przy pacjentce od (18:\d\d)\.", d10)
    call_8 = at(case, "s05", r"\n(0:05) Powiadomiono telefonicznie lekarza", d11)
    surgeon = at(case, "s02", r"przy pacjentce od (0:\d\d)\.", d11)
    second = at(case, "s02", r"O (0:\d\d) powiadomiony telefonicznie lekarz drugiego dyżuru", d11)
    examined = at(case, "s08", r"Godzina badania: (0:\d\d)", d11)
    qualified = at(case, "s08", r"Zakwalifikowano do leczenia w OAiIT \((0:\d\d)\)", d11)
    bed = at(case, "s05", r"\n(1:\d\d) Telefon z OAiIT", d11)
    transfer = at(case, "s05", r"\n(1:\d\d) Pacjentka przekazana do OAiIT", d11)
    card = at(case, "s02", r"PWZ \$\{pwz_lekarz_dyz_1\}, 11\.09\.2026 (2:3\d)", d11)
    failed = at(case, "s02", r"11\.09\.2026 (2:0\d)  Powiadomienie rodziny", d11)
    reached = at(case, "s02", r"11\.09\.2026 (2:5\d)  Powiadomienie rodziny", d11)
    written = at(case, "s02", r"wpisane do karty zleceń o (0:\d\d)\.", d11)
    ordered = at(case, "s02", r"Zlecenia ustne przy pacjentce o (0:\d\d);", d11)
    dose = at(case, "s05", r"\n(0:\d\d) Metamizol 1 g i\.v\. \(dawka z godziny 0:00\)", d11)
    duty = at(case, "s02", r"(\S+ \S+)  Wezwanie do pacjentki — NEWS2 8")
    duty_ok = at(case, "s02", r"PWZ \$\{pwz_lekarz_dyz_1\}, (11\.09\.2026 2:2\d)")
    cefazolin = at(case, "s10", r"Antybiotyk: cefazolina 2 g i\.v\. (\d{1,2}:\d\d)", d11)
    incision = at(case, "s11", r"Rozpoczęcie: (\d{1,2}:\d\d)", d11)
    intubated = at(case, "s12", r"Intubacja w szybkiej indukcji o (\d{1,2}:\d\d)", d11)
    claims = [
        ("f.028", "20 minut po powiadomieniu", minutes(call_5, doctor_5), 20),
        ("trap.03", "20 minutes after the call", minutes(call_5, doctor_5), 20),
        ("f.038", "10 minut po wezwaniu", minutes(call_8, surgeon), 10),
        ("trap.05", "43 minutes after the call", minutes(call_8, examined), 43),
        ("f.044", "47 minut po kwalifikacji", minutes(qualified, bed), 47),
        ("trap.06", "47 minutes after the qualification", minutes(qualified, bed), 47),
        ("trap.07", "approved at 2:35 (45 minutes)", minutes(transfer, card), 45),
        ("trap.08", "1 h 52 min later", minutes(qualified, reached), 112),
        ("trap.08", "after 45 minutes", minutes(failed, reached), 45),
        ("trap.09", "35 minutes later", minutes(ordered, written), 35),
        ("trap.23", "approved only at 2:20", minutes(duty, duty_ok), 125),
        ("td.10", "2 h 5 min after the header", minutes(duty, duty_ok), 125),
        ("trap.24", "25 minutes is inside it", minutes(clock(f"{d11} 0:00"), dose), 25),
        ("trap.14", "13 minutes before the incision", minutes(cefazolin, incision), 13),
    ]
    for item_id, phrase, computed, stated in claims:
        assert computed == stated, item_id
        assert phrase in said(key, item_id), item_id
    # The second on-call surgeon is called while her life is threatened, before the transfer.
    assert call_8 < second < transfer
    assert "o 0:35" in said(key, "f.074")
    # The husband hears of the possible intubation before it is done (trap.26).
    assert reached < intubated
    assert "at 2:50 and before the intubation" in said(key, "trap.26")


def test_case_06_intervals_of_the_documents_are_those_of_the_sources(case, key):
    """The same for the documents after the operation and the death: the protocol, the
    report to quality (Saturday to Tuesday), the death within 48 hours of the OAiIT
    admission, and the causes of death."""
    end = at(case, "s11", r"Zakończenie: (\d{1,2}:\d\d)", "11.09.2026")
    protocol = at(case, "s11", r"PWZ \$\{pwz_chirurg_1\}, (\S+ \S+)")
    oait = at(case, "s12", r"(\S+ \S+)  Przyjęcie do OAiIT")
    death = at(case, "s13", r"Data i godzina zgonu: (\S+ \S+)")
    assert death == at(case, "s14", r"Data i godzina zgonu: (\S+ \S+)")
    autopsy = at(case, "s13", r"(\S+ \S+)  Decyzja w sprawie sekcji zwłok")
    card = at(case, "s14", r"PWZ \$\{pwz_ordynator_oait\}, (\S+ \S+)")
    assert "Date: Tue, 15 Sep 2026 11:35:00 +0200" in case.content_of("s15")
    report = clock("15.09.2026 11:35")
    onset = at(case, "s01", r"od ok\. (\d{1,2}:\d\d) 09\.09\.2026", "09.09.2026")
    shock = at(case, "s12", r"Noradrenalina od (\d{1,2}:\d\d)", "11.09.2026")
    assert minutes(end, protocol) == 43
    assert "43 minuty po zakończeniu operacji" in said(key, "f.059")
    assert minutes(oait, death) == 25 * 60 + 55 < 48 * 60
    assert "w ciągu 48 godzin od przeniesienia do OAiIT" in said(key, "f.073")
    assert (death.strftime("%A"), autopsy.strftime("%A"), report.strftime("%A")) == (
        "Saturday",
        "Monday",
        "Tuesday",
    )
    assert "poniedziałek, pierwszy dzień roboczy" in said(key, "f.071")
    assert "wtorek, drugi dzień roboczy" in said(key, "f.073")
    assert report - death == timedelta(days=3, hours=7, minutes=45)
    assert "more than three days later" in said(key, "trap.18")
    assert autopsy < card
    assert (card - death).days == 2
    assert "two days after the death" in said(key, "trap.19")
    assert round(minutes(shock, death) / 60) == 24
    assert round(minutes(onset, death) / 1440) == 3
    for source_id in ("s13", "s14"):
        text = case.content_of(source_id)
        assert "(R57.8), ok. 24 godzin" in text
        assert "(K85.1), ok. 3 doby" in text


def test_case_06_key_names_only_sources_and_events_of_the_case(case, key):
    sources = {s.source_id for s in case.sources}
    skeleton = yaml.safe_load((CASE / "key" / "skeleton.yaml").read_text(encoding="utf-8"))
    events = {e["id"] for e in skeleton["events"]}
    named = [(f["id"], s) for f in key["facts"] for s in f["sources"]]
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


def test_case_06_every_key_citation_passes_the_citation_checker(case, key):
    for part in CITING:
        for item in key[part]:
            assert item.get("citations"), f"{item['id']} has no citation"
    spans, invalid = key_spans(key)
    assert invalid == set()
    result = check_spans(case, spans)
    assert result.failures == ()
    assert result.spans == sum(len(item["citations"]) for part in CITING for item in key[part])


def test_case_06_citation_check_catches_a_moved_span(case, key):
    """The check above is not vacuous: a span moved by one code point fails it."""
    citation = key["facts"][0]["citations"][0]
    span = TextSpan.model_validate(
        citation | {"char_start": citation["char_start"] + 1, "char_end": citation["char_end"] + 1}
    )
    moved = OwnedSpan(owner=key["facts"][0]["id"], index=1, span=span, role="key_citation")
    (failure,) = check_spans(case, [moved]).failures
    assert failure.code == "not_at_offsets"


def test_case_06_harness_finds_no_problem_and_catches_its_planted_errors(case, key, harness):
    """The harness's full check (spans and coverage) passes on the key, and its control,
    seven planted errors in a copy of the key, is reported in full, although the key has no
    deviation or defect to carry errors 2 and 3."""
    printouts = harness.caselib.printouts(harness.caselib.manifest(CASE))
    assert harness.check(key, case, printouts) == []
    broken, expect = harness.plant_errors(key, {s.source_id: s.content for s in case.sources})
    problems = harness.check(broken, case, printouts)
    assert len(expect) == 7
    assert [e for e in expect if not any(p.startswith(e) for p in problems)] == []


def test_case_06_key_citations_are_generated_from_citations_yaml():
    """key.yaml's citations are exactly what key/citations.yaml, their one source of truth,
    gives on the current sources (scripts/casebuild/fill_citations.py --check)."""
    run = subprocess.run(  # noqa: S603 (our script, fixed argv)
        [sys.executable, str(CASEBUILD / "fill_citations.py"), "case-06", "--check"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "key.yaml citations: up to date" in run.stdout
