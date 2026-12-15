"""Package 1.3a: the grid parser ``grid-parser-v1`` (style sheet section 3).

The worked examples of the style sheet (fixture ``case-grids``, copied from the sheet) must
parse to exactly the results the sheet states; ``case-t01`` carries a planted missed round;
every observation maps to its cell. Smaller grids written here test one rule each.
"""

import random
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from hugin.case import CaseModel, load_case, source_stamps
from hugin.case.canary import fresh_markers, substitute_markers
from hugin.case.manifest import CaseInput, RecordSource
from hugin.case.text import sha256_text
from hugin.case.values import ID_PATTERN
from hugin.core.config import REPO_ROOT
from hugin.graph import from_graph, to_graph
from hugin.grid import (
    GridResult,
    MissedRound,
    NotCharted,
    NotMeasured,
    WithheldPart,
    observations_of,
    parse_case,
    parse_source,
)
from hugin.grid.cells import (
    MAX_CELLS,
    MAX_REPORT_ITEMS,
    GridText,
    is_blank,
    is_empty,
    lexicon,
    split_lines,
)
from hugin.grid.timegrid import due_rounds

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).parent / "fixtures" / "cases"
CET = timezone(timedelta(hours=1))


def at(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 3, day, hour, minute, tzinfo=CET)


@pytest.fixture(scope="module")
def grids() -> CaseInput:
    return load_case(FIXTURES / "case-grids")


@pytest.fixture(scope="module")
def parsed(grids) -> dict[str, GridResult]:
    return {result.source_id: result for result in parse_case(grids)}


def codes(result: GridResult) -> Counter[str]:
    return Counter(item.code for item in result.report)


def by_id(result: GridResult, observation_id: str):
    return next(o for o in result.observations if o.observation_id == observation_id)


def column_of(result: GridResult, head: str):
    return [o for o in result.observations if o.time.as_written == head]


def is_a_cell(text: str, start: int, end: int) -> bool:
    """``text[start:end]`` is exactly one cell: between ``|`` (or the line's edge) with only
    spaces around it, or one entry of a G2 day cell, between ``; `` and the cell's edge."""
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    line_end = len(text) if line_end < 0 else line_end
    before, after = text[line_start:start], text[end:line_end]
    left = before.rstrip(" ")
    right = after.lstrip(" ")
    cell_left = left == "" or left.endswith("|")
    cell_right = right == "" or right.startswith("|")
    entry_left = before.endswith("; ") and "|" in before
    entry_right = after.startswith("; ")
    return (cell_left or entry_left) and (cell_right or entry_right)


def source_of(
    text: str,
    doc_type: str = "doc.karta_obserwacji",
    medium: str = "electronic",
    source_id: str = "x1",
) -> RecordSource:
    return RecordSource(
        source_id=source_id,
        source_kind="record",
        doc_type=doc_type,
        content=text,
        content_sha256=sha256_text(text),
        text_normalisation="nfc-lf-v1",
        rendering="grid_wide_v1",
        origin_medium=medium,
    )


def parse(text: str, **kinds: str) -> GridResult:
    return parse_source(source_of(text, **kinds), "Europe/Warsaw")


SIGN = "piel. ${p1}"
EN_DASH = chr(0x2013)
NBSP = chr(0xA0)
COMBINING_DOT = chr(0x307)
# 15.03.2026 6:00 in Arabic-Indic digits: not a date of the grammar (review 3r M1).
ARABIC_HEAD = "".join(chr(0x0660 + int(c)) if c.isdigit() else c for c in "15.03.2026 6:00")


def g1(
    rows: list[tuple[str, list[str]]],
    heads: list[str],
    *,
    period: str | None = "15.03.2026 6:00 - 15.03.2026 23:59",
    frequency: str | None = "temp., odd. co 4 h od 15.03.2026 6:00",
    before: tuple[str, ...] = ("KARTA OBSERWACJI",),
) -> str:
    lines = list(before)
    if period is not None:
        lines.append(f"Okres karty: {period}")
    if frequency is not None:
        lines.append(f"Zlecona częstość pomiarów: {frequency}")
    lines += ["", " | ".join(["Data i godz.", *heads])]
    lines += [" | ".join([label, *cells]) for label, cells in rows]
    return "\n".join(lines) + "\n"


HEADS = ["15.03.2026 6:00", "15.03.2026 10:00", "15.03.2026 14:00", "15.03.2026 22:00"]


def ward(**cells: list[str]) -> list[tuple[str, list[str]]]:
    """A four-column ward chart; each keyword replaces one row (``temp``, ``odd``)."""
    rows = {
        "temp": ("temp. [*C]", ["37,4", "37,9", "37,3", "38,9"]),
        "odd": ("odd. [/min]", ["18", "20", "22", "28"]),
        "podpis": ("Podpis", [SIGN] * 4),
    }
    for name, values in cells.items():
        rows[name] = (rows[name][0], values)
    return list(rows.values())


# --- Every observation maps to its cell ---------------------------------------------------------


def test_every_observation_maps_to_its_cell(grids, parsed):
    case_t01 = load_case(FIXTURES / "case-t01")
    results = [(grids, r) for r in parsed.values()] + [(case_t01, r) for r in parse_case(case_t01)]
    assert sum(len(r.observations) for _, r in results) == 54 + 30 + 32 + 30 + 96 + 24
    for case, result in results:
        text = case.content_of(result.source_id)
        for observation in result.observations:
            cell = observation.cell
            assert text[cell.char_start : cell.char_end] == cell.quote
            assert is_a_cell(text, cell.char_start, cell.char_end), observation.observation_id
            assert cell.content_sha256 == sha256_text(text)
            # The time, the corrections and the current value are inside the source too.
            for span in [c.span for c in observation.corrections]:
                assert text[span.char_start : span.char_end] == span.quote
                assert cell.char_start <= span.char_start < span.char_end <= cell.char_end
            assert cell.quote.endswith(observation.value)
            assert observation.time.span is not None
            span = observation.time.span
            assert text[span.char_start : span.char_end] == observation.time.as_written


def test_the_cell_check_tells_a_cell_from_part_of_one():
    text = "a | bb ccc | d\nZ-1 | x; y | z"
    assert is_a_cell(text, 4, 10)  # "bb ccc"
    assert not is_a_cell(text, 4, 6)  # "bb"
    assert is_a_cell(text, 21, 22)  # "x", an entry
    assert is_a_cell(text, 24, 25)  # "y"


def test_ids_are_deterministic_and_unique(grids, parsed):
    again = {r.source_id: r for r in parse_case(grids)}
    assert again == parsed
    ids = [o.observation_id for r in parsed.values() for o in r.observations]
    assert len(ids) == len(set(ids))
    assert "g1.t1.r1.c1" in ids
    assert "g2.t1.r2.c5.e3" in ids


# --- G1: the worked example of 3.3.2 ------------------------------------------------------------


def test_g1_example_observations_and_report(parsed):
    g1r = parsed["g1"]
    assert g1r.convention == "G1"
    assert len(g1r.observations) == 9 * 6
    assert g1r.errors == ()
    assert codes(g1r) == Counter({"unknown_label": 1, "correction": 1, "entry_delay": 6})
    delays = [item.minutes for item in g1r.report if item.code == "entry_delay"]
    assert delays == [12, 8, 5, 530, 20, 10]
    unknown = next(item for item in g1r.report if item.code == "unknown_label")
    assert (unknown.line, unknown.column, unknown.parameter_id) == (14, 1, None)


def test_g1_example_authors_are_the_podpis_of_each_column(parsed):
    g1r = parsed["g1"]
    heads = sorted({o.time.as_written for o in g1r.observations}, key=lambda h: h)
    assert len(heads) == 6
    for observation in g1r.observations:
        assert observation.author is not None
        expected = (
            "${piel_1_inicjaly}" if observation.time.start < at(15, 18) else "${piel_2_inicjaly}"
        )
        assert observation.author.as_written == f"piel. {expected}"
        assert observation.author.role_id is None
        assert observation.author.person_ref is None


def test_g1_example_correction(parsed):
    cell = next(o for o in parsed["g1"].observations if o.corrections)
    assert (cell.parameter, cell.parameter_id, cell.unit) == ("temp.", "par.temp", "*C")
    assert cell.time.as_written == "15.03.2026 14:00"
    assert cell.value == "37,3"
    (correction,) = cell.corrections
    assert correction.value == "38,3"
    assert correction.reason is None
    assert correction.corrected_at is not None
    assert correction.corrected_at.as_written == "15.03.2026 14:20"
    assert correction.corrected_at.precision == "minute"
    assert correction.corrected_at.start == at(15, 14, 20)
    assert correction.corrected_by is not None
    assert correction.corrected_by.as_written == "piel. ${piel_1_inicjaly}"
    assert correction.span.quote.startswith("[zmieniono: 38,3 — ")
    assert correction.span.quote.endswith("]")
    item = next(item for item in parsed["g1"].report if item.code == "correction")
    assert item.fields == ("date", "person")


def test_g1_example_unknown_label_is_kept(parsed):
    mews = [o for o in parsed["g1"].observations if o.parameter == "MEWS"]
    assert len(mews) == 6
    assert all(o.parameter_id is None and o.unit is None for o in mews)
    assert [o.value for o in mews] == ["1", "2", "2", "5", "—", "6"]


def test_g1_example_blank_cells_are_observations(parsed):
    blanks = [o for o in parsed["g1"].observations if o.value == "—"]
    # odd. 10:00 and 14:00, temp. 1:00, CTK 1:00, MEWS 1:00, uwagi at three rounds.
    assert len(blanks) == 8
    assert all(o.cell.quote == "—" for o in blanks)


def test_g1_example_due_rounds(grids, parsed):
    g1r = parsed["g1"]
    assert [(s.parameter_ids, s.every_minutes, s.start, s.end) for s in g1r.specs] == [
        (("par.temp", "par.tetno", "par.ctk", "par.odd", "par.spo2"), 240, at(15, 6), at(15, 22)),
        (("par.temp",), 240, at(15, 22), at(16, 3, 30)),
        (("par.tetno", "par.ctk", "par.odd", "par.spo2"), 120, at(15, 22), at(16, 3, 30)),
    ]
    assert g1r.period is not None
    text = GridText("g1", grids.content_of("g1"), "0" * 64, ZoneInfo("Europe/Warsaw"))
    due = [[r.due for r in due_rounds(text, spec, g1r.period, 99) or []] for spec in g1r.specs]
    assert due == [
        [at(15, 6), at(15, 10), at(15, 14), at(15, 18)],
        [at(15, 22), at(16, 2)],
        [at(15, 22), at(16, 0), at(16, 2)],
    ]


def test_g1_example_missed_round_and_not_measured(parsed):
    g1r = parsed["g1"]
    missed = [g for g in g1r.gaps if isinstance(g, MissedRound)]
    assert len(missed) == 1
    (round_,) = missed
    assert (round_.subtype, round_.spec, round_.due) == ("no_column", 1, at(15, 18))
    assert (round_.window_start, round_.window_end) == (at(15, 18), at(15, 22))
    assert round_.parameter_ids == ("par.temp", "par.tetno", "par.ctk", "par.odd", "par.spo2")
    assert round_.before is not None
    assert round_.after is not None
    assert round_.before.time.as_written == "15.03.2026 14:00"
    assert round_.after.time.as_written == "15.03.2026 22:00"
    # The bounding columns name every observation in them, for a candidate deviation.
    assert set(round_.before.observation_ids) == {
        o.observation_id for o in column_of(g1r, "15.03.2026 14:00")
    }
    assert len(round_.after.observation_ids) == 9
    assert round_.empty_columns == ()
    not_measured = [(g.parameter_id, g.due) for g in g1r.gaps if isinstance(g, NotMeasured)]
    assert not_measured == [
        ("par.odd", at(15, 10)),
        ("par.odd", at(15, 14)),
        ("par.ctk", at(16, 0)),
    ]
    ctk = next(g for g in g1r.gaps if isinstance(g, NotMeasured) and g.parameter_id == "par.ctk")
    (cell,) = ctk.observation_ids
    assert by_id(g1r, cell).value == "—"
    assert by_id(g1r, cell).time.as_written == "16.03.2026 1:00"
    assert len(g1r.gaps) == 4  # temp. „—” at 1:00 is no gap: 22:00 meets spec 2's window


def test_g1_example_longest_interval(parsed):
    longest = {li.parameter_id: li.minutes for li in parsed["g1"].longest_intervals}
    assert longest["par.odd"] == 960
    assert longest == {
        "par.temp": 480,
        "par.tetno": 480,
        "par.ctk": 480,
        "par.odd": 960,
        "par.spo2": 480,
    }


def test_oaiit_example(parsed):
    oaiit = parsed["g1i"]
    assert oaiit.convention == "G1-OAiIT"
    assert len(oaiit.observations) == 30
    assert oaiit.report == ()
    assert oaiit.gaps == ()  # the 4:30 column is an extra measurement, not a gap
    wlew = [o for o in oaiit.observations if o.parameter_id == "par.wlew"]
    assert {o.parameter for o in wlew} == {"wlew: noradrenalina"}
    assert {o.unit for o in wlew} == {"mcg/kg/min"}


# --- G2: the worked example of 3.4.5 ------------------------------------------------------------


def row(result: GridResult, number: str):
    return [o for o in result.observations if o.parameter == number]


def test_g2_example_observations(parsed):
    g2 = parsed["g2"]
    assert g2.convention == "G2"
    assert len(g2.observations) == 32
    assert [len(row(g2, n)) for n in ("Z-07", "Z-08", "Z-09", "Z-12", "Z-13")] == [6, 8, 6, 6, 6]
    assert g2.errors == ()
    assert codes(g2) == Counter({"correction": 1})
    ids = Counter(o.parameter_id for o in g2.observations)
    assert ids == Counter(
        {
            "par.zlec_tresc": 5,
            "par.zlec_godziny": 5,
            "par.zlec_zlecono": 5,
            "par.zlec_odstawiono": 5,
            "par.zlec_wykonanie": 12,
        }
    )


def test_g2_example_z07(parsed):
    order, hours, ordered, stopped, first, second = row(parsed["g2"], "Z-07")
    assert order.value == "Ceftriakson 2 g i.v. 1 x dz."
    (correction,) = order.corrections
    assert correction.value == "Ceftriakson 1 g i.v. 1 x dz."
    assert correction.reason == "pomyłka w dawce"
    assert correction.corrected_at is not None
    assert correction.corrected_at.start == at(15, 8, 45)
    assert correction.corrected_by is not None
    assert correction.corrected_by.as_written == "lek. ${lekarz_1}"
    # The order's cells take the order time (open for review: 3.4.3).
    for cell in (order, hours, ordered, stopped):
        assert cell.time.as_written == "15.03.2026 8:40"
        assert cell.time.basis == "stated_in_text"
    assert order.author is not None
    assert order.author.as_written == "lek. ${lekarz_1}"
    assert stopped.value == "—"
    assert stopped.author is None
    assert (first.value, first.time.as_written, first.time.basis) == (
        "10:05 piel. ${piel_1_inicjaly}",
        "10:05",
        "derived",
    )
    assert first.time.start == at(15, 10, 5)
    assert first.author is not None
    assert first.author.as_written == "piel. ${piel_1_inicjaly}"
    assert (second.value, second.time.precision, second.author) == ("—", "day", None)


def test_g2_example_z08_entries_take_their_planned_hours(parsed):
    entries = [o for o in row(parsed["g2"], "Z-08") if o.parameter_id == "par.zlec_wykonanie"]
    six, fourteen, twenty_two, next_day = entries
    assert (six.value, six.time.as_written, six.time.start) == ("—", "6:00", at(15, 6))
    assert six.time.basis == "derived"
    assert fourteen.time.start == at(15, 14, 5)
    assert (twenty_two.value, twenty_two.time.start) == ("—", at(15, 22))
    assert next_day.time.precision == "day"


def test_g2_example_checks(parsed):
    g2 = parsed["g2"]
    order_row = {o.observation_id: o.parameter for o in g2.observations}
    checks = [
        (c.kind, order_row[c.order_id], c.due, c.minutes, c.observation_ids)
        for c in g2.order_checks
    ]
    z08_22 = next(o for o in row(g2, "Z-08") if o.time.start == at(15, 22))
    z13 = [o.observation_id for o in row(g2, "Z-13") if o.parameter_id == "par.zlec_wykonanie"]
    z12 = next(o for o in row(g2, "Z-12") if o.parameter_id == "par.zlec_zlecono")
    assert checks == [
        ("not_executed", "Z-08", at(15, 22), None, (z08_22.observation_id,)),
        ("verbal_order", "Z-12", None, 150, (z12.observation_id,)),
        ("not_executed", "Z-13", at(16, 1, 35), None, tuple(z13)),
    ]


# --- G3: the worked example of 3.5.2 ------------------------------------------------------------


def test_g3_example(grids, parsed):
    g3 = parsed["g3"]
    assert g3.convention == "G3"
    assert len(g3.observations) == 30
    assert codes(g3) == Counter({"correction": 1})
    assert g3.report[0].fields == ("reason", "date", "person")
    assert g3.period is not None
    (spec,) = g3.specs
    text = GridText("g3", grids.content_of("g3"), "0" * 64, ZoneInfo("Europe/Warsaw"))
    rounds = due_rounds(text, spec, g3.period, 99) or []
    assert [r.due for r in rounds] == [at(day, hour) for day in (13, 14, 15) for hour in (5, 17)]
    (gap,) = g3.gaps
    assert isinstance(gap, NotMeasured)
    assert (gap.parameter_id, gap.due) == ("par.tetno", at(14, 17))
    (cell,) = gap.observation_ids
    assert by_id(g3, cell).value == "—"


def test_g3_example_times_and_correction(parsed):
    g3 = parsed["g3"]
    evening = next(o for o in g3.observations if o.corrections)
    assert evening.time.as_written == "15.03.2026 wieczór"
    assert evening.time.precision == "part_of_day"
    assert (evening.time.start, evening.time.end) == (
        at(15, 17),
        at(15, 22, 59) + timedelta(seconds=59),
    )
    assert evening.value == "38,4"
    (correction,) = evening.corrections
    assert correction.value == "39,4"
    assert correction.reason == "pomyłka, wpis w niewłaściwej rubryce"
    assert correction.corrected_at is not None
    assert correction.corrected_at.precision == "day"
    stool = [o.value for o in g3.observations if o.parameter == "stolec"]
    assert stool == ["0", "+", "0", "0", "—", "0"]


# --- G4: the worked example of 3.6.2 ------------------------------------------------------------


def test_g4_example(parsed):
    g4 = parsed["g4"]
    assert g4.convention == "G4"
    assert len(g4.observations) == 96
    assert all(o.author is None for o in g4.observations)
    assert codes(g4) == Counter({"correction": 1})
    assert g4.report[0].fields == ()
    fentanyl = next(o for o in g4.observations if o.corrections)
    assert (fentanyl.parameter, fentanyl.parameter_id, fentanyl.unit) == (
        "lek: fentanyl",
        "par.lek",
        "mg",
    )
    assert (fentanyl.value, fentanyl.corrections[0].value) == ("0,15", "0,1")
    correction = fentanyl.corrections[0]
    assert (correction.reason, correction.corrected_at, correction.corrected_by) == (None,) * 3
    classes = {
        o.parameter: o.parameter_id
        for o in g4.observations
        if o.parameter_id in ("par.lek", "par.wlew", "par.plyn")
    }
    assert classes == {
        "lek: propofol": "par.lek",
        "lek: fentanyl": "par.lek",
        "lek: rokuronium": "par.lek",
        "lek: cefazolina": "par.lek",
        "wlew: propofol": "par.wlew",
        "płyn: PWE": "par.plyn",
    }
    longest = {li.parameter_id: li.minutes for li in g4.longest_intervals}
    assert longest == dict.fromkeys(
        ("par.ctk", "par.tetno", "par.spo2", "par.etco2", "par.fio2"), 15
    )
    assert g4.gaps == ()
    # The text lines above the table are one segment, the lines below it another.
    above, below = g4.text_segments
    assert above.quote.startswith("KARTA PRZEBIEGU ZNIECZULENIA")
    assert above.quote.endswith("\nPRZEBIEG")
    assert below.quote.endswith("Podpis: lek. ${anestezjolog_1}")


# --- case-t01: the planted missed round ---------------------------------------------------------


def test_case_t01_planted_missed_round_is_found():
    case = load_case(FIXTURES / "case-t01")
    (result,) = parse_case(case)
    assert result.errors == ()
    assert codes(result) == Counter({"correction": 2})
    (missed,) = [g for g in result.gaps if isinstance(g, MissedRound)]
    assert (missed.subtype, missed.due) == ("no_column", at(15, 18))
    assert missed.before is not None
    assert missed.after is not None
    assert missed.before.time.as_written == "15.03.2026 14:00"
    assert missed.after.time.as_written == "15.03.2026 22:00"
    temp = next(o for o in result.observations if o.corrections)
    assert [c.value for c in temp.corrections] == ["38,2", "37,8"]
    assert temp.value == "37,2"


# --- Canary markers in place of the placeholders -----------------------------------------------


def test_results_hold_after_canary_substitution(grids, parsed):
    marked = substitute_markers(grids, fresh_markers(grids))
    for result in parse_case(marked):
        before = parsed[result.source_id]
        assert codes(result) == codes(before)
        assert len(result.observations) == len(before.observations)
        assert [type(g).__name__ for g in result.gaps] == [type(g).__name__ for g in before.gaps]
        assert [c.kind for c in result.order_checks] == [c.kind for c in before.order_checks]
        assert computed_ids(result) == computed_ids(before)
        assert result.entry_delays == before.entry_delays
        assert [(o.observation_id, o.parameter_id) for o in result.observations] == [
            (o.observation_id, o.parameter_id) for o in before.observations
        ]
        signed = [o.author.as_written for o in result.observations if o.author]
        assert all(re.search(r"HM-CANARY-", name) for name in signed)


# --- The report holds codes and positions, never source text ----------------------------------


def test_the_report_carries_no_source_text(parsed):
    for result in parsed.values():
        for item in result.report:
            for value in item.model_dump().values():
                assert (
                    value is None
                    or isinstance(value, int | tuple)
                    or re.fullmatch(r"[a-z_]+|par\.[a-z0-9_]+", value)
                )


# --- The parsed observations are a case model, through the graph mapping -----------------------


def test_parsed_observations_round_trip_through_the_mapping(grids, parsed):
    model = CaseModel(
        schema_version=1,
        case_id="case-grids",
        sources=source_stamps(grids),
        observations=observations_of(list(parsed.values())),
    )
    assert from_graph(to_graph(model)) == model
    assert from_graph(to_graph(model)).model_dump_json() == model.model_dump_json()


# --- One rule at a time -------------------------------------------------------------------------


def test_a_paper_column_left_empty_is_a_missed_round_and_unsigned():
    rows = ward(temp=["37,4", "37,9", "—", "38,9"], odd=["18", "20", "—", "28"])
    rows[2] = ("Podpis", [SIGN, SIGN, "—", SIGN])
    text = g1(rows, HEADS, before=("KARTA OBSERWACJI", "[Transkrypcja karty papierowej]"))
    result = parse(text, medium="paper")
    assert codes(result) == Counter({"unsigned": 1})
    missed = [g for g in result.gaps if isinstance(g, MissedRound)]
    assert [(g.subtype, g.due) for g in missed] == [
        ("empty_column", at(15, 14)),
        ("no_column", at(15, 18)),
    ]
    assert [c.time.as_written for c in missed[0].empty_columns] == ["15.03.2026 14:00"]
    assert by_id(result, "x1.t1.r3.c3").author is None


def test_a_hyphen_is_a_value_with_a_notice_and_counts_as_measured():
    result = parse(g1(ward(odd=["18", "-", EN_DASH, "28"]), HEADS))
    assert [item.code for item in result.report] == ["value_shape", "value_shape"]
    assert [g.kind for g in result.gaps] == ["missed_round"]  # no not_measured for odd.


def test_empty_cell_and_short_row_give_nothing():
    rows = ward()
    text = g1(rows, HEADS).replace("| 37,9 |", "|  |").replace("| 22 | 28", "| 22")
    result = parse(text)
    assert [item.code for item in result.errors] == ["cell_count", "empty_cell"]
    assert len(result.observations) == 3 * 4 - 1 - 4


def test_frequency_overlap_computes_no_gaps():
    frequency = "temp. co 4 h od 15.03.2026 6:00; temp., odd. co 2 h od 15.03.2026 14:00"
    result = parse(g1(ward(), HEADS, frequency=frequency))
    assert [(i.code, i.parameter_id) for i in result.errors] == [("frequency_overlap", "par.temp")]
    assert result.gaps == ()


def test_alias_label_and_not_charted():
    rows = [("oddech [/min]", ["18", "20", "22", "28"]), ("Podpis", [SIGN] * 4)]
    result = parse(g1(rows, HEADS, frequency="odd., tętno co 4 h od 15.03.2026 6:00"))
    assert {o.parameter_id for o in result.observations} == {"par.odd", "par.podpis"}
    charted = [g for g in result.gaps if isinstance(g, NotCharted)]
    assert [(g.parameter_id, g.spec) for g in charted] == [("par.tetno", 1)]
    assert [g.kind for g in result.gaps] == ["not_charted", "missed_round"]


def test_frequency_labels_must_be_measurements():
    result = parse(g1(ward(), HEADS, frequency="temp., uwagi, MEWS co 4 h od 15.03.2026 6:00"))
    assert [(i.code, i.parameter_id) for i in result.report] == [
        ("frequency_label", "par.uwagi"),
        ("frequency_label", None),
    ]
    assert result.specs[0].parameter_ids == ("par.temp",)


def test_time_order_and_column_head_void_their_table():
    heads = ["15.03.2026 10:00", "15.03.2026 6:00", "15.03.2026 14:00", "15.03.2026 22:00"]
    result = parse(g1(ward(), heads))
    assert [i.code for i in result.errors] == ["time_order"]
    assert result.observations == ()
    result = parse(g1(ward(), ["15.03.2026 6:00", "15.03.2026 24:00", *HEADS[2:]]))
    assert [i.code for i in result.errors] == ["column_head"]
    # A header under another convention's label is a table and breaks this convention's
    # grammar; a header under no label is text (user, 2026-11-12, P4; tested below).
    result = parse(g1(ward(), HEADS).replace("Data i godz.", "Nr"))
    assert [i.code for i in result.errors] == ["column_head"]


def test_key_lines_once_and_before_the_first_table():
    text = g1(ward(), HEADS) + "Okres karty: 15.03.2026 6:00 - 15.03.2026 23:59\n"
    assert [i.code for i in parse(text).errors] == ["key_line"]
    missing = parse(g1(ward(), HEADS, period=None))
    assert [i.code for i in missing.errors] == ["key_line", "key_line"]  # no period; no specs
    assert missing.gaps == ()
    assert len(missing.observations) == 12


def test_another_doc_type_is_read_by_no_convention():
    result = parse(g1(ward(), HEADS), doc_type="doc.historia_choroby")
    assert (result.convention, [i.code for i in result.report]) == (None, ["convention"])
    assert result.observations == ()


def test_notices_of_labels_units_signatures_and_brackets():
    rows = [
        ("temp. [K]", ["37,4", "37,9", "[nieczytelne]", "38,9"]),
        ("odd. [/min]", ["18", "20 [?]", "22", "28"]),
        ("odd. [/min]", ["18", "20", "22", "28"]),
        ("Podpis", [SIGN, "A.K.", SIGN, "[parafa]"]),
    ]
    result = parse(g1(rows, HEADS))
    assert sorted(i.code for i in result.report) == [
        "bracket",
        "duplicate_label",
        "illegible",
        "signature",
        "unit",
    ]


def test_a_broken_correction_stays_in_the_value():
    rows = ward(temp=["37,4", "[skreślono: 38,2 — data: 31.02.2026] 37,9", "37,3", "38,9"])
    result = parse(g1(rows, HEADS))
    assert [i.code for i in result.report] == ["bracket"]
    cell = by_id(result, "x1.t1.r1.c2")
    assert cell.corrections == ()
    assert cell.value.startswith("[skreślono: ")


def test_tables_after_a_page_split_must_have_the_same_rows():
    first = g1([(label, cells[:2]) for label, cells in ward()], HEADS[:2])
    second = " | ".join(["Data i godz.", *HEADS[2:]]) + "\n"
    second += "temp. [*C] | 37,3 | 38,9\nPodpis | " + SIGN + " | " + SIGN + "\n"
    result = parse(first + "Strona 2 z 2\n" + second)
    assert [i.code for i in result.report] == ["rows_differ"]
    assert len(result.observations) == 3 * 2 + 2 * 2


def test_a_clock_change_is_reported():
    heads = ["29.03.2026 1:00", "29.03.2026 2:30", "29.03.2026 3:00", "29.03.2026 6:00"]
    result = parse(g1(ward(), heads, period="29.03.2026 0:00 - 29.03.2026 23:59", frequency=None))
    assert [i.code for i in result.errors] == ["clock_change"]


def test_medium_tab_and_long_lines():
    result = parse(g1(ward(), HEADS), medium="paper")
    assert [i.code for i in result.report] == ["origin_medium"]
    result = parse(g1(ward(), HEADS).replace("KARTA OBSERWACJI", "KARTA\tOBSERWACJI"))
    assert [i.code for i in result.report] == ["tab"]
    result = parse(g1(ward(), HEADS) + "x" * 9000 + "\n")
    assert [i.code for i in result.report] == ["too_long"]


def test_entry_delay_may_be_negative():
    rows = ward()
    rows.insert(2, ("Wpisano", ["15.03.2026 5:50", "—", "15.03.2026 14:00", "16.03.2026 0:10"]))
    delays = [i.minutes for i in parse(g1(rows, HEADS)).report if i.code == "entry_delay"]
    assert delays == [-10, 0, 130]


def test_text_lines_are_segments():
    result = parse(g1(ward(), HEADS))
    assert [s.quote for s in result.text_segments] == ["KARTA OBSERWACJI"]
    lines = split_lines("a\nb")
    assert [(line.number, line.start, line.text) for line in lines] == [(1, 0, "a"), (2, 2, "b")]


# --- G2 rules ---------------------------------------------------------------------------------

G2_HEAD = "Nr | Zlecenie | Godz. podania | Zlecono | Odstawiono | 15.03.2026 | 16.03.2026"
DOC = "lek. ${l1}"


def g2(*rows: str, period: str = "15.03.2026 8:00 - 16.03.2026 23:59") -> str:
    return "\n".join(["KARTA ZLECEŃ LEKARSKICH", f"Okres karty: {period}", G2_HEAD, *rows]) + "\n"


def g2_parse(text: str) -> GridResult:
    return parse(text, doc_type="doc.karta_zlecen_lekarskich")


def kinds(result: GridResult) -> list[str]:
    return [check.kind for check in result.order_checks]


def test_g2_header_and_order_time_errors():
    bad_header = g2_parse(g2().replace("Godz. podania", "Godziny"))
    assert [i.code for i in bad_header.errors] == ["order_columns"]
    no_time = g2_parse(g2(f"Z-1 | Lek | 10:00 | {DOC} | — | — | —"))
    assert [i.code for i in no_time.errors] == ["order_time"]
    assert no_time.observations == ()


def test_g2_entry_count_unsigned_and_without_time():
    result = g2_parse(
        g2(
            f"Z-1 | Lek | 8:00, 20:00 | 15.03.2026 7:50 {DOC} | — | 9:00 {SIGN} | 8:05; {SIGN}",
            f"Z-2 | Lek | doraźnie | 15.03.2026 7:50 {DOC} | — | 14:00 | —",
        )
    )
    assert [i.code for i in result.report] == ["entry_count"]
    assert kinds(result) == ["unsigned", "execution_without_time", "unsigned"]


def test_g2_once_twice_and_not_given():
    result = g2_parse(
        g2(
            f"Z-1 | Lek | jednorazowo | 15.03.2026 9:00 {DOC} | — | 9:10 {SIGN}; 9:20 {SIGN} | —",
            f"Z-2 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | nie podano (na bloku) {SIGN} | —",
        )
    )
    assert kinds(result) == ["executed_more_than_once", "recorded_not_given", "not_executed"]
    not_given = result.order_checks[1]
    assert not_given.reason is not None
    assert not_given.reason.quote == "na bloku"


def test_g2_stopped_order_and_outside_window():
    result = g2_parse(
        g2(
            f"Z-1 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | 15.03.2026 12:00 {DOC} | — "
            f"| 10:00 {SIGN}",
            f"Z-2 | Lek | doraźnie | 15.03.2026 9:00 {DOC} | — | 8:30 {SIGN} | —",
        )
    )
    assert kinds(result) == ["not_executed", "executed_outside_window", "executed_outside_window"]
    stopped = next(o for o in result.observations if o.parameter_id == "par.zlec_odstawiono")
    assert stopped.time.as_written == "15.03.2026 12:00"
    assert stopped.author is not None


def test_g2_verbal_order_unsigned():
    result = g2_parse(g2("Z-1 | Lek | — | 16.03.2026 1:35 ustnie | — | — | —"))
    assert kinds(result) == ["verbal_order", "verbal_unsigned"]
    assert result.order_checks[0].minutes is None


# --- Fixes after review 3r --------------------------------------------------------------------


def two_columns(heads: list[str], *, period: str, frequency: str) -> GridResult:
    rows = [("temp. [*C]", ["37,0"] * len(heads)), ("Podpis", [SIGN] * len(heads))]
    return parse(g1(rows, heads, period=period, frequency=frequency))


def test_b1_a_period_ending_on_a_due_time_owes_no_round_there():
    # One chart whose period ends at 12:00, a due time of co 2 h: 12:00 is not due here.
    result = two_columns(
        ["15.03.2026 6:00", "15.03.2026 8:00", "15.03.2026 10:00"],
        period="15.03.2026 6:00 - 15.03.2026 12:00",
        frequency="temp. co 2 h od 15.03.2026 6:00",
    )
    assert result.gaps == ()
    assert result.specs[0].end == at(15, 12)


def test_b1_a_split_grid_gives_no_round_at_the_seam():
    # 3.2.11: part 1 ends where part 2 starts, at a due time of the spec; the 10:00 round is
    # due in part 2 only, where its column is.
    part_one = two_columns(
        ["15.03.2026 6:00", "15.03.2026 8:00"],
        period="15.03.2026 6:00 - 15.03.2026 10:00",
        frequency="temp. co 2 h od 15.03.2026 6:00",
    )
    part_two = two_columns(
        ["15.03.2026 10:00", "15.03.2026 12:00"],
        period="15.03.2026 10:00 - 15.03.2026 14:00",
        frequency="temp. co 2 h od 15.03.2026 10:00",
    )
    assert (part_one.gaps, part_two.gaps) == ((), ())
    # A round missing inside a part is still found.
    gap = two_columns(
        ["15.03.2026 6:00"],
        period="15.03.2026 6:00 - 15.03.2026 10:00",
        frequency="temp. co 2 h od 15.03.2026 6:00",
    )
    assert [(g.kind, g.due) for g in gap.gaps] == [("missed_round", at(15, 8))]


def test_b1_g2_a_dose_at_the_period_end_is_not_due():
    result = g2_parse(
        g2(
            f"Z-1 | Lek | 23:59 | 15.03.2026 9:00 {DOC} | — | — | —",
            period="15.03.2026 8:00 - 16.03.2026 23:59",
        )
    )
    assert [(c.kind, c.due) for c in result.order_checks] == [("not_executed", at(15, 23, 59))]


def test_b2_hostile_frequencies_return_quickly():
    rows = [("temp. [*C]", ["37,0"]), ("Podpis", [SIGN])]
    started = time.monotonic()
    # A spec from 1900: the rounds before the period are skipped by arithmetic.
    early = parse(g1(rows, ["15.03.2026 6:00"], frequency="temp. co 1 min od 01.01.1900 0:00"))
    assert early.errors == ()
    assert len(early.gaps) == 18 * 60 - 1 - 1  # every minute but 6:00 and 23:59's end
    # A period of two centuries, every minute: refused before any round is made.
    huge = parse(
        g1(
            rows,
            ["15.03.2026 6:00"],
            period="01.01.1900 0:00 - 31.12.2100 23:59",
            frequency="temp. co 1 min od 01.01.1900 0:00",
        )
    )
    assert [i.code for i in huge.errors] == ["too_long"]
    assert (huge.gaps, huge.gaps_withheld) == ((), True)
    # Years outside 1900-2100 are not dates (no overflow at the limits of datetime).
    far = parse(g1(rows, ["15.03.2026 6:00"], frequency="temp. co 1 min od 01.01.0001 0:00"))
    assert [i.code for i in far.errors] == ["key_line"]
    assert time.monotonic() - started < 5


def test_b2_many_columns_and_rounds_stay_near_linear():
    start = at(15, 6)
    heads = [
        f"{t.day:02}.{t.month:02}.{t.year} {t.hour}:{t.minute:02}"
        for t in (start + timedelta(minutes=2 * i) for i in range(5000))
    ]
    tables = [
        "\n".join(
            [
                " | ".join(["Data i godz.", *heads[k : k + 400]]),
                " | ".join(["temp. [*C]", *["37"] * len(heads[k : k + 400])]),
            ]
        )
        for k in range(0, 5000, 400)
    ]
    text = (
        "KARTA OBSERWACJI\nOkres karty: 15.03.2026 6:00 - 21.03.2026 6:00\n"
        "Zlecona częstość pomiarów: temp. co 1 min od 15.03.2026 6:00\n\n"
        + "\nStrona\n".join(tables)
        + "\n"
    )
    started = time.monotonic()
    result = parse(text)
    assert time.monotonic() - started < 10  # 82 s before the fix
    assert result.errors == ()
    assert len(result.observations) == 5000
    # The period holds 8 640 minutes; every other one has no column.
    assert len(result.gaps) == 8640 // 2
    assert {g.kind for g in result.gaps} == {"missed_round"}


def test_b2_cells_and_report_are_capped():
    started = time.monotonic()
    rows = "".join(f"temp. [*C] | {i % 50}\n" for i in range(MAX_CELLS + 10))
    big = parse(
        "Data i godz. | 15.03.2026 6:00\n" + rows, doc_type="doc.karta_przebiegu_znieczulenia"
    )
    assert [i.code for i in big.errors] == ["too_long"]
    assert big.observations == ()
    junk = parse("".join(f"Data i godz. | 15.03.2026 6:00\ntemp. | {i}\n\n" for i in range(3000)))
    assert len(junk.report) == MAX_REPORT_ITEMS + 1
    assert junk.report[-1].code == "too_long"
    assert junk.gaps_withheld
    assert time.monotonic() - started < 10


def test_s1_g3_parts_before_the_period_are_not_due():
    text = "\n".join(
        [
            "KARTA GORĄCZKOWA",
            "[Transkrypcja karty papierowej]",
            "Okres karty: 14.03.2026 12:00 - 15.03.2026 12:00",
            "Zlecona częstość pomiarów: temp. rano i wieczorem od 12.03.2026",
            "Data i pora | 14.03.2026 wieczór | 15.03.2026 rano",
            "temp. [*C] | 37,0 | 36,8",
            f"Podpis | {SIGN} | {SIGN}",
        ]
    )
    result = parse(text + "\n", doc_type="doc.karta_goraczkowa", medium="paper")
    assert result.report == ()
    assert result.gaps == ()


@pytest.mark.parametrize(
    "change",
    [
        # Dates at the limits of datetime (OverflowError before the fix).
        ("15.03.2026 6:00 - 15.03.2026 23:59", "31.12.9999 0:00 - 31.12.9999 23:59"),
        ("Data i godz. | 15.03.2026 6:00", "Data i godz. | 01.01.0001 0:00"),
        # An empty unit bracket (ValidationError before the fix).
        ("temp. [*C]", "temp. []"),
        ("temp. [*C]", "lek: cefazolina []"),
    ],
)
def test_s2_the_reviewers_inputs_are_reported_not_raised(change):
    result = parse(g1(ward(), HEADS).replace(*change))
    assert result.report  # each is reported by a code
    assert "unparsed" not in {i.code for i in result.report}


def test_s2_a_long_planned_hours_cell_is_too_long():
    hours = "6:00, 14:00, 22:00 " + "x" * 300
    result = g2_parse(g2(f"Z-1 | Lek | {hours} | 15.03.2026 9:00 {DOC} | — | — | —"))
    assert [(i.code, i.parameter_id) for i in result.errors] == [("too_long", "par.zlec_godziny")]


def test_s2_mutated_examples_never_raise(grids):
    # The reviewer's fuzzer, kept small: mutations of the worked examples with the grammar's
    # own tokens, a fixed seed. parse_source must return a result for every one.
    rng = random.Random(3)  # noqa: S311 (a fuzzer's fixed seed, not a secret)
    tokens = ["|", " | ", "—", " — ", "[", "]", "[skreślono: ", "[zmieniono: ", "; "]
    tokens += ["powód: ", "data: ", "osoba: ", "0", "9", "\n", "  ", "Z-1", "co 1 min od "]
    tokens += ["rano", "wieczór", "99:99", "31.02.2026", "29.03.2026 2:30", "${x}", "😀", "\t"]
    tokens += ["9" * 300, "x" * 3000, "nie podano (", "ustnie, wpisano ", "lek: ", "Okres karty: "]
    tokens += ["31.12.9999 23:59", "01.01.0001 0:00", "temp. []", ARABIC_HEAD]
    sources = list(grids.sources)
    for _ in range(300):
        source = rng.choice(sources)
        text = source.content or ""
        for _ in range(rng.randint(1, 4)):
            i = rng.randrange(len(text))
            text = text[:i] + rng.choice(tokens) + text[i + rng.randint(0, 5) :]
        text = unicodedata.normalize("NFC", text)
        result = parse(text, doc_type=source.doc_type, source_id=source.source_id)
        for observation in result.observations:
            cell = observation.cell
            assert text[cell.char_start : cell.char_end] == cell.quote
            assert cell.quote == cell.quote.strip(" ")
        assert "unparsed" not in {i.code for i in result.report}


def test_s3_a_voided_table_row_or_cell_withholds_the_gaps():
    second = "\n".join(
        [
            "Data i godz. | 15.03.2026 14:00 | zła głowa",
            "temp. [*C] | 37,3 | 38,9",
            f"Podpis | {SIGN} | {SIGN}",
        ]
    )
    first = g1([(label, cells[:2]) for label, cells in ward()], HEADS[:2])
    voided_table = parse(first + "Strona 2 z 2\n" + second + "\n")
    assert [i.code for i in voided_table.errors] == ["column_head"]
    assert (voided_table.gaps, voided_table.longest_intervals) == ((), ())
    assert voided_table.gaps_withheld
    short_row = parse(g1(ward(), HEADS).replace("| 37,3 | 38,9", "| 37,3"))
    assert [i.code for i in short_row.errors] == ["cell_count"]
    assert (short_row.gaps, short_row.gaps_withheld) == ((), True)
    empty = parse(g1(ward(), HEADS).replace("| 37,9 |", "|  |"))
    assert [i.code for i in empty.errors] == ["empty_cell"]
    assert empty.gaps_withheld
    # Without errors the same grid has its gaps.
    assert parse(g1(ward(), HEADS)).gaps_withheld is False


def test_s3_g2_a_voided_day_cell_withholds_that_orders_dose_checks():
    long_entry = "x" * 300
    result = g2_parse(g2(f"Z-1 | Lek | jednorazowo | 15.03.2026 9:00 {DOC} | — | {long_entry} | —"))
    assert [i.code for i in result.errors] == ["too_long"]
    assert kinds(result) == []  # no false not_executed


def test_s4_g2_entries_are_stripped():
    cell = "— ; 14:05 piel. ${piel_1_inicjaly} ;  —"
    result = g2_parse(
        g2(f"Z-1 | Lek | 6:00, 14:00, 22:00 | 15.03.2026 5:00 {DOC} | — | {cell} | —")
    )
    assert result.report == ()
    entries = [o for o in result.observations if o.parameter_id == "par.zlec_wykonanie"][:3]
    assert [o.value for o in entries] == ["—", "14:05 piel. ${piel_1_inicjaly}", "—"]
    assert all(o.cell.quote == o.value for o in entries)
    # 22:00 on 15.03 and the three doses of 16.03; 6:00 on 15.03 is before the period.
    assert [c.due for c in result.order_checks] == [
        at(15, 22),
        at(16, 6),
        at(16, 14),
        at(16, 22),
    ]


def test_m1_digits_are_ascii_only():
    result = parse(g1(ward(), [ARABIC_HEAD, *HEADS[1:]]))
    assert [i.code for i in result.errors] == ["column_head"]


@pytest.mark.parametrize(
    ("cell", "codes_found"),
    [
        ("[skreślono: 38,2]", ["no_value"]),  # M2: no current value
        ("[skreślono: 38,2]  37,2", ["bracket"]),  # M3: two spaces
        ("[skreślono: 38,2 —] 37,2", ["bracket"]),  # M4: a dangling separator
        ("[skreślono: 38,2] —", ["correction"]),  # struck, nothing put in its place
    ],
)
def test_m2_m4_correction_edges(cell, codes_found):
    rows = ward(temp=["37,4", cell, "37,3", "38,9"])
    result = parse(g1(rows, HEADS))
    assert [i.code for i in result.report] == codes_found


def test_m5_a_64_character_source_id_is_read():
    long_id = "s" + "0" * 63
    result = parse(g1(ward(), HEADS), source_id=long_id)
    assert result.errors == ()
    ids = [o.observation_id for o in result.observations]
    assert len(ids) == len(set(ids)) == 12
    assert all(len(i) <= 64 and i.startswith("s" + "0" * 20 + ".") for i in ids)


def test_n3_a_missed_round_names_only_charted_parameters():
    result = parse(g1(ward(), HEADS, frequency="temp., tętno co 4 h od 15.03.2026 6:00"))
    missed = [g for g in result.gaps if isinstance(g, MissedRound)]
    assert [g.parameter_ids for g in missed] == [("par.temp",)]
    assert [g.kind for g in result.gaps] == ["not_charted", "missed_round"]


def test_n4_spans_hold_without_padding_and_with_wide_characters():
    text = "\n".join(
        [
            "KARTA OBSERWACJI 😀",
            "Data i godz.|15.03.2026 6:00|15.03.2026 10:00",
            f"uwagi|q{COMBINING_DOT} 😀|bez{NBSP}zmian",
            f"Podpis|{SIGN}|{SIGN}",
        ]
    )
    result = parse(text + "\n")
    assert [o.cell.quote for o in result.observations] == [
        f"q{COMBINING_DOT} 😀",
        f"bez{NBSP}zmian",
        SIGN,
        SIGN,
    ]
    for observation in result.observations:
        cell = observation.cell
        assert text[cell.char_start : cell.char_end] == cell.quote


# --- Withheld parts (user, 2026-10-27): no part that gives nothing vanishes unmarked --------


@pytest.mark.parametrize(
    "kinds_of_grid",
    [
        {"period": None},  # no Okres karty: the frequency line cannot be read
        {"period": "15.03.2026 6:00 - 15.03.2026 6:00"},  # a period that ends where it starts
        # One spec of two does not parse: its rounds would go unchecked.
        {"frequency": "temp. co cztery h od 15.03.2026 6:00; odd. co 4 h od 15.03.2026 6:00"},
        {"frequency": "temp., odd. co 4 h od 15.03.2026 23:59"},  # od at the period's end
        {"frequency": "temp., odd. co 4 h od 16.03.2026 6:00"},  # od after it
        {"frequency": "MEWS co 4 h od 15.03.2026 6:00"},  # every label refused: frequency_label
        {"frequency": "temp. rano i wieczorem od 15.03.2026"},  # a G3 spec in G1
    ],
)
def test_a_frequency_that_cannot_be_used_withholds_the_gaps(kinds_of_grid):
    assert parse(g1(ward(), HEADS)).gaps  # the same grid, read whole, misses 18:00
    result = parse(g1(ward(), HEADS, **kinds_of_grid))
    assert {i.code for i in result.errors} <= {"key_line"}
    assert (result.gaps, result.gaps_withheld) == ((), True)
    # The longest intervals do not rest on the frequency, so they stay.
    assert {li.parameter_id for li in result.longest_intervals} == {"par.temp", "par.odd"}


def test_a_frequency_line_out_of_place_withholds_the_gaps():
    frequency = "Zlecona częstość pomiarów: temp., odd. co 4 h od 15.03.2026 6:00\n"
    repeated = parse(g1(ward(), HEADS).replace(frequency, frequency * 2))
    after_table = parse(g1(ward(), HEADS, frequency=None) + frequency)
    g3 = parse(
        "KARTA GORĄCZKOWA\n[Transkrypcja karty papierowej]\n"
        "Okres karty: 14.03.2026 6:00 - 15.03.2026 23:59\n"
        "Zlecona częstość pomiarów: temp. co 4 h od 14.03.2026 6:00\n"
        f"Data i pora | 14.03.2026 rano\ntemp. [*C] | 37,0\nPodpis | {SIGN}\n",
        doc_type="doc.karta_goraczkowa",
        medium="paper",
    )
    oaiit = parse(
        g1(ward(), HEADS, frequency="temp. rano i wieczorem od 15.03.2026"),
        doc_type="doc.karta_intensywnej_terapii",
    )
    g4 = parse(
        "Zlecona częstość pomiarów: CTK co 5 min od 14.03.2026 8:45\n"
        "Data i godz. | 14.03.2026 8:45 | 14.03.2026 8:50\nCTK [mmHg] | 120/80 | 118/76\n",
        doc_type="doc.karta_przebiegu_znieczulenia",
    )
    for result in (repeated, after_table, g3, oaiit, g4):
        assert [i.code for i in result.errors] == ["key_line"]
        assert (result.gaps, result.gaps_withheld) == ((), True)
    assert [li.minutes for li in g4.longest_intervals] == [5]


def test_a_key_line_that_loses_no_round_keeps_the_gaps():
    # A second Okres karty after the table is refused; the first one holds the rounds.
    second = parse(g1(ward(), HEADS) + "Okres karty: 15.03.2026 6:00 - 15.03.2026 23:59\n")
    assert [i.code for i in second.errors] == ["key_line"]
    assert second.gaps
    assert second.gaps_withheld is False
    # No period and no frequency line: no round was ordered, so none goes unchecked.
    bare = parse(g1(ward(), HEADS, period=None, frequency=None))
    assert [i.code for i in bare.errors] == ["key_line"]
    assert bare.gaps_withheld is False


def test_g2_examples_withhold_nothing(parsed):
    assert (parsed["g2"].withheld, parsed["g2"].gaps_withheld) == ((), False)


@pytest.mark.parametrize(
    "change",
    [
        ("| 16.03.2026", "| 16.03"),  # a day head that is no date: column_head
        ("Godz. podania", "Godziny"),  # a fixed column: order_columns
    ],
)
def test_g2_a_voided_table_is_marked(change):
    row = f"Z-1 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | 10:05 {SIGN} | —"
    result = g2_parse(g2(row).replace(*change))
    assert result.withheld == (WithheldPart(part="table", table=1, line=3),)
    assert (result.observations, result.order_checks, result.gaps_withheld) == ((), (), False)


def test_g2_a_table_out_of_order_and_tables_past_the_cell_bound_are_marked():
    row = f"Z-1 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | — | —"
    later = G2_HEAD.replace("15.03.2026", "14.03.2026").replace("16.03.2026", "17.03.2026")
    text = g2(row) + "Strona 2\n" + later + "\n" + row.replace("Z-1", "Z-2") + "\n"
    result = g2_parse(text)
    assert [i.code for i in result.errors] == ["time_order"]
    assert result.withheld == (WithheldPart(part="table", table=2, line=6),)
    assert kinds(result) == ["not_executed", "not_executed"]  # table 1 is judged as usual
    rows = "\n".join([row] * (MAX_CELLS // 7 + 1))
    big = g2_parse(g2(row) + "Strona 2\n" + G2_HEAD + "\n" + rows + "\nStrona 3\n" + text)
    assert [(w.part, w.table) for w in big.withheld] == [("table", 2), ("table", 3), ("table", 4)]
    assert {o.parameter for o in big.observations} == {"Z-1"}


def test_g2_order_rows_that_give_nothing_or_lose_their_checks_are_marked():
    result = g2_parse(
        g2(
            f"Z-1 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | 10:05 {SIGN}",  # cell_count
            "Z-2 | Lek | 10:00 | zzz | — | — | —",  # order_time
            f" | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | — | —",  # an empty Nr
            f"{'Z' * 257} | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | — | —",  # too_long
            f"Z-5 | Lek | 10:00 | 29.03.2026 2:30 {DOC} | — | — | —",  # clock_change
            f"Z-6 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — |  | —",  # an empty day cell
            f"Z-8 | Lek | {'1' * 300} | 15.03.2026 9:00 {DOC} | — | — | —",  # Godz. too long
            f"Z-9 | Lek | 10:00 | 15.03.2026 9:00 {DOC} |  | — | —",  # an empty Odstawiono
            f"Z-7 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | 10:05 {SIGN} | —",
            f"7 | Lek | — | 15.03.2026 9:00 {DOC} | — | — | —",  # unknown_label: read
        )
    )
    assert [i.code for i in result.errors] == [
        "cell_count",
        "order_time",
        "empty_cell",
        "too_long",
        "clock_change",
        "empty_cell",
        "too_long",
        "empty_cell",
    ]
    assert result.withheld == tuple(
        WithheldPart(part="order", table=1, row=row, line=row + 3) for row in range(1, 9)
    )
    assert {o.parameter for o in result.observations} == {"Z-6", "Z-8", "Z-9", "Z-7", "7"}
    # Z-6, Z-8 and Z-9 keep their observations but no dose of them is judged; Z-7 is judged
    # as usual.
    order_of = {o.observation_id: o.parameter for o in result.observations}
    assert [(c.kind, order_of[c.order_id]) for c in result.order_checks] == [
        ("not_executed", "Z-7")
    ]
    assert result.gaps_withheld is False


def test_g2_without_a_period_withholds_every_dose_check():
    row = f"Z-1 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | 10:05 | —"
    result = g2_parse("KARTA ZLECEŃ LEKARSKICH\n" + G2_HEAD + "\n" + row + "\n")
    assert [i.code for i in result.errors] == ["key_line"]
    assert kinds(result) == ["unsigned"]  # per-entry checks stay; no not_executed for 16.03
    assert (result.gaps_withheld, result.withheld) == (True, ())


@pytest.mark.parametrize("zlecenie", ["", "x" * 300, "[skreślono: Lek]"])
def test_g2_checks_name_an_observation_of_the_result(zlecenie):
    result = g2_parse(
        g2(
            f"Z-1 | {zlecenie} | 10:00 | 15.03.2026 9:00 ustnie | — | 10:05 | —",
            "Z-2 | Lek | 10:00 | 15.03.2026 9:00 ustnie | — | 10:05 | —",
        )
    )
    assert [i.code for i in result.errors] in (["empty_cell"], ["too_long"], ["no_value"])
    ids = {o.observation_id for o in result.observations}
    assert all(c.order_id in ids for c in result.order_checks)
    first = sorted(c.kind for c in result.order_checks if c.order_id.startswith("x1.t1.r1."))
    assert first == ["unsigned", "verbal_order", "verbal_unsigned"]
    # Zlecenie gave nothing, so the checks name the Zlecono observation instead.
    named = {c.order_id for c in result.order_checks if c.order_id.startswith("x1.t1.r1.")}
    assert named == {"x1.t1.r1.c3"}
    assert by_id(result, "x1.t1.r1.c3").parameter_id == "par.zlec_zlecono"
    # A readable Zlecenie names its order, as before.
    assert {c.order_id for c in result.order_checks if c.order_id.startswith("x1.t1.r2.")} == {
        "x1.t1.r2.c1"
    }
    assert result.withheld == (WithheldPart(part="order", table=1, row=1, line=4),)


# --- Stable ids of computed items (ingest-v1 3.4, step 1; user B4 question 4) -----------------

CASE_01 = REPO_ROOT / "testdata" / "cases" / "case-01"


def computed_ids(result: GridResult) -> list[str]:
    return [
        *(g.id for g in result.gaps),
        *(li.id for li in result.longest_intervals),
        *(c.id for c in result.order_checks),
    ]


def test_computed_ids_of_the_worked_examples(parsed):
    assert [g.id for g in parsed["g1"].gaps] == [
        "g1.nm.odd.202603151000",
        "g1.nm.odd.202603151400",
        "g1.mr.f1.202603151800",
        "g1.nm.ctk.202603160000",
    ]
    assert [li.id for li in parsed["g1"].longest_intervals] == [
        "g1.li.temp",
        "g1.li.tetno",
        "g1.li.ctk",
        "g1.li.odd",
        "g1.li.spo2",
    ]
    assert [c.id for c in parsed["g2"].order_checks] == [
        "g2.ne.t1r2.202603152200",  # the order's row, not its Nr Z-08
        "g2.vo.t1r4.c3",  # no due time: the first cell it names, Zlecono
        "g2.ne.t1r5.202603160135",
    ]
    assert computed_ids(parsed["g3"]) == [
        "g3.nm.tetno.202603141700",
        "g3.li.temp",
        "g3.li.tetno",
        "g3.li.stolec",
    ]
    assert computed_ids(parsed["g4"]) == [
        f"g4.li.{p}" for p in ("ctk", "tetno", "spo2", "etco2", "fio2")
    ]
    assert computed_ids(parsed["g1i"])[1] == "g1i.li.ctk_srednie"


def test_computed_ids_of_case_1_and_case_t01():
    results = {r.source_id: r for r in parse_case(load_case(CASE_01))}
    assert computed_ids(results["s05"]) == [
        "s05.rn.t1r8.c6e3",  # Z-08's „nie podano” at 12:00 on 10.02, the third entry
        "s05.ne.t1r17.202602112200",  # dev.01's missed metronidazole dose
        "s05.vo.t1r20.c3",
        "s05.vo.t1r21.c3",
    ]
    assert [g.id for g in results["s06"].gaps] == [
        "s06.nm.odd.202602111000",
        "s06.nm.odd.202602111400",
        "s06.mr.f3.202602111800",  # the planted missed round
    ]
    assert [li.id for li in results["s06"].longest_intervals][-1] == "s06.li.diureza"
    assert [g.id for g in results["s07"].gaps] == []
    assert computed_ids(results["s17"])[0] == "s17.li.ctk_inwazyjne"
    (t01,) = parse_case(load_case(FIXTURES / "case-t01"))
    assert [g.id for g in t01.gaps] == [
        "s01.nm.odd.202603151000",
        "s01.nm.odd.202603151400",
        "s01.mr.f1.202603151800",
    ]


def test_computed_ids_are_unique_short_and_stable(grids):
    cases = [grids, load_case(FIXTURES / "case-t01"), load_case(CASE_01)]
    results = [r for case in cases for r in parse_case(case)]
    rng = random.Random(27)  # noqa: S311 (a fuzzer's fixed seed, not a secret)
    tokens = ["|", "—", "; ", "\n", "Z-1", "co 30 min od ", "nie podano (", "10:00", "${x}"]
    grid_sources = [s for case in cases for s in case.sources if s.rendering == "grid_wide_v1"]
    for _ in range(200):
        source = rng.choice(grid_sources)
        text = source.content or ""
        for _ in range(rng.randint(1, 3)):
            i = rng.randrange(len(text))
            text = text[:i] + rng.choice(tokens) + text[i + rng.randint(0, 5) :]
        results.append(parse(text, doc_type=source.doc_type, source_id=source.source_id))
    for result in results:
        ids = computed_ids(result)
        assert len(ids) == len(set(ids)), result.source_id
        observations = {o.observation_id for o in result.observations}
        assert not observations & set(ids)
        assert all(len(i) <= 64 and re.fullmatch(ID_PATTERN, i) for i in ids)
    again = [r for case in cases for r in parse_case(case)]
    assert [computed_ids(r) for r in again] == [computed_ids(r) for r in results[: len(again)]]


def test_computed_ids_do_not_move_when_another_gap_comes_or_goes(grids, parsed):
    text = grids.content_of("g1")
    before = set(computed_ids(parsed["g1"]))
    # A new gap first in the list: temp. „—” at 6:00 is not_measured in spec 1's first round.
    more = parse(text.replace("| 37,4  ", "| —     ", 1), source_id="g1")
    assert "g1.nm.temp.202603150600" in computed_ids(more)
    assert before <= set(computed_ids(more))
    # A gap gone: odd. measured at 10:00.
    fewer = parse(
        text.replace("| —                        | —", "| 20                       | —", 1),
        source_id="g1",
    )
    assert set(computed_ids(fewer)) == before - {"g1.nm.odd.202603151000"}
    # Lines above the table: nothing that is computed moves.
    shifted = parse("Nagłówek\n\n" + text, source_id="g1")
    assert computed_ids(shifted) == computed_ids(parsed["g1"])
    # G2: a new check in Z-07 leaves the checks of Z-08, Z-12 and Z-13 as they were.
    g2_text = grids.content_of("g2").replace(
        "| 10:05 piel. ${piel_1_inicjaly}       |", "| —                                    |"
    )
    g2_more = parse(g2_text, doc_type="doc.karta_zlecen_lekarskich", source_id="g2")
    assert computed_ids(g2_more) == ["g2.ne.t1r1.202603151000", *computed_ids(parsed["g2"])]


def test_due_times_in_ids_are_on_the_case_clock():
    rows = [("temp. [*C]", ["37,0", "37,1"]), ("Podpis", [SIGN] * 2)]
    # Spring: rounds every 30 min from 1:00 on 29.03.2026; the clock jumps from 2:00 to 3:00.
    spring = parse(
        g1(
            rows,
            ["29.03.2026 1:00", "29.03.2026 4:00"],
            period="29.03.2026 1:00 - 29.03.2026 4:00",
            frequency="temp. co 30 min od 29.03.2026 1:00",
        )
    )
    assert [g.id for g in spring.gaps] == [
        "x1.mr.f1.202603290130",
        "x1.mr.f1.202603290300",
        "x1.mr.f1.202603290330",
    ]
    # Autumn: 2:00 and 2:30 come twice on 25.10.2026; the second time gets a "b".
    autumn = parse(
        g1(
            rows,
            ["25.10.2026 1:00", "25.10.2026 4:00"],
            period="25.10.2026 1:00 - 25.10.2026 4:00",
            frequency="temp. co 30 min od 25.10.2026 1:00",
        )
    )
    assert [g.id.rsplit(".", 1)[1][8:] for g in autumn.gaps] == [
        "0130",
        "0200",
        "0230",
        "0200b",
        "0230b",
        "0300",
        "0330",
    ]


# --- Entry delays (user, D11 (a), 2026-10-27): structured, per Wpisano cell --------------------


def test_entry_delays_of_the_g1_example(parsed):
    g1r = parsed["g1"]
    delays = [(by_id(g1r, d.observation_id).time.as_written, d.minutes) for d in g1r.entry_delays]
    assert delays == [
        ("15.03.2026 6:00", 12),
        ("15.03.2026 10:00", 8),
        ("15.03.2026 14:00", 5),
        ("15.03.2026 22:00", 530),
        ("16.03.2026 1:00", 20),
        ("16.03.2026 3:00", 10),
    ]
    assert {by_id(g1r, d.observation_id).parameter_id for d in g1r.entry_delays} == {"par.wpisano"}
    # The report keeps its items, the same minutes.
    assert [d.minutes for d in g1r.entry_delays] == [
        i.minutes for i in g1r.report if i.code == "entry_delay"
    ]
    for name in ("g1i", "g2", "g3", "g4"):
        assert parsed[name].entry_delays == ()


def test_entry_delays_negative_blank_and_in_a_clock_change():
    rows = ward()
    rows.insert(2, ("Wpisano", ["15.03.2026 5:50", "—", "15.03.2026 14:00", "16.03.2026 0:10"]))
    result = parse(g1(rows, HEADS))
    assert [(d.observation_id, d.minutes) for d in result.entry_delays] == [
        ("x1.t1.r3.c1", -10),
        ("x1.t1.r3.c3", 0),
        ("x1.t1.r3.c4", 130),
    ]
    rows[2] = ("Wpisano", ["29.03.2026 2:30", "x", "—", "—"])
    result = parse(g1(rows, HEADS))
    assert result.entry_delays == ()  # a clock change, and a value of another shape
    assert {i.code for i in result.report} >= {"clock_change", "value_shape"}


# --- P4 (user, 2026-11-12): a run of "|" lines is a table only under a convention's label -------

PROSE = "Szpital Testowy | Oddział Wewnętrzny | Strona 1 z 1"


@pytest.mark.parametrize(
    ("doc_type", "label"),
    [
        ("doc.karta_obserwacji", "Data i godz."),
        ("doc.karta_intensywnej_terapii", "Data i godz."),
        ("doc.karta_zlecen_lekarskich", "Nr"),
        ("doc.karta_goraczkowa", "Data i pora"),
        ("doc.karta_przebiegu_znieczulenia", "Data i godz."),
    ],
)
def test_p4_the_labels_that_open_a_table_come_from_the_list(doc_type, label):
    # Each convention's own label opens a table; the parser takes the labels from the
    # controlled list, not from this test.
    text = f"TYTUŁ\n\n{label} | x\na | b\n"
    result = parse(text, doc_type=doc_type)
    assert result.text_segments[0].quote == "TYTUŁ"
    assert len(result.text_segments) == 1  # the run is a table: no text segment holds it
    labels = {label for _, label in lexicon().conventions.values()}
    assert labels == {"Data i godz.", "Data i pora", "Nr"}
    assert lexicon().header_labels == labels


def test_p4_a_prose_line_with_a_pipe_is_text_and_takes_no_table_number():
    plain = parse(g1(ward(), HEADS))
    for text, line in (
        (g1(ward(), HEADS, before=(PROSE, "KARTA OBSERWACJI")), 1),  # above the key lines
        (g1(ward(), HEADS).replace("Zlecona", f"{PROSE}\nZlecona"), 3),  # between them
    ):
        result = parse(text)
        # The card's table is t1, the key lines after the prose line are read, no error. The
        # prose line gets a notice that withholds nothing (G1 question 1).
        assert [(i.code, i.line, i.column) for i in result.report] == [("pipe_text", line, 1)]
        assert result.gaps_withheld is False
        assert [o.observation_id for o in result.observations] == [
            o.observation_id for o in plain.observations
        ]
        assert [g.id for g in result.gaps] == [g.id for g in plain.gaps]
        assert (result.period, result.specs) != (None, ())
        # The prose line is part of a text segment, read as any printout text.
        assert any(PROSE in s.quote for s in result.text_segments)


def test_p4_a_page_header_with_a_pipe_between_two_tables_is_text():
    first = g1([(label, cells[:2]) for label, cells in ward()], HEADS[:2])
    second = " | ".join(["Data i godz.", *HEADS[2:]]) + "\n"
    second += "\n".join(" | ".join([label, *cells[2:]]) for label, cells in ward()) + "\n"
    page = "Strona 2 z 2 | wydruk 16.03.2026 7:00\nSzpital Testowy | Oddział"
    text = first + f"\n{page}\n\n" + second
    result = parse(text)
    # One notice for the two lines of the page header: one stretch of text lines with "|".
    page_line = text.split("\n").index(page.split("\n")[0]) + 1
    assert [(i.code, i.line) for i in result.report] == [("pipe_text", page_line)]
    assert result.gaps_withheld is False
    assert {o.observation_id.split(".")[1] for o in result.observations} == {"t1", "t2"}
    assert [s.quote for s in result.text_segments] == ["KARTA OBSERWACJI", page]
    assert [g.id for g in result.gaps] == [g.id for g in parse(g1(ward(), HEADS)).gaps]


def test_p4_a_run_under_no_label_is_text_and_reported():
    # The whole run is text, the header line and the rows under it included: no line of the
    # run starts with a convention's label. A header label written another way makes the
    # card's table text; the parser then sees no column and no row, so every parameter of the
    # frequency is not_charted. The pipe_text notice at the run's first line says so, and
    # withholds nothing (user, 2026-11-12, G1 question 1).
    plain = g1(ward(), HEADS)
    header = plain.split("\n").index(" | ".join(["Data i godz.", *HEADS])) + 1
    for label in ("Godzina", "Data i godz", "data i godz.", "Data  i godz.", "Data i godz.:"):
        result = parse(plain.replace("Data i godz.", label))
        assert result.observations == ()
        assert [(i.code, i.line, i.column) for i in result.report] == [("pipe_text", header, 1)]
        assert result.gaps_withheld is False
        assert [type(g).__name__ for g in result.gaps] == ["NotCharted", "NotCharted"]
        assert "temp. [*C] | 37,4" in result.text_segments[-1].quote


@pytest.mark.parametrize(
    "doc_type",
    [
        "doc.karta_obserwacji",
        "doc.karta_intensywnej_terapii",
        "doc.karta_zlecen_lekarskich",
        "doc.karta_goraczkowa",
        "doc.karta_przebiegu_znieczulenia",
    ],
)
def test_p4_every_convention_reports_a_run_under_no_label(doc_type):
    label = lexicon().conventions[doc_type][1]
    result = parse(f"TYTUŁ\n\n{label}x | y\na | b\n", doc_type=doc_type)
    assert result.observations == ()
    assert [(i.code, i.line) for i in result.report if i.code == "pipe_text"] == [("pipe_text", 3)]
    assert not any(i.code == "pipe_text" for i in result.errors)  # a notice


def test_p4_lines_glued_above_a_header_are_text_and_the_table_stays_whole():
    # The table starts at the first line of the run that starts with a convention's label;
    # the lines above it in the run are text, reported once (G1 question 1).
    plain = parse(g1(ward(), HEADS))
    for glued in (PROSE, f"{PROSE}\nx | y"):
        text = g1(ward(), HEADS).replace("\nData i godz.", f"\n{glued}\nData i godz.")
        result = parse(text)
        first = text.split("\n").index(PROSE) + 1
        assert [(i.code, i.line) for i in result.report] == [("pipe_text", first)]
        assert result.gaps_withheld is False
        assert [(o.observation_id, o.value) for o in result.observations] == [
            (o.observation_id, o.value) for o in plain.observations
        ]
        assert [g.id for g in result.gaps] == [g.id for g in plain.gaps]
        assert result.text_segments[-1].quote == glued


def test_p4_a_line_glued_above_the_header_of_each_worked_example_keeps_its_table(grids, parsed):
    labels = lexicon().header_labels
    for source in grids.sources:
        before = parsed[source.source_id]
        lines = (source.content or "").split("\n")
        header = next(
            n for n, line in enumerate(lines) if line.partition("|")[0].strip(" ") in labels
        )
        assert "|" not in lines[header - 1]  # the example's header starts its run
        lines.insert(header, PROSE)
        kinds_of = {"doc_type": source.doc_type, "medium": source.origin_medium}
        result = parse("\n".join(lines), source_id=source.source_id, **kinds_of)
        assert [(o.observation_id, o.value) for o in result.observations] == [
            (o.observation_id, o.value) for o in before.observations
        ], source.source_id
        assert [g.id for g in result.gaps] == [g.id for g in before.gaps]
        assert [c.id for c in result.order_checks] == [c.id for c in before.order_checks]
        assert result.gaps_withheld == before.gaps_withheld
        assert codes(result) == codes(before) + Counter({"pipe_text": 1})
        assert ("pipe_text", header + 1) in [(i.code, i.line) for i in result.report]


def test_p4_one_notice_for_each_stretch_of_text_lines_with_a_pipe():
    page = "Strona 1 z 2 | wydruk 16.03.2026 7:00"
    text = g1(ward(), HEADS, before=(PROSE, page, "KARTA OBSERWACJI", "a | b")) + "\nc | d\n"
    result = parse(text)
    lines = text.split("\n")
    assert [(i.code, i.line) for i in result.report] == [
        ("pipe_text", lines.index(PROSE) + 1),  # with the page line under it
        ("pipe_text", lines.index("a | b") + 1),
        ("pipe_text", lines.index("c | d") + 1),
    ]
    assert [g.id for g in result.gaps] == [g.id for g in parse(g1(ward(), HEADS)).gaps]


def test_p4_a_key_line_with_a_pipe_ends_a_stretch_of_pipe_text():
    # A key line is no text line: the prose line under it starts a stretch of its own.
    spoiled = "od 15.03.2026 6:00 | x\n"
    text = g1(ward(), HEADS, before=(PROSE,)).replace(
        "od 15.03.2026 6:00\n", spoiled + PROSE + "\n"
    )
    lines = text.split("\n")
    result = parse(text)
    assert [(i.code, i.line) for i in result.report] == [
        ("pipe_text", 1),
        ("pipe_text", lines.index(PROSE, 1) + 1),
        ("key_line", lines.index(next(x for x in lines if x.endswith("| x"))) + 1),
    ]


def test_p10_a_second_label_line_in_the_same_run_starts_a_table_of_its_own():
    # P10 (user D156, 2026-11-15): two tables with no line between them are two tables. The
    # rows of the glued second one get its own number and its own column heads, so none is
    # read under the first table's heads (before P10 they were rows of the first table, its
    # header a row with an unknown label, and every label a duplicate).
    first = g1([(label, cells[:2]) for label, cells in ward()], HEADS[:2])
    second = " | ".join(["Data i godz.", *HEADS[2:]]) + "\n"
    second += "\n".join(" | ".join([label, *cells[2:]]) for label, cells in ward()) + "\n"
    result = parse(first + second)
    whole = parse(g1(ward(), HEADS))
    assert {o.observation_id.split(".")[1] for o in result.observations} == {"t1", "t2"}
    assert result.report == ()
    times = {o.observation_id: o.time.as_written for o in result.observations}
    assert {times[f"x1.t1.r1.c{c}"] for c in (1, 2)} == set(HEADS[:2])
    assert [times[f"x1.t2.r1.c{c}"] for c in (1, 2)] == HEADS[2:]
    # The same values at the same times as one table of four columns: the same gaps and the
    # same longest intervals, computed across the two tables.
    assert sorted((o.time.as_written, o.parameter, o.value) for o in result.observations) == sorted(
        (o.time.as_written, o.parameter, o.value) for o in whole.observations
    )
    assert [g.id for g in result.gaps] == [g.id for g in whole.gaps]
    assert [(i.id, i.minutes) for i in result.longest_intervals] == [
        (i.id, i.minutes) for i in whole.longest_intervals
    ]
    assert not result.gaps_withheld
    assert "pipe_text" not in codes(result)


def test_p10_lines_above_the_first_label_stay_text_and_each_label_starts_a_table():
    # P4 holds: what stands above the first label line of a run is text; every label line
    # after it starts a table, here three in one run.
    pieces = "".join(f"Data i godz. | {head}\ntemp. [*C] | 37,4\n" for head in HEADS[:3])
    text = g1(ward(), HEADS, before=(PROSE,)).split("Data i godz.")[0] + "x | y\n" + pieces
    result = parse(text)
    tables = {o.observation_id.split(".")[1]: o.time.as_written for o in result.observations}
    assert tables == {"t1": HEADS[0], "t2": HEADS[1], "t3": HEADS[2]}
    assert "pipe_text" in codes(result)


def test_p4_a_run_under_another_conventions_label_is_still_a_table():
    g2_in_g1 = parse(g1(ward(), HEADS) + "\n" + G2_HEAD + "\nZ-1 | a | b | c | d | e | f\n")
    assert [i.code for i in g2_in_g1.errors] == ["column_head"]
    assert g2_in_g1.gaps_withheld
    assert len(g2_in_g1.observations) == len(parse(g1(ward(), HEADS)).observations)
    g1_in_g2 = g2_parse(g2() + "\nData i godz. | 15.03.2026 6:00\ntemp. | 37,0\n")
    assert [i.code for i in g1_in_g2.errors] == ["order_columns"]


def test_p4_a_key_line_with_a_pipe_outside_a_table_is_a_key_line():
    # 3.2.2: a key line is a line outside a table that starts with its prefix. A frequency
    # line that cannot be read still withholds the gaps (user, 2026-10-27, B2).
    text = g1(ward(), HEADS).replace("od 15.03.2026 6:00\n", "od 15.03.2026 6:00 | x\n")
    result = parse(text)
    assert [i.code for i in result.errors] == ["key_line"]
    assert (result.gaps, result.gaps_withheld) == ((), True)
    text = g1(ward(), HEADS).replace("15.03.2026 23:59\n", "15.03.2026 23:59 |\n")
    assert [i.code for i in parse(text).errors] == ["key_line", "key_line"]  # period, specs
    # A "|" in a frequency label spoils only that label (frequency_label, 3.2.9).
    label = parse(g1(ward(), HEADS, frequency="temp. |, odd. co 4 h od 15.03.2026 6:00"))
    assert [(i.code, i.parameter_id) for i in label.report] == [("frequency_label", None)]
    assert label.specs[0].parameter_ids == ("par.odd",)


def test_p4_a_prose_line_glued_below_a_table_is_one_of_its_rows():
    # A run is a table by its first line; a line with "|" right under the table belongs to it.
    result = parse(g1(ward(), HEADS) + PROSE + "\n")
    assert [i.code for i in result.errors] == ["cell_count"]
    assert "pipe_text" not in codes(result)
    assert result.gaps_withheld


# --- P5 (user, 2026-11-12): „—” with invisible characters around it is the blank -------------

INVISIBLE = {
    "no-break space": "\u00a0",
    "narrow no-break space": "\u202f",
    "thin space": "\u2009",
    "ideographic space": "\u3000",
    "zero width space": "\u200b",
    "no-break space and zero width space": "\u00a0\u200b",
    "zero width non-joiner": "\u200c",
    "zero width joiner": "\u200d",
    "word joiner": "\u2060",
    "zero width no-break space": "\ufeff",
    "soft hyphen": "\u00ad",
    "left-to-right mark": "\u200e",
    "variation selector 16": "\ufe0f",
}


@pytest.mark.parametrize("name", list(INVISIBLE))
@pytest.mark.parametrize("where", ["after", "before"])
def test_p5_a_dash_with_invisible_characters_is_the_blank(name, where):
    tail = INVISIBLE[name]
    cell = "—" + tail if where == "after" else tail + "—"
    plain = parse(g1(ward(odd=["18", "—", "—", "28"]), HEADS))
    result = parse(g1(ward(odd=["18", cell, cell, "28"]), HEADS))
    assert result.report == ()  # before P5: value_shape twice, and counted as measured
    assert [g.id for g in result.gaps] == [g.id for g in plain.gaps]
    assert any(isinstance(g, NotMeasured) for g in result.gaps)
    blank = by_id(result, "x1.t1.r2.c2")
    assert blank.value == cell  # as written; only what it counts as changes
    assert blank.cell.quote == cell


def test_p5_every_unicode_white_space_after_the_dash_is_blank():
    spaces = [chr(c) for c in range(0x110000) if chr(c).isspace()]
    assert {"\u00a0", "\u202f", "\u3000", "\t"} <= set(spaces)
    assert all(is_blank("—" + space) for space in spaces)
    assert all(is_blank(f"{space}—{space}\u200b") for space in spaces)


@pytest.mark.parametrize(
    "cell",
    ["—x", "— —", "——", "—\u0301", "-", "\u2013", "—\u00a0x", "0", "x\u00a0"],
)
def test_p5_anything_visible_with_the_dash_is_a_value(cell):
    assert not is_blank(cell)
    result = parse(g1(ward(odd=["18", cell, cell, "28"]), HEADS))
    assert not any(isinstance(g, NotMeasured) for g in result.gaps)  # counted as measured


def test_p5_a_tab_after_the_dash_is_blank_and_still_reported():
    result = parse(g1(ward(odd=["18", "—\t", "—", "28"]), HEADS))
    assert [i.code for i in result.report] == ["tab"]
    assert by_id(result, "x1.t1.r2.c2").value == "—\t"


def test_p5_a_wpisano_dash_with_an_invisible_character_gives_no_delay():
    rows = ward()
    rows.insert(2, ("Wpisano", ["15.03.2026 6:10", "—\u00a0", "\u200b—", "—"]))
    result = parse(g1(rows, HEADS))
    assert [i.code for i in result.report] == ["entry_delay"]  # no value_shape
    assert [d.observation_id for d in result.entry_delays] == ["x1.t1.r3.c1"]


def test_p5_a_podpis_dash_with_an_invisible_character_leaves_the_column_unsigned():
    result = parse(g1(ward(podpis=[SIGN, "—\u00a0", "\u200b—", SIGN]), HEADS))
    assert [i.code for i in result.report] == ["unsigned", "unsigned"]
    assert [o.author for o in result.observations if o.observation_id.endswith(".c2")] == [None] * 3


def test_p5_a_corrected_cell_ending_in_the_blank_is_not_measured():
    cell = "[zmieniono: 20 — data: 15.03.2026 10:30; osoba: piel. ${p1}] —\u200b"
    result = parse(g1(ward(odd=["18", cell, "—", "28"]), HEADS))
    assert [i.code for i in result.report] == ["correction"]
    observation = by_id(result, "x1.t1.r2.c2")
    assert (observation.value, len(observation.corrections)) == ("—\u200b", 1)
    assert any(g.id == "x1.nm.odd.202603151000" for g in result.gaps)


@pytest.mark.parametrize("tail", ["\u00a0", "\u200b", "\u00a0\u200b", "\ufeff", "\u2060"])
def test_p5_g2_cells_with_the_blank_and_an_invisible_character(tail):
    blank = "—" + tail
    # A day cell: the planned dose was not given.
    day = g2_parse(g2(f"Z-1 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | {blank} | 10:05 {SIGN}"))
    assert (day.report, kinds(day)) == ((), ["not_executed"])
    # One entry of a day cell: the second planned dose was not given.
    entry = g2_parse(
        g2(
            f"Z-1 | Lek | 10:00, 18:00 | 15.03.2026 9:00 {DOC} | — "
            f"| 10:05 {SIGN}; {blank} | 10:05 {SIGN}; 18:05 {SIGN}"
        )
    )
    assert (entry.report, kinds(entry)) == ((), ["not_executed"])
    assert entry.order_checks[0].due == at(15, 18)
    # Odstawiono: not stopped, so the order runs to the period's end.
    stop = g2_parse(
        g2(f"Z-1 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | {blank} | 10:05 {SIGN} | {blank}")
    )
    assert (stop.report, kinds(stop)) == ((), ["not_executed"])
    # Godz. podania: no plan, so nothing is due and an execution is never outside a plan.
    hours = g2_parse(g2(f"Z-1 | Lek | {blank} | 15.03.2026 9:00 {DOC} | — | 10:05 {SIGN} | —"))
    assert (hours.report, kinds(hours)) == ((), [])


def test_p5_the_earlier_value_of_a_correction_keeps_the_exact_rule():
    # 3.2.8: the earlier value is never „—”. Only the current value is read by P5: an earlier
    # value with an invisible character stays a correction, so the cell's current „—” keeps
    # counting as the blank (a broken bracket would make the whole cell a measured value).
    exact = parse(g1(ward(odd=["18", "[zmieniono: —] —", "—", "28"]), HEADS))
    assert "bracket" in {i.code for i in exact.report}
    near = parse(g1(ward(odd=["18", "[zmieniono: —\u00a0] —", "—", "28"]), HEADS))
    assert [i.code for i in near.report] == ["correction"]
    assert any(g.id == "x1.nm.odd.202603151000" for g in near.gaps)


# --- G1 question 2 (user, 2026-11-12): a cell of invisible characters only is empty ----------


@pytest.mark.parametrize("name", list(INVISIBLE))
def test_g1q2_a_cell_of_invisible_characters_only_is_an_empty_cell(name):
    # A reader sees an empty cell, so it is one: empty_cell, the cell gives nothing and the
    # file's gaps are withheld, as for a cell with no text. Before: a value counted as
    # measured, with value_shape (or no notice at all for a text row).
    empty = INVISIBLE[name]
    assert not is_blank(empty)
    assert is_empty(empty)
    plain = parse(g1(ward(odd=["18", "", "", "28"]), HEADS))
    result = parse(g1(ward(odd=["18", empty, f" {empty}{empty} ", "28"]), HEADS))
    assert [(i.code, i.parameter_id) for i in result.report] == [
        (i.code, i.parameter_id) for i in plain.report
    ]
    assert [i.code for i in result.report] == ["empty_cell", "empty_cell"]
    assert (result.gaps, result.longest_intervals, result.gaps_withheld) == ((), (), True)
    assert [o.observation_id for o in result.observations] == [
        o.observation_id for o in plain.observations
    ]
    assert "x1.t1.r2.c2" not in {o.observation_id for o in result.observations}


@pytest.mark.parametrize(
    ("label", "value"),
    [
        ("temp. [*C]", "37,0"),
        ("CTK [mmHg]", "120/80"),
        ("AVPU", "A"),
        ("tlenoterapia", "maska"),
        ("wentylacja", "SIMV"),
        ("uwagi", "spokojny"),
        ("Wpisano", "15.03.2026 10:05"),
        ("Podpis", SIGN),
    ],
)
def test_g1q2_an_invisible_cell_is_empty_in_every_value_kind(label, value):
    rows = dict(ward())
    rows[label] = [value, value, value, value]
    clean = parse(g1(list(rows.items()), HEADS))
    rows[label] = [value, "\u200b", value, value]
    result = parse(g1(list(rows.items()), HEADS))
    rows[label] = [value, "", value, value]
    plain = parse(g1(list(rows.items()), HEADS))
    # As a cell with no text: one empty_cell, no value_shape or signature (a Wpisano cell
    # that gives nothing also gives no entry_delay).
    assert codes(result) == codes(plain)
    assert (codes(result)["empty_cell"], codes(clean)["empty_cell"]) == (1, 0)
    assert codes(clean)["value_shape"] == codes(clean)["signature"] == 0
    assert (result.gaps, result.gaps_withheld) == ((), True)
    assert len(result.observations) == len(clean.observations) - 1


def test_g1q2_a_row_label_of_invisible_characters_only_stays_an_unknown_label():
    # A label is no value: it cannot count as measured. One of invisible characters only is
    # an unknown label as before; only a label cell with no text at all is empty_cell.
    rows = [*ward(), ("\u00a0", ["a", "b", "c", "d"])]
    result = parse(g1(rows, HEADS))
    assert [i.code for i in result.report] == ["unknown_label"]
    assert result.gaps_withheld is False
    assert [i.code for i in parse(g1([*ward(), ("", ["a"] * 4)], HEADS)).report] == ["empty_cell"]
    nr = g2_parse(g2(f"\u00a0 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | 10:05 {SIGN} | —"))
    assert ([i.code for i in nr.report], nr.withheld) == (["unknown_label"], ())


@pytest.mark.parametrize("empty", ["\u00a0", "\u200b", "\ufeff", "\u00a0\u200b\u2060"])
def test_g1q2_an_invisible_cell_is_empty_in_every_worked_example(grids, parsed, empty):
    # In each convention: the cell gives nothing and is reported empty_cell; the gaps of a
    # time grid are withheld, the due-dose checks of an order row (G2).
    for source in grids.sources:
        before = parsed[source.source_id]
        target = next(o for o in before.observations if not is_blank(o.value))
        text = source.content or ""
        start, end = target.cell.char_start, target.cell.char_end
        kinds_of = {"doc_type": source.doc_type, "medium": source.origin_medium}
        result = parse(text[:start] + empty + text[end:], source_id=source.source_id, **kinds_of)
        line = text.count("\n", 0, start) + 1
        assert ("empty_cell", line) in [(i.code, i.line) for i in result.report], source.source_id
        assert [o.observation_id for o in result.observations] == [
            o.observation_id for o in before.observations if o is not target
        ]
        if before.convention == "G2":
            assert [part.part for part in result.withheld] == ["order"]
        else:
            assert (result.gaps, result.gaps_withheld) == ((), True)


@pytest.mark.parametrize("empty", ["\u00a0", "\u200b", "\ufeff"])
def test_g1q2_g2_cells_and_entries_of_invisible_characters_only_are_empty(empty):
    def row(zlecenie: str = "Lek", hours: str = "10:00", stop: str = "—", day: str = "") -> str:
        day = day or f"10:05 {SIGN}"
        return f"Z-1 | {zlecenie} | {hours} | 15.03.2026 9:00 {DOC} | {stop} | {day} | —"

    assert (g2_parse(g2(row())).report, g2_parse(g2(row())).withheld) == ((), ())
    for cells, pid in (
        ({"zlecenie": empty}, "par.zlec_tresc"),
        ({"hours": empty}, "par.zlec_godziny"),
        ({"stop": empty}, "par.zlec_odstawiono"),
        ({"day": empty}, "par.zlec_wykonanie"),
        ({"day": f"10:05 {SIGN}; {empty}"}, "par.zlec_wykonanie"),  # one entry of a day cell
    ):
        result = g2_parse(g2(row(**cells)))
        assert ("empty_cell", pid) in [(i.code, i.parameter_id) for i in result.report], cells
        assert [part.part for part in result.withheld] == ["order"]


def test_g1q2_a_current_value_of_invisible_characters_only_after_corrections_is_no_value():
    corrected = "[skreślono: 20] \u00a0"
    result = parse(g1(ward(odd=["18", corrected, "22", "28"]), HEADS))
    plain = parse(g1(ward(odd=["18", "[skreślono: 20]", "22", "28"]), HEADS))
    assert [i.code for i in result.report] == [i.code for i in plain.report] == ["no_value"]
    assert (result.gaps, result.gaps_withheld) == ((), True)


# --- Tester additions (night 2026-11-13): P4 labels, P5 blank, G1 question 2 ----------------

# Unicode White_Space (PropList.txt) and the default-ignorable code points of Unicode 15.0
# (DerivedCoreProperties.txt), written out here and not taken from the code under test.
WHITE_SPACE = [
    *range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B),
    0x2028, 0x2029, 0x202F, 0x205F, 0x3000,
]  # fmt: skip
DEFAULT_IGNORABLE = [
    0x00AD, 0x034F, 0x061C, 0x115F, 0x1160, 0x17B4, 0x17B5, *range(0x180B, 0x1810),
    *range(0x200B, 0x2010), *range(0x202A, 0x202F), *range(0x2060, 0x2070), 0x3164,
    *range(0xFE00, 0xFE10), 0xFEFF, 0xFFA0, *range(0xFFF0, 0xFFF9), *range(0x1BCA0, 0x1BCA4),
    *range(0x1D173, 0x1D17B), *range(0xE0000, 0xE1000),
]  # fmt: skip


def test_tester_the_invisible_characters_are_unicode_white_space_and_default_ignorable():
    # The decision names white space and U+200B; every code point of both reference lists is
    # a blank around the dash and is an empty cell alone, and the two notions never overlap.
    for code in {*WHITE_SPACE, *DEFAULT_IGNORABLE}:
        char = chr(code)
        assert is_blank(f"—{char}"), hex(code)
        assert is_blank(f"{char}—{char}"), hex(code)
        assert is_empty(char), hex(code)
        assert not is_blank(char), hex(code)
        assert is_empty(f"{char}{char}"), hex(code)
    assert is_empty("")
    assert not is_blank("")
    assert is_blank("—")
    assert not is_empty("—")


@pytest.mark.parametrize(
    "cell",
    [
        "\u2010", "\u2012", "\u2013", "——", "\u2015", "\u2212", "\uff0d", "\ufe58",
        "-\u200b", "\u200b-", "\u2013\u00a0", "—\u200b—", "—\u00a0—", "—\u0338", "—.", ".—",
    ],
)  # fmt: skip
def test_tester_a_dash_other_than_the_em_dash_is_never_the_blank(cell):
    # Only U+2014, alone or among invisible characters, is the blank; a look-alike is a value
    # (a false measurement is worse than a false gap, so the doubtful dash stays a value).
    cell = cell.replace("——", "——")
    assert not is_blank(cell)
    assert not is_empty(cell)
    result = parse(g1(ward(odd=["18", cell, cell, "28"]), HEADS))
    assert not any(isinstance(g, NotMeasured) for g in result.gaps)


@pytest.mark.parametrize("space", ["", " ", "  "])
def test_tester_spaces_around_a_label_keep_the_table(space):
    # Only U+0020 is removed from a cell's ends (3.2.3), so spaces around the label are
    # fine; nothing is reported and the table is read.
    plain = parse(g1(ward(), HEADS))
    text = g1(ward(), HEADS).replace("\nData i godz. |", f"\n{space}Data i godz.{space} |")
    result = parse(text)
    assert result.report == ()
    assert [o.observation_id for o in result.observations] == [
        o.observation_id for o in plain.observations
    ]


@pytest.mark.parametrize(
    "label",
    [
        "Data\u00a0i godz.",  # a no-break space inside
        "\u00a0Data i godz.",  # a no-break space in front
        "Data i godz.\u00a0",  # a no-break space behind: only U+0020 is removed
        "Data i godz.\u200b",
        "DATA I GODZ.",
        "Data i godz.:",
        "Data i godz,",
        "Data i  godz.",
        "Godzina",
    ],
)
def test_tester_a_label_written_another_way_makes_the_run_text_with_one_notice(label):
    # The label is compared exactly; a table lost to a variant is flagged, not silent, and
    # the gaps are not withheld (the notice says so; decision P4 + G1 question 1).
    plain = parse(g1(ward(), HEADS))
    header = g1(ward(), HEADS).split("\n").index("Data i godz. | " + " | ".join(HEADS)) + 1
    result = parse(g1(ward(), HEADS).replace("Data i godz.", label, 1))
    assert result.observations == ()
    assert [(i.code, i.line, i.column) for i in result.report] == [("pipe_text", header, 1)]
    assert result.gaps_withheld is False
    assert {type(g).__name__ for g in result.gaps} == {"NotCharted"}
    assert len(plain.observations) > 0


def test_tester_a_tab_before_the_label_reports_both_the_tab_and_the_pipe_text():
    text = g1(ward(), HEADS).replace("\nData i godz.", "\n\tData i godz.")
    result = parse(text)
    assert sorted(i.code for i in result.report) == ["pipe_text", "tab"]
    assert result.observations == ()
    assert result.gaps_withheld is False


def test_tester_two_tables_apart_are_two_tables_and_pipe_text_between_is_a_notice_only():
    first = g1(ward(), HEADS)
    table = [f"{label} | " + " | ".join(cells) for label, cells in ward()]
    later = [head.replace("15.03", "16.03") for head in HEADS]
    second = "\n".join(["Data i godz. | " + " | ".join(later), *table]) + "\n"
    result = parse(f"{first}\n{PROSE}\n\n{second}")
    ids = {o.observation_id.split(".")[1] for o in result.observations}
    assert ids == {"t1", "t2"}
    assert [i.code for i in result.report if i.code == "pipe_text"] == ["pipe_text"]
    assert "pipe_text" not in {i.code for i in result.errors}


def test_tester_pipe_text_never_withholds_but_an_invisible_cell_does_in_the_same_file():
    # Both rules in one file: the withheld gaps come from the empty cell only.
    text = g1(ward(odd=["18", "\u200b", "22", "28"]), HEADS)
    text = text.replace("\nData i godz.", f"\n{PROSE}\nData i godz.")
    result = parse(text)
    assert sorted(i.code for i in result.report) == ["empty_cell", "pipe_text"]
    assert (result.gaps, result.gaps_withheld) == ((), True)
    clean = parse(g1(ward(), HEADS).replace("\nData i godz.", f"\n{PROSE}\nData i godz."))
    assert [i.code for i in clean.report] == ["pipe_text"]
    assert clean.gaps_withheld is False


# --- Review F8 (2026-11-17): a planned hour on a clock change ----------------------------------


@pytest.mark.parametrize(
    ("days", "reason"),
    [
        (("28.03.2026", "29.03.2026"), "2:30 does not exist on 29.03.2026 (spring)"),
        (("24.10.2026", "25.10.2026"), "2:30 exists twice on 25.10.2026 (autumn)"),
    ],
)
def test_g2_a_planned_hour_on_a_clock_change_withholds_the_row_not_outside_window(days, reason):
    """The dose at a planned hour the clock skips or repeats was never due, so its signed
    entry read as executed outside the window; now the hour is a clock_change, as an
    entry's own time is, and the row's due-dose checks are withheld."""
    first, second = days
    head = f"Nr | Zlecenie | Godz. podania | Zlecono | Odstawiono | {first} | {second}"
    row = f"Z-1 | Lek | 2:30 | {first} 1:00 {DOC} | — | 2:35 {SIGN} | 3:05 {SIGN}"
    period = f"Okres karty: {first} 0:00 - {second} 23:59"
    result = g2_parse("\n".join(["KARTA ZLECEŃ LEKARSKICH", period, head, row]) + "\n")
    assert "executed_outside_window" not in kinds(result), reason
    assert [i.code for i in result.errors] == ["clock_change"], reason
    assert [part.part for part in result.withheld] == ["order"], reason


def test_g2_a_planned_hour_on_an_ordinary_day_is_still_checked():
    head = "Nr | Zlecenie | Godz. podania | Zlecono | Odstawiono | 27.03.2026 | 28.03.2026"
    row = f"Z-1 | Lek | 2:30 | 27.03.2026 1:00 {DOC} | — | 2:35 {SIGN} | 5:05 {SIGN}"
    period = "Okres karty: 27.03.2026 0:00 - 28.03.2026 23:59"
    result = g2_parse("\n".join(["KARTA ZLECEŃ LEKARSKICH", period, head, row]) + "\n")
    assert result.errors == ()
    assert result.withheld == ()
