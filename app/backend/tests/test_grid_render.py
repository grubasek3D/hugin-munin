"""Ingest step 2: the grid rendering ``grid-render-v1`` and its id table (``tech/ingest-v1.md``
3.1, 3.3, 3.4, 4.3, 4.4; style sheet 3.8, the user's conditions B2 and B5).

Golden files in ``tests/fixtures/renderings/`` pin the output for the style sheet's five
worked examples (fixture ``case-grids``), the five grids of case 1 and ``case-t01``. After a
deliberate change of the rendering (a new tag), rewrite them with
``WRITE_RENDERINGS=1 .venv/bin/pytest tests/test_grid_render.py`` and read the diff (a
``HUGIN_`` name would not reach a unit test: ``conftest.py`` clears them).
"""

import os
import random
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

from hugin.case import CaseInput, load_case
from hugin.case.canary import fresh_markers, substitute_markers
from hugin.case.lines import Located, clean_ref
from hugin.case.manifest import RecordSource
from hugin.case.text import PLACEHOLDER, sha256_text
from hugin.case.values import ID_PATTERN
from hugin.core.config import REPO_ROOT
from hugin.grid import GridResult, ReportItem, parse_case, parse_source
from hugin.grid.orders import FIXED_HEADERS
from hugin.grid.render import (
    BLANK_MARK,
    CLOSE,
    OPEN,
    WITHHELD_CHECKS,
    WITHHELD_FILE,
    GridRendering,
    Refused,
    Resolved,
    render_grid,
)

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).parent / "fixtures"
RENDERINGS = FIXTURES / "renderings"
CASES = {
    "case-grids": FIXTURES / "cases" / "case-grids",
    "case-t01": FIXTURES / "cases" / "case-t01",
    "case-01": REPO_ROOT / "testdata" / "cases" / "case-01",
}
LINE_START = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_.-]*)\] ")


@pytest.fixture(scope="module")
def cases() -> dict[str, CaseInput]:
    return {name: load_case(path) for name, path in CASES.items()}


def rendered(case: CaseInput) -> list[tuple[GridResult, GridRendering]]:
    sources = {s.source_id: s for s in case.sources}
    return [
        (result, render_grid(sources[result.source_id], result, case.timezone))
        for result in parse_case(case)
    ]


@pytest.fixture(scope="module")
def renderings(cases) -> dict[str, tuple[GridResult, GridRendering]]:
    return {
        f"{name}-{result.source_id}": (result, rendering)
        for name, case in cases.items()
        for result, rendering in rendered(case)
    }


def source_of(text: str, doc_type: str = "doc.karta_obserwacji", source_id: str = "x1"):
    return RecordSource(
        source_id=source_id,
        source_kind="record",
        doc_type=doc_type,
        content=text,
        content_sha256=sha256_text(text),
        text_normalisation="nfc-lf-v1",
        rendering="grid_wide_v1",
        origin_medium="electronic",
    )


def render(text: str, doc_type: str = "doc.karta_obserwacji", source_id: str = "x1"):
    source = source_of(text, doc_type, source_id)
    result = parse_source(source, "Europe/Warsaw")
    return result, render_grid(source, result, "Europe/Warsaw")


def body(rendering: GridRendering) -> list[str]:
    lines = rendering.text.split("\n")
    return lines[lines.index(OPEN) + 1 : lines.index(CLOSE)]


def line_of(rendering: GridRendering, line_id: str) -> str:
    return next(line for line in body(rendering) if line.startswith(f"[{line_id}] "))


SIGN = "piel. ${p1}"
HEADS = ["15.03.2026 6:00", "15.03.2026 10:00", "15.03.2026 14:00", "15.03.2026 22:00"]


def g1(
    rows: list[tuple[str, list[str]]], *, above: str = "KARTA OBSERWACJI", freq: str = ""
) -> str:
    frequency = freq or "temp., odd. co 4 h od 15.03.2026 6:00"
    lines = [
        above,
        "Okres karty: 15.03.2026 6:00 - 15.03.2026 23:59",
        f"Zlecona częstość pomiarów: {frequency}",
        "",
        " | ".join(["Data i godz.", *HEADS]),
        *(" | ".join([label, *cells]) for label, cells in rows),
    ]
    return "\n".join(lines) + "\n"


WARD = [
    ("temp. [*C]", ["37,4", "37,9", "37,3", "38,9"]),
    ("odd. [/min]", ["18", "20", "22", "28"]),
    ("Podpis", [SIGN] * 4),
]

G2_HEAD = "Nr | Zlecenie | Godz. podania | Zlecono | Odstawiono | 15.03.2026 | 16.03.2026"
DOC = "lek. ${l1}"


def g2(*rows: str, period: str | None = "15.03.2026 8:00 - 16.03.2026 23:59") -> str:
    lines = ["KARTA ZLECEŃ LEKARSKICH", *([f"Okres karty: {period}"] if period else [])]
    return "\n".join([*lines, G2_HEAD, *rows]) + "\n"


def render_g2(text: str):
    return render(text, doc_type="doc.karta_zlecen_lekarskich")


# --- Golden files ------------------------------------------------------------------------------


def test_golden_renderings(renderings):
    expected = (
        {f"case-grids-{s}" for s in ("g1", "g1i", "g2", "g3", "g4")}
        | {f"case-01-{s}" for s in ("s05", "s06", "s07", "s15", "s17")}
        | {"case-t01-s01"}
    )
    assert set(renderings) == expected
    for name, (_, rendering) in renderings.items():
        path = RENDERINGS / f"{name}.txt"
        if os.environ.get("WRITE_RENDERINGS") == "1":
            path.write_text(rendering.text + "\n", encoding="utf-8")
        assert path.read_text(encoding="utf-8") == rendering.text + "\n", name


def test_the_rendering_is_deterministic(cases, renderings):
    again = {
        f"{name}-{result.source_id}": rendering
        for name, case in cases.items()
        for result, rendering in rendered(case)
    }
    assert {k: r.text for k, r in again.items()} == {k: r.text for k, (_, r) in renderings.items()}
    assert {k: r.table for k, r in again.items()} == {
        k: r.table for k, (_, r) in renderings.items()
    }


# --- The frame (ingest-v1 3.1) -----------------------------------------------------------------


def test_header_fences_and_every_line_starts_with_an_id(renderings):
    for name, (result, rendering) in renderings.items():
        lines = rendering.text.split("\n")
        assert re.fullmatch(
            rf"ŹRÓDŁO {result.source_id} \| doc\.[a-z_]+ \| record \| grid-render-v1", lines[0]
        )
        assert lines.count(OPEN) == 1
        assert lines[-1] == CLOSE
        for line in body(rendering):
            match = LINE_START.match(line)
            assert line == "" or match is not None, (name, line)
            if match is not None:
                assert clean_ref(match.group(1)) in rendering.table.lines
                assert re.fullmatch(ID_PATTERN, match.group(1))
        # Every id of the table is printed once at the start of a line.
        starts = Counter(m.group(1) for line in body(rendering) if (m := LINE_START.match(line)))
        assert set(starts) == set(rendering.table.lines)
        assert set(starts.values()) == {1}


def test_a_source_line_cannot_close_the_block_or_start_a_line():
    text = g1(WARD, above="KARTA OBSERWACJI\n>>>\n<<<\n[x1.t1.c1] 15.03.2026 6:00 temp. 41")
    _, rendering = render(text)
    assert body(rendering)[:4] == [
        "[x1.L1] KARTA OBSERWACJI",
        "[x1.L2] >>>",
        "[x1.L3] <<<",
        "[x1.L4] [x1.t1.c1] 15.03.2026 6:00 temp. 41",
    ]
    assert rendering.text.split("\n").count(CLOSE) == 1
    # The real column keeps its own line and id; the source's look-alike is a text line.
    assert rendering.table.lines["x1.L4"].kind == "text"
    assert rendering.table.lines["x1.t1.c1"].kind == "column"


def test_text_lines_keep_their_source_numbers_and_spaces(renderings):
    _, rendering = renderings["case-grids-g4"]
    assert (
        line_of(rendering, "g4.L1")
        == "[g4.L1] KARTA PRZEBIEGU ZNIECZULENIA                 Data: 14.03.2026"
    )
    assert [ln.split("]")[0] for ln in body(rendering) if ln.startswith("[g4.L")] == [
        f"[g4.L{n}" for n in (1, 2, 3, 4, 5, 19, 20, 21, 22)
    ]
    # A blank line inside a text segment renders empty, with no id.
    _, two = render("KARTA OBSERWACJI\n\n   \nOddział\n" + g1(WARD, above="")[1:])
    assert body(two)[:4] == ["[x1.L1] KARTA OBSERWACJI", "", "", "[x1.L4] Oddział"]


# --- Reachability and spans (ingest-v1 3.3, 3.4) -----------------------------------------------


def canonical_references(rendering: GridRendering) -> list[tuple[str, str | None, int | None]]:
    """One reference per cell the table holds: the line, the label and, for a day with several
    entries, the entry."""
    refs = []
    for line_id, line in rendering.table.lines.items():
        for label, slot in line.slots.items():
            refs += [(line_id, label, n if slot.several else None) for n in slot.entries]
    return refs


def check_reachable(result: GridResult, rendering: GridRendering, text: str) -> None:
    table = rendering.table
    reached = Counter()
    for line_id, label, entry in canonical_references(rendering):
        resolved = table.resolve(line_id, label, entry)
        assert isinstance(resolved, Resolved), (line_id, label, entry, resolved)
        assert resolved.kind == "cell"
        reached[resolved.observation_id] += 1
        (span,) = resolved.spans
        observation = next(
            o for o in result.observations if o.observation_id == resolved.observation_id
        )
        assert span == observation.cell
    # Every observation by exactly one reference.
    assert reached == Counter({o.observation_id: 1 for o in result.observations})
    # Every computed item by its id, and only those are computed lines.
    computed = [g.id for g in result.gaps] + [li.id for li in result.longest_intervals]
    computed += [c.id for c in result.order_checks]
    assert sorted(computed) == sorted(
        i for i, line in table.lines.items() if line.kind == "computed"
    )
    # Every span of the table is its source text.
    for line in table.lines.values():
        for span in line.spans:
            assert span.source_id == result.source_id
            assert text[span.char_start : span.char_end] == span.quote
            assert span.content_sha256 == sha256_text(text)
            assert span.quote == span.quote.strip()
        assert line.kind == "computed" or len(line.spans) <= 1


def test_every_observation_and_computed_item_is_reachable(cases, renderings):
    counts = {}
    for name, (result, rendering) in renderings.items():
        case = cases[name.rsplit("-", 1)[0]]
        check_reachable(result, rendering, case.content_of(result.source_id))
        counts[name] = len(result.observations)
    assert counts == {
        "case-grids-g1": 54,
        "case-grids-g1i": 30,
        "case-grids-g2": 32,
        "case-grids-g3": 30,
        "case-grids-g4": 96,
        "case-t01-s01": 24,
        "case-01-s05": 224,
        "case-01-s06": 266,
        "case-01-s07": 40,
        "case-01-s15": 192,
        "case-01-s17": 90,
    }


def test_rendering_and_reachability_hold_on_mutated_grids(cases):
    # The parser's fuzzer, on the worked examples and case 1: whatever the parse gives, the
    # rendering is made, every line starts with an id and every observation is reachable.
    rng = random.Random(5)  # noqa: S311 (a fuzzer's fixed seed, not a secret)
    tokens = ["|", " | ", "—", "—; —", "; ", "[skreślono: ", "] ", "\n", "Z-1", "10:00", "${x}"]
    tokens += ["co 30 min od ", "rano", "nie podano (", "ustnie, wpisano ", "Okres karty: "]
    tokens += ["Wpisano", "temp. [*C]", "15.03.2026 7:10", ">>>", "\n\n", "x" * 300]
    sources = [s for c in cases.values() for s in c.sources if s.rendering == "grid_wide_v1"]
    for _ in range(300):
        source = rng.choice(sources)
        text = source.content or ""
        for _ in range(rng.randint(1, 4)):
            i = rng.randrange(len(text))
            text = text[:i] + rng.choice(tokens) + text[i + rng.randint(0, 5) :]
        text = unicodedata.normalize("NFC", text)
        result, rendering = render(text, doc_type=source.doc_type, source_id=source.source_id)
        check_reachable(result, rendering, text)
        assert all(line == "" or LINE_START.match(line) for line in body(rendering))
        assert (WITHHELD_FILE in rendering.text) == result.gaps_withheld


# --- Resolution (ingest-v1 4.1, 4.3, 4.4) ------------------------------------------------------


def test_resolution_of_each_kind_of_line(renderings):
    result, rendering = renderings["case-grids-g1"]
    table = rendering.table
    text_line = table.resolve("[g1.L3]")
    assert isinstance(text_line, Resolved)
    assert (text_line.kind, text_line.line, text_line.spans[0].quote) == (
        "text",
        3,
        "KARTA OBSERWACJI",
    )
    period = table.resolve("g1.okres")
    assert isinstance(period, Resolved)
    assert period.spans == (result.period.span,)
    spec = table.resolve(" [ g1.f2 ] ")  # spaces and one pair of brackets are dropped
    assert isinstance(spec, Resolved)
    assert spec.spans == (result.specs[1].span,)
    head = table.resolve("g1.t1.c4")
    assert isinstance(head, Resolved)
    assert (head.kind, head.spans[0].quote) == ("head", "15.03.2026 22:00")
    assert head.observation_id == "g1.t1.r1.c4"
    corrected = table.resolve("g1.t1.c3", " temp. ")
    assert isinstance(corrected, Resolved)
    assert corrected.observation_id == "g1.t1.r1.c3"
    # A corrected cell is cited whole, its bracket included (user, question 8).
    assert corrected.spans[0].quote.startswith("[zmieniono: 38,3")
    assert corrected.spans[0].quote.endswith("] 37,3")
    # The label is compared after NFC: a decomposed "ę" finds "tętno".
    pulse = table.resolve("g1.t1.c3", unicodedata.normalize("NFD", "tętno"))
    assert isinstance(pulse, Resolved)
    assert pulse.spans[0].quote == "104"


def test_resolution_refusals(renderings):
    _, s05 = renderings["case-01-s05"]
    table = s05.table
    assert table.resolve("s05.t1.r99", "Zlecenie") == Refused("s05.t1.r99", "unknown_line")
    assert table.resolve("s05.t1.r8", "10.02") == Refused("s05.t1.r8", "unknown_label")
    assert table.resolve("s05.t1.r8") == Refused("s05.t1.r8", "unknown_label")
    # 10.02.2026 has four entries in Z-08: the reference must say which (the B4 probe's miss).
    assert table.resolve("s05.t1.r8", "10.02.2026") == Refused("s05.t1.r8", "entry_needed")
    assert table.resolve("s05.t1.r8", "10.02.2026", 5) == Refused("s05.t1.r8", "unknown_entry")
    third = table.resolve("s05.t1.r8", "10.02.2026", 3)
    assert isinstance(third, Resolved)
    assert third.spans[0].quote == "12:05 nie podano (pacjent na bloku operacyjnym) piel. ${piel_1}"
    # A day of one entry takes no number, or 1.
    for entry in (None, 1):
        one = table.resolve("s05.t1.r6", "10.02.2026", entry)
        assert isinstance(one, Resolved)
        assert one.spans[0].quote == "8:05 piel. ${piel_1}"
    assert table.resolve("s05.t1.r6", "10.02.2026", 2) == Refused("s05.t1.r6", "unknown_entry")
    assert table.labels("s05.t1.r8") == (
        "Zlecenie",
        "Godz. podania",
        "Zlecono",
        "Odstawiono",
        "09.02.2026",
        "10.02.2026",
        "11.02.2026",
        "12.02.2026",
    )
    assert table.labels("s05.L1") == ()
    _, g1r = renderings["case-grids-g1"]
    assert g1r.table.resolve("g1.t1.c3", "temp. [*C]") == Refused("g1.t1.c3", "unknown_label")
    assert g1r.table.resolve("g1.L5") == Refused("g1.L5", "unknown_line")  # the period's line


def test_a_quote_on_a_text_line_is_located_by_quote_locate_v1(renderings):
    _, rendering = renderings["case-grids-g1"]
    found = rendering.text_lines.locate("[g1.L19]", "dnia 20.03.2026 10:12")
    assert isinstance(found, Located)
    assert rendering.text_lines.span(found).quote == "dnia 20.03.2026 10:12"
    # Only the text lines of the text segments are text lines: not the key lines, not a row.
    assert rendering.text_lines.shown == (1, 2, 3, 4, 18, 19)
    assert rendering.text_lines.line("g1.L5") is None  # Okres karty: cited as g1.okres
    assert rendering.text_lines.line("g1.L9") is None  # a table row


def test_computed_lines_resolve_to_their_evidence(renderings):
    result, rendering = renderings["case-grids-g1"]
    table = rendering.table
    missed = table.resolve("g1.mr.f1.202603151800")
    assert isinstance(missed, Resolved)
    assert missed.kind == "computed"
    # The spec and the two neighbouring heads (B4, variant (i)).
    assert [s.quote for s in missed.spans] == [
        "temp., tętno, CTK, odd., SpO2 co 4 h od 15.03.2026 6:00 do 15.03.2026 22:00",
        "15.03.2026 14:00",
        "15.03.2026 22:00",
    ]
    blank = table.resolve("g1.nm.ctk.202603160000")
    assert isinstance(blank, Resolved)
    assert [s.quote for s in blank.spans] == [result.specs[2].span.quote, "—"]
    longest = table.resolve("g1.li.odd")
    assert isinstance(longest, Resolved)
    assert [s.quote for s in longest.spans] == ["15.03.2026 6:00", "15.03.2026 22:00"]
    _, s05 = renderings["case-01-s05"]
    dose = s05.table.resolve("s05.ne.t1r17.202602112200")
    assert isinstance(dose, Resolved)
    assert [s.quote for s in dose.spans] == ["Metronidazol 500 mg i.v. co 8 h", "—"]
    not_given = s05.table.resolve("s05.rn.t1r8.c6e3")
    assert isinstance(not_given, Resolved)
    # The entry's cell holds its reason.
    assert "nie podano (pacjent na bloku operacyjnym)" in not_given.spans[1].quote


# --- B2: withheld gaps are shown as withheld ---------------------------------------------------


def test_b2_a_file_with_withheld_gaps_says_so_and_has_no_gap_line():
    _, whole = render(g1(WARD))
    assert any(" LUKA " in line for line in body(whole))
    assert WITHHELD_FILE not in whole.text
    voided = [
        (label, [*cells[:3], ""]) if label == "odd. [/min]" else (label, cells)
        for label, cells in WARD
    ]
    result, rendering = render(g1(voided))
    assert result.gaps_withheld
    lines = rendering.text.split("\n")
    assert lines[1] == WITHHELD_FILE
    assert lines[2] == OPEN
    assert not any(" LUKA " in line or "NAJDŁUŻSZY" in line for line in body(rendering))
    # A frequency that cannot be used withholds the gaps but keeps the longest intervals.
    result, rendering = render(g1(WARD, freq="temp. co cztery h od 15.03.2026 6:00"))
    assert (result.gaps_withheld, result.gaps) == (True, ())
    assert rendering.text.split("\n")[1] == WITHHELD_FILE
    assert any("NAJDŁUŻSZY ODSTĘP odd." in line for line in body(rendering))
    assert not any(" LUKA " in line for line in body(rendering))


def test_b2_g2_withheld_rows_and_tables_are_marked():
    result, rendering = render_g2(
        g2(
            f"Z-1 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | 10:05 {SIGN}",  # cell_count
            f"Z-6 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — |  | —",  # an empty day cell
            f"Z-7 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | 10:05 {SIGN} | —",
        )
        + "Strona 2\n"
        + G2_HEAD.replace("Godz. podania", "Godziny")
        + f"\nZ-8 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | — | —\n"
    )
    assert [(w.part, w.row, w.line) for w in result.withheld] == [
        ("order", 1, 4),
        ("order", 2, 5),
        ("table", None, 8),
    ]
    lines = rendering.text.split("\n")
    assert lines[1:4] == [
        "UWAGA: wiersz zlecenia w linii 4 nie dał odczytu, ma błąd parsera.",
        "UWAGA: tabela w linii 8 nie dała odczytu, ma błąd parsera.",
        OPEN,
    ]
    # Z-6 kept its observations: its line ends with the mark; Z-7 is judged as usual.
    assert line_of(rendering, "x1.t1.r2").endswith(f" | {WITHHELD_CHECKS}")
    assert WITHHELD_CHECKS not in line_of(rendering, "x1.t1.r3")
    assert "x1.t1.r1" not in rendering.table.lines
    assert WITHHELD_FILE not in rendering.text  # the period is valid: doses are due
    # Without a valid period no dose is due: the B2 line, and the per-entry checks stay.
    result, rendering = render_g2(
        g2(f"Z-1 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | 10:05 | —", period=None)
    )
    assert rendering.text.split("\n")[1] == WITHHELD_FILE
    assert [c.kind for c in result.order_checks] == ["unsigned"]
    assert "SPRAWDZENIE unsigned: [x1.t1.r1] Z-1, wpis: 15.03.2026" in rendering.text


def test_the_g2_examples_have_no_withheld_mark(renderings):
    _, rendering = renderings["case-grids-g2"]
    assert "UWAGA" not in rendering.text


# --- B5: no order time is printed for „—” in Odstawiono -----------------------------------------


def test_b5_odstawiono_blank_has_no_time(renderings):
    for name in ("case-grids-g2", "case-01-s05"):
        result, rendering = renderings[name]
        stopped = {
            o.observation_id.rsplit(".", 1)[0]: o
            for o in result.observations
            if o.parameter_id == "par.zlec_odstawiono"
        }
        for row, observation in stopped.items():
            parts = line_of(rendering, row).split(" | ")
            (part,) = [p for p in parts if p.startswith("Odstawiono: ")]
            if observation.value == "—":
                assert part == f"Odstawiono: {BLANK_MARK}"
                # The order time the parser gave the cell stands only in Zlecono.
                written = observation.time.as_written
                assert [p for p in parts if written in p] == [
                    next(p for p in parts if p.startswith("Zlecono: "))
                ]
            else:
                assert part == f"Odstawiono: {observation.cell.quote}"


# --- G2 planned hours, entry numbers; repeated labels --------------------------------------------


def test_g2_planned_hours_and_entry_numbers(renderings):
    _, rendering = renderings["case-grids-g2"]
    z08 = line_of(rendering, "g2.t1.r2")
    assert (
        "| 15.03.2026: e1 (6:00) „—”; e2 (14:00) 14:05 piel. ${piel_1_inicjaly}; e3 (22:00) „—” |"
        in z08
    )
    assert z08.endswith("| 16.03.2026: „—”")  # a lone „—”: no hour, no number
    assert "| 15.03.2026: (10:00) 10:05 piel. ${piel_1_inicjaly} |" in line_of(
        rendering, "g2.t1.r1"
    )
    # Entries that do not match the planned hours get no hour (the parser matched none).
    _, other = render_g2(
        g2(
            f"Z-1 | Lek | 8:00, 20:00 | 15.03.2026 7:50 {DOC} | — | 9:00 {SIGN} "
            f"| 8:05 {SIGN}; 9:05 {SIGN}; 21:00 {SIGN}"
        )
    )
    assert line_of(other, "x1.t1.r1").endswith(
        f"| 15.03.2026: 9:00 {SIGN} | 16.03.2026: e1 8:05 {SIGN}; e2 9:05 {SIGN}; e3 21:00 {SIGN}"
    )


def test_a_repeated_label_is_numbered_in_every_column():
    rows = [*WARD[:2], ("temp. [*C]", ["—", "36,9", "—", "37,0"]), WARD[2]]
    result, rendering = render(g1(rows))
    assert "duplicate_label" in {i.code for i in result.report}
    for column in range(1, 5):
        line = line_of(rendering, f"x1.t1.c{column}")
        assert "; temp. #2 " in line
        assert line.count("temp. ") == 2
    second = rendering.table.resolve("x1.t1.c2", "temp. #2")
    assert isinstance(second, Resolved)
    assert second.observation_id == "x1.t1.r3.c2"
    # A label written "x #2" in the source is not taken by the numbering.
    rows = [("uwagi", ["a"] * 4), ("uwagi #2", ["b"] * 4), ("uwagi", ["c"] * 4), *WARD]
    _, rendering = render(g1(rows))
    assert line_of(rendering, "x1.t1.c1").startswith(
        "[x1.t1.c1] 15.03.2026 6:00 | uwagi a; uwagi #2 b; uwagi #3 c;"
    )


def test_a_corrected_blank_keeps_its_bracket_and_reads_as_the_blank_mark():
    rows = [("temp. [*C]", ["[zmieniono: 37,4] —", "37,9", "37,3", "38,9"]), *WARD[1:]]
    _, rendering = render(g1(rows))
    assert line_of(rendering, "x1.t1.c1").startswith(
        f"[x1.t1.c1] 15.03.2026 6:00 | temp. [zmieniono: 37,4] {BLANK_MARK};"
    )


# --- D11 (a): the entry delay after the Wpisano cell --------------------------------------------


def test_d11_entry_delay_is_printed_after_wpisano(renderings):
    _, rendering = renderings["case-grids-g1"]
    assert "; Wpisano 16.03.2026 6:50 (wpis po 530 min); Podpis" in line_of(rendering, "g1.t1.c4")
    rows = [*WARD[:2], ("Wpisano", ["15.03.2026 5:50", "—", "15.03.2026 14:00", "x"]), WARD[2]]
    _, early = render(g1(rows))
    assert "; Wpisano 15.03.2026 5:50 (wpis 10 min przed); " in line_of(early, "x1.t1.c1")
    assert f"; Wpisano {BLANK_MARK}; " in line_of(early, "x1.t1.c2")
    assert "; Wpisano 15.03.2026 14:00 (wpis po 0 min); " in line_of(early, "x1.t1.c3")
    assert "; Wpisano x; " in line_of(early, "x1.t1.c4")  # no time, no delay


def test_gap_lines_of_every_shape():
    # not_charted: a parameter of the spec with no row, by the list's first label.
    rows = [("oddech [/min]", ["18", "20", "22", "28"]), ("Podpis", [SIGN] * 4)]
    result, rendering = render(g1(rows, freq="odd., tętno co 4 h od 15.03.2026 6:00"))
    assert line_of(rendering, "x1.nc.tetno") == (
        "[x1.nc.tetno] LUKA not_charted: tętno, zlecenie [x1.f1]; karta nie ma wiersza tego "
        "parametru"
    )
    # The file's own label for a parameter it charts (an alias).
    assert "parametry: oddech; sąsiednie kolumny" in line_of(rendering, "x1.mr.f1.202603151800")
    nc = rendering.table.resolve("x1.nc.tetno")
    assert isinstance(nc, Resolved)
    assert nc.spans == (result.specs[0].span,)
    # empty_column: a paper column left empty names its column and head as evidence.
    rows = [
        ("temp. [*C]", ["37,4", "37,9", "—", "38,9"]),
        ("odd. [/min]", ["18", "20", "—", "28"]),
        ("Podpis", [SIGN, SIGN, "—", SIGN]),
    ]
    text = g1(rows, above="KARTA OBSERWACJI\n[Transkrypcja karty papierowej]")
    paper = source_of(text).model_copy(update={"origin_medium": "paper"})
    result = parse_source(paper, "Europe/Warsaw")
    rendering = render_grid(paper, result, "Europe/Warsaw")
    line = line_of(rendering, "x1.mr.f1.202603151400")
    assert line.startswith("[x1.mr.f1.202603151400] LUKA missed_round (empty_column): ")
    assert line.endswith(
        "sąsiednie kolumny [x1.t1.c2] 15.03.2026 10:00 i [x1.t1.c4] 15.03.2026 22:00; "
        "puste kolumny okna: [x1.t1.c3] 15.03.2026 14:00"
    )
    evidence = rendering.table.resolve("x1.mr.f1.202603151400")
    assert isinstance(evidence, Resolved)
    assert [s.quote for s in evidence.spans][1:] == [HEADS[1], HEADS[3], HEADS[2]]
    # A round with no column after it: the neighbour that is missing is said.
    two = g1([(label, cells[:2]) for label, cells in WARD]).replace(
        " | ".join(["Data i godz.", *HEADS]), " | ".join(["Data i godz.", *HEADS[:2]])
    )
    _, rendering = render(two)
    assert line_of(rendering, "x1.mr.f1.202603151400").endswith(
        "sąsiednia kolumna przed oknem [x1.t1.c2] 15.03.2026 10:00, po oknie brak kolumny"
    )


def test_due_times_print_on_the_case_clock():
    rows = [("temp. [*C]", ["37,0", "37,1"]), ("Podpis", [SIGN] * 2)]
    text = "\n".join(
        [
            "KARTA OBSERWACJI",
            "Okres karty: 29.03.2026 1:00 - 29.03.2026 5:00",
            "Zlecona częstość pomiarów: temp. co 2 h od 29.03.2026 1:00",
            "Data i godz. | 29.03.2026 1:00 | 29.03.2026 5:00",
            *(" | ".join([label, *cells]) for label, cells in rows),
        ]
    )
    _, rendering = render(text + "\n")
    # 1:00 and 2 hours is 4:00 on the ward clock after the spring change.
    assert line_of(rendering, "x1.mr.f1.202603290400").startswith(
        "[x1.mr.f1.202603290400] LUKA missed_round (no_column): zlecenie [x1.f1], runda "
        "należna 29.03.2026 4:00, okno do 29.03.2026 5:00,"
    )


def test_rendering_the_parsers_largest_inputs_stays_fast():
    started = time.monotonic()
    junk = "".join(f"Data i godz. | 15.03.2026 6:00\ntemp. | {i}\n\n" for i in range(3000))
    render(junk)
    heads = [f"15.03.2026 {6 + i // 60}:{i % 60:02}" for i in range(0, 600, 2)]
    text = (
        "KARTA OBSERWACJI\nOkres karty: 15.03.2026 6:00 - 15.03.2026 16:00\n"
        "Zlecona częstość pomiarów: temp. co 1 min od 15.03.2026 6:00\n"
        + " | ".join(["Data i godz.", *heads])
        + "\n"
        + " | ".join(["temp. [*C]", *["37"] * len(heads)])
        + "\n"
    )
    result, rendering = render(text)
    assert len(result.gaps) == 300
    assert len(rendering.table.lines) > 600
    assert time.monotonic() - started < 10


# --- What is not printed ------------------------------------------------------------------------


def test_parser_notices_are_not_printed(renderings):
    result, rendering = renderings["case-grids-g1"]
    assert {i.code for i in result.report} == {"unknown_label", "correction", "entry_delay"}
    for code in ("unknown_label", "correction", "entry_delay"):
        assert code not in rendering.text


def test_only_computed_lines_name_computed_kinds(renderings):
    _, rendering = renderings["case-01-s06"]
    computed = [ln for ln in body(rendering) if " LUKA " in ln or "NAJDŁUŻSZY" in ln]
    assert [ln.split("]")[0][1:] for ln in computed][:3] == [
        "s06.nm.odd.202602111000",
        "s06.nm.odd.202602111400",
        "s06.mr.f3.202602111800",
    ]
    lines = body(rendering)
    assert lines[lines.index(computed[0]) - 1] == ""  # one empty line before them


# --- Canary markers ----------------------------------------------------------------------------


def test_canary_markers_change_only_the_markers(cases):
    for case in cases.values():
        markers = fresh_markers(case)
        marked = substitute_markers(case, markers)
        before = {r.source_id: g for r, g in rendered(case)}
        for result, rendering in rendered(marked):
            original = before[result.source_id]
            substituted = PLACEHOLDER.sub(lambda m, found=markers: found[m.group(1)], original.text)
            assert rendering.text == substituted
            assert list(rendering.table.lines) == list(original.table.lines)
            check_reachable(result, rendering, marked.content_of(result.source_id))


# --- Misuse ------------------------------------------------------------------------------------


def test_render_refuses_a_result_of_another_source(cases):
    case = cases["case-grids"]
    sources = {s.source_id: s for s in case.sources}
    g1r, g2r = parse_case(case)[0], parse_case(case)[2]
    with pytest.raises(ValueError, match="another source"):
        render_grid(sources["g1"], g2r, case.timezone)
    prose = next(s for s in cases["case-01"].sources if s.rendering != "grid_wide_v1")
    with pytest.raises(ValueError, match="not a loaded"):
        render_grid(prose, g1r, case.timezone)


# --- Fixes after review R2 -----------------------------------------------------------------------


def text_ids(rendering: GridRendering) -> dict[int, str]:
    """Source line number to its text-line id, for the lines the rendering shows as text."""
    return {
        line.line: line_id
        for line_id, line in rendering.table.lines.items()
        if line.kind == "text" and line.line is not None
    }


def check_nothing_left_out(result: GridResult, rendering: GridRendering, text: str) -> None:
    """Every source line that holds text is a text line, or the period's or the specs' line,
    or a line of a table that the rendering prints (user, "popołudnie, 4")."""
    lines = text.split("\n")
    starts = [0]
    for line in lines[:-1]:
        starts.append(starts[-1] + len(line) + 1)

    def line_of(offset: int) -> int:
        return max(n for n, start in enumerate(starts, start=1) if start <= offset)

    tables = {line_of(o.cell.char_start) for o in result.observations}
    tables |= {line_of(o.time.span.char_start) for o in result.observations if o.time.span}
    keys = {line_of(s.span.char_start) for s in result.specs}
    if result.period is not None:
        keys.add(line_of(result.period.span.char_start))
    shown = set(text_ids(rendering)) | tables | keys
    left_out = [n for n, line in enumerate(lines, start=1) if line.strip() and n not in shown]
    assert left_out == [], left_out


PAGE_TWO = "Data i godz. | 16.03.2026 2:00 | zła głowa\ntemp. [*C] | 39,9 | 41,0\n"


def test_r2_1_a_label_with_a_no_break_space_is_reachable():
    nbsp, wide = chr(0xA0), chr(0x3000)
    rows = [
        ("temp. [*C]", ["37,4", "37,9", "37,3", "38,9"]),
        (f"uwagi{nbsp}", ["a", "b", "c", "d"]),
        (f"{wide}uwagi", ["e", "f", "g", "h"]),
        (nbsp, ["x", "y", "z", "w"]),
        *WARD[1:],
    ]
    result, rendering = render(g1(rows))
    line = line_of(rendering, "x1.t1.c1")
    assert "; uwagi a; uwagi #2 e; #1 x; odd. 18 /min;" in line
    for label, quote in (("uwagi", "a"), (f"uwagi{nbsp}", "a"), ("uwagi #2", "e"), ("#1", "x")):
        found = rendering.table.resolve("x1.t1.c1", label)
        assert isinstance(found, Resolved), label
        assert found.spans[0].quote == quote
    # The slots are the printed labels, which are their own lookup key.
    assert rendering.table.labels("x1.t1.c1")[:4] == ("temp.", "uwagi", "uwagi #2", "#1")
    check_reachable(result, rendering, g1(rows))


@pytest.mark.parametrize(
    ("change", "unread"),
    [
        # A second Okres karty before the table, and one after it.
        (
            lambda t: t.replace(
                "Zlecona", "Okres karty: 15.03.2026 6:00 - 20.03.2026 23:59\nZlecona"
            ),
            ["Okres karty: 15.03.2026 6:00 - 20.03.2026 23:59"],
        ),
        (
            lambda t: t + "Okres karty: 15.03.2026 6:00 - 20.03.2026 23:59\n",
            ["Okres karty: 15.03.2026 6:00 - 20.03.2026 23:59"],
        ),
        # A frequency line that gives nothing, and one that loses one spec of two.
        (
            lambda t: t.replace("co 4 h od", "co cztery h od"),
            ["Zlecona częstość pomiarów: temp., odd. co cztery h od 15.03.2026 6:00"],
        ),
        (
            lambda t: t.replace(
                "temp., odd. co 4 h od 15.03.2026 6:00",
                "temp. co 4 h od 15.03.2026 6:00; odd. co 2 h noc",
            ),
            ["Zlecona częstość pomiarów: temp. co 4 h od 15.03.2026 6:00; odd. co 2 h noc"],
        ),
        # A row with the wrong number of cells; a cell whose corrections leave no value.
        (lambda t: t.replace("| 37,3 | 38,9", "| 37,3"), ["temp. [*C] | 37,4 | 37,9 | 37,3"]),
        (
            lambda t: t.replace("| 20 |", "| [zmieniono: 20] |"),
            ["odd. [/min] | 18 | [zmieniono: 20] | 22 | 28"],
        ),
        # A table voided by one head it cannot read, on a second page.
        (
            lambda t: t + "Strona 2 z 2\n" + PAGE_TWO,
            ["Data i godz. | 16.03.2026 2:00 | zła głowa", "temp. [*C] | 39,9 | 41,0"],
        ),
        # A prose line with "|"; a line over the grammar's bound.
        (
            lambda t: t.replace(
                "KARTA OBSERWACJI", "KARTA OBSERWACJI\nOddział: Chirurgia | Sala 4"
            ),
            ["Oddział: Chirurgia | Sala 4"],
        ),
        (lambda t: t + "x" * 9000 + " KONIEC\n", ["x" * 9000 + " KONIEC"]),
    ],
)
def test_r2_2_every_line_no_table_covers_is_a_text_line(change, unread):
    text = change(g1(WARD))
    result, rendering = render(text)
    lines = text.split("\n")
    ids = text_ids(rendering)
    for line in unread:
        number = lines.index(line) + 1
        line_id = ids[number]
        assert line_id == f"x1.L{number}"
        assert f"[{line_id}] {line}" in body(rendering)
        # Cited the prose way, through text-lines-v1.
        quote = line[-20:].strip()
        located = rendering.text_lines.locate(line_id, quote)
        assert isinstance(located, Located)
        assert rendering.text_lines.span(located).quote == quote
        found = rendering.table.resolve(line_id)
        assert isinstance(found, Resolved)
        assert found.kind == "text"
        assert [s.quote for s in found.spans] == ([] if len(line) > 8000 else [line.strip()])
    check_nothing_left_out(result, rendering, text)
    check_reachable(result, rendering, text)


def test_r2_2_where_an_unread_line_stands():
    text = g1(WARD).replace("| 37,3 | 38,9", "| 37,3")
    _, rendering = render(text)
    lines = body(rendering)
    # A row the rendered table leaves out follows that table's lines.
    assert (
        lines[lines.index(line_of(rendering, "x1.t1.c4")) + 1]
        == "[x1.L6] temp. [*C] | 37,4 | 37,9 | 37,3"
    )
    # A prose line with "|" stands in its place as a text line. It is no table, since its run
    # has no convention's label at its head (user, 2026-11-12, P4): the card's own table is t1,
    # the key lines after the prose line are read, and the gaps are computed. The parser
    # reports the line (pipe_text), a notice that withholds nothing.
    result, rendering = render(
        g1(WARD).replace("KARTA OBSERWACJI", "KARTA OBSERWACJI\nOddział: Chirurgia | Sala 4")
    )
    assert body(rendering)[:3] == [
        "[x1.L1] KARTA OBSERWACJI",
        "[x1.L2] Oddział: Chirurgia | Sala 4",
        "[x1.okres] Okres karty: 15.03.2026 6:00 - 15.03.2026 23:59",
    ]
    assert "x1.t1.c1" in rendering.table.lines
    assert "x1.t2.c1" not in rendering.table.lines
    assert [(i.code, i.line) for i in result.report] == [("pipe_text", 2)]
    assert result.gaps_withheld is False
    assert [gap.id for gap in result.gaps] == [gap.id for gap in render(g1(WARD))[0].gaps]


def test_r2_2_g2_rows_that_gave_nothing_are_text_lines():
    text = g2(
        f"Z-1 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | 10:05 {SIGN}",  # cell_count
        "Z-2 | Lek | 10:00 | zzz | — | — | —",  # order_time
        f"Z-3 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | 10:05 {SIGN} | —",
    )
    result, rendering = render_g2(text)
    lines = body(rendering)
    assert lines[lines.index(line_of(rendering, "x1.t1.r3")) + 1 :][:2] == [
        f"[x1.L4] Z-1 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | 10:05 {SIGN}",
        "[x1.L5] Z-2 | Lek | 10:00 | zzz | — | — | —",
    ]
    assert rendering.text.split("\n")[1:3] == [
        "UWAGA: wiersz zlecenia w linii 4 nie dał odczytu, ma błąd parsera.",
        "UWAGA: wiersz zlecenia w linii 5 nie dał odczytu, ma błąd parsera.",
    ]
    check_nothing_left_out(result, rendering, text)


def test_r2_2_a_file_that_did_not_parse_is_all_text_lines(cases):
    case = cases["case-grids"]
    source = next(s for s in case.sources if s.source_id == "g1")
    stopped = GridResult(
        source_id="g1",
        convention="G1",
        gaps_withheld=True,
        report=(ReportItem(code="unparsed", line=1, column=1),),
    )
    rendering = render_grid(source, stopped, case.timezone)
    text = case.content_of("g1")
    assert rendering.text.split("\n")[1] == WITHHELD_FILE
    assert len(text_ids(rendering)) == sum(1 for line in text.split("\n") if line.strip())
    check_nothing_left_out(stopped, rendering, text)


def test_r2_2_the_golden_sources_leave_nothing_out(cases, renderings):
    for name, (result, rendering) in renderings.items():
        case = cases[name.rsplit("-", 1)[0]]
        check_nothing_left_out(result, rendering, case.content_of(result.source_id))


def test_r2_3_a_large_g2_renders_in_linear_time():
    cell = "; ".join(["9:00"] * 40)  # forty unsigned entries a day: a check each
    rows = [f"Z-{i} | Lek | doraźnie | 15.03.2026 9:00 {DOC} | — | {cell} | —" for i in range(200)]
    started = time.monotonic()
    result, _ = render_g2(g2(*rows))
    assert len(result.order_checks) == 200 * 40  # one unsigned check per entry
    assert time.monotonic() - started < 10  # about an hour for 1 MiB before the fix


def test_r2_5_verbal_order_write_up_wording():
    def check_line(zlecono: str) -> str:
        _, rendering = render_g2(g2(f"Z-1 | Lek | — | {zlecono} | — | — | —"))
        return next(line for line in body(rendering) if "SPRAWDZENIE verbal_order" in line)

    after = check_line(f"15.03.2026 9:00 ustnie, wpisano 15.03.2026 10:30 {DOC}")
    assert after.endswith("Z-1, wpisano 90 min po zleceniu")
    before = check_line(f"15.03.2026 9:00 ustnie, wpisano 15.03.2026 8:00 {DOC}")
    assert before.endswith("Z-1, wpisano 60 min przed zleceniem")
    missing = check_line(f"15.03.2026 9:00 ustnie {DOC}")
    assert missing.endswith("Z-1, bez czasu wpisania")
    unreadable = check_line(f"15.03.2026 9:00 ustnie, wpisano 15.03.2026 25:00 {DOC}")
    assert unreadable.endswith("Z-1, czas wpisania nieczytelny")


def test_r2_5_a_form_feed_prints_as_a_space():
    rows = [("uwagi", ["a\x0cb", "—", "—", "—"]), *WARD]
    text = g1(rows, above="KARTA OBSERWACJI\x0cStrona 2")
    result, rendering = render(text)
    assert "\x0c" not in rendering.text
    assert line_of(rendering, "x1.L1") == "[x1.L1] KARTA OBSERWACJI Strona 2"
    assert "| uwagi a b; temp." in line_of(rendering, "x1.t1.c1")
    # The source text and every span keep the form feed.
    whole = rendering.table.resolve("x1.L1")
    assert isinstance(whole, Resolved)
    assert whole.spans[0].quote == "KARTA OBSERWACJI\x0cStrona 2"
    cell = rendering.table.resolve("x1.t1.c1", "uwagi")
    assert isinstance(cell, Resolved)
    assert cell.spans[0].quote == "a\x0cb"
    check_reachable(result, rendering, text)


def test_r2_7_the_second_pass_of_an_autumn_hour_says_so():
    rows = [("temp. [*C]", ["37,0", "37,1"]), ("Podpis", [SIGN] * 2)]
    text = "\n".join(
        [
            "KARTA OBSERWACJI",
            "Okres karty: 25.10.2026 1:00 - 25.10.2026 4:00",
            "Zlecona częstość pomiarów: temp. co 30 min od 25.10.2026 1:00",
            "Data i godz. | 25.10.2026 1:00 | 25.10.2026 4:00",
            *(" | ".join([label, *cells]) for label, cells in rows),
        ]
    )
    _, rendering = render(text + "\n")
    first = line_of(rendering, "x1.mr.f1.202610250200")
    second = line_of(rendering, "x1.mr.f1.202610250200b")
    assert "runda należna 25.10.2026 2:00, okno do 25.10.2026 2:30," in first
    assert (
        "runda należna 25.10.2026 2:00 (po zmianie czasu), okno do 25.10.2026 2:30 "
        "(po zmianie czasu)," in second
    )
    assert "okno do 25.10.2026 2:00 (po zmianie czasu)," in line_of(
        rendering, "x1.mr.f1.202610250230"
    )


def test_r2_10_resolve_names_what_it_ignored(renderings):
    _, rendering = renderings["case-grids-g1"]
    table = rendering.table
    assert table.resolve("g1.L3").ignored == ()
    assert table.resolve("g1.L3", "temp.", 2).ignored == ("label", "entry")
    assert table.resolve("g1.f1", "x").ignored == ("label",)
    assert table.resolve("g1.mr.f1.202603151800", None, 1).ignored == ("entry",)
    assert table.resolve("g1.t1.c1", None, 1).ignored == ("entry",)
    assert table.resolve("g1.t1.c1", "temp.", 1).ignored == ("entry",)
    assert table.resolve("g1.t1.c1", "temp.").ignored == ()
    _, s05 = renderings["case-01-s05"]
    assert s05.table.resolve("s05.t1.r8", "10.02.2026", 3).ignored == ()


def test_r2_11_equal_evidence_spans_are_given_once():
    # Zlecenie gave nothing: the verbal order names Zlecono, which is also the order's cell.
    result, rendering = render_g2(g2("Z-1 |  | — | 15.03.2026 9:00 ustnie | — | — | —"))
    (verbal,) = [c for c in result.order_checks if c.kind == "verbal_order"]
    assert verbal.order_id == verbal.observation_ids[0] == "x1.t1.r1.c3"
    found = rendering.table.resolve(verbal.id)
    assert isinstance(found, Resolved)
    assert [s.quote for s in found.spans] == ["15.03.2026 9:00 ustnie"]


def test_r2_11_entry_numbers_come_from_the_ids_not_from_their_place():
    day = f"6:05 {SIGN};  ; 22:10 {SIGN}"  # the second entry gives nothing
    result, rendering = render_g2(
        g2(f"Z-1 | Lek | 6:00, 14:00, 22:00 | 15.03.2026 5:00 {DOC} | — | {day} | —")
    )
    assert [o.observation_id for o in result.observations][-3:-1] == [
        "x1.t1.r1.c5.e1",
        "x1.t1.r1.c5.e3",
    ]
    line = line_of(rendering, "x1.t1.r1")
    assert f"| 15.03.2026: e1 (6:00) 6:05 {SIGN}; e3 (22:00) 22:10 {SIGN} |" in line
    assert line.endswith(f" | {WITHHELD_CHECKS}")
    table = rendering.table
    assert table.resolve("x1.t1.r1", "15.03.2026", 2) == Refused("x1.t1.r1", "unknown_entry")
    third = table.resolve("x1.t1.r1", "15.03.2026", 3)
    assert isinstance(third, Resolved)
    assert third.observation_id == "x1.t1.r1.c5.e3"


# --- P4 and P5 (user, 2026-11-12) -------------------------------------------------------------


def test_p4_a_run_under_no_label_renders_as_text_lines():
    # A header label written another way makes the whole run text (P4): each of its lines is
    # an ordinary text line, cited the prose way, and none is left out.
    text = g1(WARD).replace("Data i godz.", "Godzina")
    result, rendering = render(text)
    assert result.observations == ()
    lines = text.split("\n")
    ids = text_ids(rendering)
    for number in range(5, 9):  # the header and the three rows
        line_id = ids[number]
        assert f"[{line_id}] {lines[number - 1]}" in body(rendering)
        found = rendering.table.resolve(line_id)
        assert isinstance(found, Resolved)
        assert (found.kind, [s.quote for s in found.spans]) == ("text", [lines[number - 1]])
    assert not any(line_id.startswith("x1.t") for line_id in rendering.table.lines)
    check_nothing_left_out(result, rendering, text)


@pytest.mark.parametrize("tail", ["\u00a0", "\u200b", "\u00a0\u200b", "\ufeff"])
def test_p5_a_blank_with_an_invisible_character_reads_as_the_blank_mark(tail):
    rows = [
        ("temp. [*C]", ["37,4", "37,9", "37,3", "38,9"]),
        ("odd. [/min]", ["18", "—" + tail, f"[zmieniono: 22] {tail}—", "28"]),
        ("Podpis", [SIGN] * 4),
    ]
    text = g1(rows)
    result, rendering = render(text)
    # The mark alone, with no unit and without the invisible characters: what the parser
    # counted (a not_measured gap), as for a plain „—”.
    assert f"; odd. {BLANK_MARK}; " in line_of(rendering, "x1.t1.c2")
    assert f"; odd. [zmieniono: 22] {BLANK_MARK}; " in line_of(rendering, "x1.t1.c3")
    assert any("LUKA not_measured: odd." in line for line in body(rendering))
    # Cited as a whole cell, the invisible characters included: the span is the cell (3.2.3).
    for column, cell in ((2, "—" + tail), (3, f"[zmieniono: 22] {tail}—")):
        found = rendering.table.resolve(f"x1.t1.c{column}", "odd.")
        assert isinstance(found, Resolved)
        assert [s.quote for s in found.spans] == [cell]
    order = g2(f"Z-1 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | —{tail} | —{tail} | 10:05 {SIGN}")
    result, rendering = render_g2(order)
    line = line_of(rendering, "x1.t1.r1")
    assert f"Odstawiono: {BLANK_MARK} | 15.03.2026: {BLANK_MARK} | " in line
    assert [c.kind for c in result.order_checks] == ["not_executed"]
    found = rendering.table.resolve("x1.t1.r1", "15.03.2026")
    assert isinstance(found, Resolved)
    assert [s.quote for s in found.spans] == ["—" + tail]


# --- G1 questions 1 and 2 (user, 2026-11-12) ----------------------------------------------------


def test_g1q1_lines_glued_above_a_header_render_as_text_and_the_table_as_columns():
    glued = "Oddział: Chirurgia | Sala 4"
    text = g1(WARD).replace("\nData i godz.", f"\n{glued}\nData i godz.")
    result, rendering = render(text)
    _, plain = render(g1(WARD))
    number = text.split("\n").index(glued) + 1
    assert f"[{text_ids(rendering)[number]}] {glued}" in body(rendering)
    for column in range(1, 5):  # the table is whole: the same column lines as without it
        assert line_of(rendering, f"x1.t1.c{column}") == line_of(plain, f"x1.t1.c{column}")
    assert [i.code for i in result.report] == ["pipe_text"]  # not printed (notices never are)
    assert not any("pipe_text" in line for line in body(rendering))
    check_nothing_left_out(result, rendering, text)
    check_reachable(result, rendering, text)


@pytest.mark.parametrize("empty", ["\u00a0", "\u200b", "\u00a0\u200b", "\ufeff"])
def test_g1q2_a_cell_of_invisible_characters_only_renders_as_an_empty_cell(empty):
    # The cell gives nothing, as a cell with no text: no value in its column line, the row is
    # still printed whole (no text line for it), and the file's gaps are withheld.
    rows = [WARD[0], ("odd. [/min]", ["18", empty, "22", "28"]), WARD[2]]
    result, rendering = render(g1(rows))
    plain_result, plain = render(g1([WARD[0], ("odd. [/min]", ["18", "", "22", "28"]), WARD[2]]))
    assert body(rendering) == body(plain)
    assert [i.code for i in result.report] == [i.code for i in plain_result.report]
    assert "odd." not in line_of(rendering, "x1.t1.c2")
    assert not any(line.startswith("[x1.L") and "odd." in line for line in body(rendering))
    check_nothing_left_out(result, rendering, g1(rows))
    order = g2(f"Z-1 | Lek | 10:00 | 15.03.2026 9:00 {DOC} | — | 10:05 {SIGN}; {empty} | —")
    result, rendering = render_g2(order)
    assert "empty_cell" in [i.code for i in result.report]
    check_nothing_left_out(result, rendering, order)


# --- What the rendering prints for each cell (IdTable.printed, the value echo measure) ----------


def check_printed(rendering: GridRendering) -> None:
    """Every cell has its printed words, and they stand in its line right after its label,
    column name or day head (and a day entry's ``eN`` and planned hour)."""
    table = rendering.table
    seen = set()
    for line_id, label, entry in canonical_references(rendering):
        resolved = table.resolve(line_id, label, entry)
        assert isinstance(resolved, Resolved)
        assert resolved.observation_id is not None
        words = table.printed[resolved.observation_id]
        seen.add(resolved.observation_id)
        line = line_of(rendering, line_id)
        if table.lines[line_id].kind == "column":
            assert f" {label} {words};" in line.replace(" | ", " ; ", 1) + ";"
            continue
        if label in FIXED_HEADERS:
            assert f" | {label}: {words} |" in line + " |"
            continue
        day = line.split(f" | {label}: ", 1)[1].split(" | ")[0]
        piece = day if entry is None else day.split(f"e{entry} ", 1)[1]
        piece = re.sub(r"^\([0-9:]+\) ", "", piece)  # a planned hour
        assert piece == words if entry is None else piece.startswith(words)
    assert seen == set(table.printed)


def printed_at(rendering: GridRendering, line_id: str, label: str, entry: int | None = None):
    resolved = rendering.table.resolve(line_id, label, entry)
    assert isinstance(resolved, Resolved)
    assert resolved.observation_id is not None
    return rendering.table.printed[resolved.observation_id]


def test_the_id_table_keeps_what_the_rendering_prints_for_each_cell(renderings):
    for _, rendering in renderings.values():
        check_printed(rendering)
    g1_rendering = renderings["case-grids-g1"][1]
    # D11: the entry delay; a correction first, then the value and its unit; a blank, no unit.
    assert printed_at(g1_rendering, "g1.t1.c4", "Wpisano") == "16.03.2026 6:50 (wpis po 530 min)"
    assert printed_at(g1_rendering, "g1.t1.c3", "temp.") == (
        "[zmieniono: 38,3 — data: 15.03.2026 14:20; osoba: piel. ${piel_1_inicjaly}] 37,3 *C"
    )
    assert printed_at(g1_rendering, "g1.t1.c2", "odd.") == BLANK_MARK
    # A day entry without its eN and planned hour.
    g2_rendering = renderings["case-grids-g2"][1]
    assert printed_at(g2_rendering, "g2.t1.r2", "15.03.2026", 2) == "14:05 piel. ${piel_1_inicjaly}"


def test_printed_words_keep_no_form_feed():
    rows = [("uwagi", ["a\x0cb", "—", "—", "—"]), *WARD]
    _, rendering = render(g1(rows))
    resolved = rendering.table.resolve("x1.t1.c1", "uwagi")
    assert isinstance(resolved, Resolved)
    assert resolved.observation_id is not None
    assert rendering.table.printed[resolved.observation_id] == "a b"
    check_printed(rendering)
