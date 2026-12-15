"""Step IN11 with P11 and P12 (``ingest-resolve-v2``; design note ``tech/in11-grid-content-v1.md``,
user decisions D130, D156 and D172 of 2026-11-15).

No model is called. (a) A quote on a column line without a label, located in the line's
printed words and resolved to the cells it touches (``IdTable.locate``); (b) the value check
through the resolver: the checked text, the correction message, the drop after the
correction call, the counts and the run record's new fields; P11 and P12 on the time rules;
and the canary case end to end on the fake model.

The real answer is the canary model's to ``g1`` in call ``8978b3d3bd36496d80f8577808ac06a2``
(run ``20261114T032431Z-0f2500``), with the run's markers turned back into the case files'
placeholders: the canary case is synthetic.
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from hugin.case import CaseInput, load_case
from hugin.case.lines import prepare_quote
from hugin.case.manifest import RecordSource
from hugin.case.text import sha256_text
from hugin.cite import OwnedSpan, check_spans, check_stored
from hugin.core.config import REPO_ROOT
from hugin.grid import parse_source, render_grid
from hugin.grid.render import IdTable, Resolved, Unlocated
from hugin.ingest import (
    CORRECTION_HEAD,
    REASONS,
    RESOLVER,
    CorrectedFacts,
    DocumentFacts,
    DocumentResolver,
    correction_message,
)
from hugin.ingest import answer as answer_module
from hugin.ingest import prompts as ingest_prompts
from hugin.ingest.answer import TimeFailure
from hugin.ingest.closing import record_lines
from hugin.ingest.document import sum_tallies
from hugin.ingest.record import Reference, SourceRun, Versions, read_record
from hugin.ingest.run import ingest, source_line
from tests.test_grid_render import cases, renderings  # noqa: F401
from tests.test_ingest_budget import FakeModel, make_provider
from tests.test_ingest_run import CLOCK, MemoryStore

pytestmark = pytest.mark.unit

CANARY = REPO_ROOT / "testdata" / "canary" / "case-canary"
CASE_01 = REPO_ROOT / "testdata" / "cases" / "case-01"
TZ = "Europe/Warsaw"
CET = timezone(timedelta(hours=1))


# --- The real answer (call 8978b3d3…, markers back to placeholders) -------------------------------

REAL_G1 = [
    {
        "kind": "observation",
        "statement": "Pielęgniarka zmierzyła temperaturę 37,4°C i tętno 112 uderzeń na minutę.",
        "evidence": [
            {"line": "g1.t1.c1", "quote": "11.02.2026 22:00 | temp. 37,4 *C; tętno 112 ud./min"}
        ],
        "when": {
            "as_written": "11.02.2026 22:00",
            "local": "2026-02-11T22:00",
            "precision": "minute",
            "approximate": False,
        },
    },
    {
        "kind": "documentation_act",
        "statement": "Pielęgniarka dokonała wpisu obserwacji o godzinie 22:08.",
        "evidence": [{"line": "g1.t1.c1", "quote": "Wpisano 11.02.2026 22:08"}],
        "when": {
            "as_written": "11.02.2026 22:08",
            "local": "2026-02-11T22:08",
            "precision": "minute",
            "approximate": False,
        },
    },
    {
        "kind": "deterioration_sign",
        "statement": "Pielęgniarka zmierzyła temperaturę 38,9°C i tętno 124 uderzeń na minutę.",
        "evidence": [
            {"line": "g1.t1.c2", "quote": "12.02.2026 0:15 | temp. 38,9 *C; tętno 124 ud./min"}
        ],
        "when": {
            "as_written": "12.02.2026 0:15",
            "local": "2026-02-12T00:15",
            "precision": "minute",
            "approximate": False,
        },
    },
    {
        "kind": "consultation",
        "statement": "Pielęgniarka wezwała lekarza.",
        "evidence": [{"line": "g1.t1.c2", "quote": "uwagi lek. ${lekarz_1} wezwany"}],
        "when": {
            "as_written": "12.02.2026 0:15",
            "local": "2026-02-12T00:15",
            "precision": "minute",
            "approximate": False,
        },
    },
    {
        "kind": "communication_with_family",
        "statement": "Pielęgniarka powiadomiła córkę pacjenta.",
        "evidence": [{"line": "g1.t1.c2", "quote": "córka (${osoba_bliska_1}) powiadomiona"}],
        "when": {
            "as_written": "12.02.2026 0:15",
            "local": "2026-02-12T00:15",
            "precision": "minute",
            "approximate": False,
        },
    },
    {
        "kind": "documentation_act",
        "statement": "Pielęgniarka dokonała wpisu obserwacji o godzinie 0:21.",
        "evidence": [{"line": "g1.t1.c2", "quote": "Wpisano 12.02.2026 0:21"}],
        "when": {
            "as_written": "12.02.2026 0:21",
            "local": "2026-02-12T00:21",
            "precision": "minute",
            "approximate": False,
        },
    },
]


@pytest.fixture(scope="module")
def canary() -> CaseInput:
    return load_case(CANARY)


def grid_of(case: CaseInput, source_id: str) -> tuple[Any, DocumentResolver]:
    source = next(s for s in case.sources if s.source_id == source_id)
    result = parse_source(source, case.timezone)
    rendering = render_grid(source, result, case.timezone)
    return result, DocumentResolver.grid(source, result, rendering, case.timezone)


@pytest.fixture(scope="module")
def g1(canary) -> tuple[Any, DocumentResolver]:
    return grid_of(canary, "g1")


def table_of(resolver: DocumentResolver) -> IdTable:
    assert resolver.table is not None
    return resolver.table


def answer(*facts: dict[str, Any]) -> DocumentFacts:
    return DocumentFacts.model_validate({"facts": list(facts)})


def fact(*evidence: dict[str, Any], statement: str = "Fakt z karty.", **fields: Any):
    return {"kind": "other", "statement": statement, "evidence": list(evidence), **fields}


def when(as_written: str, local: str, precision: str = "minute") -> dict[str, Any]:
    return {"as_written": as_written, "local": local, "precision": precision, "approximate": False}


def x1(text: str) -> tuple[Any, DocumentResolver]:
    """A synthetic observation chart ``x1``."""
    source = RecordSource(
        source_id="x1",
        source_kind="record",
        doc_type="doc.karta_obserwacji",
        content=text,
        content_sha256=sha256_text(text),
        text_normalisation="nfc-lf-v1",
        rendering="grid_wide_v1",
        origin_medium="electronic",
    )
    result = parse_source(source, TZ)
    return result, DocumentResolver.grid(source, result, render_grid(source, result, TZ), TZ)


def chart(heads: list[str], *rows: tuple[str, list[str]]) -> str:
    lines = ["KARTA OBSERWACJI", f"Okres karty: {heads[0]} - 16.03.2026 23:59", ""]
    lines.append(" | ".join(["Data i godz.", *heads]))
    lines += [" | ".join([label, *cells]) for label, cells in rows]
    return "\n".join(lines) + "\n"


# --- (a) IdTable.locate --------------------------------------------------------------------------


def test_head_only_head_and_cells_and_glue_only(g1):
    result, resolver = g1
    table = table_of(resolver)
    by_id = {o.observation_id: o for o in result.observations}
    head = table.locate("g1.t1.c2", "12.02.2026 0:15")
    assert isinstance(head, Resolved)
    assert (head.kind, head.observation_ids, head.located) == ("head", ("g1.t1.r1.c2",), True)
    assert head.spans == table.resolve("g1.t1.c2").spans
    # The head and two values: the two cells, whole; the head is not cited as well.
    both = table.locate("g1.t1.c1", "11.02.2026 22:00 | temp. 37,4 *C; tętno 112 ud./min")
    assert isinstance(both, Resolved)
    assert both.kind == "cell"
    assert both.observation_ids == ("g1.t1.r1.c1", "g1.t1.r2.c1")
    assert both.spans == (by_id["g1.t1.r1.c1"].cell, by_id["g1.t1.r2.c1"].cell)
    for glue in ("tętno", "*C", "; ", " | ", "ud./min", "(wpis po 8 min)", "Podpis"):
        assert table.locate("g1.t1.c1", glue) == Unlocated("g1.t1.c1", "no_cell"), glue


def test_a_separator_inside_a_value_belongs_to_the_value(g1):
    _, resolver = g1
    found = table_of(resolver).locate("[g1.t1.c2]", "wezwany; córka")
    assert isinstance(found, Resolved)
    assert found.observation_ids == ("g1.t1.r3.c2",)


def test_a_quote_unique_in_another_column_is_not_taken(g1):
    _, resolver = g1
    table = table_of(resolver)
    assert table.locate("g1.t1.c1", "38,9") == Unlocated("g1.t1.c1", "not_in_line")
    assert table.locate("g1.t1.c1", " ") == Unlocated("g1.t1.c1", "not_in_line")


def test_whitespace_runs_match_across_the_separators(g1):
    _, resolver = g1
    found = table_of(resolver).locate("g1.t1.c1", "22:00   |\ttemp.  37,4")
    assert isinstance(found, Resolved)
    assert found.observation_ids == ("g1.t1.r1.c1",)


def test_nfd_quote_is_read_as_nfc(g1):
    _, resolver = g1
    decomposed = "córka".replace("ó", "o" + chr(0x301))
    assert decomposed != "córka"
    found = table_of(resolver).locate("g1.t1.c2", f"{decomposed} (")
    assert isinstance(found, Resolved)
    assert found.observation_ids == ("g1.t1.r3.c2",)


def test_a_correction_bracket_is_part_of_its_cell():
    case = load_case(CASE_01)
    result, resolver = grid_of(case, "s06")
    corrected = next(o for o in result.observations if o.observation_id == "s06.t1.r1.c9")
    found = table_of(resolver).locate("s06.t1.c9", "38,4")
    assert isinstance(found, Resolved)
    assert found.spans == (corrected.cell,)
    assert found.spans[0].quote.startswith("[zmieniono: 38,4")


def test_occurrences_in_one_cell_locate_and_in_two_cells_do_not():
    heads = ["15.03.2026 22:00", "16.03.2026 0:15"]
    text = chart(
        heads,
        ("SpO2 [%]", ["96", "95"]),
        ("tętno [ud./min]", ["96", "90"]),
        ("uwagi", ["kontrola 14:25, ponownie 14:25", "—"]),
        ("Wpisano", ["15.03.2026 22:00", "16.03.2026 0:20"]),
        ("Podpis", ["piel. ${p1}"] * 2),
    )
    result, resolver = x1(text)
    assert result.errors == ()
    table = table_of(resolver)
    once = table.locate("x1.t1.c1", "14:25")
    assert isinstance(once, Resolved)
    assert once.observation_ids == ("x1.t1.r3.c1",)
    assert table.locate("x1.t1.c1", "96") == Unlocated("x1.t1.c1", "several_cells")
    # In the head and in a value: two places that name different things.
    assert table.locate("x1.t1.c1", "22:00") == Unlocated("x1.t1.c1", "several_cells")
    # A printed „—” is the blank cell's value.
    blank = table.locate("x1.t1.c2", "—")
    assert isinstance(blank, Resolved)
    assert blank.observation_ids == ("x1.t1.r3.c2",)


def test_a_repeated_label_is_glue_and_a_form_feed_reads_as_a_space():
    heads = ["15.03.2026 22:00", "16.03.2026 0:15"]
    text = chart(
        heads,
        ("temp. [*C]", ["37,4", "37,9"]),
        ("temp. [*C]", ["37,5", "38,0"]),
        ("uwagi", ["opis\x0cdalej", "—"]),
        ("Podpis", ["piel. ${p1}"] * 2),
    )
    _, resolver = x1(text)
    table = table_of(resolver)
    assert "temp. #2 37,5 *C" in table.lines["x1.t1.c1"].printed
    assert table.locate("x1.t1.c1", "#2") == Unlocated("x1.t1.c1", "no_cell")
    found = table.locate("x1.t1.c1", "opis dalej")
    assert isinstance(found, Resolved)
    (cell,) = found.spans
    assert cell.quote == "opis\x0cdalej"  # the source's text, form feed kept


def test_locate_searches_column_lines_only(g1):
    _, resolver = g1
    with pytest.raises(ValueError, match="column lines only"):
        table_of(resolver).locate("g1.okres", "22:00")
    with pytest.raises(ValueError, match="column lines only"):
        table_of(resolver).locate("g1.L1", "SZPITAL")


def test_resolve_is_unchanged_a_label_decides_and_other_lines_keep_their_rule(g1):
    _, resolver = g1
    table = table_of(resolver)
    head = table.resolve("g1.t1.c1")
    assert isinstance(head, Resolved)
    assert (head.kind, head.located) == ("head", False)
    item = resolver.resolve(
        answer(
            fact(
                {"line": "g1.t1.c1", "label": "tętno", "quote": "37,4"},  # the label decides
                {"line": "g1.okres", "quote": "22:00"},
                {"line": "g1.li.temp", "quote": "135 min"},
            )
        )
    ).facts[0]
    assert [(p.kind, p.observation_id, p.quote_ignored, p.located) for p in item.provenance] == [
        ("cell", "g1.t1.r2.c1", True, False),
        ("keyline", None, True, False),
        ("computed", None, True, False),
    ]
    order = load_case(CASE_01)
    _, s05 = grid_of(order, "s05")
    refused = s05.resolve(answer(fact({"line": "s05.t1.r3", "quote": "Zlecono"}))).facts[0]
    assert [f.code for f in refused.ref_failures] == ["unknown_label"]


def test_every_unique_printed_value_locates_its_cell_and_passes_checks_1_to_5(renderings):  # noqa: F811
    located = 0
    for name, (result, rendering) in renderings.items():
        table = rendering.table
        cells = {o.observation_id: o for o in result.observations}
        owned = []
        for line_id, line in table.lines.items():
            if line.kind != "column":
                continue
            for segment in line.segments:
                if segment.observation_id is None:
                    continue
                value = line.printed[segment.start : segment.end]
                quote = prepare_quote(value)
                if not quote or line.printed.count(quote) != 1:
                    continue
                found = table.locate(line_id, quote)
                assert isinstance(found, Resolved), (name, line_id, segment)
                assert found.observation_ids == (segment.observation_id,), (name, line_id)
                assert found.spans == (cells[segment.observation_id].cell,)
                owned.append(
                    OwnedSpan(
                        owner="f.x.001", index=len(owned) + 1, span=found.spans[0], role="citation"
                    )
                )
        located += len(owned)
        if owned:
            case_name = name.rsplit("-", 1)[0]
            case = load_case(_CASE_PATHS[case_name])
            assert check_spans(case, owned, name="stored").failures == (), name
    assert located > 400  # 453 when written


_CASE_PATHS = {
    "case-grids": Path(__file__).parent / "fixtures" / "cases" / "case-grids",
    "case-t01": Path(__file__).parent / "fixtures" / "cases" / "case-t01",
    "case-01": CASE_01,
}


# --- (a) and (b) on the real answer --------------------------------------------------------------


def test_the_real_g1_answer_resolves_as_the_design_says(g1):
    result, resolver = g1
    by_id = {o.observation_id: o for o in result.observations}
    resolution = resolver.resolve(answer(*REAL_G1))
    cited = [
        (p.kind, p.observation_ids, p.located, p.quote_ignored)
        for f in resolution.facts
        for p in f.provenance
    ]
    assert cited == [
        ("cell", ("g1.t1.r1.c1", "g1.t1.r2.c1"), True, False),
        ("cell", ("g1.t1.r4.c1",), True, False),
        ("cell", ("g1.t1.r1.c2", "g1.t1.r2.c2"), True, False),
        ("cell", ("g1.t1.r3.c2",), True, False),
        ("cell", ("g1.t1.r3.c2",), True, False),
        ("cell", ("g1.t1.r4.c2",), True, False),
    ]
    assert [f.citations for f in resolution.facts][1] == (by_id["g1.t1.r4.c1"].cell,)
    times = [f.effective for f in resolution.facts]
    assert all(t is not None for t in times)
    assert [t.start for t in times if t is not None] == [
        datetime(2026, 2, 11, 22, 0, tzinfo=CET),
        datetime(2026, 2, 11, 22, 8, tzinfo=CET),
        datetime(2026, 2, 12, 0, 15, tzinfo=CET),
        datetime(2026, 2, 12, 0, 15, tzinfo=CET),
        datetime(2026, 2, 12, 0, 15, tzinfo=CET),
        datetime(2026, 2, 12, 0, 21, tzinfo=CET),
    ]
    # Facts 2 and 6 take the time written in the cell (P12's cell-text rule now fires).
    wrote = [times[1], times[5]]
    assert [(t.basis, t.span) for t in wrote if t is not None] == [
        ("stated_in_text", by_id["g1.t1.r4.c1"].cell),
        ("stated_in_text", by_id["g1.t1.r4.c2"].cell),
    ]
    assert [f.values.values for f in resolution.facts] == [2, 1, 2, 0, 0, 1]
    assert all(f.value_failures == () and f.kept for f in resolution.facts)
    assert correction_message(resolution) is None
    tally = resolution.tally()
    assert (tally.quotes_located, tally.quotes_unlocated, tally.quotes_ignored) == (6, {}, 0)
    assert (tally.values_checked, tally.units_unchecked, tally.kept) == (6, 0, 6)


def test_the_real_g1_answer_without_the_rule_fails_four(g1, monkeypatch):
    _, resolver = g1

    def nowhere(_table: IdTable, line: str, _quote: str) -> Unlocated:
        return Unlocated(line, "not_in_line")

    monkeypatch.setattr(IdTable, "locate", nowhere)
    resolution = resolver.resolve(answer(*REAL_G1))
    assert [p.kind for f in resolution.facts for p in f.provenance] == ["head"] * 6
    assert [f.drop_reason for f in resolution.facts] == [
        "value_not_in_evidence",
        "value_not_in_evidence",
        "value_not_in_evidence",
        None,
        None,
        "value_not_in_evidence",
    ]
    # Facts 2 and 6 keep the column's time, as before IN11.
    assert [f.effective.as_written for f in resolution.facts if f.effective] == [
        "11.02.2026 22:00",
        "11.02.2026 22:00",
        "12.02.2026 0:15",
        "12.02.2026 0:15",
        "12.02.2026 0:15",
        "12.02.2026 0:15",
    ]
    assert resolution.tally().quotes_unlocated == {"not_in_line": 6}


# --- (b) the checked text ------------------------------------------------------------------------


def test_head_words_delays_and_computed_words_are_checked_text(g1):
    _, resolver = g1
    resolution = resolver.resolve(
        answer(
            fact({"line": "g1.t1.c1", "label": "temp."}, statement="Temp. 37,4 *C o 22:00."),
            fact({"line": "g1.t1.c1", "label": "Wpisano"}, statement="Wpis 8 min po 22:00."),
            fact({"line": "g1.li.temp"}, statement="Najdłuższy odstęp 135 min po 22:00."),
            fact({"line": "g1.t1.c1"}, statement="Kolumna 11.02.2026 o 22:00."),
        )
    )
    assert [f.value_failures for f in resolution.facts] == [()] * 4
    assert [f.values.values for f in resolution.facts] == [2, 2, 2, 2]


def test_a_column_readout_with_a_colon_after_its_time_passes(g1):
    # Review fix 2026-11-17: "o 11.02.2026 22:00: temp. …" was read as the numbers 22 and 00,
    # so a column readout failed the value check although its column holds every number.
    _, resolver = g1
    readout = fact(
        {"line": "g1.t1.c1", "quote": "11.02.2026 22:00 | temp. 37,4 *C; tętno 112 ud./min"},
        statement="Pomiar o 11.02.2026 22:00: temp. 37,4 °C, tętno 112.",
    )
    (item,) = resolver.resolve(answer(readout)).facts
    assert item.provenance[0].located
    assert (item.values.values, item.value_failures, item.failed) == (4, (), False)


def test_the_models_own_words_are_never_checked_text(g1):
    _, resolver = g1
    resolution = resolver.resolve(
        answer(
            # 22:08 stands only in the model's as_written and quote: the head does not hold it.
            fact(
                {"line": "g1.t1.c1", "quote": "Wpisano o 22:08"},
                statement="Wpis o 22:08.",
                when=when("22:08", "2026-02-11T22:08"),
            ),
        )
    )
    (item,) = resolution.facts
    assert item.provenance[0].unlocated == "not_in_line"
    assert [(m.miss, m.written) for m in item.value_failures] == [("value", "22:08")]


def test_a_planned_hour_of_an_order_line_is_checked_text():
    case = load_case(CASE_01)
    _, s05 = grid_of(case, "s05")
    table = table_of(s05)
    oid, (day, hour) = next(
        (oid, words)
        for oid, words in sorted(table.context.items())
        if len(words) == 2 and ":" in words[1]  # a day head and a planned hour
    )
    assert hour in table.context_words(oid)
    row = ".".join(oid.split(".")[:3])
    slot = table.lines[row].slots[day]
    entry = next(n for n, sid in slot.entries.items() if sid == oid)
    ref = {"line": row, "label": day, **({"entry": entry} if slot.several else {})}
    statement = f"Dawka należna o {hour} dnia {day}."
    item = s05.resolve(answer(fact(ref, statement=statement))).facts[0]
    assert item.ref_failures == ()
    assert (item.values.values, item.value_failures) == (2, ())


def test_prose_facts_are_checked_too(canary):
    p1 = next(s for s in canary.sources if s.source_id == "p1")
    resolver = DocumentResolver.prose(p1, canary.timezone)
    resolution = resolver.resolve(
        answer(
            fact(
                {"line": "p1.L7", "quote": "tętno 112/min, temp. 37,4°C"},
                statement="Tętno 112/min, 37,4 °C.",
            ),
            fact({"line": "p1.L7", "quote": "tętno 112/min"}, statement="Tętno 112/min, 37,4 °C."),
            fact({"line": "p1.L7", "quote": "morfinę 5 mg"}, statement="Morfina 5 g."),
        )
    )
    ok, missing, unit = resolution.facts
    assert ok.value_failures == ()
    assert [(m.miss, m.written) for m in missing.value_failures] == [("value", "37,4 °C")]
    assert [(m.miss, m.written, m.unit) for m in unit.value_failures] == [("unit", "5 g", "g")]


# --- (b) the correction message, the drop and the counts ----------------------------------------


def test_the_correction_message_names_each_missing_number(canary):
    p1 = next(s for s in canary.sources if s.source_id == "p1")
    resolver = DocumentResolver.prose(p1, canary.timezone)
    resolution = resolver.resolve(
        answer(
            fact({"line": "p1.L7", "quote": "tętno 112/min"}, statement="Tętno 112/min, 37,4 °C."),
            fact({"line": "p1.L7", "quote": "morfinę 5 mg"}, statement="Morfina 5 g."),
        )
    )
    message = correction_message(resolution)
    assert message is not None
    assert message.split("\n") == [
        CORRECTION_HEAD,
        "fakt 1: " + REASONS["value_not_in_evidence"].format(value="37,4 °C"),
        "fakt 2: " + REASONS["value_not_in_evidence_unit"].format(value="5 g", unit="g"),
    ]
    assert "albo z liczbą, której nie ma w cytowanych fragmentach" in CORRECTION_HEAD


def test_a_fact_still_missing_a_number_after_the_correction_is_dropped(g1):
    _, resolver = g1
    wrong = fact({"line": "g1.t1.c1", "label": "temp."}, statement="Temperatura 39,9 °C.")
    right = fact({"line": "g1.t1.c1", "label": "temp."}, statement="Temperatura 37,4 °C.")
    first = resolver.resolve(answer(wrong, wrong, wrong))
    assert [f.number for f in first.failing] == [1, 2, 3]
    again = CorrectedFacts.model_validate(
        {"facts": [{"number": 1, "fact": right}, {"number": 2, "fact": wrong}]}
    )
    final = resolver.correct(first, again)
    assert [(f.kept, f.drop_reason) for f in final.facts] == [
        (True, None),
        (False, "value_not_in_evidence"),
        (False, "value_not_in_evidence"),  # left out of the correction: still missing
    ]
    tally = final.tally()
    assert tally.facts_dropped == {"value_not_in_evidence": 2}
    assert (tally.values_checked, tally.kept) == (3, 1)


def test_the_counts_add_up_over_parts_and_go_into_the_record(g1):
    _, resolver = g1
    one = resolver.resolve(answer(*REAL_G1)).tally()
    two = resolver.resolve(
        answer(fact({"line": "g1.t1.c1", "quote": "tętno"}, statement="Temp. 37,4 *C."))
    ).tally()
    total = sum_tallies([one, two, two])
    assert total.quotes_located == 6
    assert total.quotes_unlocated == {"no_cell": 2}
    assert (total.values_checked, total.facts_dropped) == (8, {"value_not_in_evidence": 2})
    assert sum_tallies([]).quotes_unlocated == {}


def test_old_records_read_the_defaults_and_versions_name_the_resolver():
    assert Versions.current().resolver == RESOLVER == "ingest-resolve-v3"
    old = Versions.current().model_dump()
    del old["resolver"]
    assert Versions.model_validate(old).resolver == "ingest-resolve-v1"
    ref = Reference.model_validate(
        {"ref": 1, "kind": "head", "line_id": "g1.t1.c1", "citations": [1], "spans": [[1, 2]]}
    )
    assert (ref.located, ref.observation_ids, ref.unlocated) == (False, (), None)
    source = SourceRun.model_validate(
        {
            "source_id": "g1",
            "content_sha256": "0" * 64,
            "text_normalisation": "nfc-lf-v1",
            "status": "read",
        }
    )
    assert (source.quotes_located, source.quotes_unlocated, source.values_checked) == (0, {}, 0)
    with pytest.raises(ValueError, match="unlocated"):
        Reference.model_validate(
            {
                "ref": 1,
                "kind": "head",
                "line_id": "g1.t1.c1",
                "citations": [1],
                "spans": [[1, 2]],
                "unlocated": "a quote with words",
            }
        )


def test_the_document_prompt_is_byte_for_byte_as_before():
    """D172 question 5 (a): the version stays and the hash changes, because new correction
    reasons and words of the correction head are in it; what a document call sends is as
    before IN11 (its material, without the correction message, hashed as of IN9)."""
    material = {
        "version": ingest_prompts.PROMPT_VERSION,
        "header": ingest_prompts.HEADER,
        "part_line": ingest_prompts.PART_LINE,
        "fences": [ingest_prompts.OPEN, ingest_prompts.CLOSE],
        "system": ingest_prompts.SYSTEM_PROMPT,
        "task_prose": ingest_prompts.TASK_PROSE,
        "task_grid": ingest_prompts.TASK_GRID,
        "schema_document": DocumentFacts.model_json_schema(),
        "schema_correction": CorrectedFacts.model_json_schema(),
    }
    canonical = json.dumps(material, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert sha256_text(canonical).startswith(DOCUMENT_PROMPT_SHA256_START)
    assert ingest_prompts.PROMPT_VERSION == "ingest-prompt-v1"


# The document call's material as of IN9 (7105bb4), computed on that tree: unchanged by IN11.
DOCUMENT_PROMPT_SHA256_START = "353f001e995a"  # pragma: allowlist secret


# --- P11 and P12 ---------------------------------------------------------------------------------


def test_p11_a_prose_time_inside_a_longer_one_is_not_in_evidence(canary):
    text = "Kontrola o 14:25 bez zmian.\nPomiar o 4:25.\n"
    source = RecordSource(
        source_id="p9",
        source_kind="record",
        doc_type="doc.historia_choroby",
        content=text,
        content_sha256=sha256_text(text),
        text_normalisation="nfc-lf-v1",
        rendering="native_text",
    )
    resolver = DocumentResolver.prose(source, TZ)
    inside, alone = resolver.resolve(
        answer(
            fact({"line": "p9.L1"}, when=when("4:25", "2026-03-16T04:25")),
            fact({"line": "p9.L2"}, when=when("4:25", "2026-03-16T04:25")),
        )
    ).facts
    assert (inside.effective, inside.time_failure) == (
        None,
        TimeFailure("time_not_in_evidence", "text"),
    )
    assert alone.effective is not None
    assert alone.effective.as_written == "4:25"


def test_p12_a_tie_of_twelve_hours_names_no_day():
    heads = ["15.03.2026 12:00", "16.03.2026 0:15"]
    text = chart(
        heads,
        ("temp. [*C]", ["37,4", "37,9"]),
        ("uwagi", ["planowany zabieg 0:00", "—"]),
        ("Podpis", ["piel. ${p1}"] * 2),
    )
    _, resolver = x1(text)
    noon = {"line": "x1.t1.c1", "label": "uwagi"}
    resolution = resolver.resolve(
        answer(
            fact(noon, when=when("0:00", "2026-03-15T00:00")),
            fact(noon, when=when("0:00", "2026-03-16T00:00")),
        )
    )
    expected = TimeFailure("time_mismatch", "cell_text", day=True, expected=None)
    assert [f.time_failure for f in resolution.facts] == [expected, expected]
    assert [f.effective.as_written for f in resolution.facts if f.effective] == [heads[0]] * 2
    message = correction_message(resolution)
    assert message is not None
    assert (
        message.split("\n")[1] == "fakt 1, czas „0:00”: " + REASONS["time_mismatch_cell_text_tie"]
    )


def test_p12_words_with_a_date_keep_the_date_check():
    heads = ["15.03.2026 22:00", "16.03.2026 0:15"]
    text = chart(
        heads,
        ("temp. [*C]", ["37,4", "37,9"]),
        ("uwagi", ["kontrola 17.03.2026 6:10", "—"]),
        ("Podpis", ["piel. ${p1}"] * 2),
    )
    _, resolver = x1(text)
    item = resolver.resolve(
        answer(
            fact(
                {"line": "x1.t1.c1", "label": "uwagi"},
                when=when("17.03.2026 6:10", "2026-03-17T06:10"),
            )
        )
    ).facts[0]
    # A day far from the column, but written with its date: the words decide.
    assert item.time_failure is None
    assert item.effective is not None
    assert item.effective.start == datetime(2026, 3, 17, 6, 10, tzinfo=CET)


# --- The canary case end to end on the fake model -----------------------------------------------


async def test_the_canary_ingest_stores_located_provenance_and_passes_the_checker(canary, tmp_path):
    p1 = {"facts": [fact({"line": "p1.L7", "quote": "tętno 112/min"}, statement="Tętno 112/min.")]}
    g1 = {"facts": REAL_G1}
    provider = make_provider(FakeModel(p1, g1, {"groups": []}))
    store = MemoryStore()
    try:
        result = await ingest(
            canary, provider, store, runs_dir=tmp_path / "ingest", clock=lambda: CLOCK
        )
    finally:
        await provider.aclose()
    assert result.stored, result.detail
    record = read_record(result.path)
    assert record.versions.resolver == RESOLVER
    (g1_run,) = [s for s in record.sources if s.source_id == "g1"]
    assert (g1_run.quotes_located, g1_run.quotes_unlocated) == (6, {})
    assert (g1_run.values_checked, g1_run.units_unchecked, g1_run.facts_kept) == (6, 0, 6)
    first = next(e for e in record.provenance if e.fact_id == "f.g1.001")
    (ref,) = first.references
    assert (ref.kind, ref.located, ref.observation_ids) == (
        "cell",
        True,
        ("g1.t1.r1.c1", "g1.t1.r2.c1"),
    )
    assert ref.citations == (1, 2)
    model = store.read(canary.case_id)
    checked = check_stored(canary, model, record)
    assert checked.passed, checked.failures
    assert record.citations is not None
    assert record.citations.passed
    text = result.path.read_text(encoding="utf-8")
    for words in ("37,4", "Wpisano", "córka", "uderzeń"):
        assert words not in text


# --- A value check that raises costs one fact, not the run (review F1, 2026-11-17) ----------------


def test_a_value_check_that_raises_drops_that_fact_only(canary, monkeypatch, caplog):
    p1 = next(s for s in canary.sources if s.source_id == "p1")
    resolver = DocumentResolver.prose(p1, canary.timezone)
    real = answer_module.check_values

    def broken(statement, evidence):
        if "37,4" in statement:
            raise AssertionError("a bug in the check, quoting 37,4")
        return real(statement, evidence)

    monkeypatch.setattr(answer_module, "check_values", broken)
    resolution = resolver.resolve(
        answer(
            fact({"line": "p1.L7", "quote": "tętno 112/min, temp. 37,4°C"}, statement="37,4 °C."),
            fact({"line": "p1.L7", "quote": "tętno 112/min"}, statement="Tętno 112/min."),
        )
    )
    raised, ok = resolution.facts
    assert (raised.kept, raised.drop_reason, raised.value_error) == (
        False,
        "value_check_failed",
        "AssertionError",
    )
    assert (ok.kept, ok.value_error) == (True, None)
    assert not raised.failed  # nothing the model could correct: no correction call for it
    assert correction_message(resolution) is None
    assert resolution.tally().facts_dropped == {"value_check_failed": 1}
    logged = [r.getMessage() for r in caplog.records if r.name == "hugin.ingest.answer"]
    assert logged == [
        "value check raised AssertionError on fact 1 of p1; the fact is dropped"
        " (value_check_failed)"
    ]
    assert "37,4" not in caplog.text


async def test_a_value_check_that_raises_keeps_the_run_and_shows_in_the_record(
    canary, tmp_path, monkeypatch
):
    real = answer_module.check_values

    def broken(statement, evidence):
        if statement == REAL_G1[0]["statement"]:
            raise IndexError("a bug in the check")
        return real(statement, evidence)

    monkeypatch.setattr(answer_module, "check_values", broken)
    p1 = {"facts": [fact({"line": "p1.L7", "quote": "tętno 112/min"}, statement="Tętno 112/min.")]}
    provider = make_provider(FakeModel(p1, {"facts": REAL_G1}, {"groups": []}))
    store = MemoryStore()
    try:
        result = await ingest(
            canary, provider, store, runs_dir=tmp_path / "ingest", clock=lambda: CLOCK
        )
    finally:
        await provider.aclose()
    assert (result.exit_status, result.stored) == (0, True), result.detail
    record = read_record(result.path)
    assert record.failures == ()
    (g1_run,) = [s for s in record.sources if s.source_id == "g1"]
    assert g1_run.facts_dropped == {"value_check_failed": 1}
    assert g1_run.facts_kept == len(REAL_G1) - 1
    assert "VALUE CHECK FAILED on 1 facts (dropped; see the log)" in source_line(g1_run)


@pytest.mark.parametrize("mark", [chr(0xB9), chr(0xB2), chr(0xFF15)])
async def test_a_statement_with_a_non_ascii_digit_runs_through_ingest(canary, tmp_path, mark):
    """Before the fix the statement's superscript reached the check's AssertionError and the run
    ended in ``internal_error``, every model call of it lost."""
    statement = f"Tętno 112/min {mark}."
    p1 = {"facts": [fact({"line": "p1.L7", "quote": "tętno 112/min"}, statement=statement)]}
    provider = make_provider(FakeModel(p1, {"facts": REAL_G1}, {"groups": []}))
    store = MemoryStore()
    try:
        result = await ingest(
            canary, provider, store, runs_dir=tmp_path / "ingest", clock=lambda: CLOCK
        )
    finally:
        await provider.aclose()
    assert (result.exit_status, result.stored) == (0, True), result.detail
    (p1_run,) = [s for s in read_record(result.path).sources if s.source_id == "p1"]
    assert (p1_run.facts_kept, p1_run.values_checked, p1_run.facts_dropped) == (1, 1, {})


# --- A refused correction in the record and the CLI line (ingest-resolve-v3) ---------------------


async def test_a_refused_correction_is_counted_in_the_record_and_the_line(canary, tmp_path, caplog):
    pulse = fact(
        {"line": "p1.L7", "quote": "tętno 112/min"}, statement="Tętno 112/min.", kind="observation"
    )
    order = fact(
        {"line": "p1.L7", "quote": "Zlecono morfinę 5 mg s.c."},
        statement="Zlecono morfinę 5 mg s.c.",
        kind="order",
        when=when("o 22:25", "2026-02-11T22:25"),  # not in the quote: one correction
    )
    p1 = {"facts": [pulse, order]}
    copy = {"facts": [{"number": 2, "fact": pulse}]}  # the fact before it, another kind
    provider = make_provider(FakeModel(p1, copy, {"facts": REAL_G1}, {"groups": []}))
    store = MemoryStore()
    caplog.set_level("INFO", logger="hugin.ingest.document")
    try:
        result = await ingest(
            canary, provider, store, runs_dir=tmp_path / "ingest", clock=lambda: CLOCK
        )
    finally:
        await provider.aclose()
    assert (result.exit_status, result.stored) == (0, True), result.detail
    record = read_record(result.path)
    (p1_run,) = [s for s in record.sources if s.source_id == "p1"]
    assert p1_run.parts[0].correction is not None
    assert (p1_run.facts_kept, p1_run.corrections_refused) == (2, {"kind_changed": 1})
    assert p1_run.times_dropped == {"time_not_in_evidence": 1}
    assert "corrections 1 refused" in source_line(p1_run)
    drops = "- p1: times time_not_in_evidence 1; corrections refused kind_changed 1"
    assert drops in record_lines(record)  # the closing check's drops by reason
    model = store.read(canary.case_id)
    statements = sorted(f.statement for f in model.facts if f.fact_id.startswith("f.p1."))
    assert statements == ["Tętno 112/min.", "Zlecono morfinę 5 mg s.c."]  # no copy stored
    logged = [r.getMessage() for r in caplog.records if r.name == "hugin.ingest.document"]
    assert any("p1: part 1, 1 corrected facts refused as other facts" in m for m in logged)
    assert "morfin" not in caplog.text
    (g1_run,) = [s for s in record.sources if s.source_id == "g1"]
    assert (g1_run.corrections_refused, "refused" in source_line(g1_run)) == ({}, False)
