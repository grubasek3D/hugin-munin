"""Package 1.5, step C3: checks 6 to 10 of the citation checker, ``check_stored`` and the
``version_changed`` notice (citation-checker-v1 §4, §6, §9; ``hugin/cite/checker.py``), and
the checker's place in the ingest run, before the write (question 1 (a)).

The stored case model and its run record come from a real ingest run (``hugin.ingest.run``)
on a small synthetic case: no model is called, the provider is the real adapter on the fake
model server of ``tests/test_ingest_budget.py``, and the store is ``MemoryStore``. The case
has a prose note (p1), an observation chart with a missed round (g1) and a chart whose
frequency line has an error, so its gaps are withheld (w1). Its facts cite prose lines,
cells, a key line, a computed gap (``g1.mr.f1.202602120000``) and two longest intervals, one
of them on the withheld chart.

A clean stored case passes; one planted error per code 6 to 10 is reported with that code and
nothing else; a parser or renderer version change is a notice, not a failure; a run on the
marker-substituted case passes; the report holds no text of the case; a failure of checks 6 to
10 in a run stops the write.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from hugin.case import ByTool, CaseInput, CaseModel, load_case
from hugin.case.canary import fresh_markers, substitute_markers
from hugin.case.text import MARKER_PREFIX, sha256_text
from hugin.cite import (
    STORED_CODES,
    CitationReport,
    InputResult,
    Notice,
    SpanFailure,
    check_stored,
    owned_spans,
)
from hugin.grid import COMPONENT, RENDERING, observations_of
from hugin.ingest import run as run_module
from hugin.ingest.record import FactProvenance, RunRecord, read_record
from hugin.ingest.run import RunResult, ingest
from tests.test_ingest_budget import FakeModel, make_provider
from tests.test_ingest_run import CLOCK, PROSE, PROSE_ANSWER, MemoryStore

pytestmark = pytest.mark.unit

CASE_ID = "case-u3"
GAP_ID = "g1.mr.f1.202602120000"

# --- The synthetic case ------------------------------------------------------------------------

# Rounds due every 2 h from 22:00: the 0:00 round has no column (a missed round).
GRID = (
    "KARTA OBSERWACJI\n"
    "Okres karty: 11.02.2026 22:00 - 12.02.2026 6:00\n"
    "Zlecona częstość pomiarów: temp., tętno co 2 h od 11.02.2026 22:00\n"
    "\n"
    "Data i godz. | 11.02.2026 22:00 | 12.02.2026 2:00 | 12.02.2026 4:00\n"
    "temp. [*C] | 37,4 | 38,9 | 38,2\n"
    "tętno [ud./min] | 112 | 124 | 118\n"
)
# The frequency line names a day that does not exist (key_line): no gap is computed.
WITHHELD = (
    "KARTA OBSERWACJI\n"
    "Okres karty: 11.02.2026 22:00 - 12.02.2026 6:00\n"
    "Zlecona częstość pomiarów: temp. co 2 h od 32.02.2026 22:00\n"
    "\n"
    "Data i godz. | 11.02.2026 22:00 | 12.02.2026 2:00\n"
    "temp. [*C] | 37,4 | 38,9\n"
)
MANIFEST = """\
schema_version: 1
case_id: {case_id}
language: pl
timezone: Europe/Warsaw
data_origin: synthetic
author: tests/test_cite_stored.py (invented, no real patient, hospital or person)
created: 2026-11-13
canary_placeholders:
  - lekarz_1
sources:
  - source_id: p1
    source_kind: record
    doc_type: doc.historia_choroby
    file: p1-historia-choroby.txt
    content_sha256: {p1}
    text_normalisation: nfc-lf-v1
    rendering: native_text
  - source_id: g1
    source_kind: record
    doc_type: doc.karta_obserwacji
    file: g1-karta-obserwacji.txt
    content_sha256: {g1}
    text_normalisation: nfc-lf-v1
    rendering: grid_wide_v1
    origin_medium: electronic
  - source_id: w1
    source_kind: record
    doc_type: doc.karta_obserwacji
    file: w1-karta-obserwacji.txt
    content_sha256: {w1}
    text_normalisation: nfc-lf-v1
    rendering: grid_wide_v1
    origin_medium: electronic
"""
FILES = {
    "p1-historia-choroby.txt": PROSE,
    "g1-karta-obserwacji.txt": GRID,
    "w1-karta-obserwacji.txt": WITHHELD,
}


def write_case(parent: Path, case_id: str = CASE_ID) -> Path:
    """The synthetic case in ``parent/<case_id>``."""
    root = parent / case_id
    (root / "sources").mkdir(parents=True)
    for name, text in FILES.items():
        (root / "sources" / name).write_text(text, encoding="utf-8")
    hashes = {name[:2]: sha256_text(text) for name, text in FILES.items()}
    (root / "manifest.yaml").write_text(
        MANIFEST.format(case_id=case_id, **hashes), encoding="utf-8"
    )
    return root


# --- The model's answers -------------------------------------------------------------------------

# f.g1.001: a cell, then the missed round, whose evidence is the spec and the two heads.
MISSED = {
    "kind": "observation",
    "statement": "O północy nie zmierzono temperatury ani tętna.",
    "evidence": [{"line": "g1.t1.c2", "label": "temp."}, {"line": GAP_ID}],
}
# f.g1.002: a longest interval, whose evidence is two heads.
INTERVAL = {
    "kind": "observation",
    "statement": "Tętno nie było mierzone przez cztery godziny.",
    "evidence": [{"line": "g1.li.tetno"}],
}
# f.w1.001: the key line (the period) and a cell of the withheld chart.
PERIOD = {
    "kind": "observation",
    "statement": "Karta obejmuje noc z gorączką.",
    "evidence": [{"line": "w1.okres"}, {"line": "w1.t1.c2", "label": "temp."}],
}
# f.w1.002: a longest interval of the withheld chart: no gap, so it stands.
WITHHELD_INTERVAL = {
    "kind": "observation",
    "statement": "Temperatury nie mierzono przez cztery godziny.",
    "evidence": [{"line": "w1.li.temp"}],
}
# f.p1.003: a whole line of the note, with the doctor's placeholder (a marker when marked).
SIGNED = {
    "kind": "observation",
    "statement": "Zlecenie wpisał lekarz.",
    "evidence": [{"line": "p1.L3"}],
}
ANSWERS = (
    # f.p1.001 (two prose lines), f.p1.002 (a quote), f.p1.003 (a whole line)
    {"facts": [*PROSE_ANSWER["facts"], SIGNED]},
    {"facts": [MISSED, INTERVAL]},
    {"facts": [PERIOD, WITHHELD_INTERVAL]},
    {"groups": []},
)
STATEMENTS = (MISSED["statement"], INTERVAL["statement"], PERIOD["statement"])


@dataclass(frozen=True)
class Stored:
    """A run's stored case: the loaded case, the model as stored, the record as written."""

    case: CaseInput
    model: CaseModel
    record: RunRecord
    result: RunResult
    store: MemoryStore


async def run_ingest(
    case: CaseInput, tmp_path: Path, *answers: Any
) -> tuple[RunResult, MemoryStore]:
    store = MemoryStore()
    provider = make_provider(FakeModel(*(answers or ANSWERS)))
    result = await ingest(case, provider, store, runs_dir=tmp_path / "ingest", clock=lambda: CLOCK)
    return result, store


@pytest.fixture
async def stored(tmp_path: Path) -> Stored:
    case = load_case(write_case(tmp_path / "cases"))
    result, store = await run_ingest(case, tmp_path)
    assert result.stored, result.detail
    return Stored(case, store.read(CASE_ID), read_record(result.path), result, store)


def failures(result: InputResult) -> list[tuple[str, int | None, str | None, str]]:
    return [(f.owner, f.index, f.source_id, f.code) for f in result.failures]


def fact(model: CaseModel, fact_id: str):
    (found,) = [f for f in model.facts if f.fact_id == fact_id]
    return found


def entry(record: RunRecord, fact_id: str) -> FactProvenance:
    (found,) = [e for e in record.provenance if e.fact_id == fact_id]
    return found


# --- Planting errors -----------------------------------------------------------------------------


def with_facts(model: CaseModel, **changed: Any) -> CaseModel:
    """The model with the facts named by id (dots as ``_``) replaced; ``None`` drops one."""
    facts = []
    for f in model.facts:
        key = f.fact_id.replace(".", "_")
        if key not in changed:
            facts.append(f)
        elif changed[key] is not None:
            facts.append(changed[key])
    return model.model_copy(update={"facts": tuple(facts)})


def with_entries(record: RunRecord, **changed: Any) -> RunRecord:
    """The record with the provenance entries named by fact id (dots as ``_``) replaced;
    ``None`` drops one; an id the record lacks is added."""
    entries, done = [], set()
    for e in record.provenance:
        key = e.fact_id.replace(".", "_")
        done.add(key)
        if key not in changed:
            entries.append(e)
        elif changed[key] is not None:
            entries.append(changed[key])
    entries += [e for key, e in changed.items() if key not in done and e is not None]
    return record.model_copy(update={"provenance": tuple(entries)})


def with_refs(e: FactProvenance, **update: Any) -> FactProvenance:
    """``e`` with its reference number ``ref`` (as ``r<n>``) updated; ``None`` drops it."""
    refs = []
    for ref in e.references:
        key = f"r{ref.ref}"
        if key not in update:
            refs.append(ref)
        elif update[key] is not None:
            refs.append(ref.model_copy(update=update[key]))
    return e.model_copy(update={"references": tuple(refs)})


type Planter = Callable[[Stored], tuple[CaseModel, RunRecord]]


def _observation_edited(s: Stored) -> tuple[CaseModel, RunRecord]:
    observations = list(s.model.observations)
    first = observations[0]
    observations[0] = first.model_copy(update={"value": first.value + "0"})
    return s.model.model_copy(update={"observations": tuple(observations)}), s.record


def _observation_missing(s: Stored) -> tuple[CaseModel, RunRecord]:
    return s.model.model_copy(update={"observations": s.model.observations[1:]}), s.record


def _observation_extra(s: Stored) -> tuple[CaseModel, RunRecord]:
    copy = s.model.observations[0].model_copy(update={"observation_id": "g1.t9.r9.c9"})
    observations = (*s.model.observations, copy)
    return s.model.model_copy(update={"observations": observations}), s.record


def _gap_in_a_withheld_file(s: Stored) -> tuple[CaseModel, RunRecord]:
    """The period reference of f.w1.001 recorded as a gap of its (withheld) source."""
    retarget = {"kind": "computed", "line_id": "w1.mr.f1.202602120000"}
    changed = with_refs(entry(s.record, "f.w1.001"), r1=retarget)
    return s.model, with_entries(s.record, f_w1_001=changed)


def _unknown_gap(s: Stored) -> tuple[CaseModel, RunRecord]:
    """A missed round at 2:00, where the chart has a column."""
    changed = with_refs(entry(s.record, "f.g1.001"), r2={"line_id": "g1.mr.f1.202602120200"})
    return s.model, with_entries(s.record, f_g1_001=changed)


def _unknown_source(s: Stored) -> tuple[CaseModel, RunRecord]:
    """A computed id of no source of the case."""
    changed = with_refs(entry(s.record, "f.g1.002"), r1={"line_id": "x9.li.tetno"})
    return s.model, with_entries(s.record, f_g1_002=changed)


def _evidence_dropped(s: Stored) -> tuple[CaseModel, RunRecord]:
    """The spec span (citation 2 of f.g1.001, evidence only) dropped from the fact, and the
    record renumbered to match: provenance holds, the evidence does not."""
    f = fact(s.model, "f.g1.001")
    assert [c.source_id for c in f.citations] == ["g1"] * 4
    citations = f.citations[:1] + f.citations[2:]
    e = entry(s.record, "f.g1.001")
    (direct, computed) = e.references
    assert computed.citations == (2, 3, 4)
    changed = e.model_copy(
        update={
            "citations": 3,
            "references": (
                direct,
                computed.model_copy(update={"citations": (2, 3), "spans": computed.spans[1:]}),
            ),
        }
    )
    model = with_facts(s.model, f_g1_001=f.model_copy(update={"citations": citations}))
    return model, with_entries(s.record, f_g1_001=changed)


def _evidence_extra(s: Stored) -> tuple[CaseModel, RunRecord]:
    """The cell f.g1.001 cites directly recorded as evidence of its gap too."""
    e = entry(s.record, "f.g1.001")
    (direct, computed) = e.references
    more = {
        "citations": (*direct.citations, *computed.citations),
        "spans": direct.spans + computed.spans,
    }
    return s.model, with_entries(s.record, f_g1_001=with_refs(e, r2=more))


def _reference_missing(s: Stored) -> tuple[CaseModel, RunRecord]:
    """f.p1.001's second reference (its quote, citation 2) left out of the record."""
    changed = with_refs(entry(s.record, "f.p1.001"), r2=None)
    return s.model, with_entries(s.record, f_p1_001=changed)


def _entry_missing(s: Stored) -> tuple[CaseModel, RunRecord]:
    return s.model, with_entries(s.record, f_p1_002=None)


def _offsets_differ(s: Stored) -> tuple[CaseModel, RunRecord]:
    e = entry(s.record, "f.p1.001")
    ((start, end),) = e.references[0].spans
    changed = with_refs(e, r1={"spans": ((start + 1, end + 1),)})
    return s.model, with_entries(s.record, f_p1_001=changed)


def _offsets_disagree_in_one_entry(s: Stored) -> tuple[CaseModel, RunRecord]:
    """P30 (user D156): f.g1.001's citation 1 given by two references with different offsets,
    the wrong one first. Before P30 the later one won and the entry passed."""
    e = entry(s.record, "f.g1.001")
    ((start, end),) = e.references[0].spans
    wrong = e.references[0].model_copy(update={"spans": ((start + 1, end + 1),)})
    right = e.references[0].model_copy(update={"ref": 3})
    changed = e.model_copy(update={"references": (wrong, *e.references[1:], right)})
    return s.model, with_entries(s.record, f_g1_001=changed)


def _entry_names_a_missing_citation(s: Stored) -> tuple[CaseModel, RunRecord]:
    """f.p1.002 has one citation; its entry gets a reference naming a second one."""
    e = entry(s.record, "f.p1.002")
    extra = e.references[0].model_copy(update={"ref": 2, "citations": (2,)})
    return s.model, with_entries(
        s.record, f_p1_002=e.model_copy(update={"references": (*e.references, extra)})
    )


def _entry_without_its_fact(s: Stored) -> tuple[CaseModel, RunRecord]:
    ghost = entry(s.record, "f.p1.002").model_copy(update={"fact_id": "f.p1.099"})
    return s.model, with_entries(s.record, f_p1_099=ghost)


def _fact_of_another_run(s: Stored) -> tuple[CaseModel, RunRecord]:
    """f.p1.001 as if another run had produced it: this record holds nothing about it."""
    f = fact(s.model, "f.p1.001")
    assert isinstance(f.produced_by, ByTool)
    other = f.produced_by.model_copy(update={"run_id": "20261112T000000Z-000000"})
    return with_facts(s.model, f_p1_001=f.model_copy(update={"produced_by": other})), s.record


# Each planted error and what it must give: (owner, index, source, code), nothing else.
PLANTED: dict[str, tuple[Planter, list[tuple[str, int | None, str | None, str]]]] = {
    "observation edited": (_observation_edited, [("g1.t1.r1.c1", None, "g1", "observation_drift")]),
    "observation missing": (
        _observation_missing,
        [("g1.t1.r1.c1", None, "g1", "observation_drift")],
    ),
    "observation extra": (_observation_extra, [("g1.t9.r9.c9", None, "g1", "observation_drift")]),
    "gap in a withheld file": (
        _gap_in_a_withheld_file,
        [("f.w1.001", 1, "w1", "computed_withheld")],
    ),
    "unknown gap": (_unknown_gap, [("f.g1.001", 2, "g1", "computed_unknown")]),
    "id of no source": (_unknown_source, [("f.g1.002", 1, "g1", "computed_unknown")]),
    "evidence dropped": (_evidence_dropped, [("f.g1.001", 2, "g1", "computed_evidence")]),
    "evidence extra": (_evidence_extra, [("f.g1.001", 2, "g1", "computed_evidence")]),
    "reference missing": (_reference_missing, [("f.p1.001", 2, "p1", "provenance")]),
    "entry missing": (_entry_missing, [("f.p1.002", 1, "p1", "provenance")]),
    "offsets differ": (_offsets_differ, [("f.p1.001", 1, "p1", "provenance")]),
    "offsets disagree in one entry": (
        _offsets_disagree_in_one_entry,
        [("f.g1.001", 1, "g1", "provenance")],
    ),
    "entry names a missing citation": (
        _entry_names_a_missing_citation,
        [("f.p1.002", None, "p1", "provenance")],
    ),
    "entry without its fact": (_entry_without_its_fact, [("f.p1.099", None, "p1", "provenance")]),
    "fact of another run": (
        _fact_of_another_run,
        [("f.p1.001", 1, "p1", "provenance"), ("f.p1.001", 2, "p1", "provenance")],
    ),
}


# --- A clean stored case -------------------------------------------------------------------------


async def test_the_fake_run_cites_what_the_planted_errors_need(stored):
    """The run gave the facts and references the planted errors below rely on."""
    kinds = {
        e.fact_id: [(ref.ref, ref.kind, ref.line_id, ref.citations) for ref in e.references]
        for e in stored.record.provenance
    }
    assert kinds == {
        "f.p1.001": [(1, "prose", "p1.L1", (1,)), (2, "prose", "p1.L2", (2,))],
        "f.p1.002": [(1, "prose", "p1.L3", (1,))],
        "f.p1.003": [(1, "prose", "p1.L3", (1,))],
        "f.g1.001": [(1, "cell", "g1.t1.c2", (1,)), (2, "computed", GAP_ID, (2, 3, 4))],
        "f.g1.002": [(1, "computed", "g1.li.tetno", (1, 2))],
        "f.w1.001": [(1, "keyline", "w1.okres", (1,)), (2, "cell", "w1.t1.c2", (2,))],
        "f.w1.002": [(1, "computed", "w1.li.temp", (1, 2))],
    }
    (g1, w1) = [s.grid for s in stored.record.sources[1:]]
    assert (g1.gaps, g1.gaps_withheld) == (1, False)
    assert (w1.gaps, w1.gaps_withheld) == (0, True)
    assert stored.model.observations[0].observation_id == "g1.t1.r1.c1"


async def test_a_clean_stored_case_passes_with_its_counts(stored):
    result = check_stored(stored.case, stored.model, stored.record)
    assert result.passed, result.failures
    assert result.name == "stored"
    assert result.spans == len(owned_spans(stored.model))
    assert result.observations == len(stored.model.observations) == 8
    assert result.computed == 3
    assert result.notices == ()
    assert result.line() == (
        f"stored: {result.spans} spans, {result.spans} ok (100.0%); "
        "8 observations, no drift; 3 computed refs, 3 ok"
    )
    # The run checked the same before its write, and its record says so.
    assert stored.record.citations == result


@pytest.mark.parametrize("planted", PLANTED)
async def test_a_planted_error_is_reported_with_its_code_and_nothing_else(stored, planted):
    plant, expected = PLANTED[planted]
    model, record = plant(stored)
    result = check_stored(stored.case, model, record)
    assert failures(result) == expected
    assert not result.passed


def test_every_stored_code_has_a_planted_error():
    assert {code for _, wanted in PLANTED.values() for *_, code in wanted} == set(STORED_CODES)


async def test_counts_after_planted_errors(stored):
    """Check 6 counts observations on both sides; checks 7 to 9 count references, not spans;
    a failure about a whole item takes nothing from the span count."""
    model, record = _observation_extra(stored)
    result = check_stored(stored.case, model, record)
    assert (result.observations, result.drifted, result.ok) == (9, 1, result.spans)
    model, record = _unknown_gap(stored)
    result = check_stored(stored.case, model, record)
    assert (result.computed, result.computed_failed, result.ok) == (3, 1, result.spans)
    assert result.line().endswith("; 8 observations, no drift; 3 computed refs, 2 ok")
    model, record = _reference_missing(stored)
    result = check_stored(stored.case, model, record)
    assert result.ok == result.spans - 1
    model, record = _fact_of_another_run(stored)
    assert check_stored(stored.case, model, record).computed == 3  # f.p1.001 has none


async def test_the_first_failing_check_names_the_code(stored):
    """A citation moved one code point (check 3) also disagrees with its record entry; only
    ``not_at_offsets`` is reported for it."""
    f = fact(stored.model, "f.p1.001")
    first = f.citations[0]
    moved = first.model_copy(
        update={"char_start": first.char_start + 1, "char_end": first.char_end + 1}
    )
    model = with_facts(
        stored.model, f_p1_001=f.model_copy(update={"citations": (moved, *f.citations[1:])})
    )
    result = check_stored(stored.case, model, stored.record)
    assert failures(result) == [("f.p1.001", 1, "p1", "not_at_offsets")]


async def test_check_7_is_only_for_gaps(stored):
    """The withheld chart's longest interval stands (f.w1.002 passes in the clean case); a
    longest interval it does not have is unknown, not withheld."""
    changed = with_refs(entry(stored.record, "f.w1.002"), r1={"line_id": "w1.li.tetno"})
    record = with_entries(stored.record, f_w1_002=changed)
    result = check_stored(stored.case, stored.model, record)
    assert failures(result) == [("f.w1.002", 1, "w1", "computed_unknown")]


async def test_a_version_change_is_a_notice_not_a_failure(stored):
    versions = stored.record.versions.model_copy(
        update={"grid_parser": "grid-parser-v0", "grid_render": "grid-render-v0"}
    )
    record = stored.record.model_copy(update={"versions": versions})
    result = check_stored(stored.case, stored.model, record)
    assert result.passed
    assert result.notices == (
        Notice(component="grid_parser", at_run="grid-parser-v0", today=COMPONENT),
        Notice(component="grid_render", at_run="grid-render-v0", today=RENDERING),
    )
    report = CitationReport(case_id=CASE_ID, inputs=(result,))
    assert report.passed
    assert report.render().split("\n")[-1] == (
        f"notices: version_changed grid_parser grid-parser-v0 at the run, {COMPONENT} today; "
        f"version_changed grid_render grid-render-v0 at the run, {RENDERING} today"
    )
    clean = CitationReport(
        case_id=CASE_ID, inputs=(check_stored(stored.case, stored.model, stored.record),)
    )
    assert clean.render().split("\n")[-1] == "notices: none"


async def test_a_model_or_record_of_another_case_is_refused(stored):
    other = stored.record.model_copy(update={"case_id": "case-u9"})
    with pytest.raises(ValueError, match="another case"):
        check_stored(stored.case, stored.model, other)
    with pytest.raises(ValueError, match="another case"):
        check_stored(
            stored.case, stored.model.model_copy(update={"case_id": "case-u9"}), stored.record
        )


# --- The report -----------------------------------------------------------------------------------


async def test_the_report_names_ids_codes_and_counts_only(stored):
    """Every planted error at once (each on its own item); the printed report holds none of
    the case's quotes, statements, labels or values."""
    model, record = stored.model, stored.record
    for name in (
        "observation edited",
        "gap in a withheld file",
        "evidence extra",
        "entry without its fact",
        "entry missing",
    ):
        planted = PLANTED[name][0](Stored(stored.case, model, record, stored.result, stored.store))
        model, record = planted
    result = check_stored(stored.case, model, record)
    codes = {f.code for f in result.failures}
    assert codes == set(STORED_CODES) - {"computed_unknown"}
    text = CitationReport(case_id=CASE_ID, inputs=(result,)).render()
    lines = text.split("\n")
    assert lines[0] == f"check-citations {CASE_ID}"
    assert lines[1] == result.line()
    assert lines[2:-1] == [f"  {f.line()}" for f in result.failures]
    assert "  g1.t1.r1.c1 #- g1 observation_drift" in lines
    assert "  f.p1.099 #- p1 provenance" in lines
    needles = {o.span.quote for o in owned_spans(model)}
    needles |= {f.statement for f in model.facts}
    needles |= {o.parameter for o in model.observations} | {o.value for o in model.observations}
    found = [n for n in needles if len(n) > 2 and any(c.isalpha() for c in n) and n in text]
    assert found == []


def test_a_failure_about_a_whole_item_prints_no_index_and_counts_no_span():
    drift = SpanFailure(owner="g1.t1.r1.c1", index=None, source_id="g1", code="observation_drift")
    ghost = SpanFailure(owner="f.p1.099", index=None, source_id=None, code="provenance")
    gap = SpanFailure(owner="f.g1.001", index=2, source_id="g1", code="computed_unknown")
    assert drift.line() == "g1.t1.r1.c1 #- g1 observation_drift"
    assert ghost.line() == "f.p1.099 #- - provenance"
    result = InputResult(
        name="stored", spans=0, failures=(drift, ghost, gap), observations=1, computed=1
    )
    assert (result.ok, result.drifted, result.computed_failed, result.passed) == (0, 1, 1, False)
    assert result.line() == (
        "stored: 0 spans, 0 ok (no spans); 1 observation, 1 drifted; 1 computed ref, 0 ok"
    )
    with pytest.raises(ValueError, match="more drifted observations"):
        InputResult(name="stored", spans=0, failures=(drift,), observations=0)
    with pytest.raises(ValueError, match="more failed computed references"):
        InputResult(name="stored", spans=0, failures=(gap,), computed=0)
    with pytest.raises(ValueError, match="greater than or equal to 1"):
        SpanFailure(owner="f.p1.001", index=0, source_id="p1", code="provenance")


# --- The marked case and the run ------------------------------------------------------------------


async def test_a_run_on_the_marked_case_passes_and_its_report_has_no_marker(tmp_path):
    case = load_case(write_case(tmp_path / "cases"))
    markers = fresh_markers(case)
    marked = substitute_markers(case, markers)
    result, store = await run_ingest(marked, tmp_path)
    assert result.stored, result.detail
    model = store.read(CASE_ID)
    assert any(MARKER_PREFIX in o.span.quote for o in owned_spans(model))
    checked = check_stored(marked, model, read_record(result.path))
    assert checked.passed, checked.failures
    assert checked.computed == 3
    report = CitationReport(case_id=CASE_ID, inputs=(checked,)).render()
    assert not any(marker in report for marker in markers.values())
    # Stamped on the marked text, the model is stale against the placeholder text.
    stale = check_stored(case, model, read_record(result.path))
    assert {f.code for f in stale.failures} >= {"stale_source"}


async def test_a_failure_of_checks_6_to_10_in_a_run_stops_the_write(tmp_path, monkeypatch):
    """question 1 (a): ``check_stored`` runs before the write. The observations handed to
    the case model are planted with one changed value (check 6)."""

    def edited(results):
        first, *rest = observations_of(results)
        return (first.model_copy(update={"value": first.value + "0"}), *rest)

    monkeypatch.setattr(run_module, "observations_of", edited)
    case = load_case(write_case(tmp_path / "cases"))
    result, store = await run_ingest(case, tmp_path)
    assert not result.stored
    assert store.writes == 0
    record = result.record
    assert record.failures == ("citations_failed",)
    assert record.citations is not None
    assert failures(record.citations) == [("g1.t1.r1.c1", None, "g1", "observation_drift")]
    assert result.detail == f"citations: {record.citations.line()}"
    assert read_record(result.path).citations == record.citations


async def test_the_runs_record_carries_the_stored_counts(stored):
    citations = stored.record.citations
    assert citations is not None
    assert (citations.observations, citations.computed, citations.notices) == (8, 3, ())
    # The record that was checked before the write is the one written, but for these.
    checked_on = stored.record.model_copy(update={"stored": False, "exit_status": 1})
    assert check_stored(stored.case, stored.model, checked_on) == citations
