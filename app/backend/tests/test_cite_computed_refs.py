"""Checks 6 to 9 of the citation checker on the computed lines of case 1 (all four kinds the
renderer attaches evidence to) and on a changed parser (citation-checker-v1 §4, §5).

The stored case is case 1 itself, ingested by the fake model with no fact; the facts that rest
on a computed item are added by hand, citing exactly the spans the renderer attaches today. No
model is called; the store is ``MemoryStore``.
"""

import pytest

from hugin.case import ByTool, CaseInput, CaseModel, Fact, TextSpan, load_case
from hugin.cite import check_stored
from hugin.core.config import REPO_ROOT
from hugin.grid import GRID_RENDERING, parse_source, render_grid
from hugin.grid.result import GridResult
from hugin.ingest.record import FactProvenance, Reference, RunRecord, read_record
from hugin.ingest.run import ingest
from tests.test_ingest_budget import FakeModel, make_provider
from tests.test_ingest_run import CLOCK, MemoryStore

pytestmark = pytest.mark.unit

CASE_01 = REPO_ROOT / "testdata" / "cases" / "case-01"
EMPTY = {"facts": []}


def computed_ids(case: CaseInput) -> list[tuple[str, str]]:
    """``(source_id, computed id)`` of every gap, longest interval and order check today."""
    found = []
    for source in case.sources:
        if source.rendering != GRID_RENDERING:
            continue
        parsed = parse_source(source, case.timezone)
        items = [*parsed.gaps, *parsed.longest_intervals, *parsed.order_checks]
        found += [(source.source_id, item.id) for item in items]
    return found


@pytest.fixture(scope="module")
def case() -> CaseInput:
    return load_case(CASE_01)


@pytest.fixture
async def base(case, tmp_path) -> tuple[CaseModel, RunRecord]:
    """Case 1 stored by a run that answered every document with no fact."""
    store = MemoryStore()
    provider = make_provider(FakeModel(*[EMPTY] * 200))
    runs = tmp_path / "runs"
    result = await ingest(case, provider, store, runs_dir=runs, clock=lambda: CLOCK)
    assert result.stored, result.detail
    return store.read(case.case_id), read_record(result.path)


def evidence_of(case: CaseInput, source_id: str, item_id: str) -> list[TextSpan]:
    """The spans the renderer attaches to a computed line, as cited spans of the source."""
    (source,) = [s for s in case.sources if s.source_id == source_id]
    parsed = parse_source(source, case.timezone)
    line = render_grid(source, parsed, case.timezone).table.lines[item_id]
    text = source.content
    assert text is not None
    return [
        TextSpan(
            source_id=source_id,
            char_start=span.char_start,
            char_end=span.char_end,
            quote=text[span.char_start : span.char_end],
        )
        for span in line.spans
    ]


def with_computed_fact(
    base: tuple[CaseModel, RunRecord],
    case: CaseInput,
    source_id: str,
    item_id: str,
    *,
    drop: int | None = None,
) -> tuple[CaseModel, RunRecord]:
    """``base`` plus one fact of the run that cites the item's evidence (less citation
    number ``drop``, when given)."""
    model, record = base
    spans = evidence_of(case, source_id, item_id)
    assert spans, item_id
    if drop is not None:
        del spans[drop - 1]
    fact = Fact(
        fact_id=f"f.{source_id}.900",
        kind="observation",
        statement="Wiersz obliczony.",
        citations=tuple(spans),
        produced_by=ByTool(run_id=record.run_id),
    )
    reference = Reference(
        ref=1,
        kind="computed",
        line_id=item_id,
        citations=tuple(range(1, len(spans) + 1)),
        spans=tuple((s.char_start, s.char_end) for s in spans),
    )
    entry = FactProvenance(fact_id=fact.fact_id, citations=len(spans), references=(reference,))
    return (
        model.model_copy(update={"facts": (*model.facts, fact)}),
        record.model_copy(update={"provenance": (*record.provenance, entry)}),
    )


def test_case_1_has_all_four_kinds_of_computed_item(case):
    kinds = {item_id.split(".")[1] for _, item_id in computed_ids(case)}
    assert {"mr", "nm", "li"} <= kinds
    assert kinds & {"vo", "rn", "ne"}  # order checks


async def test_a_case_with_no_planted_error_passes_at_100(base, case):
    model, record = base
    result = check_stored(case, model, record)
    assert result.passed, result.failures[:3]
    assert result.computed == 0
    assert result.observations == len(model.observations) > 100


async def test_every_computed_item_of_case_1_cited_with_its_evidence_passes(base, case):
    """One fact per computed item (gap, not-measured, longest interval, order check)."""
    for source_id, item_id in computed_ids(case):
        model, record = with_computed_fact(base, case, source_id, item_id)
        result = check_stored(case, model, record)
        assert result.passed, (item_id, result.failures[:3])
        assert result.computed == 1


async def test_every_computed_item_of_case_1_fails_when_one_evidence_span_is_missing(base, case):
    for source_id, item_id in computed_ids(case):
        model, record = with_computed_fact(base, case, source_id, item_id, drop=1)
        result = check_stored(case, model, record)
        codes = [f.code for f in result.failures]
        if len(evidence_of(case, source_id, item_id)) == 1:
            # the only span dropped: the fact has no citation left; Fact refuses it
            continue
        assert codes == ["computed_evidence"], (item_id, codes)


async def test_evidence_of_another_item_is_refused(base, case):
    """The spans of one longest interval cited for another."""
    items = [(s, i) for s, i in computed_ids(case) if ".li." in i]
    (s1, i1) = items[0]
    # two intervals of one chart may share their heads; take one whose evidence differs
    (i2,) = next(
        [i]
        for s, i in items[1:]
        if {(x.char_start, x.char_end) for x in evidence_of(case, s, i)}
        != {(x.char_start, x.char_end) for x in evidence_of(case, s1, i1)}
    )
    model, record = with_computed_fact(base, case, s1, i1)
    wrong = record.provenance[-1].references[0].model_copy(update={"line_id": i2})
    entry = record.provenance[-1].model_copy(update={"references": (wrong,)})
    record = record.model_copy(update={"provenance": (*record.provenance[:-1], entry)})
    result = check_stored(case, model, record)
    assert [f.code for f in result.failures] == ["computed_evidence"]


async def test_a_gap_id_that_does_not_exist_is_unknown(base, case):
    source_id, item_id = next((s, i) for s, i in computed_ids(case) if ".mr." in i)
    model, record = with_computed_fact(base, case, source_id, item_id)
    wrong = (
        record.provenance[-1]
        .references[0]
        .model_copy(update={"line_id": item_id[:-1] + ("1" if item_id[-1] != "1" else "2")})
    )
    entry = record.provenance[-1].model_copy(update={"references": (wrong,)})
    record = record.model_copy(update={"provenance": (*record.provenance[:-1], entry)})
    assert [f.code for f in check_stored(case, model, record).failures] == ["computed_unknown"]


# --- A parser that changed after the run ----------------------------------------------------


async def test_a_parser_that_moved_an_observation_is_drift_not_a_notice(base, case, monkeypatch):
    """The stored observations were parsed by the parser of the run; today's parser gives
    another value for one. That is check 6 (``observation_drift``) and only that: no
    version notice, since the record says the same version as today."""
    model, record = base
    real = parse_source

    def changed(source, timezone):
        result = real(source, timezone)
        if not result.observations:
            return result
        first, *rest = result.observations
        edited = first.model_copy(update={"value": first.value + "0"})
        return result.model_copy(update={"observations": (edited, *rest)})

    monkeypatch.setattr("hugin.cite.checker.parse_source", changed)
    result = check_stored(case, model, record)
    codes = {f.code for f in result.failures}
    assert codes == {"observation_drift"}
    assert len(result.failures) == len(
        [
            s
            for s in case.sources
            if s.rendering == GRID_RENDERING and real(s, case.timezone).observations
        ]
    )
    assert result.notices == ()


async def test_a_parser_that_lost_a_gap_fails_the_fact_that_rests_on_it(base, case, monkeypatch):
    """Computed ids survive a parser fix only while the item is still computed."""
    source_id, item_id = next((s, i) for s, i in computed_ids(case) if ".mr." in i)
    model, record = with_computed_fact(base, case, source_id, item_id)
    real = parse_source

    def lost(source, timezone):
        result: GridResult = real(source, timezone)
        return result.model_copy(update={"gaps": ()})

    monkeypatch.setattr("hugin.cite.checker.parse_source", lost)
    result = check_stored(case, model, record)
    assert [(f.owner, f.code) for f in result.failures] == [
        (f"f.{source_id}.900", "computed_unknown")
    ]


async def test_a_new_parser_version_with_the_same_parse_is_only_a_notice(base, case):
    model, record = base
    versions = record.versions.model_copy(update={"grid_parser": "grid-parser-v0"})
    result = check_stored(case, model, record.model_copy(update={"versions": versions}))
    assert result.passed
    assert [n.component for n in result.notices] == ["grid_parser"]
