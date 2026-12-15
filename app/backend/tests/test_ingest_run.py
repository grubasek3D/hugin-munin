"""Ingest step 8: the run, its record and the ``ingest`` command (``hugin/ingest/run.py``,
``hugin/ingest/record.py``, ``hugin/__main__.py``; design note ``tech/ingest-v1.md`` §8, §9, §10,
§13; user decisions P6, P9, P10).

No model is called. The provider is the real adapter (its validate-or-retry, its call log)
on the fake model server of ``tests/test_ingest_budget.py``, and the store is an in-memory
twin of ``CaseStore`` that maps the case model to the graph as the real one does. The case is
a small synthetic one, written into a temporary directory: a prose note and a grid.
"""

import json
import logging
import os
import stat
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, get_args

import pytest
from neo4j.exceptions import ServiceUnavailable

from hugin import __main__ as cli
from hugin.calllog import CallLogError, JsonlCallLog
from hugin.case import ByTool, CaseInput, CaseModel, TextSpan, load_case
from hugin.case.text import sha256_text
from hugin.case.values import iter_models
from hugin.cite import checker as checker_module
from hugin.cite import owned_spans
from hugin.core.config import Settings
from hugin.core.egress import EgressBlocked
from hugin.core.startup import startup
from hugin.graph import (
    CaseExistsError,
    CaseNotFoundError,
    GraphConfigError,
    GraphStoreError,
    to_graph,
)
from hugin.grid import observations_of, parse_case
from hugin.grid import parser as parser_module
from hugin.ingest import run as run_module
from hugin.ingest.budget import DOCUMENT_MAX_TOKENS
from hugin.ingest.document import SCHEMA_RETRIES
from hugin.ingest.merge import MERGE_MAX_TOKENS
from hugin.ingest.prompts import PROMPT_VERSION, prompt_hash
from hugin.ingest.record import (
    RUN_FAILURES,
    RecordError,
    RunFailure,
    RunRecord,
    Versions,
    read_record,
    record_path,
)
from hugin.ingest.run import (
    DELETE_COMMAND,
    RunResult,
    ingest,
    merge_line,
    source_line,
    summary_lines,
)
from hugin.provider.openai_compat import OpenAICompatProvider
from tests.test_ingest_budget import FakeModel, make_provider

pytestmark = pytest.mark.unit

CASE_ID = "case-u1"
CLOCK = datetime(2026, 11, 13, 3, 4, 5, tzinfo=UTC)

# --- The synthetic case ------------------------------------------------------------------------

PROSE = (
    "Wpis lekarski 11.02.2026 22:20\n"
    "Pacjent zgłasza kłujący ból brzucha, tętno 112/min.\n"
    "Zlecono morfinę 5 mg s.c., lek. ${lekarz_1}.\n"
)
GRID = (
    "KARTA OBSERWACJI\n"
    "Okres karty: 11.02.2026 22:00 - 12.02.2026 2:00\n"
    "\n"
    "Data i godz. | 11.02.2026 22:00 | 12.02.2026 0:15\n"
    "temp. [*C] | 37,4 | 38,9\n"
    "tętno [ud./min] | 112 | 124\n"
    "uwagi | — | lekarz dyżurny poinformowany\n"
)
MANIFEST = """\
schema_version: 1
case_id: {case_id}
language: pl
timezone: Europe/Warsaw
data_origin: synthetic
author: tests/test_ingest_run.py (invented, no real patient, hospital or person)
created: 2026-11-13
canary_placeholders:
  - lekarz_1
sources:
  - source_id: p1
    source_kind: record
    doc_type: doc.historia_choroby
    file: p1-historia-choroby.txt
    content_sha256: {prose_sha256}
    text_normalisation: nfc-lf-v1
    rendering: native_text
  - source_id: g1
    source_kind: record
    doc_type: doc.karta_obserwacji
    file: g1-karta-obserwacji.txt
    content_sha256: {grid_sha256}
    text_normalisation: nfc-lf-v1
    rendering: grid_wide_v1
    origin_medium: electronic
"""


def write_case(parent: Path, case_id: str = CASE_ID) -> Path:
    """The synthetic case in ``parent/<case_id>``: a prose note (p1) and a grid (g1)."""
    root = parent / case_id
    (root / "sources").mkdir(parents=True)
    (root / "sources" / "p1-historia-choroby.txt").write_text(PROSE, encoding="utf-8")
    (root / "sources" / "g1-karta-obserwacji.txt").write_text(GRID, encoding="utf-8")
    manifest = MANIFEST.format(
        case_id=case_id, prose_sha256=sha256_text(PROSE), grid_sha256=sha256_text(GRID)
    )
    (root / "manifest.yaml").write_text(manifest, encoding="utf-8")
    return root


# --- The model's answers, as the model would write them ------------------------------------------

PAIN = {
    "kind": "observation",
    "statement": "Pacjent zgłosił kłujący ból brzucha.",
    "evidence": [{"line": "p1.L1"}, {"line": "p1.L2", "quote": "kłujący ból brzucha"}],
    "when": {
        "as_written": "11.02.2026 22:20",
        "local": "2026-02-11T22:20",
        "precision": "minute",
        "approximate": False,
    },
}
ORDER = {
    "kind": "order",
    "status": "ordered",
    "statement": "Zlecono morfinę podskórnie.",
    "evidence": [{"line": "p1.L3", "quote": "morfinę 5 mg s.c."}],
}
CALLED = {
    "kind": "observation",
    "statement": "Poinformowano lekarza dyżurnego o stanie chorego.",
    "evidence": [{"line": "g1.t1.c2", "label": "uwagi"}],
}
FEVER = {
    "kind": "observation",
    "statement": "Temperatura wzrosła do gorączkowej.",
    "evidence": [{"line": "g1.t1.c2", "label": "temp."}],
}
PROSE_ANSWER = {"facts": [PAIN, ORDER]}
GRID_ANSWER = {"facts": [CALLED, FEVER]}
MERGE_ANSWER = {"groups": [{"facts": ["f.p1.001", "f.g1.001"]}]}
STATEMENTS = (PAIN["statement"], ORDER["statement"], CALLED["statement"], FEVER["statement"])
# Not a valid answer of any schema: every attempt of validate-or-retry fails.
INVALID = "to nie jest JSON"


# --- The store's twin ----------------------------------------------------------------------------


class MemoryStore:
    """``CaseStore``'s twin: cases in a dict, the census counted on the graph the mapping
    makes, a case never overwritten."""

    def __init__(self, *models: CaseModel) -> None:
        self.cases = {model.case_id: model for model in models}
        self.writes = 0

    def census(self, case_id: str) -> dict[str, int]:
        model = self.cases.get(case_id)
        if model is None:
            return {}
        return dict(sorted(Counter(node.label for node in to_graph(model).nodes).items()))

    def write(self, model: CaseModel) -> None:
        self.writes += 1
        if model.case_id in self.cases:
            raise CaseExistsError(f"case {model.case_id} is stored already; delete it first")
        self.cases[model.case_id] = model

    def read(self, case_id: str) -> CaseModel:
        model = self.cases.get(case_id)
        if model is None:
            raise CaseNotFoundError(f"no case {case_id} in the store")
        return model

    def delete(self, case_id: str) -> int:
        model = self.cases.pop(case_id, None)
        return 0 if model is None else len(to_graph(model).nodes)


class FailingStore(MemoryStore):
    """A store whose census or write raises ``error``."""

    def __init__(self, *, census: BaseException | None = None, write: BaseException | None = None):
        super().__init__()
        self.census_error = census
        self.write_error = write

    def census(self, case_id: str) -> dict[str, int]:
        if self.census_error is not None:
            raise self.census_error
        return super().census(case_id)

    def write(self, model: CaseModel) -> None:
        if self.write_error is not None:
            raise self.write_error
        super().write(model)


# --- Helpers -------------------------------------------------------------------------------------


@pytest.fixture
def case(tmp_path: Path) -> CaseInput:
    return load_case(write_case(tmp_path / "cases"))


class Harness:
    """The run's inputs: the fake model, the provider with a call log on disk, the store, the
    record directory."""

    def __init__(self, tmp_path: Path, *answers: Any, store: MemoryStore | None = None) -> None:
        self.model = FakeModel(*answers)
        self.calllog_dir = tmp_path / "calllog"
        self.runs_dir = tmp_path / "ingest"
        self.provider = make_provider(self.model, calllog=JsonlCallLog(self.calllog_dir))
        self.store = store if store is not None else MemoryStore()

    async def run(self, case: CaseInput, **options: Any) -> RunResult:
        return await ingest(
            case,
            self.provider,
            self.store,
            runs_dir=self.runs_dir,
            clock=lambda: CLOCK,
            **options,
        )

    def logged_call_ids(self) -> list[str]:
        """Every call in the call log, in the order made."""
        log = JsonlCallLog(self.calllog_dir)
        calls = [
            call
            for path in sorted(self.calllog_dir.glob("*.jsonl"))
            for call in log.read(date.fromisoformat(path.stem))
        ]
        return [call.call_id for call in calls]


def record_call_ids(record: RunRecord) -> list[str]:
    """Every call id the record names: the sources' (counts and chat attempts), then the
    merge's."""
    ids = [call_id for source in record.sources for call_id in source.call_ids]
    if record.merge is not None:
        ids += record.merge.call_ids
    return ids


# --- A whole case through the run ----------------------------------------------------------------


async def test_a_case_goes_through_the_run_and_is_stored(tmp_path, case):
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    result = await h.run(case)

    assert result.stored
    assert result.exit_status == 0
    assert result.detail is None
    stored = h.store.cases[CASE_ID]
    assert stored == result.model
    # Facts in time order: the note (22:20), then the cells of the 0:15 column, by extraction.
    assert [fact.fact_id for fact in stored.facts] == [
        "f.p1.001",
        "f.g1.001",
        "f.g1.002",
        "f.p1.002",
    ]
    by_id = {fact.fact_id: fact for fact in stored.facts}
    assert [fact.statement for fact in stored.facts] == [
        PAIN["statement"],
        CALLED["statement"],
        FEVER["statement"],
        ORDER["statement"],
    ]
    # 22:20 and 0:15 are disjoint: the group is linked contradicts, on the later fact.
    assert [(link.fact_id, link.relation) for link in by_id["f.g1.001"].links] == [
        ("f.p1.001", "contradicts")
    ]
    # Every fact is a new proposal of this run (§8).
    tool = ByTool(
        component="ingest-v1",
        run_id=result.record.run_id,
        model_id="test-model",
        prompt_version=PROMPT_VERSION,
    )
    assert {fact.produced_by for fact in stored.facts} == {tool}
    assert {fact.review_state for fact in stored.facts} == {"proposal"}
    # The observations are the parser's, all of them (§8).
    assert stored.observations == observations_of(parse_case(case))
    assert len(stored.observations) == 6
    assert (stored.segments, stored.persons, stored.gaps, stored.deviations) == ((), (), (), ())


async def test_the_record_holds_what_section_9_lists(tmp_path, case):
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    result = await h.run(case)
    record = read_record(result.path)

    assert record == result.record
    assert result.path == h.runs_dir / CASE_ID / f"{record.run_id}.json"
    assert record.run_id.startswith("20261113T030405Z-")
    assert (record.case_id, record.exit_status, record.stored, record.failures) == (
        CASE_ID,
        0,
        True,
        (),
    )
    assert (record.started, record.ended) == (CLOCK, CLOCK)
    assert record.versions == Versions.current()
    assert record.versions.prompt_sha256 == prompt_hash()
    assert (record.versions.text_lines, record.versions.grid_render) == (
        "text-lines-v1",
        "grid-render-v1",
    )
    assert record.versions.graph_store == "graph-store-v1"
    model = record.model
    assert (model.model_id, model.context_window) == ("test-model", 32768)
    assert (model.max_tokens, model.merge_max_tokens) == (DOCUMENT_MAX_TOKENS, MERGE_MAX_TOKENS)
    assert len(model.config_version) == 64

    prose, grid = record.sources
    assert [prose.source_id, grid.source_id] == ["p1", "g1"]
    assert prose.content_sha256 == sha256_text(PROSE)
    assert prose.text_normalisation == "nfc-lf-v1"
    assert (prose.rendering, grid.rendering) == ("text-lines-v1", "grid-render-v1")
    assert (prose.status, grid.status) == ("read", "read")
    assert (prose.facts, prose.facts_kept, grid.facts_kept) == (2, 2, 2)
    assert len(prose.parts) == 1
    part = prose.parts[0]
    assert (part.index, part.total, part.first_line, part.last_line) == (1, 1, 1, 3)
    assert part.tokens > 0
    assert part.call.prompt_tokens is not None
    assert part.call.completion_tokens == 50
    assert grid.grid is not None
    assert (grid.grid.observations, grid.grid.gaps_withheld, grid.grid.errors) == (6, False, {})
    assert prose.grid is None

    assert record.merge is not None
    assert (record.merge.status, record.merge.groups_kept, record.merge.links) == (
        "done",
        1,
        {"contradicts": 1},
    )
    assert record.case_model is not None
    assert (record.case_model.facts, record.case_model.observations) == (4, 6)
    assert record.citations is not None
    assert record.citations.passed
    assert record.citations.name == "stored"


async def test_the_record_names_every_call_of_the_run_in_order(tmp_path, case):
    """P10: every model call of the run, counts and chat calls, and nothing else."""
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    result = await h.run(case)
    named = record_call_ids(result.record)
    assert len(named) == len(set(named))
    assert named == h.logged_call_ids()
    # Counts (tokenize) and the chat calls are both among them.
    assert len(h.model.counted) > 0
    assert len(named) == len(h.model.counted) + len(h.model.chats)


async def test_the_record_has_the_provenance_of_every_citation(tmp_path, case):
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    result = await h.run(case)
    assert result.model is not None
    facts = {fact.fact_id: fact for fact in result.model.facts}
    provenance = {entry.fact_id: entry for entry in result.record.provenance}
    assert set(provenance) == set(facts)
    for fact_id, entry in provenance.items():
        fact = facts[fact_id]
        assert entry.citations == len(fact.citations)
        cited = sorted(n for reference in entry.references for n in reference.citations)
        assert cited == list(range(1, len(fact.citations) + 1))  # check 10's rule
        for reference in entry.references:
            spans = [fact.citations[n - 1] for n in reference.citations]
            assert reference.spans == tuple((s.char_start, s.char_end) for s in spans)

    pain = provenance["f.p1.001"].references
    assert [(r.ref, r.kind, r.line_id, r.line) for r in pain] == [
        (1, "prose", "p1.L1", 1),
        (2, "prose", "p1.L2", 2),
    ]
    (called,) = provenance["f.g1.001"].references
    assert (called.kind, called.line_id, called.observation_id) == (
        "cell",
        "g1.t1.c2",
        "g1.t1.r3.c2",
    )


async def test_owned_spans_name_each_span_once_with_its_role(tmp_path, case):
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    result = await h.run(case)
    assert result.model is not None
    spans = owned_spans(result.model)
    assert len({(s.owner, s.index) for s in spans}) == len(spans)
    roles = Counter(s.role for s in spans)
    citations = sum(len(fact.citations) for fact in result.model.facts)
    assert roles["citation"] == citations
    assert roles["time"] >= 1  # the note's 22:20, written in its first line
    every_observation_span = [
        m for o in result.model.observations for m in iter_models(o) if isinstance(m, TextSpan)
    ]
    assert roles["internal"] == len(every_observation_span)
    assert result.record.citations is not None
    assert result.record.citations.spans == len(spans)


async def test_the_record_is_private(tmp_path, case):
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    result = await h.run(case)
    assert stat.S_IMODE(result.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(result.path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(h.runs_dir.stat().st_mode) == 0o700


async def test_a_record_directory_open_to_others_is_refused_before_any_call(tmp_path, case):
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    (h.runs_dir / CASE_ID).mkdir(parents=True)
    (h.runs_dir / CASE_ID).chmod(0o755)
    with pytest.raises(RecordError, match="open to other users"):
        await h.run(case)
    assert (h.model.chats, h.model.counted) == ([], [])


def test_a_record_path_is_made_of_ids_only(tmp_path):
    assert record_path(tmp_path, "case-01", "20261113T030405Z-a1b2c3") == (
        tmp_path / "case-01" / "20261113T030405Z-a1b2c3.json"
    )
    for case_id, run_id in (
        ("../x", "20261113T030405Z-a1b2c3"),
        ("..", "20261113T030405Z-a1b2c3"),
        ("case-01", "../../etc"),
        ("case-01", "20261113T030405Z-a1b2c3/x"),
    ):
        with pytest.raises(ValueError, match="not a"):
            record_path(tmp_path, case_id, run_id)


def test_a_record_field_refuses_text():
    """The record's string fields are patterns no sentence matches: a field that would carry
    case text by mistake fails validation instead of being written."""
    from hugin.ingest.record import DocumentFailed, Reference  # noqa: PLC0415

    with pytest.raises(ValueError, match="validation error"):
        DocumentFailed(code="lekarz dyżurny", stage="document")
    with pytest.raises(ValueError, match="validation error"):
        Reference(ref=1, kind="prose", line_id="Pacjent zgłasza ból", citations=(1,), spans=())


# --- The failure branches: nothing stored, the record says why -----------------------------------


async def test_a_failed_document_stores_nothing_and_the_record_says_why(tmp_path, case):
    """User, 2026-10-27 (ingest-v1 §17 question 1 (a)): the case fails; the run stops at the
    failed document, so the grid after it is not read and spends no call."""
    attempts = SCHEMA_RETRIES + 1
    h = Harness(tmp_path, *[INVALID] * attempts)
    result = await h.run(case)

    assert not result.stored
    assert result.exit_status == 1
    assert h.store.cases == {}
    assert h.store.writes == 0
    record = result.record
    assert record.failures == ("document_failed",)
    prose, grid = record.sources
    assert (prose.status, grid.status) == ("failed", "not_read")
    assert prose.failure is not None
    assert (prose.failure.code, prose.failure.stage, prose.failure.part) == (
        "invalid_output",
        "document",
        1,
    )
    assert prose.failure.call_id == prose.call_ids[-1]
    assert len(h.model.chats) == attempts
    assert grid.call_ids == ()
    assert record.merge is None
    assert record.case_model is None
    assert record_call_ids(record) == h.logged_call_ids()
    assert result.detail is not None
    assert result.detail.startswith("p1: invalid_output (document, part 1, call ")


async def test_a_failed_merge_call_stores_nothing(tmp_path, case):
    """P6: a merge call with no valid answer fails the case like a document."""
    attempts = SCHEMA_RETRIES + 1
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, *[INVALID] * attempts)
    result = await h.run(case)

    assert not result.stored
    assert h.store.cases == {}
    record = result.record
    assert record.failures == ("merge_failed",)
    assert [s.status for s in record.sources] == ["read", "read"]
    assert record.merge is not None
    assert (record.merge.status, record.merge.failure) == ("failed", "invalid_output")
    assert record.merge.failure_call_id == record.merge.call_ids[-1]
    assert record.merge.links == {}
    assert record.case_model is None
    assert record_call_ids(record) == h.logged_call_ids()
    assert result.detail is not None
    assert result.detail.startswith("merge: invalid_output (call ")


async def test_a_merge_cut_on_purpose_stores_the_chronology(tmp_path, case):
    """P6: a deliberate cut of the merge stays possible; the case is stored without links."""
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER)
    result = await h.run(case, merge_call=False)

    assert result.stored
    record = result.record
    assert record.merge is not None
    assert (record.merge.status, record.merge.call_ids, record.merge.links) == ("cut", (), {})
    assert record.model.merge_max_tokens is None
    assert len(h.model.chats) == 2
    assert all(fact.links == () for fact in h.store.cases[CASE_ID].facts)


async def test_an_unparsed_grid_fails_the_case_before_any_call(tmp_path, case, monkeypatch):
    """P9: a grid that parses to nothing (the parser's last guard, error ``unparsed``) is a
    failed document: nothing stored, no model call, the record names the source."""

    def overflow(self):
        raise OverflowError("date out of range")

    monkeypatch.setattr(parser_module._Parse, "run", overflow)
    h = Harness(tmp_path)
    result = await h.run(case)

    assert not result.stored
    assert h.store.cases == {}
    assert (h.model.chats, h.model.counted) == ([], [])
    record = result.record
    assert record.failures == ("unparsed",)
    prose, grid = record.sources
    assert (prose.status, grid.status) == ("not_read", "unparsed")
    assert grid.grid is not None
    assert (grid.grid.unparsed_line, grid.grid.observations) == (1, 0)
    assert grid.grid.errors == {"unparsed": 1}
    assert result.detail == "grid sources that gave nothing (unparsed): g1"


async def test_a_stored_case_is_refused_before_any_call(tmp_path, case):
    stored = CaseModel(schema_version=1, case_id=CASE_ID, sources=run_module.source_stamps(case))
    h = Harness(tmp_path, store=MemoryStore(stored))
    result = await h.run(case)

    assert not result.stored
    assert h.store.cases == {CASE_ID: stored}
    assert (h.model.chats, h.model.counted) == ([], [])
    assert result.record.failures == ("case_exists",)
    assert [s.status for s in result.record.sources] == ["not_read", "not_read"]
    command = DELETE_COMMAND.format(case_id=CASE_ID)
    assert command == "python -m hugin case-delete case-u1 --yes"
    assert result.detail == f"case {CASE_ID} is stored already; delete it with: {command}"


async def test_a_case_stored_meanwhile_is_refused_at_the_write(tmp_path, case):
    error = CaseExistsError(f"case {CASE_ID} was stored meanwhile")
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER, store=FailingStore(write=error))
    result = await h.run(case)
    assert not result.stored
    assert result.record.failures == ("case_exists",)
    assert result.record.case_model is not None  # built and checked, then refused
    assert result.detail is not None
    assert "case-delete case-u1 --yes" in result.detail


@pytest.mark.parametrize(
    ("store", "failure", "calls"),
    [
        (FailingStore(census=ServiceUnavailable("no route")), "store_failed", False),
        (
            FailingStore(census=EgressBlocked("connect", "127.0.0.1:7687")),
            "egress_blocked",
            False,
        ),
        (FailingStore(write=GraphStoreError("case-u1: edges not all made")), "store_failed", True),
    ],
)
async def test_a_store_that_fails_stores_nothing(tmp_path, case, store, failure, calls):
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER, store=store)
    result = await h.run(case)
    assert not result.stored
    assert result.record.failures == (failure,)
    assert bool(h.model.chats) is calls
    assert result.detail is not None
    assert result.detail.startswith("the store: ")
    # A driver's message is not shown, only its class.
    assert "no route" not in result.detail


async def test_citations_below_100_percent_are_not_stored(tmp_path, case, monkeypatch):
    """citation-checker-v1 question 1 (a): the checker runs before the write. Ingest copies
    every quote from the source, so a failure is planted: the first citation the checker gets
    is moved one code point, its quote kept (check 3, ``not_at_offsets``). Checks 6 to 10 in
    the run are tested in ``tests/test_cite_stored.py``."""
    real = checker_module.owned_spans

    def moved(model):
        first, *rest = real(model)
        span = first.span.model_copy(
            update={"char_start": first.span.char_start + 1, "char_end": first.span.char_end + 1}
        )
        return (first.model_copy(update={"span": span}), *rest)

    monkeypatch.setattr(checker_module, "owned_spans", moved)
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    result = await h.run(case)
    assert not result.stored
    assert h.store.writes == 0
    record = result.record
    assert record.failures == ("citations_failed",)
    assert record.citations is not None
    assert [(f.owner, f.index, f.code) for f in record.citations.failures] == [
        ("f.p1.001", 1, "not_at_offsets")
    ]
    assert record.case_model is not None
    assert result.detail is not None
    assert result.detail.startswith("citations: stored: ")


async def test_a_case_model_the_schema_refuses_is_recorded_by_place_and_type(
    tmp_path, case, monkeypatch
):
    """V10: observation ids that repeat. The record keeps where and the error type, never
    the input or pydantic's message."""
    monkeypatch.setattr(run_module, "observations_of", lambda results: observations_of(results) * 2)
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    result = await h.run(case)
    assert not result.stored
    record = result.record
    assert record.failures == ("case_model_invalid",)
    assert [(p.loc, p.type) for p in record.validation] == [((), "value_error")]
    assert record.case_model is None
    assert record.provenance  # the facts' ids were made; nothing was stored


class StopAt:
    """A provider whose chat calls raise ``error``; counts go through."""

    def __init__(self, inner: OpenAICompatProvider, error: BaseException) -> None:
        self.inner = inner
        self.error = error
        self.model_id = inner.model_id
        self.config_version = inner.config_version
        self.context_window = inner.context_window

    async def complete(self, request):
        raise self.error

    async def count_tokens(self, text):
        return await self.inner.count_tokens(text)

    async def aclose(self):
        await self.inner.aclose()


async def test_an_egress_refusal_stops_the_run_and_is_recorded(tmp_path, case):
    h = Harness(tmp_path)
    blocked = EgressBlocked("connect", "192.0.2.9:8081")
    result = await ingest(
        case,
        StopAt(h.provider, blocked),
        h.store,
        runs_dir=h.runs_dir,
    )
    assert not result.stored
    assert result.record.failures == ("egress_blocked",)
    assert [s.status for s in result.record.sources] == ["stopped", "not_read"]
    assert result.detail == "egress refused: 192.0.2.9:8081 (connect) is not on the allow-list"


class BrokenCallLog:
    """A call log that cannot be written: the provider sends nothing (written ahead)."""

    async def append(self, entry: Any) -> None:
        raise CallLogError("call log var/calllog/2026-11-13.jsonl: No space left on device")


async def test_a_call_log_failure_stops_the_run_and_is_recorded(tmp_path, case):
    model = FakeModel(PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    provider = make_provider(model, calllog=BrokenCallLog())
    result = await ingest(case, provider, MemoryStore(), runs_dir=tmp_path / "ingest")
    assert not result.stored
    assert result.record.failures == ("call_log_failed",)
    assert [s.status for s in result.record.sources] == ["stopped", "not_read"]
    assert (model.chats, model.counted) == ([], [])
    assert result.detail is not None
    assert result.detail.endswith("No space left on device")


async def test_a_bug_is_recorded_and_raised(tmp_path, case, monkeypatch):
    async def broken(*args, **kwargs):
        raise RuntimeError("a bug")

    monkeypatch.setattr(run_module, "merge", broken)
    h = Harness(tmp_path, PROSE_ANSWER, GRID_ANSWER)
    with pytest.raises(RuntimeError, match="a bug"):
        await h.run(case)
    (path,) = (h.runs_dir / CASE_ID).iterdir()
    record = read_record(path)
    assert (record.failures, record.error, record.stored) == (
        ("internal_error",),
        "RuntimeError",
        False,
    )
    assert [s.status for s in record.sources] == ["read", "read"]


async def test_an_interrupt_is_recorded_and_raised(tmp_path, case):
    h = Harness(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        await ingest(case, StopAt(h.provider, KeyboardInterrupt()), h.store, runs_dir=h.runs_dir)
    (path,) = (h.runs_dir / CASE_ID).iterdir()
    record = read_record(path)
    assert (record.failures, record.error) == (("interrupted",), "KeyboardInterrupt")
    assert [s.status for s in record.sources] == ["stopped", "not_read"]


def test_every_failure_code_is_listed():
    assert get_args(RunFailure.__value__) == RUN_FAILURES


# --- The command ---------------------------------------------------------------------------------


@pytest.fixture
def command(monkeypatch, egress_hook, tmp_path):
    """``main()`` with the real startup on settings that ignore the developer's .env, the
    call log and the run records in the test's directory, ``open_provider`` on the fake
    model and ``open_case_store`` on a memory store. Returns a function that sets the
    answers and the store."""
    for name in list(os.environ):
        if name.startswith("HUGIN_"):
            monkeypatch.delenv(name)
    settings = Settings(
        _env_file=None,
        egress_allow=("127.0.0.1:8081",),
        calllog_dir=tmp_path / "calllog",
        ingest_runs_dir=tmp_path / "ingest",
    )
    monkeypatch.setattr(cli, "startup", lambda: startup(settings))

    def arrange(*answers: Any, store: MemoryStore | None = None) -> tuple[FakeModel, MemoryStore]:
        model = FakeModel(*answers)
        memory = store if store is not None else MemoryStore()

        def open_fake(settings_: Settings, model_id: str | None = None) -> OpenAICompatProvider:
            if model_id not in (None, "test-model"):
                from hugin.provider import RegistryError  # noqa: PLC0415

                raise RegistryError(f"unknown model id {model_id!r}")
            return make_provider(model, calllog=JsonlCallLog(settings_.calllog_dir))

        class Opened:
            def __enter__(self) -> MemoryStore:
                return memory

            def __exit__(self, *exc: object) -> None:
                return None

        monkeypatch.setattr(cli, "open_provider", open_fake)
        monkeypatch.setattr(cli, "open_case_store", Opened)
        return model, memory

    arrange.settings = settings  # type: ignore[attr-defined]
    return arrange


def test_ingest_prints_a_line_per_source_the_merge_and_the_totals(command, tmp_path, capsys):
    case_dir = write_case(tmp_path / "cases")
    _, store = command(PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    assert cli.main(["ingest", str(case_dir)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert CASE_ID in store.cases
    assert out[0].startswith("case      case-u1: 2 sources, model test-model (config ")
    assert out[1].startswith("p1        text-lines-v1  parts 1  tokens ")
    assert "facts 2 of 2  dropped refs 0, times 0" in out[1]
    assert out[2].startswith("g1        grid-render-v1  parts 1  tokens ")
    assert out[3].startswith("merge     done: batches 1, calls 3, groups 1 kept, 0 dropped, ")
    assert "links 1 contradicts" in out[3]
    assert out[4].startswith("totals    4 facts, 6 observations, citations 20 spans 100.0%, ")
    assert out[5] == "stored    case-u1"
    (record_file,) = (tmp_path / "ingest" / CASE_ID).iterdir()
    run_id = record_file.stem
    assert out[6:] == [
        f"run       {run_id}",
        f"call log  {tmp_path / 'calllog'}",
        f"record    {record_file}",
    ]


def test_ingest_of_a_stored_case_exits_1_with_the_delete_command(command, tmp_path, capsys):
    case_dir = write_case(tmp_path / "cases")
    stored = CaseModel(
        schema_version=1, case_id=CASE_ID, sources=run_module.source_stamps(load_case(case_dir))
    )
    model, _ = command(store=MemoryStore(stored))
    assert cli.main(["ingest", str(case_dir)]) == 1
    captured = capsys.readouterr()
    assert "error: case case-u1 is stored already; delete it with: " in captured.err
    assert "python -m hugin case-delete case-u1 --yes" in captured.err
    assert "FAILED    case_exists: case not stored" in captured.out
    assert model.chats == []
    assert len(list((tmp_path / "ingest" / CASE_ID).iterdir())) == 1


def test_ingest_of_a_failed_document_exits_1(command, tmp_path, capsys):
    case_dir = write_case(tmp_path / "cases")
    command(*[INVALID] * (SCHEMA_RETRIES + 1))
    assert cli.main(["ingest", str(case_dir)]) == 1
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert "FAILED invalid_output (document, part 1, call " in lines[1]
    assert lines[2] == "g1        not read"
    assert "error: p1: invalid_output" in captured.err


def test_ingest_with_an_unknown_model_exits_2(command, tmp_path, capsys):
    case_dir = write_case(tmp_path / "cases")
    command()
    assert cli.main(["ingest", str(case_dir), "--model", "no-such-model"]) == 2
    assert "unknown model id" in capsys.readouterr().err
    assert not (tmp_path / "ingest").exists()


def test_ingest_without_the_graph_settings_exits_2(command, tmp_path, capsys, monkeypatch):
    case_dir = write_case(tmp_path / "cases")
    command()

    def missing():
        raise GraphConfigError("NEO4J_PASSWORD is not set")

    monkeypatch.setattr(cli, "open_case_store", missing)
    assert cli.main(["ingest", str(case_dir)]) == 2
    assert "error: NEO4J_PASSWORD is not set" in capsys.readouterr().err


def test_ingest_of_a_case_that_does_not_load_exits_1(command, tmp_path, capsys):
    case_dir = write_case(tmp_path / "cases")
    (case_dir / "sources" / "p1-historia-choroby.txt").write_text(PROSE + "dopisek\n")
    model, _ = command()
    assert cli.main(["ingest", str(case_dir)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert "dopisek" not in err
    assert model.chats == []
    assert not (tmp_path / "ingest").exists()


# --- No case text outside the call log and the store (§10) ---------------------------------------


def needles(case: CaseInput, model: CaseModel) -> set[str]:
    """Every text of the run that must not leave the call log and the store: each statement,
    each quote of a span of the case model, each line and each cell of the sources. Pieces of
    four code points or more with a letter in them: a bare number or a dash could stand in a
    count or a time of the record by chance."""
    texts = set(STATEMENTS)
    texts |= {fact.statement for fact in model.facts}
    texts |= {m.quote for m in iter_models(model) if isinstance(m, TextSpan)}
    for source in case.sources:
        assert source.content is not None
        for line in source.content.splitlines():
            texts.add(line.strip())
            texts |= {cell.strip() for cell in line.split("|")}
    return {t for t in texts if len(t) >= 4 and any(c.isalpha() for c in t)}


def test_no_case_text_in_the_record_the_output_or_the_log(command, tmp_path, capsys, caplog):
    """§10: a run on the fake model writes case text only to the call log and the store. Every
    byte it wrote elsewhere (the record, stdout, stderr, the application log) is searched for
    every statement, quote, line and cell of the case."""
    case_dir = write_case(tmp_path / "cases")
    # One correction call on the way: a quote that is not in its line, corrected.
    wrong = {**ORDER, "evidence": [{"line": "p1.L3", "quote": "morfina 5 mg"}]}
    corrected = {"facts": [{"number": 2, "fact": ORDER}]}
    _, store = command({"facts": [PAIN, wrong]}, corrected, GRID_ANSWER, MERGE_ANSWER)
    with caplog.at_level(logging.DEBUG):
        assert cli.main(["ingest", str(case_dir)]) == 0
    captured = capsys.readouterr()
    (record_file,) = (tmp_path / "ingest" / CASE_ID).iterdir()
    written = {
        "record": record_file.read_text(encoding="utf-8"),
        "stdout": captured.out,
        "stderr": captured.err,
        "log": caplog.text,
    }
    case = load_case(case_dir)
    found = needles(case, store.cases[CASE_ID])
    assert len(found) >= 15
    assert "kłujący ból brzucha" in found
    assert "lekarz dyżurny poinformowany" in found
    leaks = {(where, text) for where, data in written.items() for text in found if text in data}
    assert leaks == set()
    # The call log has them: the scan would see a leak.
    calllog = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "calllog").glob("*.jsonl"))
    assert "kłujący ból brzucha" in calllog
    # The record holds ids, numbers and codes: its JSON parses back into the record model.
    assert RunRecord.model_validate_json(written["record"]).stored


def test_print_lines_have_no_text_of_their_own_making(tmp_path):
    """The printed lines of a failed run name codes and ids."""
    from hugin.ingest.record import MergeRun, SourceRun  # noqa: PLC0415

    source = SourceRun(
        source_id="s05",
        content_sha256="a" * 64,
        text_normalisation="nfc-lf-v1",
        status="not_read",
    )
    assert source_line(source) == "s05       not read"
    merged = MergeRun(
        status="cut", facts=3, timeless=1, prompt_version="merge-prompt-v1", prompt_sha256="b" * 64
    )
    assert merge_line(merged) == "merge     cut: no merge call, 3 facts in time order, no links"


def test_json_of_the_record_is_plain(tmp_path):
    """The record file is JSON a reader without our models can read."""
    record = RunRecord(
        run_id="20261113T030405Z-a1b2c3",
        case_id=CASE_ID,
        started=CLOCK,
        ended=CLOCK,
        exit_status=1,
        stored=False,
        failures=("case_exists",),
        versions=Versions.current(),
        model={
            "model_id": "test-model",
            "config_version": "c" * 64,
            "context_window": 32768,
            "max_tokens": 8192,
        },
        sources=(),
    )
    data = json.loads(record.model_dump_json())
    assert data["format"] == "ingest-run-v1"
    assert data["failures"] == ["case_exists"]
    assert summary_lines(RunResult(record, tmp_path / "r.json"), tmp_path)[1] == (
        "FAILED    case_exists: case not stored"
    )
