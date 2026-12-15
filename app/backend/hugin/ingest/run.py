"""Ingest step 8: the run, a case in and a case model out (design note ``tech/ingest-v1.md`` §8,
§9, §10; user decisions P6, P9, P10).

``ingest`` takes a loaded case, a model provider and the case store, in this order:

1. **Before any model call** the run record's directory is made private (``record.prepare``)
   and the store is asked whether the case id is stored. A stored case is never overwritten
   (B3): the run stops with ``case_exists`` and the caller prints the command that deletes it.
2. **Every grid source is parsed** (``grid-parser-v1``). A grid that gives nothing, error
   ``unparsed``, fails the case like a document (user decision P9): nothing is stored, and the
   record names every such source. No model call is made for the case then.
3. **The documents are read** in manifest order, one at a time, through one ``Budget`` (calls
   run one at a time: the router holds one model and serves other work too). The first
   document that fails stops the run: nothing will be stored (user, 2026-10-27, §17 question
   1 (a)), so the sources after it are not read and spend no calls; the record says which
   document failed, at which stage and call, and why.
4. **The merge** (§7): the same-event groups and the chronology. A failed merge call fails the
   case like a document (user decision P6). ``merge_call=False`` cuts the merge on purpose
   (§14): the case is stored with the chronology and no link, and the record says ``cut``.
5. **The case model** (§8): the facts in chronological order, every observation of every grid
   as the parser gives it, new proposals produced by ``ingest-v1``; validated by the case
   schema (V10). A refusal is ``case_model_invalid``, recorded by field and error type only.
6. **The citation checker** (citation-checker-v1, ``check_stored``, checks 1 to 10) on the
   case model and the run record as it stands before the write (stored false; the checker
   reads its versions and its provenance): a case below 100% is not stored
   (``citations_failed``).
7. **One transaction** through ``CaseStore.write``.
8. **The run record**, written once at the end, also on failure (``hugin.ingest.record``).

A run never raises for a case that fails: the record and ``RunResult`` say why. An egress
refusal and a call-log failure stop the run and are recorded as such. Any other exception is
a bug: the record is written with ``internal_error`` (or ``interrupted``) and the exception's
class, and the exception goes on. Nothing here prints or logs case text: lines and messages
hold ids, codes, counts and call ids.
"""

import asyncio
import logging
import re
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Protocol, assert_never

from neo4j.exceptions import DriverError, Neo4jError
from pydantic import ValidationError

from hugin.calllog import CallLogError
from hugin.case import ByTool, CaseInput, CaseModel, Source, source_stamps
from hugin.cite import InputResult, check_stored
from hugin.core.egress import EgressBlocked
from hugin.graph import CaseExistsError, GraphStoreError
from hugin.grid import GRID_RENDERING, GridResult, observations_of, parse_case, render_grid
from hugin.ingest.budget import DOCUMENT_MAX_TOKENS, Budget
from hugin.ingest.document import Document, DocumentOutcome, read_document
from hugin.ingest.merge import MERGE_MAX_TOKENS, Merged, SourceFacts, merge
from hugin.ingest.prompts import PROMPT_VERSION
from hugin.ingest.record import (
    INGEST_COMPONENT,
    CaseModelBuilt,
    FactProvenance,
    MergeRun,
    ModelUsed,
    RecordError,
    RunFailure,
    RunRecord,
    SourceRun,
    SourceStatus,
    ValidationProblem,
    Versions,
    links_of,
    new_run_id,
    prepare,
    provenance_of,
    record_path,
    write_record,
)
from hugin.provider import ModelProvider

logger = logging.getLogger(__name__)

# The command that removes a stored case (B3: deletion is explicit and separate).
DELETE_COMMAND: Final = "python -m hugin case-delete {case_id} --yes"

# What a store call may raise besides a bug: our refusals, the egress guard's, the driver's
# and the server's. ``store_error`` says how each is shown.
STORE_ERRORS: Final = (EgressBlocked, GraphStoreError, Neo4jError, DriverError)


class CaseWriter(Protocol):
    """What the run needs of the case store (``hugin.graph.CaseStore``)."""

    def census(self, case_id: str) -> Mapping[str, int]:
        """The stored case's nodes by label; empty when no case of this id is stored."""
        ...

    def write(self, model: CaseModel) -> None:
        """Store ``model`` in one transaction; ``CaseExistsError`` when it is stored."""
        ...


type SourceProgress = Callable[[SourceRun], None]


@dataclass(frozen=True, slots=True)
class RunResult:
    """A run's outcome: its record and where it was written; the case model it built, when it
    got that far (stored when ``record.stored``); and ``detail``, one line for the terminal
    on why the run failed (ids, codes and our own error messages, never case text)."""

    record: RunRecord
    path: Path
    model: CaseModel | None = None
    detail: str | None = None
    written: bool = True

    @property
    def stored(self) -> bool:
        return self.record.stored

    @property
    def exit_status(self) -> int:
        """The record's, or 1 when the record could not be written (``written`` false)."""
        return self.record.exit_status if self.written else 1


async def ingest(
    case: CaseInput,
    provider: ModelProvider,
    store: CaseWriter,
    *,
    runs_dir: Path,
    merge_call: bool = True,
    max_tokens: int = DOCUMENT_MAX_TOKENS,
    on_source: SourceProgress | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> RunResult:
    """Run ingest on ``case`` (see the module). ``runs_dir`` holds the run records
    (``Settings.ingest_runs_dir``); ``merge_call=False`` cuts the merge call (§14);
    ``on_source`` is called with each source's record as soon as the source is read.

    Raises ``RecordError`` before any call when the record's directory cannot be made private.
    Otherwise returns, except for a bug or an interrupt, which is recorded and raised again.
    A record that cannot be written at the end is logged and reported in ``RunResult``
    (``written`` false, ``detail``): the run's other work, a stored case included, stands.
    """
    started = clock()
    run_id = new_run_id(started)
    path = record_path(runs_dir, case.case_id, run_id)
    prepare(path)
    run = _Run(case, provider, store, run_id, merge_call, max_tokens, on_source, started, clock)
    try:
        await run.go()
        record = run.record(started, clock())
    except BaseException as exc:
        stopped = isinstance(exc, KeyboardInterrupt | asyncio.CancelledError)
        run.fail("interrupted" if stopped else "internal_error", None, error=type(exc).__name__)
        try:
            write_record(path, run.record(started, clock()))
        except Exception as failed:  # the first exception is the one to raise
            logger.warning("ingest run %s: no run record (%s)", run_id, type(failed).__name__)
        raise
    try:
        write_record(path, record)
    except RecordError as exc:
        logger.warning("ingest %s run %s: no run record", case.case_id, run_id)
        detail = "; ".join(d for d in (run.detail, f"no run record: {exc}") if d)
        return RunResult(record, path, run.model, detail, written=False)
    return RunResult(record, path, run.model, run.detail)


# --- The run --------------------------------------------------------------------------------------


class _Run:
    def __init__(
        self,
        case: CaseInput,
        provider: ModelProvider,
        store: CaseWriter,
        run_id: str,
        merge_call: bool,
        max_tokens: int,
        on_source: SourceProgress | None,
        started: datetime,
        clock: Callable[[], datetime],
    ) -> None:
        self.case = case
        self.provider = provider
        self.store = store
        self.run_id = run_id
        self.merge_call = merge_call
        self.max_tokens = max_tokens
        self.on_source = on_source
        self.started = started
        self.clock = clock
        self.grids: dict[str, GridResult] = {}
        self.sources: list[SourceRun] = []
        self.outcomes: list[DocumentOutcome] = []
        self.merge_run: MergeRun | None = None
        self.model: CaseModel | None = None
        self.validation: tuple[ValidationProblem, ...] = ()
        self.citations: InputResult | None = None
        self.provenance: tuple[FactProvenance, ...] = ()
        self.reading: str | None = None
        self.failures: list[RunFailure] = []
        self.error: str | None = None
        self.detail: str | None = None
        self.stored = False

    def fail(self, code: RunFailure, detail: str | None, *, error: str | None = None) -> None:
        self.failures.append(code)
        self.error = error
        if detail is not None:
            self.detail = detail
        logger.warning("ingest %s run %s: %s", self.case.case_id, self.run_id, code)

    async def go(self) -> None:
        try:
            await self._steps()
        except EgressBlocked as exc:
            self.fail("egress_blocked", str(exc))
        except CallLogError as exc:
            self.fail("call_log_failed", str(exc))

    async def _steps(self) -> None:
        if not self._absent() or not self._parsed():
            return
        if not await self._read():
            return
        merged = await self._merge()
        if merged is None:
            return
        model = self._build(merged)
        if model is None or not self._checked(model):
            return
        self._write(model)

    # --- 1. the store -------------------------------------------------------------------------

    def _absent(self) -> bool:
        case_id = self.case.case_id
        try:
            census = self.store.census(case_id)
        except STORE_ERRORS as exc:
            self._store_failed(exc)
            return False
        if census:
            self._exists()
            return False
        return True

    def _exists(self) -> None:
        case_id = self.case.case_id
        command = DELETE_COMMAND.format(case_id=case_id)
        self.fail("case_exists", f"case {case_id} is stored already; delete it with: {command}")

    def _store_failed(self, exc: BaseException) -> None:
        code: RunFailure = "egress_blocked" if isinstance(exc, EgressBlocked) else "store_failed"
        self.fail(code, f"the store: {store_error(exc)}")

    # --- 2. the grids -------------------------------------------------------------------------

    def _parsed(self) -> bool:
        self.grids = {result.source_id: result for result in parse_case(self.case)}
        unparsed = [
            source_id
            for source_id, result in self.grids.items()
            if any(item.code == "unparsed" for item in result.errors)
        ]
        if not unparsed:
            return True
        for source in self.case.sources:
            status: SourceStatus = "unparsed" if source.source_id in unparsed else "not_read"
            self._add(SourceRun.unread(source, status, self.grids.get(source.source_id)))
        self.fail("unparsed", f"grid sources that gave nothing (unparsed): {', '.join(unparsed)}")
        return False

    # --- 3. the documents ---------------------------------------------------------------------

    async def _read(self) -> bool:
        budget = Budget(self.provider, max_tokens=self.max_tokens)
        for source in self.case.sources:
            grid = self.grids.get(source.source_id)
            self.reading = source.source_id
            began = time.monotonic()
            outcome = await read_document(self._document(source, grid), budget)
            self.reading = None
            self.outcomes.append(outcome)
            self._add(SourceRun.of(source, outcome, time.monotonic() - began, grid))
            failure = outcome.failure
            if failure is not None:
                # The sources after it are not read: the record lists them as not_read.
                where = f"{failure.stage}, part {failure.part}, call {failure.call_id}"
                self.fail("document_failed", f"{source.source_id}: {failure.code} ({where})")
                return False
        return True

    def _document(self, source: Source, grid: GridResult | None) -> Document:
        timezone = self.case.timezone
        if source.rendering == GRID_RENDERING:
            if grid is None:  # pragma: no cover (parse_case parses every grid source)
                raise AssertionError(f"{source.source_id}: a grid source without its parse")
            return Document.grid(source, grid, render_grid(source, grid, timezone), timezone)
        return Document.prose(source, timezone)

    def _add(self, source_run: SourceRun) -> None:
        self.sources.append(source_run)
        if self.on_source is not None:
            self.on_source(source_run)

    # --- 4. the merge -------------------------------------------------------------------------

    async def _merge(self) -> Merged | None:
        produced_by = ByTool(
            component=INGEST_COMPONENT,
            run_id=self.run_id,
            model_id=self.provider.model_id,
            prompt_version=PROMPT_VERSION,
        )
        doc_types = {source.source_id: source.doc_type for source in self.case.sources}
        documents = [
            SourceFacts(outcome.source_id, doc_types[outcome.source_id], outcome.facts(produced_by))
            for outcome in self.outcomes
        ]
        self.provenance = provenance_of(self.outcomes)
        began = time.monotonic()
        merged = await merge(
            documents,
            self.provider if self.merge_call else None,
            timezone_name=self.case.timezone,
        )
        self.merge_run = MergeRun.of(merged.record, time.monotonic() - began)
        if merged.record.status == "failed":
            record = merged.record
            detail = f"merge: {record.failure} (call {record.failure_call_id})"
            self.fail("merge_failed", detail)
            return None
        return merged

    # --- 5. the case model --------------------------------------------------------------------

    def _build(self, merged: Merged) -> CaseModel | None:
        try:
            model = CaseModel(
                schema_version=1,
                case_id=self.case.case_id,
                sources=source_stamps(self.case),
                facts=merged.facts,
                observations=observations_of(tuple(self.grids.values())),
            )
        except ValidationError as exc:
            self.validation = validation_problems(exc)
            self.fail("case_model_invalid", f"the case model: {exc.error_count()} errors")
            return None
        self.model = model
        return model

    # --- 6. the citation checker --------------------------------------------------------------

    def _checked(self, model: CaseModel) -> bool:
        # The record as it would be written now: checks 7 to 10 read its provenance.
        before_write = self.record(self.started, self.clock())
        result = check_stored(self.case, model, before_write)
        self.citations = result
        # Clean, not passed: an empty model has no wrong citation to keep out of the store;
        # check-citations and the closing check fail it (review F3).
        if result.clean:
            return True
        self.fail("citations_failed", f"citations: {result.line()}")
        return False

    # --- 7. the write -------------------------------------------------------------------------

    def _write(self, model: CaseModel) -> None:
        try:
            self.store.write(model)
        except CaseExistsError:
            self._exists()
            return
        except STORE_ERRORS as exc:
            self._store_failed(exc)
            return
        self.stored = True

    # --- 8. the record ------------------------------------------------------------------------

    def record(self, started: datetime, ended: datetime) -> RunRecord:
        built = None
        if self.model is not None:
            built = CaseModelBuilt(
                facts=len(self.model.facts),
                observations=len(self.model.observations),
                links=links_of(self.model.facts),
            )
        return RunRecord(
            run_id=self.run_id,
            case_id=self.case.case_id,
            started=started.astimezone(UTC),
            ended=ended.astimezone(UTC),
            exit_status=0 if self.stored and not self.failures else 1,
            stored=self.stored,
            failures=tuple(self.failures),
            error=self.error,
            versions=Versions.current(),
            model=ModelUsed(
                model_id=self.provider.model_id,
                config_version=self.provider.config_version,
                context_window=self.provider.context_window,
                max_tokens=self.max_tokens,
                merge_max_tokens=MERGE_MAX_TOKENS if self.merge_call else None,
            ),
            sources=self._all_sources(),
            merge=self.merge_run,
            case_model=built,
            validation=self.validation,
            citations=self.citations,
            provenance=self.provenance,
        )

    def _all_sources(self) -> tuple[SourceRun, ...]:
        """The sources done, then the rest in manifest order: the one being read when the run
        stopped (``stopped``; its calls are in the call log), the others ``not_read``."""
        done = {source.source_id for source in self.sources}
        rest = [
            SourceRun.unread(
                source,
                "stopped" if source.source_id == self.reading else "not_read",
                self.grids.get(source.source_id),
            )
            for source in self.case.sources
            if source.source_id not in done
        ]
        return (*self.sources, *rest)


def store_error(exc: BaseException) -> str:
    """How a store error is shown: our own errors (``GraphStoreError``, ``EgressBlocked``)
    name ids, labels, counts and addresses; a driver's or server's message is not ours to
    vouch for, so only its class is shown."""
    if isinstance(exc, GraphStoreError | EgressBlocked):
        return str(exc)
    return type(exc).__name__


# --- Validation -----------------------------------------------------------------------------------


def validation_problems(exc: ValidationError) -> tuple[ValidationProblem, ...]:
    """The errors of a refused case model by place and type. A place that is not a plain
    field name or index (a validator's own name) is shown as ``_``; the input and the message
    are left out."""
    problems = []
    for error in exc.errors(include_url=False, include_context=False, include_input=False):
        loc = tuple(
            part if isinstance(part, int) or _PLAIN.fullmatch(part) else "_"
            for part in error["loc"]
        )
        kind = error["type"] if _CODE.fullmatch(error["type"]) else "other"
        problems.append(ValidationProblem(loc=loc, type=kind))
    return tuple(problems)


_PLAIN: Final = re.compile(r"[A-Za-z0-9_.-]{0,64}")
_CODE: Final = re.compile(r"[a-z][a-z0-9_]{0,63}")


# --- The lines the CLI prints (§9: ids, codes, counts and seconds; never case text) --------------

# The first column of every line: a source id, or what the line is about.
LABEL_WIDTH: Final = 10


def source_line(source: SourceRun) -> str:
    """One source: id, rendering, parts, tokens counted and used, facts kept, references and
    times dropped, seconds; or why it was not read."""
    head = labelled(source.source_id, "")
    match source.status:
        case "unparsed":
            grid = source.grid
            where = (
                ""
                if grid is None or grid.unparsed_line is None
                else f" at line {grid.unparsed_line}"
            )
            return f"{head}grid unparsed{where}: nothing read"
        case "not_read":
            return f"{head}not read"
        case "stopped":
            return f"{head}stopped while reading it: the run ended there"
        case "read" | "failed":
            pass
        case _ as unreachable:
            assert_never(unreachable)
    used = f"{_n(source.prompt_tokens)} in, {_n(source.completion_tokens)} out"
    parts = [
        f"{head}{source.rendering or '?'}",
        f"parts {len(source.parts)}",
        f"tokens {source.tokens_counted} counted, {used}",
    ]
    failure = source.failure
    if failure is None:
        parts.append(f"facts {source.facts_kept} of {source.facts}")
        parts.append(
            f"dropped refs {sum(source.references_dropped.values())}, "
            f"times {sum(source.times_dropped.values())}"
        )
        if source.quotes_located or source.quotes_unlocated:  # IN11 (a)
            parts.append(
                f"quotes {source.quotes_located} located, "
                f"{sum(source.quotes_unlocated.values())} not"
            )
        dropped = source.facts_dropped.get("value_not_in_evidence", 0)
        parts.append(f"values {source.values_checked} checked, {dropped} facts dropped")
        if broken := source.facts_dropped.get("value_check_failed", 0):  # review F1
            parts.append(f"VALUE CHECK FAILED on {broken} facts (dropped; see the log)")
        if refused := sum(source.corrections_refused.values()):  # ingest-resolve-v3
            parts.append(f"corrections {refused} refused")
    else:
        where = f"{failure.stage}, part {failure.part or '-'}, call {failure.call_id or '-'}"
        parts.append(f"FAILED {failure.code} ({where})")
    parts.append(f"{source.seconds or 0:.1f} s")
    return "  ".join(parts)


def merge_line(merge_run: MergeRun) -> str:
    """The merge: its status, batches and calls, groups, links by relation, seconds."""
    head = labelled("merge", "")
    if merge_run.status == "cut":
        return f"{head}cut: no merge call, {merge_run.facts} facts in time order, no links"
    calls = f"batches {len(merge_run.batches)}, calls {len(merge_run.call_ids)}"
    if merge_run.status == "failed":
        call = merge_run.failure_call_id or "-"
        return f"{head}FAILED {merge_run.failure} (call {call}), {calls}"
    dropped = sum(merge_run.groups_dropped.values())
    links = ", ".join(f"{n} {relation}" for relation, n in merge_run.links.items()) or "none"
    return (
        f"{head}done: {calls}, groups {merge_run.groups_kept} kept, {dropped} dropped, "
        f"links {links}, {merge_run.seconds or 0:.1f} s"
    )


def summary_lines(result: RunResult, calllog_dir: Path) -> list[str]:
    """The totals, the outcome, the run id, the call-log directory and the record's path."""
    record = result.record
    read = [source for source in record.sources if source.status in ("read", "failed")]
    built = record.case_model
    citations = "not checked"
    if record.citations is not None:
        citations = f"{record.citations.spans} spans {record.citations.percent()}"
    used = _n(_sum(s.prompt_tokens for s in read)), _n(_sum(s.completion_tokens for s in read))
    totals = (
        f"{built.facts if built else 0} facts, {built.observations if built else 0} observations, "
        f"citations {citations}, tokens {sum(s.tokens_counted for s in read)} counted, "
        f"{used[0]} in, {used[1]} out (documents), "
        f"{(record.ended - record.started).total_seconds():.1f} s"
    )
    outcome = ("stored", record.case_id)
    if not record.stored:
        outcome = ("FAILED", f"{', '.join(record.failures)}: case not stored")
    return [
        labelled("totals", totals),
        labelled(*outcome),
        labelled("run", record.run_id),
        labelled("call log", str(calllog_dir)),
        labelled("record", str(result.path)),
    ]


def labelled(label: str, text: str) -> str:
    """A printed line: its label in the first column, then the text."""
    return f"{label:<{LABEL_WIDTH}}{text}"


def _n(tokens: int | None) -> str:
    return "?" if tokens is None else str(tokens)


def _sum(values: Iterable[int | None]) -> int | None:
    items = list(values)
    return None if any(v is None for v in items) else sum(v for v in items if v is not None)
