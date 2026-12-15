"""Ingest step 8: the run record (design note ``tech/ingest-v1.md`` §9, §10; record format
``ingest-run-v1``).

One JSON file per run, ``<Settings.ingest_runs_dir>/<case_id>/<run_id>.json`` (``var/ingest/``
by default), written once at the end of the run, also when it failed. The directories are
``0700`` and the file ``0600``: ``var/`` is sensitive storage, even though the record holds no
case text.

**What it holds** (§9): the run id, the case id, start and end (UTC), the exit status and the
failure codes; the versions of every component that shaped the stored case; the model; per
source its hash, rendering, parts, tokens counted and used, latency, every call id in order
(user decision P10), the facts kept and what was dropped by reason; the merge; the citation
check made before the write; and the **provenance** of every stored citation, per fact id and
citation number, which the citation checker's checks 7 to 10 read (citation-checker-v1).

**What it never holds:** quotes, labels, statements, times as written, or any other text of a
source or of an answer. The models below take ids, offsets, hashes, counts, codes and call ids
only, and their string fields are patterns that no sentence matches, so a field that would
carry case text by mistake fails validation instead of being written. The model's own words
are in the call log, under its rule; the record points to them by call id.
"""

import os
import re
import stat
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError

from hugin.case.lines import QUOTE_LOCATE, TEXT_LINES
from hugin.case.manifest import Source
from hugin.case.model import Fact
from hugin.case.values import ID_PATTERN, Id, Sha256
from hugin.cite import InputResult
from hugin.core.private_dirs import make_private_dirs
from hugin.graph.mapping import MAPPING_VERSION
from hugin.grid.render import RENDERING
from hugin.grid.result import COMPONENT, GridResult
from hugin.ingest.answer import RESOLVER
from hugin.ingest.budget import SPLIT_VERSION
from hugin.ingest.document import CallRecord, DocumentFailure, DocumentOutcome, PartOutcome
from hugin.ingest.merge import MergeBatch, MergeRecord
from hugin.ingest.prompts import PROMPT_VERSION, prompt_hash

RECORD_FORMAT: Final = "ingest-run-v1"
INGEST_COMPONENT: Final = "ingest-v1"

# A run id: the start on the UTC clock and six random hex digits, as the retrieval sheet's.
RUN_ID_PATTERN: Final = r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}$"

# The string types of the record. None of them admits a space, so no sentence of a source
# or an answer fits any field.
type Code = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]
type Tag = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$", max_length=64)]
type LineId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", max_length=128)]
type CallId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
type RunId = Annotated[str, Field(pattern=RUN_ID_PATTERN)]
type ModelId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:/-]*$", max_length=128)]
type ErrorName = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_.]*$", max_length=128)]
type Counts = dict[Code, NonNegativeInt]

# Why a run did not store its case. A run stops at the first of them, except ``unparsed``,
# which names every grid that gave nothing before any model call is made.
type RunFailure = Literal[
    # The case id is stored already (before the run, or at the write: another writer).
    "case_exists",
    # A grid source parsed to nothing, error ``unparsed`` (user decision P9).
    "unparsed",
    # A document gave no valid answer (user, 2026-10-27, ingest-v1 §17 question 1 (a)).
    "document_failed",
    # The merge call failed (user decision P6). A merge cut on purpose is no failure.
    "merge_failed",
    # The case model refused what the run built (V10 or another rule of the case schema).
    "case_model_invalid",
    # The citation checker found a stored span below 100% (citation-checker-v1 question 1).
    "citations_failed",
    # The store refused the write or could not be reached.
    "store_failed",
    # The egress guard refused a connection (security.md).
    "egress_blocked",
    # The call log could not be written; the call that needed it was not made.
    "call_log_failed",
    # Anything else: a bug. ``RunRecord.error`` names the exception's class.
    "internal_error",
    # The run was interrupted (Ctrl-C, a cancelled task); ``error`` names the class.
    "interrupted",
]
RUN_FAILURES: Final[tuple[RunFailure, ...]] = (
    "case_exists",
    "unparsed",
    "document_failed",
    "merge_failed",
    "case_model_invalid",
    "citations_failed",
    "store_failed",
    "egress_blocked",
    "call_log_failed",
    "internal_error",
    "interrupted",
)

# What happened to one source in the run.
type SourceStatus = Literal["read", "failed", "unparsed", "not_read", "stopped"]


class RecordBase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


# --- Versions and the model ----------------------------------------------------------------------


class Versions(RecordBase):
    """Every component whose version shaped the case model (§9). The prompt hash covers every
    constant the model reads in a document call and both answer schemas; the merge prompt's
    version and hash are in ``MergeRun``. ``resolver``: the rules that resolve an answer
    (``hugin.ingest.answer.RESOLVER``; ``ingest-resolve-v3`` adds the correction round's
    identity rule); a record written before ``ingest-resolve-v2`` (IN11) has none and reads
    ``ingest-resolve-v1``. ``split``: the rules that cut a document into
    parts (``hugin.ingest.budget.SPLIT_VERSION``); a record written before ``ingest-split-v2``
    (a grid table read in groups of whole lines) has none and reads ``ingest-split-v1``."""

    ingest: Tag
    prompt: Tag
    prompt_sha256: Sha256
    text_lines: Tag
    quote_locate: Tag
    grid_render: Tag
    grid_parser: Tag
    graph_store: Tag
    resolver: Tag = "ingest-resolve-v1"
    split: Tag = "ingest-split-v1"

    @classmethod
    def current(cls) -> Self:
        return cls(
            ingest=INGEST_COMPONENT,
            prompt=PROMPT_VERSION,
            prompt_sha256=prompt_hash(),
            text_lines=TEXT_LINES,
            quote_locate=QUOTE_LOCATE,
            grid_render=RENDERING,
            grid_parser=COMPONENT,
            graph_store=MAPPING_VERSION,
            resolver=RESOLVER,
            split=SPLIT_VERSION,
        )


class ModelUsed(RecordBase):
    """The model of the run: its registry id, the SHA-256 of its registry entry
    (``config_version``, as the call log has it), its window, and the answer limits of the
    document calls and of the merge calls (none when the merge was cut)."""

    model_id: ModelId
    config_version: Sha256
    context_window: int = Field(ge=1)
    max_tokens: int = Field(ge=1)
    merge_max_tokens: int | None = Field(default=None, ge=1)


# --- Sources ------------------------------------------------------------------------------------


class CallMade(RecordBase):
    """One chat request (``hugin.ingest.document.CallRecord``): the ids of its attempts, in
    order; the prompt tokens counted before it and whether that was an estimate; the answer
    limit; the server's usage over every attempt; the latency; whether usage and count agreed
    (none when not compared)."""

    call_ids: tuple[CallId, ...]
    counted: NonNegativeInt
    estimated: bool
    max_tokens: int = Field(ge=1)
    prompt_tokens: NonNegativeInt | None
    completion_tokens: NonNegativeInt | None
    latency_ms: NonNegativeInt
    honest: bool | None

    @classmethod
    def of(cls, call: CallRecord) -> Self:
        return cls(
            call_ids=call.call_ids,
            counted=call.counted,
            estimated=call.estimated,
            max_tokens=call.max_tokens,
            prompt_tokens=call.prompt_tokens,
            completion_tokens=call.completion_tokens,
            latency_ms=call.latency_ms,
            honest=call.honest,
        )


class PartRead(RecordBase):
    """One part of a document as it was sent: ``index`` of ``total``, its source lines, how
    often it was halved, its tokens counted (the part's own text, without the fixed parts of
    the prompt), its document call and its correction call, or why a due correction was
    skipped; the facts its final resolution held and kept."""

    index: int = Field(ge=1)
    total: int = Field(ge=1)
    first_line: int = Field(ge=1)
    last_line: int = Field(ge=1)
    halvings: NonNegativeInt
    tokens: NonNegativeInt
    tokens_estimated: bool
    call: CallMade
    correction: CallMade | None = None
    correction_skipped: Code | None = None
    facts: NonNegativeInt
    kept: NonNegativeInt

    @classmethod
    def of(cls, part: PartOutcome) -> Self:
        resolution = part.resolution
        return cls(
            index=part.index,
            total=part.total,
            first_line=part.first_line,
            last_line=part.last_line,
            halvings=part.halvings,
            tokens=part.tokens.tokens,
            tokens_estimated=part.tokens.estimated,
            call=CallMade.of(part.call),
            correction=None if part.correction is None else CallMade.of(part.correction),
            correction_skipped=part.correction_skipped,
            facts=len(resolution.facts),
            kept=len(resolution.kept),
        )


class DocumentFailed(RecordBase):
    """Why a document gave no facts (``hugin.ingest.document.DocumentFailure``): the code (an
    ``LLMError`` kind or ``too_large``), the stage, the part, the failed call, and for
    ``too_large`` whether a line or a table did not fit, with its source lines."""

    code: Code
    stage: Code
    part: int | None = Field(default=None, ge=1)
    call_id: CallId | None = None
    what: Code | None = None
    first_line: int | None = Field(default=None, ge=1)
    last_line: int | None = Field(default=None, ge=1)

    @classmethod
    def of(cls, failure: DocumentFailure) -> Self:
        return cls(
            code=failure.code,
            stage=failure.stage,
            part=failure.part,
            call_id=failure.call_id,
            what=failure.what,
            first_line=failure.first_line,
            last_line=failure.last_line,
        )


class GridParsed(RecordBase):
    """A grid source as ``grid-parser-v1`` gave it: its convention, its observations (all of
    them go into the case model, §8), its computed gaps and whether they were withheld, its
    errors and notices by code, and the line of an ``unparsed`` error (user decision P9)."""

    convention: Tag | None
    observations: NonNegativeInt
    gaps: NonNegativeInt
    gaps_withheld: bool
    errors: Counts
    notices: Counts
    unparsed_line: int | None = Field(default=None, ge=1)

    @classmethod
    def of(cls, result: GridResult) -> Self:
        unparsed = [item.line for item in result.errors if item.code == "unparsed"]
        return cls(
            convention=result.convention,
            observations=len(result.observations),
            gaps=len(result.gaps),
            gaps_withheld=result.gaps_withheld,
            errors=_count(item.code for item in result.errors),
            notices=_count(item.code for item in result.notices),
            unparsed_line=unparsed[0] if unparsed else None,
        )


class SourceRun(RecordBase):
    """One source in the run, in manifest order (§9).

    ``status``: ``read`` (its facts are in the case model), ``failed`` (``failure`` says why),
    ``unparsed`` (a grid that gave nothing, P9; no model call was made for the case),
    ``not_read`` (the run stopped before it), or ``stopped`` (the run stopped while reading
    it: an egress refusal, a call-log failure, a bug or an interrupt; its calls are in the call
    log only). ``rendering`` is what the model read
    (``text-lines-v1`` or ``grid-render-v1``). ``call_ids`` lists every model call made for
    the source in the order made: counts (``tokenize``) and every attempt of every chat call
    (P10). ``facts``: the facts the model gave over all parts; ``facts_kept`` those stored; the
    drops and corrections by reason, as ``hugin.ingest.answer.Tally`` counts them, with IN11's
    counts: quotes on column lines located and unlocated by reason, the statements' numbers
    checked and those whose unit stood unchecked (a fact dropped by the value check is under
    ``facts_dropped``, ``value_not_in_evidence``). Counts and codes only, never a number of a
    statement. A record written before IN11 has none of them, which is true of it.
    ``corrections_refused``: corrected facts refused as other facts, by reason
    (``hugin.ingest.answer.refusal``, ``ingest-resolve-v3``); a record written before v3 has
    none, which is true of it: every corrected fact was taken.
    """

    source_id: Id
    content_sha256: Sha256
    text_normalisation: Tag
    rendering: Tag | None = None
    status: SourceStatus
    grid: GridParsed | None = None
    parts: tuple[PartRead, ...] = ()
    call_ids: tuple[CallId, ...] = ()
    truncations: NonNegativeInt = 0
    seconds: float | None = Field(default=None, ge=0)
    facts: NonNegativeInt = 0
    facts_kept: NonNegativeInt = 0
    facts_dropped: Counts = Field(default_factory=dict)
    references_dropped: Counts = Field(default_factory=dict)
    times_dropped: Counts = Field(default_factory=dict)
    times_replaced: Counts = Field(default_factory=dict)
    lines_corrected: NonNegativeInt = 0
    quotes_ignored: NonNegativeInt = 0
    corrections_ignored: NonNegativeInt = 0
    quotes_located: NonNegativeInt = 0
    quotes_unlocated: Counts = Field(default_factory=dict)
    values_checked: NonNegativeInt = 0
    units_unchecked: NonNegativeInt = 0
    corrections_refused: Counts = Field(default_factory=dict)
    failure: DocumentFailed | None = None

    @classmethod
    def unread(cls, source: Source, status: SourceStatus, grid: GridResult | None) -> Self:
        """A source no document call was made for."""
        return cls(
            source_id=source.source_id,
            content_sha256=source.content_sha256,
            text_normalisation=source.text_normalisation,
            status=status,
            grid=None if grid is None else GridParsed.of(grid),
        )

    @classmethod
    def of(
        cls, source: Source, outcome: DocumentOutcome, seconds: float, grid: GridResult | None
    ) -> Self:
        tally = outcome.tally()
        return cls(
            source_id=source.source_id,
            content_sha256=source.content_sha256,
            text_normalisation=source.text_normalisation,
            rendering=outcome.rendering,
            status="read" if outcome.ok else "failed",
            grid=None if grid is None else GridParsed.of(grid),
            parts=tuple(PartRead.of(part) for part in outcome.parts),
            call_ids=outcome.call_ids,
            truncations=outcome.truncations,
            seconds=round(seconds, 3),
            facts=tally.facts,
            facts_kept=len(outcome.kept),
            facts_dropped=dict(tally.facts_dropped),
            references_dropped=dict(tally.references_dropped),
            times_dropped=dict(tally.times_dropped),
            times_replaced=dict(tally.times_replaced),
            lines_corrected=tally.lines_corrected,
            quotes_ignored=tally.quotes_ignored,
            corrections_ignored=tally.corrections_ignored,
            quotes_located=tally.quotes_located,
            quotes_unlocated=dict(tally.quotes_unlocated),
            values_checked=tally.values_checked,
            units_unchecked=tally.units_unchecked,
            corrections_refused=dict(tally.corrections_refused),
            failure=None if outcome.failure is None else DocumentFailed.of(outcome.failure),
        )

    @property
    def tokens_counted(self) -> int:
        """The prompt tokens counted before the document and correction calls."""
        return sum(call.counted for call in self._calls())

    @property
    def prompt_tokens(self) -> int | None:
        """The server's prompt tokens over every chat call; none if a call gave no usage."""
        return _sum_or_none(call.prompt_tokens for call in self._calls())

    @property
    def completion_tokens(self) -> int | None:
        return _sum_or_none(call.completion_tokens for call in self._calls())

    def _calls(self) -> list[CallMade]:
        calls = [part.call for part in self.parts]
        calls += [part.correction for part in self.parts if part.correction is not None]
        return calls


# --- The merge ----------------------------------------------------------------------------------


class MergeBatchRun(RecordBase):
    """One merge call's part of the fact list (``hugin.ingest.merge.MergeBatch``)."""

    facts: NonNegativeInt
    first_fact: Id
    last_fact: Id
    tokens_counted: NonNegativeInt
    estimated: bool
    call_ids: tuple[CallId, ...]
    prompt_tokens: NonNegativeInt | None
    completion_tokens: NonNegativeInt | None
    latency_ms: NonNegativeInt
    groups_proposed: NonNegativeInt
    halved: NonNegativeInt = 0

    @classmethod
    def of(cls, batch: MergeBatch) -> Self:
        return cls(
            facts=batch.facts,
            first_fact=batch.first_fact,
            last_fact=batch.last_fact,
            tokens_counted=batch.tokens_counted,
            estimated=batch.estimated,
            call_ids=batch.call_ids,
            prompt_tokens=batch.prompt_tokens,
            completion_tokens=batch.completion_tokens,
            latency_ms=batch.latency_ms,
            groups_proposed=batch.groups_proposed,
            halved=batch.halved,
        )


class MergeRun(RecordBase):
    """What the merge did (``hugin.ingest.merge.MergeRecord``): ``done``, ``cut`` (no merge
    call, the chronology only) or ``failed`` (P6: the case is then not stored); its prompt;
    its batches; the groups kept and dropped by reason; the links made by relation; every
    call id in order (P10); a failure's code and call."""

    status: Literal["done", "cut", "failed"]
    facts: NonNegativeInt
    timeless: NonNegativeInt
    prompt_version: Tag
    prompt_sha256: Sha256
    batches: tuple[MergeBatchRun, ...] = ()
    across_batches: bool = False
    groups_kept: NonNegativeInt = 0
    groups_dropped: Counts = Field(default_factory=dict)
    links: Counts = Field(default_factory=dict)
    call_ids: tuple[CallId, ...] = ()
    truncated_call_ids: tuple[CallId, ...] = ()
    failure: Code | None = None
    failure_call_id: CallId | None = None
    seconds: float | None = Field(default=None, ge=0)

    @classmethod
    def of(cls, record: MergeRecord, seconds: float) -> Self:
        return cls(
            status=record.status,
            facts=record.facts,
            timeless=record.timeless,
            prompt_version=record.prompt_version,
            prompt_sha256=record.prompt_sha256,
            batches=tuple(MergeBatchRun.of(batch) for batch in record.batches),
            across_batches=record.across_batches,
            groups_kept=record.groups_kept,
            groups_dropped=dict(record.groups_dropped),
            links=dict(record.links),
            call_ids=record.call_ids,
            truncated_call_ids=record.truncated_call_ids,
            failure=record.failure,
            failure_call_id=record.failure_call_id,
            seconds=round(seconds, 3),
        )


# --- The case model, its check and its provenance ------------------------------------------------


class CaseModelBuilt(RecordBase):
    """The case model the run built: its facts, its observations (the parser's, all of
    them, §8), and the links between facts by relation."""

    facts: NonNegativeInt
    observations: NonNegativeInt
    links: Counts


class ValidationProblem(RecordBase):
    """One error of a case model the schema refused: where (field names and indexes) and the
    error type. The input and pydantic's message are left out: they may hold case text."""

    loc: tuple[Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]*$", max_length=64)] | int, ...]
    type: Code


class Reference(RecordBase):
    """What one reference of a fact resolved to (``hugin.ingest.answer.Provenance``).

    ``ref`` is its number in the fact's evidence as the model gave it; ``citations`` the
    numbers (from 1) of the stored fact's citations it gave, and ``spans`` their offsets in
    the source, ``(char_start, char_end)`` in that order. By ``kind``:

    - ``prose``: ``line`` is the source line of the span; ``corrected`` when the model named
      another line and the quote was found, unique, in this one.
    - ``cell`` and ``head``: ``observation_id`` is the cell's observation (for a head, the
      column's first observation).
    - ``keyline``: ``line_id`` says which key line (the period or a frequency spec).
    - ``computed``: ``line_id`` is the computed item's stable id (a gap, a longest interval,
      an order check) and ``citations`` its evidence.

    ``line_id`` is the line the reference resolved to in every kind; ``quote_ignored`` marks a
    quote on a grid reference that takes none.

    IN11 (a): ``located`` marks a quote on a column line located there, ``observation_ids``
    every cell such a reference (or any ``cell`` reference) cites, in line order
    (``observation_id`` is the first), and ``unlocated`` why a quote on a column line was not
    located (the reference is then the column head). A record written before IN11 has none
    of them, which is true of it.
    """

    ref: int = Field(ge=1)
    kind: Literal["prose", "keyline", "cell", "head", "computed"]
    line_id: LineId
    citations: tuple[int, ...]
    spans: tuple[tuple[NonNegativeInt, NonNegativeInt], ...]
    line: int | None = Field(default=None, ge=1)
    observation_id: Id | None = None
    corrected: bool = False
    quote_ignored: bool = False
    located: bool = False
    observation_ids: tuple[Id, ...] = ()
    unlocated: Code | None = None


class FactProvenance(RecordBase):
    """Where every citation of one stored fact came from: the fact's id, its number of
    citations, and its references in evidence order."""

    fact_id: Id
    citations: NonNegativeInt
    references: tuple[Reference, ...]


def provenance_of(outcomes: Iterable[DocumentOutcome]) -> tuple[FactProvenance, ...]:
    """The provenance of every kept fact of ``outcomes``, by fact id, in extraction order."""
    found = []
    for outcome in outcomes:
        for fid, resolution in outcome.kept:
            citations = resolution.citations
            found.append(
                FactProvenance(
                    fact_id=fid,
                    citations=len(citations),
                    references=tuple(
                        Reference(
                            ref=p.ref,
                            kind=p.kind,
                            line_id=p.line_id,
                            citations=p.citations,
                            spans=tuple(
                                (citations[n - 1].char_start, citations[n - 1].char_end)
                                for n in p.citations
                            ),
                            line=p.line,
                            observation_id=p.observation_id,
                            corrected=p.corrected,
                            quote_ignored=p.quote_ignored,
                            located=p.located,
                            observation_ids=p.observation_ids,
                            unlocated=p.unlocated,
                        )
                        for p in resolution.provenance
                    ),
                )
            )
    return tuple(found)


def links_of(facts: Sequence[Fact]) -> dict[str, int]:
    """The links between ``facts``, counted by relation."""
    return _count(link.relation for fact in facts for link in fact.links)


# --- The record ----------------------------------------------------------------------------------


class RunRecord(RecordBase):
    """One ingest run (§9). ``exit_status`` is the CLI's: 0 when the case was stored, 1 when
    anything failed (``failures`` says what, the sources and the merge say where).
    ``error`` names the class of an unexpected exception (``internal_error``), never its
    message. The sections after ``sources`` are present as far as the run got."""

    format: Literal["ingest-run-v1"] = RECORD_FORMAT
    run_id: RunId
    case_id: Id
    started: AwareDatetime
    ended: AwareDatetime
    exit_status: Literal[0, 1]
    stored: bool
    failures: tuple[RunFailure, ...] = ()
    error: ErrorName | None = None
    versions: Versions
    model: ModelUsed
    sources: tuple[SourceRun, ...]
    merge: MergeRun | None = None
    case_model: CaseModelBuilt | None = None
    validation: tuple[ValidationProblem, ...] = ()
    citations: InputResult | None = None
    provenance: tuple[FactProvenance, ...] = ()


def new_run_id(now: datetime) -> str:
    """A run id from the start of the run (an aware time; shown on the UTC clock)."""
    return f"{now.astimezone(UTC):%Y%m%dT%H%M%SZ}-{os.urandom(3).hex()}"


# --- Writing --------------------------------------------------------------------------------------


class RecordError(Exception):
    """The record's directory cannot be made private or the record cannot be written. The
    message names the path and the reason, never case text."""


def record_path(runs_dir: Path, case_id: str, run_id: str) -> Path:
    """Where the record of ``run_id`` goes. The ids are checked first: an id starts with a
    letter or digit and holds no ``/``, so the path cannot climb out of ``runs_dir``."""
    if not re.fullmatch(ID_PATTERN, case_id):
        raise ValueError("not a case id")
    if not re.fullmatch(RUN_ID_PATTERN, run_id):
        raise ValueError("not a run id")
    return runs_dir / case_id / f"{run_id}.json"


def prepare(path: Path) -> None:
    """Make the record's directories, each ``0700``, and refuse one that is open to other
    users. Run before the first model call, so that a run is not lost at its end."""
    for directory in (path.parent.parent, path.parent):
        try:
            make_private_dirs(directory)
            mode = directory.stat().st_mode
        except OSError as exc:
            raise RecordError(f"run record directory {directory}: {exc.strerror}") from exc
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise RecordError(f"run record directory {directory} is open to other users: chmod 700")
    if path.exists():
        raise RecordError(f"run record {path} exists")


def write_record(path: Path, record: BaseModel) -> None:
    """Write ``record`` to ``path`` (``0600``, never over an existing file), after
    ``prepare``. Any record model: the candidates command writes its own format with it."""
    prepare(path)
    data = (record.model_dump_json(indent=2) + "\n").encode("utf-8")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    except OSError as exc:
        raise RecordError(f"run record {path}: {exc.strerror}") from exc
    try:
        written = 0
        while written < len(data):
            written += os.write(fd, data[written:])
        os.fsync(fd)
    except OSError as exc:
        raise RecordError(f"run record {path}: {exc.strerror}") from exc
    finally:
        os.close(fd)


def read_record(path: Path) -> RunRecord:
    """A record as written, validated."""
    return RunRecord.model_validate_json(path.read_bytes())


def find_record(runs_dir: Path, case_id: str, run_id: str | None = None) -> tuple[Path, RunRecord]:
    """The record of the run ``run_id`` of a case, or by default of the latest run that
    stored it (the citation checker's input, citation-checker-v1 §8). A run id starts with the
    run's start on the UTC clock, so the names sort in the order the runs began.

    ``RecordError`` when there is no such record, or a record on the way cannot be read: a
    damaged record stops the search rather than being passed over. The message names the
    path and the reason, never what the file holds."""
    if run_id is not None:
        path = record_path(runs_dir, case_id, run_id)
        return path, _read_checked(path)
    if not re.fullmatch(ID_PATTERN, case_id):
        raise ValueError("not a case id")
    directory = runs_dir / case_id
    try:
        names = sorted(directory.iterdir(), reverse=True)
    except FileNotFoundError:
        names = []
    except OSError as exc:
        raise RecordError(f"run record directory {directory}: {exc.strerror}") from exc
    for path in names:
        if path.suffix == ".json" and re.fullmatch(RUN_ID_PATTERN, path.stem):
            record = _read_checked(path)
            if record.stored:
                return path, record
    raise RecordError(f"no record of a run that stored case {case_id} in {directory}")


def _read_checked(path: Path) -> RunRecord:
    try:
        return read_record(path)
    except FileNotFoundError as exc:
        raise RecordError(f"no run record {path}") from exc
    except OSError as exc:
        raise RecordError(f"run record {path}: {exc.strerror}") from exc
    except ValidationError as exc:  # its message may quote the file: only the count is shown
        raise RecordError(
            f"run record {path}: not a valid {RECORD_FORMAT} record ({exc.error_count()} errors)"
        ) from exc


# --- Helpers -------------------------------------------------------------------------------------


def _count(codes: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for code in codes:
        counts[code] = counts.get(code, 0) + 1
    return dict(sorted(counts.items()))


def _sum_or_none(values: Iterable[int | None]) -> int | None:
    items = list(values)
    if any(value is None for value in items):
        return None
    return sum(value for value in items if value is not None)
