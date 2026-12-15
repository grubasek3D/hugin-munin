"""The run record of the candidates command (design note ``tech/candidates-v1.md`` §7; record
format ``candidates-run-v1``; package 1.7, step A5).

One JSON file per run, ``<Settings.candidates_runs_dir>/<case_id>/<run_id>.json``
(``var/candidates/`` by default), written once at the end of the run, also when it failed or
was refused. When the file cannot be written after the store was written, the run ends with
``stored_without_record`` (exit 3): the candidates are stored and the record is missing.
The directories are ``0700`` and the file ``0600``, through ingest's ``prepare`` and
``write_record`` (``hugin.core.private_dirs``): ``var/`` is sensitive storage, even though the
record holds no case text.

**What it holds:** the run id and the case id, start and end (UTC), the mode and the options,
the exit status, whether the store was written, the failures (code, stage, item id, and for a
bug the exception's class); the ingest runs the stored case rests on; the versions
(``candidates-v1``, the typing file's hash, the procedure corpus's hash, ``grid-parser-v1``,
the graph mapping); the earlier candidates the case held and which of them this run replaced;
the checks' report (``ChecksReport.to_record()``: per clause, per event, per candidate, per
grid source); per candidate its id, clause, kind, minutes, evidence ids, ``stored`` and why it
was dropped; the counts.

**What it never holds:** a statement, a sentence, a quote, a label, a matched word or any
other text of a case or of the typing. Every string field has a pattern no sentence matches,
and the checks' report is refused whole if any of its strings (keys included) holds a space
or a character outside the id alphabet: a field that would carry case text by mistake fails
validation instead of being written.
"""

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Final, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NonNegativeInt, field_validator

from hugin.case.values import Id, Sha256
from hugin.deviations.rerun import DropReason
from hugin.ingest.record import RUN_ID_PATTERN, record_path, write_record

RECORD_FORMAT: Final = "candidates-run-v1"

type Code = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]
type Tag = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$", max_length=64)]
type RunId = Annotated[str, Field(pattern=RUN_ID_PATTERN)]
type ErrorName = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_.]*$", max_length=128)]

# Why a run did not end with its candidates stored (§7), with the exit status of each in
# ``EXIT_STATUS``. A run stops at the first of them.
type FailureCode = Literal[
    # The case's split is the holdout (D152) and --split holdout was not given, or the flag
    # was given for a case outside the holdout. Before the store opens.
    "holdout_refused",
    # The full mode (stage 2: the model's steps) was asked for; only --checks-only is built.
    "stage_2_not_built",
    # The store's settings are missing or unreadable (NEO4J_URI, NEO4J_PASSWORD).
    "store_unconfigured",
    # The case directory cannot be loaded (manifest, a source's hash).
    "case_not_loaded",
    # The procedures or the clause typing cannot be loaded, or do not belong together.
    "typing_invalid",
    # No case of this id is in the store.
    "case_not_stored",
    # The store could not be reached, refused a read or a write, or holds a case the mapping
    # cannot read.
    "store_failed",
    # A source's hash or normalisation differs from the stored case's stamp (§1).
    "sources_changed",
    # A grid source re-parsed today gives other observations than the stored ones (§1).
    "grid_drift",
    # The case holds candidates of an earlier run and --replace was not given.
    "proposals_exist",
    # A candidate the run would take out carries a review act: never replaced or deleted.
    "reviewed_candidates",
    # The case's candidates changed between the run's read and its write.
    "case_changed",
    # Anything else: a bug (a gate refusal, a statement that failed its final screen, an
    # unexpected exception). ``Failure.error`` names the exception's class.
    "internal_error",
    # The run was interrupted (Ctrl-C).
    "interrupted",
    # The candidates ARE stored, but this record could not be written afterwards (review of
    # 03-a4-a5, defect 2). Its own exit status, 3, so that a script and a person see that the
    # store holds the run's candidates and the next run needs --replace.
    "stored_without_record",
]
EXIT_STATUS: Final[Mapping[str, Literal[1, 2, 3]]] = {
    "holdout_refused": 2,
    "stage_2_not_built": 2,
    "store_unconfigured": 2,
    "case_not_loaded": 1,
    "typing_invalid": 1,
    "case_not_stored": 1,
    "store_failed": 1,
    "sources_changed": 1,
    "grid_drift": 1,
    "proposals_exist": 1,
    "reviewed_candidates": 1,
    "case_changed": 1,
    "internal_error": 1,
    "interrupted": 1,
    "stored_without_record": 3,
}

# Where the run was when it failed: the step of the command (§7: the check step for a
# failure that is not a model call's).
type Stage = Literal[
    "arguments", "case", "typing", "store", "sources", "grid", "rerun", "checks", "write", "record"
]

# A string of the checks' report: an id, a code, a kind, a convention. No space, no quote.
_TOKEN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:+-]{0,127}$")


class RecordBase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class Failure(RecordBase):
    """One failure: its code, the stage, the item it concerns (a source, an observation, a
    clause, an event or a candidate id) and, for a bug, the exception's class and the codes
    it carried (a gate refusal's ``repeated_id``, a statement's ``judgement``)."""

    code: FailureCode
    stage: Stage
    item: Id | None = None
    error: ErrorName | None = None
    reasons: tuple[Code, ...] = ()


class Options(RecordBase):
    """The command line as given (``--unattended`` has no effect in stage 1; it is kept)."""

    checks_only: bool
    dry_run: bool
    replace: bool
    split: Literal["holdout"] | None
    unattended: bool


class Versions(RecordBase):
    """What shaped the candidates: the component, the typing file and the procedure corpus
    (each by hash, as far as the run read them), the grid parser and the graph mapping."""

    candidates: Tag
    typing_sha256: Sha256 | None = None
    procedures_sha256: Sha256 | None = None
    grid_parser: Tag
    graph_store: Tag


class EarlierCandidates(RecordBase):
    """The candidates the stored case held before the run, by the rerun rule
    (``hugin.deviations.rerun``): this tool's, which of them were replaceable (and are
    ``replaced`` when the run stored), which carry a review act, and how many were kept."""

    held: NonNegativeInt
    ours: tuple[Id, ...] = ()
    replaceable: tuple[Id, ...] = ()
    reviewed: tuple[Id, ...] = ()
    kept: NonNegativeInt = 0


class CandidateOutcome(RecordBase):
    """One candidate the checks proposed: what it is, and what became of it. ``minutes``: per
    item of its episode, the least and the most minutes any reading gives, or none."""

    deviation_id: Id
    clause_id: Id
    kind: Code
    minutes: tuple[tuple[int, int] | None, ...]
    fact_ids: tuple[Id, ...]
    observation_ids: tuple[Id, ...]
    stored: bool
    dropped: DropReason | None = None


class CandidatesRunRecord(RecordBase):
    """One run of ``python -m hugin candidates`` (module docstring). ``exit_status`` is the
    command's: 0 done (also a dry run), 1 failed, 2 refused before the store opened, 3 the
    candidates stored and this record not written (it is then only in memory: the closing
    log line and the terminal say so)."""

    format: Literal["candidates-run-v1"] = RECORD_FORMAT
    run_id: RunId
    case_id: Id
    started: AwareDatetime
    ended: AwareDatetime
    mode: Literal["checks_only", "full"]
    options: Options
    exit_status: Literal[0, 1, 2, 3]
    stored: bool
    failures: tuple[Failure, ...] = ()
    ingest_run_ids: tuple[Tag, ...] = ()
    versions: Versions
    earlier: EarlierCandidates | None = None
    replaced: tuple[Id, ...] = ()
    checks: dict[str, Any] | None = None
    candidates: tuple[CandidateOutcome, ...] = ()
    counts: dict[Code, NonNegativeInt] = Field(default_factory=dict)

    @field_validator("checks")
    @classmethod
    def _ids_and_codes_only(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None:
            _tokens_only(value)
        return value


def _tokens_only(value: object) -> None:
    """Every string in ``value``, keys included, is a token (``_TOKEN``); numbers, booleans
    and None pass. The message names no value."""
    stack: list[object] = [value]
    while stack:
        item = stack.pop()
        match item:
            case str():
                if not _TOKEN.match(item):
                    raise ValueError("the checks' report holds a string that is no id or code")
            case Mapping():
                stack.extend(item.keys())
                stack.extend(item.values())
            case list() | tuple():
                stack.extend(item)
            case bool() | int() | float() | None:
                pass
            case _:
                raise ValueError(f"the checks' report holds a {type(item).__name__}")


def candidates_record_path(runs_dir: Path, case_id: str, run_id: str) -> Path:
    """Where the record of ``run_id`` goes; the ids are checked so the path cannot climb out
    of ``runs_dir`` (``ValueError``)."""
    return record_path(runs_dir, case_id, run_id)


def write_candidates_record(path: Path, record: CandidatesRunRecord) -> None:
    """Write ``record`` once, ``0600`` in ``0700`` directories, never over a file
    (``RecordError`` with the path and the reason)."""
    write_record(path, record)


def read_candidates_record(path: Path) -> CandidatesRunRecord:
    """A record as written, validated."""
    return CandidatesRunRecord.model_validate_json(path.read_bytes())
