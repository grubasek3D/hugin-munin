"""The candidates command, stage 1 (design note ``tech/candidates-v1.md`` §1, §7; package 1.7,
steps A4 and A5):

    python -m hugin candidates CASE_ID --checks-only [--dry-run] [--replace]
                               [--split holdout] [--unattended]

It reads the stored case, runs the code checks of stage 1 over it (``propose_candidates``),
and appends the tool's candidates to the stored case in one transaction
(``CaseStore.append_candidates``). Every candidate is a proposal: only a person accepts or
rejects it. It calls no model; the full mode (stage 2, the model's steps) is not built and is
refused (``stage_2_not_built``). Run it where ingest runs, in the app's jail:
``deploy/devbox/hugin-jail python -m hugin candidates case-01 --checks-only``.

**Steps,** each refusing with a code of §7 (``record.FailureCode``; exit 1 unless noted):

1. The holdout (D152): cases 2, 3 and 6 only with ``--split holdout``, as the score sheet
   (``hugin.eval.score_sheet.split_refusal``): ``holdout_refused``, exit 2, before the store
   opens. Without ``--checks-only``: ``stage_2_not_built``, exit 2.
2. The case (``load_case`` of ``<cases_dir>/<case_id>``), the procedures and the clause typing
   (``<procedures_dir>/clause-typing.yaml``): ``case_not_loaded``, ``typing_invalid``.
3. The store opens (``store_unconfigured``, exit 2) and the stored case is read:
   ``case_not_stored``, ``store_failed``.
4. The sources: every stored source stamp must be today's source, hash and normalisation,
   and no source may be missing on either side: ``sources_changed``. Every grid source is
   parsed again (``grid-parser-v1``) and its observations must equal the stored ones, as the
   citation checker's check 6 compares them: ``grid_drift``.
5. The rerun rule (``hugin.deviations.rerun``): a case that holds candidates of an earlier
   run is refused without ``--replace`` (``proposals_exist``); with it, the unreviewed ones
   are replaced and the reviewed ones kept.
6. The checks on the stored case without its candidates; the new candidates met with the
   kept ones (a pair a person rejected is dropped and counted).
7. Unless ``--dry-run``: the append, one transaction (``reviewed_candidates`` when a
   candidate to replace gained a review act, ``case_changed`` when the case's candidates
   changed since the read).
8. The run record (``hugin.deviations.record``), written also on a failure or a refusal.
   If it cannot be written after the store was written: ``stored_without_record``, exit 3,
   and the terminal and the closing log line say first that the candidates are stored.

A gate refusal, a statement that fails its final screen or any other exception is a bug:
``internal_error``, with the exception's class and the codes it carried. An untyped clause is
a counted notice, not an error. ``--unattended`` is recorded and changes nothing in stage 1.

**Logs** (§7): one ERROR line per failure with ids and codes only, and a closing line
``candidates run=<run_id> case=<case_id> exit=<n> stored=<bool> record=<written|missing>``
with the counts. Neither the
console, the log nor the record holds a statement, a quote, a label or any case text.
"""

import argparse
import logging
import re
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from collections.abc import Set as AbstractSet
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal, NoReturn, Protocol, TextIO
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from hugin.case import CaseInput, CaseLoadError, CaseModel, load_case
from hugin.case.candidates import CandidateRefusedError, without_candidates
from hugin.case.model import CandidateDeviation
from hugin.case.values import ID_PATTERN, ByTool
from hugin.core.config import Settings
from hugin.core.secrets import SecretFileExposedError
from hugin.deviations.propose import (
    COMPONENT,
    ChecksInputError,
    Proposal,
    StatementError,
    propose_candidates,
)
from hugin.deviations.record import (
    EXIT_STATUS,
    CandidateOutcome,
    CandidatesRunRecord,
    EarlierCandidates,
    Failure,
    FailureCode,
    Options,
    Stage,
    Versions,
    candidates_record_path,
    write_candidates_record,
)
from hugin.deviations.rerun import DROP_REASONS, Earlier, Sifted, earlier_candidates, sift
from hugin.deviations.typing_format import TYPING_FILENAME
from hugin.deviations.typing_loader import ClauseTyping, TypingError, load_typing
from hugin.graph import (
    MAPPING_VERSION,
    CaseNotFoundError,
    GraphConfigError,
    GraphMappingError,
)
from hugin.graph.store import AppendResult, CandidatesChangedError, ReviewedCandidatesError
from hugin.grid import COMPONENT as GRID_PARSER
from hugin.grid import GridResult, parse_case
from hugin.ingest.record import INGEST_COMPONENT, RecordError, new_run_id, prepare
from hugin.ingest.run import STORE_ERRORS, labelled, store_error
from hugin.retrieval import Procedure, ProcedureError, load_procedures

logger = logging.getLogger(__name__)

COMMAND: Final = "python -m hugin candidates"
EXIT_FAILED: Final = 1
EXIT_CONFIG: Final = 2
_TAG: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}$")
CLAUSE_STATES: Final = ("checked", "untyped", "not_read", "not_checkable", "label_refused")
# How many ids a message names before it says "and more".
SHOWN: Final = 5


class CandidateStore(Protocol):
    """What the command needs of the case store (``hugin.graph.CaseStore``)."""

    def read(self, case_id: str) -> CaseModel:
        """The stored case; ``CaseNotFoundError`` when none is stored."""
        ...

    def append_candidates(
        self,
        case_id: str,
        candidates: Sequence[CandidateDeviation],
        *,
        component: str,
        clauses: AbstractSet[str],
        seen: Collection[str],
        replacing: Iterable[str] = (),
    ) -> AppendResult:
        """The new candidates in, the named earlier ones of ``component`` out, one
        transaction."""
        ...


type StoreOpener = Callable[[], AbstractContextManager[CandidateStore]]


@dataclass(frozen=True, slots=True)
class Request:
    """The command line."""

    case_id: str
    checks_only: bool = False
    dry_run: bool = False
    replace: bool = False
    split: Literal["holdout"] | None = None
    unattended: bool = False

    @property
    def options(self) -> Options:
        return Options(
            checks_only=self.checks_only,
            dry_run=self.dry_run,
            replace=self.replace,
            split=self.split,
            unattended=self.unattended,
        )

    def command_line(self, *, replace: bool | None = None) -> str:
        """The command as given (``replace`` overrides ``--replace``), to rerun it."""
        parts = [COMMAND, self.case_id]
        parts += ["--checks-only"] * self.checks_only + ["--dry-run"] * self.dry_run
        if self.replace if replace is None else replace:
            parts.append("--replace")
        if self.split is not None:
            parts += ["--split", self.split]
        return " ".join(parts + ["--unattended"] * self.unattended)


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """A run's record, where it went, and the lines for the terminal: ``detail`` is why it
    failed (ids, codes and our own messages, never case text). ``written`` is false when the
    record could not be written."""

    record: CandidatesRunRecord
    path: Path
    detail: str | None = None
    written: bool = True

    @property
    def exit_status(self) -> int:
        """The record's; a run that would have ended 0 but lost its record ends 1."""
        if self.written or self.record.exit_status:
            return self.record.exit_status
        return EXIT_FAILED


class _Stop(Exception):  # noqa: N818 (a control-flow signal, not an error type of the API)
    """A step stops the run: the failure and its message for the terminal."""

    def __init__(self, failure: Failure, detail: str) -> None:
        super().__init__(failure.code)
        self.failure = failure
        self.detail = detail


def _stop(
    code: FailureCode,
    stage: Stage,
    detail: str,
    *,
    item: str | None = None,
    error: BaseException | None = None,
    reasons: Sequence[str] = (),
) -> NoReturn:
    safe = item if item is not None and re.fullmatch(ID_PATTERN, item) else None
    failure = Failure(
        code=code,
        stage=stage,
        item=safe,
        error=None if error is None else type(error).__name__,
        reasons=tuple(r for r in reasons if re.fullmatch(r"^[a-z][a-z0-9_]*$", r)),
    )
    raise _Stop(failure, detail)


# --- The run -----------------------------------------------------------------------------------


@dataclass
class _Run:
    request: Request
    settings: Settings
    run_id: str
    started: datetime
    stage: Stage = "arguments"
    failures: list[Failure] = field(default_factory=list)
    detail: str | None = None
    typing_sha256: str | None = None
    procedures_sha256: str | None = None
    ingest_run_ids: tuple[str, ...] = ()
    earlier: Earlier | None = None
    proposal: Proposal | None = None
    sifted: Sifted | None = None
    appended: AppendResult | None = None
    untyped: dict[str, int] = field(default_factory=dict)

    @property
    def case_id(self) -> str:
        return self.request.case_id

    def go(self, open_store: StoreOpener) -> None:
        try:
            self._steps(open_store)
        except _Stop as stop:
            self.fail(stop.failure, stop.detail)

    def fail(self, failure: Failure, detail: str) -> None:
        self.failures.append(failure)
        self.detail = detail
        extra = "" if failure.error is None else f" error={failure.error}"
        extra += "".join(f" reason={r}" for r in failure.reasons)
        logger.error(
            "candidates failed run=%s case=%s code=%s stage=%s item=%s%s",
            self.run_id,
            self.case_id,
            failure.code,
            failure.stage,
            failure.item or "-",
            extra,
        )

    # --- the steps -------------------------------------------------------------------------

    def _steps(self, open_store: StoreOpener) -> None:
        self._arguments()
        self.stage = "case"
        case = self._case()
        self.stage = "typing"
        procedures, typing = self._typing()
        self.stage = "store"
        with ExitStack() as stack:
            try:
                store = stack.enter_context(open_store())
            except (GraphConfigError, SecretFileExposedError) as exc:
                _stop("store_unconfigured", "store", str(exc), error=exc)
            stored = self._read(store)
            self.stage = "sources"
            self._sources(case, stored)
            self.stage = "grid"
            grids = self._grids(case, stored)
            self.stage = "rerun"
            earlier = self._earlier(stored)
            self.stage = "checks"
            proposal = self._checks(stored, typing, procedures, grids, ZoneInfo(case.timezone))
            self.sifted = sift(proposal.candidates, earlier.kept)
            if not self.request.dry_run:
                self.stage = "write"
                self._write(store, typing, earlier, self.sifted)

    def _arguments(self) -> None:
        # Imported here: the score sheet loads the eval stack, which no other step needs.
        from hugin.eval.score_sheet import split_refusal  # noqa: PLC0415

        refused = split_refusal(self.case_id, self.request.split)
        if refused is not None:
            _stop("holdout_refused", "arguments", refused)
        if not self.request.checks_only:
            _stop(
                "stage_2_not_built",
                "arguments",
                "stage 2 (the model's steps) is not built: run with --checks-only",
            )

    def _case(self) -> CaseInput:
        try:
            return load_case(self.settings.cases_dir / self.case_id)
        except CaseLoadError as exc:
            _stop("case_not_loaded", "case", str(exc), error=exc)

    def _typing(self) -> tuple[list[Procedure], ClauseTyping]:
        # Imported here: the corpus hash lives with the index builds, which load psycopg.
        from hugin.retrieval.index import corpus_sha256  # noqa: PLC0415

        try:
            procedures = load_procedures(self.settings.procedures_dir)
        except ProcedureError as exc:
            _stop("typing_invalid", "typing", f"the procedures: {exc}", error=exc)
        self.procedures_sha256 = corpus_sha256(procedures)
        try:
            typing = load_typing(self.settings.procedures_dir / TYPING_FILENAME, procedures)
        except TypingError as exc:
            first = exc.refusals[0] if exc.refusals else None
            item = None if first is None else first.clause_id or first.event_id
            codes = [r.code for r in exc.refusals]
            _stop("typing_invalid", "typing", str(exc), item=item, error=exc, reasons=codes[:8])
        self.typing_sha256 = typing.typing_sha256
        self.untyped = dict(sorted(_count(typing.untyped.values()).items()))
        return procedures, typing

    def _read(self, store: CandidateStore) -> CaseModel:
        try:
            stored = store.read(self.case_id)
        except CaseNotFoundError as exc:
            _stop(
                "case_not_stored",
                "store",
                f"no case {self.case_id} in the store: ingest it first",
                error=exc,
            )
        except (GraphMappingError, ValidationError) as exc:  # their messages may hold values
            _stop("store_failed", "store", _unreadable(exc), error=exc)
        except STORE_ERRORS as exc:
            _stop("store_failed", "store", f"the store: {store_error(exc)}", error=exc)
        if stored.case_id != self.case_id:
            _stop("store_failed", "store", f"the store returned another case than {self.case_id}")
        self.ingest_run_ids = ingest_runs(stored)
        return stored

    def _sources(self, case: CaseInput, stored: CaseModel) -> None:
        today = {s.source_id: (s.content_sha256, s.text_normalisation) for s in case.sources}
        then = {s.source_id: (s.content_sha256, s.text_normalisation) for s in stored.sources}
        changed = sorted(i for i in today.keys() | then.keys() if today.get(i) != then.get(i))
        if changed:
            _stop(
                "sources_changed",
                "sources",
                f"case {self.case_id}: the stored case was read from other texts than the"
                f" sources have now ({', '.join(changed)}); ingest it again",
                item=changed[0],
            )

    def _grids(self, case: CaseInput, stored: CaseModel) -> tuple[GridResult, ...]:
        results = parse_case(case)
        drifted = observation_drift(stored, results)
        if drifted:
            shown = ", ".join(drifted[:SHOWN]) + (" and more" if len(drifted) > SHOWN else "")
            _stop(
                "grid_drift",
                "grid",
                f"case {self.case_id}: {len(drifted)} observations differ from today's parse"
                f" of the grid sources ({shown})",
                item=drifted[0],
            )
        return results

    def _earlier(self, stored: CaseModel) -> Earlier:
        earlier = self.earlier = earlier_candidates(stored)
        if earlier.ours and not self.request.replace:
            _stop(
                "proposals_exist",
                "rerun",
                f"case {self.case_id} holds {len(earlier.ours)} candidates of an earlier run"
                f" ({len(earlier.replaceable)} unreviewed, {len(earlier.reviewed)} reviewed):"
                " pass --replace to replace the unreviewed ones; reviewed ones are kept",
                item=earlier.ours[0],
            )
        return earlier

    def _checks(
        self,
        stored: CaseModel,
        typing: ClauseTyping,
        procedures: Sequence[Procedure],
        grids: Sequence[GridResult],
        zone: ZoneInfo,
    ) -> Proposal:
        try:
            proposal = propose_candidates(
                without_candidates(stored),
                typing,
                procedures,
                grids,
                run_id=self.run_id,
                zone=zone,
            )
        except ChecksInputError as exc:
            match exc.code:
                case "typing_mismatch":
                    _stop("typing_invalid", "typing", str(exc), item=exc.item, error=exc)
                case "grid_drift":
                    _stop("grid_drift", "grid", str(exc), item=exc.item, error=exc)
                case _:
                    _stop("internal_error", "checks", str(exc), item=exc.item, error=exc)
        except CandidateRefusedError as exc:
            _stop(
                "internal_error",
                "checks",
                f"a bug: the gate refused {exc}",
                item=exc.deviation_id,
                error=exc,
                reasons=[exc.code],
            )
        except StatementError as exc:
            _stop(
                "internal_error",
                "checks",
                f"a bug: {exc}",
                item=exc.deviation_id,
                error=exc,
                reasons=exc.codes,
            )
        self.proposal = proposal
        return proposal

    def _write(
        self, store: CandidateStore, typing: ClauseTyping, earlier: Earlier, sifted: Sifted
    ) -> None:
        if not sifted.stored and not earlier.replaceable:
            return  # nothing to add and nothing to replace: the store is not written
        try:
            self.appended = store.append_candidates(
                self.case_id,
                sifted.stored,
                component=COMPONENT,
                clauses=frozenset(typing.clause_ids),
                seen=earlier.seen,
                replacing=earlier.replaceable,
            )
        except ReviewedCandidatesError as exc:
            _stop("reviewed_candidates", "write", str(exc), item=exc.deviation_id, error=exc)
        except CandidatesChangedError as exc:
            _stop("case_changed", "write", str(exc), item=exc.deviation_id, error=exc)
        except CaseNotFoundError as exc:
            _stop("case_not_stored", "write", f"no case {self.case_id} in the store", error=exc)
        except CandidateRefusedError as exc:
            _stop(
                "internal_error",
                "write",
                f"a bug: the gate refused {exc}",
                item=exc.deviation_id,
                error=exc,
                reasons=[exc.code],
            )
        except (GraphMappingError, ValidationError) as exc:
            _stop("store_failed", "write", _unreadable(exc), error=exc)
        except STORE_ERRORS as exc:
            _stop("store_failed", "write", f"the store: {store_error(exc)}", error=exc)

    # --- the record ------------------------------------------------------------------------

    def record(self, ended: datetime) -> CandidatesRunRecord:
        code = self.failures[0].code if self.failures else None
        exit_status: Literal[0, 1, 2, 3] = 0 if code is None else EXIT_STATUS[code]
        stored = self.appended is not None
        report = None if self.proposal is None else self.proposal.report
        sifted = self.sifted
        outcomes: list[CandidateOutcome] = []
        if report is not None:
            dropped = {} if sifted is None else sifted.dropped
            added = set() if self.appended is None else set(self.appended.added)
            outcomes = [
                CandidateOutcome(
                    deviation_id=c.deviation_id,
                    clause_id=c.clause_id,
                    kind=c.kind,
                    minutes=c.minutes,
                    fact_ids=c.fact_ids,
                    observation_ids=c.observation_ids,
                    stored=c.deviation_id in added,
                    dropped=dropped.get(c.deviation_id),
                )
                for c in report.candidates
            ]
        earlier = None
        if self.earlier is not None:
            earlier = EarlierCandidates(
                held=len(self.earlier.seen),
                ours=self.earlier.ours,
                replaceable=self.earlier.replaceable,
                reviewed=self.earlier.reviewed,
                kept=len(self.earlier.kept),
            )
        return CandidatesRunRecord(
            run_id=self.run_id,
            case_id=self.case_id,
            started=self.started,
            ended=ended,
            mode="checks_only" if self.request.checks_only else "full",
            options=self.request.options,
            exit_status=exit_status,
            stored=stored,
            failures=tuple(self.failures),
            ingest_run_ids=self.ingest_run_ids,
            versions=Versions(
                candidates=COMPONENT,
                typing_sha256=self.typing_sha256,
                procedures_sha256=self.procedures_sha256,
                grid_parser=GRID_PARSER,
                graph_store=MAPPING_VERSION,
            ),
            earlier=earlier,
            replaced=() if self.appended is None else self.appended.removed,
            checks=None if report is None else report.to_record(),
            candidates=tuple(outcomes),
            counts=self.counts(outcomes),
        )

    def counts(self, outcomes: Sequence[CandidateOutcome]) -> dict[str, int]:
        found: dict[str, int] = {}
        report = None if self.proposal is None else self.proposal.report
        if report is not None:
            found["clauses"] = len(report.clauses)
            states = _count(c.state for c in report.clauses)
            found |= {state: states.get(state, 0) for state in CLAUSE_STATES}
            found |= {f"untyped_{reason}": n for reason, n in self.untyped.items()}
            found["proposed"] = len(outcomes)
            found["written"] = sum(o.stored for o in outcomes)
            found["dropped"] = sum(o.dropped is not None for o in outcomes)
            reasons = _count(o.dropped for o in outcomes if o.dropped is not None)
            found |= {reason: reasons.get(reason, 0) for reason in DROP_REASONS}
        found["replaced"] = 0 if self.appended is None else len(self.appended.removed)
        return found


# --- Pure helpers ------------------------------------------------------------------------------


def _count(values: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def _unreadable(exc: Exception) -> str:
    # GraphMappingError and ValidationError messages may hold values: the class only.
    return f"the stored case does not read back ({type(exc).__name__})"


def ingest_runs(model: CaseModel) -> tuple[str, ...]:
    """The ingest runs whose facts the stored case holds, by id (``ingest-v1``'s provenance);
    an id that is not a plain tag is left out of the record."""
    found = {
        produced.run_id
        for fact in model.facts
        if isinstance(produced := fact.produced_by, ByTool)
        and produced.component == INGEST_COMPONENT
        and produced.run_id is not None
        and _TAG.match(produced.run_id)
    }
    return tuple(sorted(found))


def observation_drift(model: CaseModel, results: Sequence[GridResult]) -> list[str]:
    """The ids of the observations that differ between the stored case and today's parse of
    its grid sources, compared as pydantic objects by id (one missing on either side has
    drifted too), as the citation checker's check 6 compares them."""
    fresh = {o.observation_id: o for result in results for o in result.observations}
    stored = {o.observation_id: o for o in model.observations}
    ids = [*fresh, *(i for i in stored if i not in fresh)]
    return [i for i in ids if stored.get(i) != fresh.get(i)]


# --- The command -------------------------------------------------------------------------------


def run_candidates(
    request: Request,
    settings: Settings,
    open_store: StoreOpener,
    *,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> RunOutcome:
    """One run (module docstring). Raises ``RecordError`` before anything else when the
    record's directory cannot be made private. Otherwise returns, except for an unexpected
    exception or an interrupt, which is recorded (``internal_error``, ``interrupted``) and
    raised again."""
    started = clock()
    run_id = new_run_id(started)
    path = candidates_record_path(settings.candidates_runs_dir, request.case_id, run_id)
    prepare(path)
    run = _Run(request, settings, run_id, started)
    try:
        run.go(open_store)
        record = run.record(clock())
    except BaseException as exc:
        stopped = isinstance(exc, KeyboardInterrupt)
        code: FailureCode = "interrupted" if stopped else "internal_error"
        run.fail(Failure(code=code, stage=run.stage, error=type(exc).__name__), code)
        try:
            record = run.record(clock())
            write_candidates_record(path, record)
            _closing(RunOutcome(record, path, run.detail))
        except Exception as failed:  # the first exception is the one to raise
            logger.warning("candidates run=%s: no run record (%s)", run_id, type(failed).__name__)
        raise
    try:
        write_candidates_record(path, record)
    except RecordError as exc:
        outcome = _without_record(run, record, path, exc, clock)
        _closing(outcome)
        return outcome
    outcome = RunOutcome(record, path, run.detail)
    _closing(outcome)
    return outcome


def _without_record(
    run: _Run,
    record: CandidatesRunRecord,
    path: Path,
    exc: RecordError,
    clock: Callable[[], datetime],
) -> RunOutcome:
    """The run's outcome when its record cannot be written. If the store was written, the run
    ends ``stored_without_record`` (exit 3), and the message says first that the candidates
    are stored, with their count and the run id, so that the next run's ``proposals_exist`` is
    explained (review of 03-a4-a5, defect 2)."""
    if run.appended is None:
        logger.warning("candidates run=%s case=%s: no run record", run.run_id, run.case_id)
        what = f"no run record: {exc}; nothing was written to the store"
        detail = "; ".join(d for d in (run.detail, what) if d)
        return RunOutcome(record, path, detail, written=False)
    added = len(run.appended.added)
    replaced = len(run.appended.removed)
    detail = (
        f"the candidates ARE stored: {added} written to case {run.case_id} by run {run.run_id}"
        f" (stored=true, {replaced} replaced); only the run record is missing: {exc}. The"
        " store holds them as proposals of this run, so the next run on this case needs"
        " --replace, or it stops with proposals_exist"
    )
    run.fail(Failure(code="stored_without_record", stage="record"), detail)
    return RunOutcome(run.record(clock()), path, detail, written=False)


def _closing(outcome: RunOutcome) -> None:
    """The closing log line: ids, the exit, whether the store was written, whether the
    record was, the counts."""
    record = outcome.record
    counts = " ".join(f"{key}={value}" for key, value in record.counts.items())
    logger.log(
        logging.INFO if outcome.exit_status == 0 else logging.WARNING,
        "candidates run=%s case=%s exit=%d stored=%s record=%s %s",
        record.run_id,
        record.case_id,
        outcome.exit_status,
        "true" if record.stored else "false",
        "written" if outcome.written else "missing",
        counts,
    )


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """``candidates CASE_ID`` on the top-level ``commands``."""
    parser = commands.add_parser(
        "candidates",
        help="propose candidate deviations on a stored case (package 1.7; stage 1: code checks)",
    )
    parser.add_argument(
        "case_id", metavar="CASE_ID", type=_case_id, help="a stored case under HUGIN_CASES_DIR"
    )
    parser.add_argument(
        "--checks-only",
        action="store_true",
        help="stage 1: the code checks only, no model call (the only mode built)",
    )
    parser.add_argument("--dry-run", action="store_true", help="run every step but the store write")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="rerun: replace the earlier run's unreviewed candidates (reviewed ones are kept)",
    )
    parser.add_argument(
        "--split",
        choices=["holdout"],
        help="a holdout case (D152): only at a decision point; the look is recorded",
    )
    parser.add_argument(
        "--unattended",
        action="store_true",
        help="no operator at the terminal (recorded; no effect in stage 1)",
    )


def _case_id(value: str) -> str:
    if not re.fullmatch(ID_PATTERN, value):
        raise argparse.ArgumentTypeError("not a case id")
    return value


def _open_store() -> AbstractContextManager[CandidateStore]:
    # Imported here, as the score sheet does: the CLI module imports every command.
    from hugin.__main__ import open_case_store  # noqa: PLC0415

    return open_case_store()


def run_command(args: argparse.Namespace, settings: Settings, out: TextIO, err: TextIO) -> int:
    """``candidates`` (module docstring)."""
    request = Request(
        case_id=args.case_id,
        checks_only=args.checks_only,
        dry_run=args.dry_run,
        replace=args.replace,
        split="holdout" if args.split == "holdout" else None,
        unattended=args.unattended,
    )
    try:
        outcome = run_candidates(request, settings, _open_store)
    except RecordError as exc:
        print(f"error: {exc}", file=err)
        return EXIT_CONFIG
    for line in report_lines(outcome, request):
        print(line, file=out)
    record = outcome.record
    if record.failures:
        failure = record.failures[0]
        print(f"error: {failure.code}: {outcome.detail}", file=err)
        replace = failure.code in ("proposals_exist", "stored_without_record")
        again = request.command_line(replace=True if replace else None)
        print(f"rerun: {again}", file=err)
    elif not outcome.written:
        print(f"error: {outcome.detail}", file=err)
    return outcome.exit_status


def report_lines(outcome: RunOutcome, request: Request) -> Iterator[str]:
    """What the terminal shows: ids, codes and counts only."""
    record = outcome.record
    counts = record.counts
    runs = ", ".join(record.ingest_run_ids) or "-"
    yield labelled("case", f"{record.case_id}, ingest run {runs}")
    if record.versions.typing_sha256 is not None:
        untyped = counts.get("untyped", 0)
        typing = f"{record.versions.typing_sha256[:12]} ({COMPONENT}, {record.mode})"
        yield labelled("typing", typing)
        if "clauses" in counts:
            states = ", ".join(f"{s} {counts.get(s, 0)}" for s in CLAUSE_STATES)
            yield labelled("clauses", f"{counts['clauses']}: {states}")
        if untyped:
            reasons = ", ".join(
                f"{key.removeprefix('untyped_')} {n}"
                for key, n in counts.items()
                if key.startswith("untyped_")
            )
            yield f"notice: {untyped} clauses untyped ({reasons}); see the record"
    for candidate in record.candidates:
        state = "stored" if candidate.stored else (candidate.dropped or "not stored")
        yield labelled("candidate", f"{candidate.deviation_id} ({candidate.kind}) {state}")
    if record.candidates or "proposed" in counts:
        dropped = ", ".join(f"{r} {counts.get(r, 0)}" for r in DROP_REASONS)
        yield labelled(
            "proposed",
            f"{counts.get('proposed', 0)}, written {counts.get('written', 0)}, dropped"
            f" {counts.get('dropped', 0)} ({dropped}), replaced {counts.get('replaced', 0)}",
        )
        yield "candidates are proposals: a person accepts or rejects each one"
    if request.dry_run and not record.failures:
        yield "dry run: nothing was written to the store"
    elif not record.stored and not record.failures:
        yield "nothing was written to the store: no candidate to add and none to replace"
    yield labelled("run", f"{record.run_id}, exit {outcome.exit_status}")
    yield labelled("record", str(outcome.path) + ("" if outcome.written else " (NOT written)"))
