"""``scripts/procedure-apply``: step 3 of the procedure-change path (plan 1.2, D148).

    scripts/procedure-apply --check            # every proposal against the procedures, the cases
    scripts/procedure-apply --dry-run          # the edit and the steps, nothing done
    scripts/procedure-apply --preflight-only   # only the preflight; it calls the router
    scripts/procedure-apply                    # every accepted proposal
    scripts/procedure-apply PC-001 PC-003      # only these (each must be accepted)

The real run starts with the preflight (``hugin.retrieval.preflight``, D165): the model router,
the database, a real embedding on the build placement, the GPU's state and temperature and the
free disk, and the length of every chunk after the edit (D173: the corpus after the edit is
chunked in memory in every variant of the index build, counted through the router, and every
chunk over the embedder's limit is named). Every failed check is printed, the exit status is 2
and nothing is edited; ``--dry-run`` lists it as a step without running it,
``--preflight-only`` runs only it (it plans the edit first, so a refused edit shows there too).

A run checks every proposal first (``proposals.check_tree``) and refuses, changing nothing,
when one has a problem. Then it plans the edits of the accepted proposals in memory
(``proposals.plan_edits``: no renumbering, refused when not accepted or ambiguous), and:

1. writes the changed procedure files (the new clauses, and any ``adaptations`` entries in the
   front matter) and marks the proposals ``applied``, with the procedures
   hash before and after (``hugin.retrieval.index.corpus_sha256``, the hash the indexes, the
   sheet and the explorer API record), and prints the new hash;
2. rebuilds the four retrieval indexes in the jail (``python -m hugin retrieval build
   --allow-evict``: the corpus hash is part of an index's spec, so every variant is built anew
   and the old ready index is retired);
3. runs the retrieval sheet again (``python -m hugin retrieval-sheet CASE --allow-evict``, case
   1 unless ``--sheet-case`` names others; skipped when the build failed);
4. runs ``scripts/casebuild/run check_all`` on every case;
5. reports the key items that point into each changed procedure.

Steps 2 and 3 call the embedder through the model router (they unload the chat model). The
commands are the existing ones; nothing here embeds or builds anything itself.

**A run stopped halfway** (review F4, 2026-11-17). Before it writes the first procedure file a
real run writes ``.apply-pending.json`` beside the proposals (``Pending``: the ids, the date,
the procedures hash and clause count before and after), atomically, and removes it once every
proposal of the run is marked. A run stopped in between (a crash, an ``OSError``, Ctrl-C)
leaves the procedures edited and the proposals not all marked, and the record says so; the
next run of the same proposals finishes the write and the marks with the hash from before
the edit, which the tree no longer shows (without the record it would take the edited tree's
hash for both). Accepted clauses already standing in the procedures with no such record are
refused, as is a record that does not fit the tree; ``--check`` names an unfinished record.

``--dry-run`` reads only: it prints the diff of every procedure file, the hash the procedures
would have, the steps with their commands and the key report, and runs nothing. With
``--root`` it works on a copy of the repository's ``testdata`` (``--dry-run`` and ``--check``
only: the jail and the case tools read the checkout). Output names ids, clause ids, files,
counts and hashes; the procedure text appears only in the diff; no case text is printed.
"""

import argparse
import datetime as dt
import difflib
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TextIO

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hugin.core.config import REPO_ROOT
from hugin.retrieval import preflight as preflight_module
from hugin.retrieval.procedures import Procedure, ProcedureError, load_procedures
from hugin.retrieval.proposals import (
    PROPOSALS_DIR,
    Applied,
    ClauseRef,
    EditPlan,
    EditRefusedError,
    ProceduresHash,
    ProposalError,
    ProposalFile,
    case_ids,
    check_tree,
    key_refs,
    load_proposals,
    mark_applied,
    plan_edits,
    procedures_after,
    write_plan,
)

EXIT_OK: Final = 0
EXIT_FAILED: Final = 1  # a step failed, or --check found a problem
EXIT_REFUSED: Final = 2  # nothing was changed
JAIL: Final = "deploy/devbox/hugin-jail"
CASEBUILD: Final = "scripts/casebuild/run"
DEFAULT_SHEET_CASES: Final = ("case-01",)
PENDING_NAME: Final = ".apply-pending.json"  # in the proposals directory
MAX_PENDING_BYTES: Final = 4096
_SHA256: Final = r"^[0-9a-f]{64}$"


@dataclass(frozen=True, slots=True)
class Paths:
    root: Path

    @property
    def procedures(self) -> Path:
        return self.root / "testdata" / "procedures"

    @property
    def proposals(self) -> Path:
        return self.procedures / PROPOSALS_DIR

    @property
    def cases(self) -> Path:
        return self.root / "testdata" / "cases"

    @property
    def pending(self) -> Path:
        return self.proposals / PENDING_NAME

    def shown(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)


class Pending(BaseModel):
    """The record of a real run that has begun to write (module docstring, review F4): what
    the marks of its proposals must say, kept until every one of them is marked."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    format: Literal["procedure-apply-pending-v1"] = "procedure-apply-pending-v1"
    ids: tuple[str, ...] = Field(min_length=1)
    date: dt.date
    procedures_before: str = Field(pattern=_SHA256)
    procedures_after: str = Field(pattern=_SHA256)
    clauses_before: int = Field(ge=0)
    clauses_after: int = Field(ge=0)


def read_pending(paths: Paths) -> Pending | None:
    """The record of an interrupted run, or None when there is none. ``ProposalError`` when
    it cannot be read: then nothing tells what the procedures were before that run."""
    path = paths.pending
    if not path.exists() and not path.is_symlink():
        return None
    where = paths.shown(path)
    if path.is_symlink() or not path.is_file():
        raise ProposalError(f"{where}: not a regular file; check the procedures by hand")
    raw = path.read_bytes()
    if len(raw) > MAX_PENDING_BYTES:
        raise ProposalError(f"{where}: over {MAX_PENDING_BYTES} bytes; check it by hand")
    try:
        return Pending.model_validate_json(raw)
    except ValidationError as exc:
        raise ProposalError(
            f"{where}: not a record of an interrupted apply ({exc.error_count()} errors);"
            " check the procedures and the proposals by hand, then remove it"
        ) from exc


def write_pending(paths: Paths, pending: Pending) -> None:
    """Write the record through a temporary file in the same directory, so that a crash
    leaves no record or the whole one."""
    path = paths.pending
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{PENDING_NAME}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(pending.model_dump_json(indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def unmarked(pending: Pending, files: Sequence[ProposalFile]) -> list[str]:
    """The proposals of an interrupted run that are not marked yet (none: it had marked them
    all and stopped before it removed its record). ``EditRefusedError`` when the record names
    a proposal that is gone or neither accepted nor applied now."""
    by_id = {f.proposal.id: f.proposal.status for f in files}
    left = []
    for proposal_id in pending.ids:
        match by_id.get(proposal_id):
            case "accepted":
                left.append(proposal_id)
            case "applied":
                pass
            case status:
                raise EditRefusedError(
                    f"{PENDING_NAME} names {proposal_id}, which is {status or 'not there'} now;"
                    " check the procedures and the proposals by hand, then remove it"
                )
    return left


@dataclass(frozen=True, slots=True)
class Step:
    """A command of the run: ``argv[0]`` is relative to the repository root."""

    name: str
    argv: tuple[str, ...]
    timeout_s: int
    needs: str | None = None  # the step that must have passed first

    @property
    def shown(self) -> str:
        return " ".join(self.argv)


type StepRunner = Callable[[Step, Path], int]
type Preflight = Callable[[Path, TextIO, Sequence[str]], Sequence[str]]  # reasons; none = passed


def steps(cases: Sequence[str], sheet_cases: Sequence[str]) -> list[Step]:
    """The steps after the edit, in order."""
    out = [
        Step(
            "build",
            (JAIL, "python", "-m", "hugin", "retrieval", "build", "--allow-evict"),
            timeout_s=3 * 3600,
        )
    ]
    out += [
        Step(
            f"sheet {case}",
            (JAIL, "python", "-m", "hugin", "retrieval-sheet", case, "--allow-evict"),
            timeout_s=3 * 3600,
            needs="build",
        )
        for case in sheet_cases
    ]
    out += [
        Step(f"check_all {case}", (CASEBUILD, "check_all", case), timeout_s=3600) for case in cases
    ]
    return out


def run_step(step: Step, root: Path) -> int:
    """Run one step from the repository root, its output on the terminal; its exit status."""
    argv = [str(root / step.argv[0]), *step.argv[1:]]
    try:
        return subprocess.run(argv, cwd=root, check=False, timeout=step.timeout_s).returncode  # noqa: S603 (fixed argv)
    except subprocess.TimeoutExpired:
        print(f"step {step.name}: no end after {step.timeout_s} s", file=sys.stderr)
        return 124


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scripts/procedure-apply",
        description="Apply accepted procedure proposals (plan 1.2, D148).",
    )
    parser.add_argument("ids", nargs="*", metavar="ID", help="proposals (default: all accepted)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="show the edit and the steps only")
    mode.add_argument("--check", action="store_true", help="check every proposal; change nothing")
    mode.add_argument(
        "--preflight-only",
        action="store_true",
        help="run only the preflight (router, database, embedder, GPU, disk); change nothing",
    )
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root (a copy)")
    parser.add_argument(
        "--sheet-case",
        action="append",
        metavar="CASE",
        help=f"case of the retrieval sheet (repeatable; default {DEFAULT_SHEET_CASES[0]})",
    )
    return parser


@dataclass(frozen=True, slots=True)
class Prepared:
    """A planned run: the edit, the procedures hash and clause count before and after; when
    it finishes an interrupted run, that run's record (its hash and count before)."""

    plan: EditPlan
    hashes: tuple[str, str]
    counts: tuple[int, int]
    resumed: Pending | None = None


def main(  # noqa: PLR0911 (one return per way out: refused, checked, preflight, done)
    argv: Sequence[str] | None = None,
    *,
    runner: StepRunner = run_step,
    preflight: Preflight = preflight_module.run_preflight,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
    today: dt.date | None = None,
    checkout: Path = REPO_ROOT,
) -> int:
    """The command. ``runner``, ``preflight``, ``today`` and ``checkout`` are seams for the
    tests."""
    args = build_parser().parse_args(argv)
    paths = Paths(args.root.resolve())
    if not (args.dry_run or args.check) and paths.root != checkout.resolve():
        print(f"error: --root {paths.root} works with --dry-run or --check only", file=err)
        return EXIT_REFUSED
    try:
        files = load_proposals(paths.proposals)
        problems = check_tree(files, paths.procedures, paths.cases)
        if args.check:
            return _check(files, problems, paths, out)
        _check_sheet_cases(args.sheet_case or DEFAULT_SHEET_CASES, paths)
        if not (args.dry_run or args.preflight_only):
            _drop_finished_record(paths, files)
        prepared = prepare(files, problems, args.ids, paths, out)
    except (ProposalError, EditRefusedError, ProcedureError) as exc:
        print(f"error: {exc}", file=err)
        return EXIT_REFUSED
    if args.preflight_only:
        return _preflight(preflight, paths.root, _ids_of(prepared), out, err)
    if prepared is None:
        return EXIT_OK
    run = steps(case_ids(paths.cases), args.sheet_case or DEFAULT_SHEET_CASES)
    _print_warnings(prepared.plan, out)
    if args.dry_run:
        return _dry_run(prepared, paths, run, out)
    if _preflight(preflight, paths.root, _ids_of(prepared), out, err):
        return EXIT_REFUSED
    return _apply(prepared, paths, run, runner, today, out, err)


def _drop_finished_record(paths: Paths, files: Sequence[ProposalFile]) -> None:
    """Remove the record of an apply that marked every proposal and stopped before it removed
    the record (review FR-4): nothing is left to finish, and the next run starts clean. A
    record that still has proposals to mark stays: ``prepare`` resumes it."""
    pending = read_pending(paths)
    if pending is not None and not unmarked(pending, files):
        paths.pending.unlink(missing_ok=True)


def _ids_of(prepared: Prepared | None) -> list[str]:
    return [] if prepared is None else sorted(f.proposal.id for f in prepared.plan.proposals)


def _preflight(
    preflight: Preflight, root: Path, ids: Sequence[str], out: TextIO, err: TextIO
) -> int:
    """The preflight (D165): nothing is edited unless every check passes. 0 or EXIT_REFUSED."""
    what = "router, database, embedder, GPU, disk" + (", chunk lengths" if ids else "")
    print(f"preflight   checking {what}", file=out, flush=True)
    status = preflight_module.report(preflight(root, out, ids), out, err)
    return EXIT_REFUSED if status else EXIT_OK


def _check_sheet_cases(sheet_cases: Sequence[str], paths: Paths) -> None:
    unknown = sorted(set(sheet_cases) - set(case_ids(paths.cases)))
    if unknown:
        raise ProposalError(f"--sheet-case names no case: {', '.join(unknown)}")


def prepare(
    files: Sequence[ProposalFile],
    problems: Sequence[str],
    ids: Sequence[str],
    paths: Paths,
    out: TextIO,
) -> Prepared | None:
    """The plan of the run, or None when there is nothing to apply. Raises when a proposal has
    a problem, or when the edit is refused; also when accepted clauses already stand in the
    procedures and no record of an interrupted run says what the procedures were before, or
    when such a record does not fit this run (review F4)."""
    if problems:
        listed = "".join(f"\n  - {problem}" for problem in problems)
        raise ProposalError(f"the proposals have problems; nothing is applied:{listed}")
    pending = read_pending(paths)
    left = [] if pending is None else unmarked(pending, files)
    selected = _select(files, ids, out)
    if not selected:
        print("nothing to apply: no accepted proposal", file=out)
        return None
    plan = plan_edits(selected, paths.procedures)
    procedures = load_procedures(paths.procedures)
    changed = procedures_after(plan, procedures)

    from hugin.retrieval.index import corpus_sha256  # noqa: PLC0415 (loads psycopg)

    hashes = (corpus_sha256(procedures), corpus_sha256(changed))
    if pending is not None and left:
        return _resume(pending, left, plan, hashes[1], out)
    in_place = sorted(i for edit in plan.edits for i in edit.in_place)
    if in_place:
        raise EditRefusedError(
            f"{', '.join(in_place)} already in the procedures while the proposal is accepted,"
            f" and no {PENDING_NAME} records the run that wrote it: the procedures hash before"
            " the edit is unknown, so no proposal is marked; nothing is changed. Put the"
            " procedure files back as they were (git diff testdata/procedures), then run again"
        )
    return Prepared(plan, hashes, counts=(_n_clauses(procedures), _n_clauses(changed)))


def _resume(
    pending: Pending, left: Sequence[str], plan: EditPlan, after: str, out: TextIO
) -> Prepared:
    """Finish an interrupted run: the same proposals, and the same procedures after the edit
    as that run planned; its hash and clause count before stand in for the tree's."""
    ids = sorted(f.proposal.id for f in plan.proposals)
    if ids != sorted(left):
        raise EditRefusedError(
            f"an apply of {' '.join(left)} stopped before it marked them ({PENDING_NAME});"
            f" finish it first: scripts/procedure-apply {' '.join(left)}"
        )
    if after != pending.procedures_after:
        raise EditRefusedError(
            f"an apply of {' '.join(left)} stopped before it marked them ({PENDING_NAME}), and"
            f" the procedures after the edit would hash to {after}, not to"
            f" {pending.procedures_after} as that run planned: they changed since; nothing is"
            f" changed. Check them by hand (git diff testdata/procedures), then remove"
            f" {PENDING_NAME}"
        )
    print(
        f"resume      the apply of {' '.join(left)} stopped before it marked them; finishing"
        f" it with the procedures hash from before it, {pending.procedures_before}",
        file=out,
    )
    return Prepared(
        plan,
        hashes=(pending.procedures_before, pending.procedures_after),
        counts=(pending.clauses_before, pending.clauses_after),
        resumed=pending,
    )


def _n_clauses(procedures: Sequence[Procedure]) -> int:
    return sum(len(procedure.clauses) for procedure in procedures)


def _apply(
    prepared: Prepared,
    paths: Paths,
    run: Sequence[Step],
    runner: StepRunner,
    today: dt.date | None,
    out: TextIO,
    err: TextIO,
) -> int:
    plan, (before, after), (n_before, n_after) = prepared.plan, prepared.hashes, prepared.counts
    pending = prepared.resumed or Pending(
        ids=tuple(sorted(f.proposal.id for f in plan.proposals)),
        date=today or dt.datetime.now(dt.UTC).date(),
        procedures_before=before,
        procedures_after=after,
        clauses_before=n_before,
        clauses_after=n_after,
    )
    if prepared.resumed is None:
        try:
            write_pending(paths, pending)
        except OSError as exc:
            print(f"error: {PENDING_NAME} cannot be written ({exc}); nothing is changed", file=err)
            return EXIT_REFUSED
    try:
        write_plan(plan)
    except EditRefusedError as exc:  # refused before it wrote anything
        if prepared.resumed is None:
            paths.pending.unlink(missing_ok=True)
        print(f"error: {exc}", file=err)
        return EXIT_REFUSED
    except OSError as exc:
        return _stopped(exc, pending, paths, err)
    applied = Applied(
        date=pending.date,
        procedures_before=ProceduresHash(sha256=pending.procedures_before),
        procedures_after=ProceduresHash(sha256=pending.procedures_after),
    )
    try:
        for proposal_file in sorted(plan.proposals, key=lambda f: f.proposal.id):
            marked = mark_applied(proposal_file, applied)
            print(f"applied     {marked.proposal.id} {marked.proposal.placement.new_id}", file=out)
    except (OSError, EditRefusedError, ProposalError) as exc:
        return _stopped(exc, pending, paths, err)
    paths.pending.unlink(missing_ok=True)
    _print_edits(plan, paths, out)
    print(f"procedures  sha256 {after} (was {before})", file=out)
    print(f"clauses     {n_after} (were {n_before})", file=out)
    failed = _run_steps(run, paths.root, runner, out)
    _print_key_report(plan, paths, out, now=True)
    _print_next(n_before, out)
    if failed:
        print(f"FAILED      {', '.join(failed)}", file=out)
        print(
            "            the procedures and the proposals are applied; run the failed steps"
            " by hand (their commands are above)",
            file=out,
        )
        return EXIT_FAILED
    print("done        every step passed", file=out)
    return EXIT_OK


def _stopped(exc: Exception, pending: Pending, paths: Paths, err: TextIO) -> int:
    """A run that stopped after it began to write: what state it left, how to finish it."""
    ids = " ".join(pending.ids)
    print(
        f"error: the apply stopped after it began to write ({type(exc).__name__}: {exc})\n"
        "state: procedures edited, proposals not all marked; "
        f"{paths.shown(paths.pending)} records the run (the procedures hash before it,"
        f" {pending.procedures_before}); run scripts/procedure-apply {ids} again to finish it",
        file=err,
    )
    return EXIT_FAILED


def _select(files: Sequence[ProposalFile], ids: Sequence[str], out: TextIO) -> list[ProposalFile]:
    if not ids:
        return [f for f in files if f.proposal.status == "accepted"]
    by_id = {f.proposal.id: f for f in files}
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise ProposalError(f"no proposal {', '.join(unknown)}")
    chosen = []
    for proposal_id in dict.fromkeys(ids):
        proposal_file = by_id[proposal_id]
        match proposal_file.proposal.status:
            case "accepted":
                chosen.append(proposal_file)
            case "applied":
                print(f"skipped     {proposal_id}: already applied", file=out)
            case status:
                raise EditRefusedError(
                    f"{proposal_id} is {status}: only an accepted proposal is applied"
                )
    return chosen


def _check(
    files: Sequence[ProposalFile], problems: Sequence[str], paths: Paths, out: TextIO
) -> int:
    pending = read_pending(paths)
    left = [] if pending is None else unmarked(pending, files)
    if left:  # review F4: the tree is half applied
        problems = [
            *problems,
            f"an apply of {' '.join(left)} stopped before it marked them ({PENDING_NAME});"
            f" run scripts/procedure-apply {' '.join(left)} to finish it",
        ]
    for proposal_file in files:
        proposal = proposal_file.proposal
        placement = proposal.placement
        where = (
            f"new section {proposal.new_ref.section}, after {placement.after}"
            if placement.new_section
            else f"after {placement.after}"
        )
        effects = ", ".join(
            f"{case_id} {effect.effect}"
            for case_id, effect in sorted(proposal.effect_on_cases.items())
        )
        noted = f"; {len(proposal.adaptations)} adaptations" if proposal.adaptations else ""
        print(
            f"{proposal.id} {proposal.status:<8} {placement.new_id}"
            f" ({where}; {proposal.origin.gap}{noted})\n       {effects}",
            file=out,
        )
        for warning in proposal.warnings:
            print(f"       WARNING: {warning}", file=out)
    for problem in problems:
        print(f"problem: {problem}", file=out)
    print(f"proposals: {len(files)}; problems: {len(problems)}", file=out)
    if any(f.proposal.status == "accepted" for f in files):
        # Review F9: the length needs the router, so a clean check is no promise the build
        # takes the clause (PC-004: 529 tokens against 511, D173).
        print(
            "not checked: the length of every chunk after the edit (D173, the embedder's"
            " limit); scripts/procedure-apply --preflight-only measures it through the router",
            file=out,
        )
    return EXIT_FAILED if problems else EXIT_OK


def _print_warnings(plan: EditPlan, out: TextIO) -> None:
    for proposal_file in plan.proposals:
        for warning in proposal_file.proposal.warnings:
            print(f"WARNING     {proposal_file.proposal.id}: {warning}", file=out)


def _dry_run(prepared: Prepared, paths: Paths, run: Sequence[Step], out: TextIO) -> int:
    plan, hashes, counts = prepared.plan, prepared.hashes, prepared.counts
    print("dry run: nothing is written and nothing is run", file=out)
    print(f"proposals   {_ids(plan)} (accepted)", file=out)
    for edit in plan.changed:
        name = paths.shown(edit.path)
        out.writelines(
            difflib.unified_diff(
                edit.before.splitlines(keepends=True),
                edit.after.splitlines(keepends=True),
                fromfile=f"a/{name}",
                tofile=f"b/{name}",
                n=1,
            )
        )
    _print_edits(plan, paths, out)
    print(f"procedures  sha256 {hashes[1]} would be (now {hashes[0]})", file=out)
    print(f"clauses     {counts[1]} would be (now {counts[0]})", file=out)
    print(f"steps it would run, from {paths.root}:", file=out)
    files = ", ".join(edit.path.name for edit in plan.changed) or "no file"
    lines = [
        "preflight: router, database, embedder (a real call, on the build placement), GPU state"
        f" and temperature (limit {preflight_module.MAX_GPU_TEMP_C} C), free disk; any failed"
        " check stops the run before the edit (python -m hugin.retrieval.preflight in the jail);"
        " it also builds the corpus after the edit in memory, chunks it in every variant of the"
        " index build, counts each chunk through the router and refuses, naming every chunk over"
        " the embedder's limit (D173)",
        f"write {files}",
        f"mark {_ids(plan)} applied, with the hash before and after; print the new hash",
        *(f"{s.shown}{f'   (only when {s.needs} passed)' if s.needs else ''}" for s in run),
        "report the key items that point into the changed procedures",
    ]
    for n, line in enumerate(lines, start=1):
        print(f"  {n}. {line}", file=out)
    _print_key_report(plan, paths, out, now=False)
    return EXIT_OK


def _ids(plan: EditPlan) -> str:
    return " ".join(sorted(f.proposal.id for f in plan.proposals))


def _print_edits(plan: EditPlan, paths: Paths, out: TextIO) -> None:
    for edit in plan.edits:
        what = f"inserts {', '.join(edit.inserted)}" if edit.inserted else "no change"
        kept = f"; already in place {', '.join(edit.in_place)}" if edit.in_place else ""
        noted = f"; adds {edit.adaptations} to adaptations" if edit.adaptations else ""
        print(f"edit        {paths.shown(edit.path)}: {what}{kept}{noted}", file=out)


def _run_steps(run: Sequence[Step], root: Path, runner: StepRunner, out: TextIO) -> list[str]:
    passed: set[str] = set()
    failed: list[str] = []
    for step in run:
        if step.needs is not None and step.needs not in passed:
            print(f"skipped     {step.shown} ({step.needs} failed)", file=out)
            failed.append(f"{step.name} (skipped)")
            continue
        print(f"run         {step.shown}", file=out, flush=True)
        status = runner(step, root)
        if status == 0:
            passed.add(step.name)
        else:
            print(f"failed      {step.name}: exit {status}", file=out)
            failed.append(step.name)
    return failed


def _print_key_report(plan: EditPlan, paths: Paths, out: TextIO, *, now: bool) -> None:
    """Per case and changed procedure: each key item with the clause numbers it names; then
    the items that name a clause in the section of a new clause (the ones to look at first
    when the keys are re-pointed)."""
    codes = {edit.code for edit in plan.changed}
    new = [ClauseRef.parse(i) for edit in plan.changed for i in edit.inserted]
    when = "" if now else " (read now; the real run prints it after its steps)"
    print(
        f"key items that point into {', '.join(sorted(codes)) or 'no procedure'}{when}:", file=out
    )
    for case_id in case_ids(paths.cases):
        refs = key_refs(paths.cases / case_id, codes)
        for code in sorted(codes):
            named: dict[str, list[str]] = {}
            for ref in refs:
                if ref.code == code:
                    numbers = named.setdefault(ref.item, [])
                    number = ref.clause_id.removeprefix(f"{code}.")
                    if number not in numbers:
                        numbers.append(number)
            items = ", ".join(f"{item} {' '.join(numbers)}" for item, numbers in named.items())
            print(f"  {case_id} {code}: {len(named)} items{': ' if items else ''}{items}", file=out)
            for clause in (c for c in new if c.code == code):
                near = [
                    item
                    for item, numbers in named.items()
                    if any(n.split(".")[0] == str(clause.section) for n in numbers)
                ]
                if near:
                    print(
                        f"    in section {clause.section} with {clause}: {' '.join(near)}", file=out
                    )


def _print_next(n_before: int, out: TextIO) -> None:
    print(
        "next        re-point the keys (plan 1.2), then update the unit tests that pin"
        f" {n_before} clauses and run pytest -m unit",
        file=out,
    )


if __name__ == "__main__":
    sys.exit(main())
