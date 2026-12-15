"""The closing check of package 1.4 (design note ``tech/ingest-v1.md`` §13, plan 1.4): a case goes
through ingest and the citation checker in the app's jail, and the numbers per document go to
the phase log as the first input to score sheet v1 (1.8).

    scripts/ingest-closing-check.sh [CASE_DIR]

runs ``python -m hugin.ingest.closing [CASE_DIR]`` in the jail, from ``app/backend``
(``CASE_DIR`` defaults to case 1, ``../../testdata/cases/case-01``):

1. **A case in the store already is refused** (B3: a stored case is never overwritten): the
   check prints the commands that show and delete it, and runs nothing else.
2. ``python -m hugin ingest CASE_DIR`` runs as a command of its own; its output passes through
   as it comes, after the command line, both ready for the phase log.
3. The run record that run wrote is the one new record under ``<ingest_runs_dir>/<case_id>/``.
4. When ingest exits 0, ``python -m hugin check-citations CASE_DIR`` runs the same way.
5. From the record: a Markdown table of the numbers per document (status, parts, facts given
   and kept, facts, references and times dropped, tokens counted, the server's prompt and
   completion tokens, seconds, calls), their totals, the drops by reason, the merge; then the
   five conditions of the check: ingest exits 0, the case is in the store, the run record
   exists, the run kept at least one fact (review F3, 2026-11-17: the grids' observations
   alone put a case with no fact in the store at 100%), the citations are at 100%
   (``check-citations`` exits 0, which it does only with at least one span).

The case is **not deleted** at the end: the citation checker's step C5 and the explorer need
it. Exit 0 when the five conditions hold, 1 otherwise, 2 on configuration errors. Like the two
commands it runs, it prints ids, counts, codes and paths, never case text.
"""

import argparse
import logging
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TextIO

from pydantic import ValidationError

from hugin.case import CaseLoadError, load_case
from hugin.core.egress import NetworkNotIsolatedError
from hugin.core.secrets import SecretFileExposedError
from hugin.core.startup import startup
from hugin.graph import GraphConfigError
from hugin.ingest.record import RUN_ID_PATTERN, RunRecord, SourceRun, read_record
from hugin.ingest.run import STORE_ERRORS, labelled, merge_line, store_error

logger = logging.getLogger(__name__)

DEFAULT_CASE_DIR: Final = "../../testdata/cases/case-01"
EXIT_FAILED: Final = 1
EXIT_CONFIG: Final = 2

type Census = Callable[[str], Mapping[str, int]]
type Runner = Callable[[Sequence[str]], int]


def refusal(case_id: str, census: Mapping[str, int]) -> list[str] | None:
    """The lines that refuse a case found in the store, with the commands that show what it
    holds and delete it (run in the jail, as this check is); None when the case is absent."""
    if not census:
        return None
    nodes = sum(census.values())
    return [
        f"error: case {case_id} is in the store already ({nodes} nodes) and is never "
        "overwritten (B3); nothing was run",
        "see what it holds, then delete it, in the jail as this check runs:",
        f"  python -m hugin case-delete {case_id}",
        f"  python -m hugin case-delete {case_id} --yes",
    ]


def record_names(runs_dir: Path, case_id: str) -> set[str]:
    """The run records of a case, by file name."""
    directory = runs_dir / case_id
    if not directory.is_dir():
        return set()
    return {
        path.name
        for path in directory.iterdir()
        if path.suffix == ".json" and re.fullmatch(RUN_ID_PATTERN, path.stem)
    }


@dataclass(frozen=True, slots=True)
class Outcome:
    """What the check found: each condition, and the record when there was one."""

    ingest_status: int
    nodes: int
    record_path: Path | None
    record: RunRecord | None
    citations_status: int | None

    @property
    def facts_kept(self) -> int:
        """The facts the run kept, over every source; 0 without a record."""
        if self.record is None:
            return 0
        return sum(source.facts_kept for source in self.record.sources)

    @property
    def passed(self) -> bool:
        return (
            self.ingest_status == 0
            and self.nodes > 0
            and self.record is not None
            and self.facts_kept > 0
            and self.citations_status == 0
        )


def closing_check(
    case_dir: str, case_id: str, runs_dir: Path, census: Census, run: Runner, out: TextIO
) -> int:
    """The check (module docstring). ``census`` counts a case's nodes in the store by label;
    ``run`` runs ``python`` with the arguments it is given and returns the exit status. Store
    errors are the caller's (``STORE_ERRORS``)."""
    refused = refusal(case_id, census(case_id))
    if refused is not None:
        print(refused[0], file=sys.stderr)
        for line in refused[1:]:
            print(line, file=out)
        return EXIT_FAILED
    before = record_names(runs_dir, case_id)
    ingest_status = _run(run, ["-m", "hugin", "ingest", case_dir], out)
    new = sorted(record_names(runs_dir, case_id) - before)
    path = runs_dir / case_id / new[-1] if new else None
    record = None
    if path is not None:
        try:
            record = read_record(path)
        except (OSError, ValidationError) as exc:
            print(f"error: run record {path}: cannot be read ({type(exc).__name__})", file=out)
    citations = None
    if ingest_status == 0:
        citations = _run(run, ["-m", "hugin", "check-citations", case_dir], out)
    nodes = sum(census(case_id).values())
    outcome = Outcome(ingest_status, nodes, path, record, citations)
    for line in report_lines(case_id, outcome):
        print(line, file=out)
    return 0 if outcome.passed else EXIT_FAILED


def _run(run: Runner, arguments: list[str], out: TextIO) -> int:
    print(f"\n$ python {' '.join(arguments)}", file=out, flush=True)
    status = run(arguments)
    print(f"(exit {status})", file=out, flush=True)
    return status


# --- What goes into the phase log ---------------------------------------------------------------

COLUMNS: Final = (
    "source",
    "rendering",
    "status",
    "parts",
    "facts",
    "kept",
    "facts dropped",
    "refs dropped",
    "times dropped",
    "tokens counted",
    "prompt tokens",
    "completion tokens",
    "seconds",
    "calls",
)


def report_lines(case_id: str, outcome: Outcome) -> list[str]:
    """The table of the record's numbers, the merge, then the five conditions and the
    verdict."""
    lines = [""]
    record = outcome.record
    if record is not None:
        lines += record_lines(record)
    stored = f"yes ({outcome.nodes} nodes)" if outcome.nodes else "no"
    citations = outcome.citations_status
    lines += [
        "",
        labelled("check", f"ingest exit 0: {_yes(outcome.ingest_status == 0)}"),
        labelled("check", f"{case_id} in the store: {stored}"),
        labelled("check", f"run record: {outcome.record_path or 'none written'}"),
        labelled(
            "check",
            f"facts kept: {outcome.facts_kept} (at least 1): {_yes(outcome.facts_kept > 0)}",
        ),
        labelled(
            "check",
            "citations 100% (check-citations exit 0): "
            + ("not run" if citations is None else _yes(citations == 0)),
        ),
        labelled("closing", "PASSED" if outcome.passed else "FAILED"),
    ]
    return lines


def record_lines(record: RunRecord) -> list[str]:
    """The run, the per-document table with its totals, the drops by reason, the merge."""
    model = record.model
    versions = record.versions
    lines = [
        f"run {record.run_id}, model {model.model_id} (config {model.config_version[:12]}), "
        f"{versions.prompt} {versions.prompt_sha256[:12]}, {versions.grid_render}, "
        f"stored {_yes(record.stored)}, {(record.ended - record.started).total_seconds():.1f} s",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
    ]
    lines += ["| " + " | ".join(row) + " |" for row in (*map(_row, record.sources), _total(record))]
    drops = [line for line in map(_drops, record.sources) if line]
    if drops:
        lines += ["", "drops by reason:", *drops]
    content = [line for line in map(_content, record.sources) if line]
    if content:
        lines += ["", f"grid quotes and values ({versions.resolver}):", *content]
    if record.merge is not None:
        lines += ["", merge_line(record.merge)]
    if record.citations is not None:
        found = record.citations
        lines.append(
            labelled("citations", f"{found.spans} spans {found.percent()} (before the write)")
        )
    return lines


def _row(source: SourceRun) -> tuple[str, ...]:
    status: str = source.status
    if source.failure is not None:
        status = f"failed {source.failure.code} ({source.failure.stage})"
    return (
        source.source_id,
        source.rendering or "-",
        status,
        str(len(source.parts)),
        str(source.facts),
        str(source.facts_kept),
        str(sum(source.facts_dropped.values())),
        str(sum(source.references_dropped.values())),
        str(sum(source.times_dropped.values())),
        str(source.tokens_counted),
        _n(source.prompt_tokens),
        _n(source.completion_tokens),
        "-" if source.seconds is None else f"{source.seconds:.1f}",
        str(len(source.call_ids)),
    )


def _total(record: RunRecord) -> tuple[str, ...]:
    sources = record.sources

    def total(name: str) -> str:
        values = [getattr(s, name) for s in sources]
        return "?" if any(v is None for v in values) else str(sum(values))

    seconds = sum(s.seconds or 0 for s in sources)
    return (
        "total",
        "",
        f"{sum(s.status == 'read' for s in sources)} of {len(sources)} read",
        str(sum(len(s.parts) for s in sources)),
        total("facts"),
        total("facts_kept"),
        str(sum(sum(s.facts_dropped.values()) for s in sources)),
        str(sum(sum(s.references_dropped.values()) for s in sources)),
        str(sum(sum(s.times_dropped.values()) for s in sources)),
        total("tokens_counted"),
        total("prompt_tokens"),
        total("completion_tokens"),
        f"{seconds:.1f}",
        str(sum(len(s.call_ids) for s in sources)),
    )


def _drops(source: SourceRun) -> str:
    parts = []
    for name, counts in (
        ("facts", source.facts_dropped),
        ("refs", source.references_dropped),
        ("times", source.times_dropped),
        ("times replaced", source.times_replaced),
        ("corrections refused", source.corrections_refused),
    ):
        if counts:
            parts.append(f"{name} " + ", ".join(f"{code} {n}" for code, n in counts.items()))
    return f"- {source.source_id}: " + "; ".join(parts) if parts else ""


def _content(source: SourceRun) -> str:
    """IN11's counts of one source: quotes on column lines located and not (by reason), the
    statements' numbers checked, units left unchecked, facts dropped for a missing number."""
    if not (source.quotes_located or source.quotes_unlocated or source.values_checked):
        return ""
    unlocated = ", ".join(f"{code} {n}" for code, n in source.quotes_unlocated.items())
    dropped = source.facts_dropped.get("value_not_in_evidence", 0)
    return (
        f"- {source.source_id}: quotes {source.quotes_located} located, "
        f"{sum(source.quotes_unlocated.values())} not ({unlocated or 'none'}); values "
        f"{source.values_checked} checked, {source.units_unchecked} units unchecked, "
        f"{dropped} facts dropped"
    )


def _n(value: int | None) -> str:
    return "?" if value is None else str(value)


def _yes(value: bool) -> str:
    return "yes" if value else "no"


# --- The command --------------------------------------------------------------------------------


def store_census(case_id: str) -> Mapping[str, int]:
    """The case's nodes in the graph store by label, through the app's own login."""
    # Imported here: the CLI module imports the whole command stack.
    from hugin.__main__ import open_case_store  # noqa: PLC0415

    with open_case_store() as store:
        return store.census(case_id)


def run_python(arguments: Sequence[str]) -> int:
    """``python ARGUMENTS`` with this interpreter, in this directory, its output passed
    through."""
    return subprocess.run([sys.executable, *arguments], check=False).returncode  # noqa: S603


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hugin.ingest.closing",
        description="the closing check of package 1.4: ingest, check-citations, the numbers",
    )
    parser.add_argument("case_dir", nargs="?", default=DEFAULT_CASE_DIR, help="the case")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        settings = startup()
    except (ValidationError, NetworkNotIsolatedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    try:
        case_id = load_case(Path(args.case_dir)).case_id
    except CaseLoadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILED
    try:
        return closing_check(
            args.case_dir, case_id, settings.ingest_runs_dir, store_census, run_python, sys.stdout
        )
    except (GraphConfigError, SecretFileExposedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except STORE_ERRORS as exc:
        print(f"error: the store: {store_error(exc)}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
