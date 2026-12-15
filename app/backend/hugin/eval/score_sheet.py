"""Score sheet v1 (plan 1.8): the command, its files and the printed sheet.

    python -m hugin score-sheet CASE_ID [--run RUN_ID] [--split holdout]

It reads the case store, so it runs where ingest does, in the app's jail:
``deploy/devbox/hugin-jail python -m hugin score-sheet case-01``. It calls no model.

**Inputs.** The case (``load_case``: its sources' text, to compare numbers), its answer key
(``hugin.eval.key``), the record of the ingest run (``--run``, or the latest run that stored
the case: ``find_record``, as ``check-citations`` takes it), and the case model that run
stored (``CaseStore.read``). Refused before any score, exit 1: a source whose text changed
since the run (its offsets no longer count on today's text), a stored case whose facts are not
the ones the record names (another run stored it), a key citation outside its source.

**Split** (D152, 2026-11-15): case 1 tunes; cases 2, 3 and 6 are the holdout, scored only at a
decision point with ``--split holdout``. Without the flag a holdout case is refused (exit 2)
before anything is read, and the flag on any other case is refused too. Every scored look
writes its run directory, the split in its manifest, so the looks at the holdout are on disk.
The golden-set manifest (eval pipeline step E1, not built) is to hold the split later.

**Files**, as the retrieval sheet's (``hugin.retrieval.sheet_report``), under
``<Settings.score_runs_dir>/<run_id>/`` (``var/score/``; directory ``0700``, files ``0600``):

- ``results.jsonl``: one row per item: each key fact, each extracted fact, each planted
  deviation, each candidate deviation, by id, with what it matched and how;
- ``summary.json``: every count (``build_summary``); a rate is ``{"hits", "total"}``;
- ``manifest.json``: what made the numbers: the case and its key's hash, the ingest run (its
  record, model, versions), the rules, the code version.

No quote, statement or other case text in any of them, or on the console: ids, kinds, codes,
counts and times. ``render`` prints the sheet as markdown from the files.

**Exit:** 0 the sheet is written and is a score, however weak; 1 inputs refused, or the sheet
is written but is no score (the case model holds no fact: an empty extraction scores 0 and is
never a pass); 2 configuration or usage.
"""

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, TextIO

from pydantic import ValidationError

from hugin.case import CaseInput, CaseLoadError, CaseModel, load_case
from hugin.case.values import ID_PATTERN
from hugin.core.config import REPO_ROOT, Settings
from hugin.core.private_dirs import make_private_dirs
from hugin.core.secrets import SecretFileExposedError
from hugin.eval.key import CaseKey, KeyReadError, key_path, read_key
from hugin.eval.score import (
    DeviationScore,
    FactScore,
    score_deviations,
    score_facts,
)
from hugin.graph import CaseNotFoundError, CaseStore, GraphConfigError, GraphMappingError
from hugin.ingest.record import (
    RUN_ID_PATTERN,
    CallMade,
    RecordError,
    RunRecord,
    SourceRun,
    find_record,
    new_run_id,
)
from hugin.ingest.run import STORE_ERRORS, labelled, store_error

type Json = dict[str, Any]
type Split = Literal["tuning", "holdout"]

FORMAT: Final = "score-sheet-v1"
COMMAND: Final = "python -m hugin score-sheet"
RESULTS_NAME: Final = "results.jsonl"
SUMMARY_NAME: Final = "summary.json"
MANIFEST_NAME: Final = "manifest.json"
EXIT_FAILED: Final = 1
EXIT_CONFIG: Final = 2

# D152 (2026-11-15). A case not named here is in no split and is scored without the flag.
SPLITS: Final[Mapping[str, Split]] = {
    "case-01": "tuning",
    "case-02": "holdout",
    "case-03": "holdout",
    "case-06": "holdout",
}
# Design note eval-pipeline-v1 section 5.1 (D154): under ten items a rate is printed as counts only.
PERCENT_FROM: Final = 10

FACT_RULE: Final = (
    "an extracted fact matches a key fact when both have the same kind (for patient_attribute"
    " also the same attribute, for diagnosis the same role) and a citation of each lies in the"
    " same source, the two overlapping by at least half of the shorter span (the retrieval"
    " sheet's hit rule, 2026-10-27); a key fact is found when at least one extracted fact"
    " matches it, and one extracted fact may find several"
)
VALUE_RULE: Final = (
    "every number of a matched fact's statement (dates, clock times, numbers with their units,"
    " read as ingest's value check reads them) stands in the key's statement of a fact it"
    " matches or in the source text the key cites for it"
)
NEUTRAL_RULE: Final = (
    "key facts marked scoring: acceptable_extra are outside the total; an extracted fact that"
    " matches only such facts is neutral"
)
UNMATCHED_RULE: Final = (
    "an extracted fact that matches no key fact is unmatched and listed for review; it may be"
    " a true fact the key lacks, so it is not called invented (D154, point 17)"
)
DEVIATION_RULE: Final = (
    "a candidate hits a planted deviation when its clause is the deviation's clause_id"
    " (lenient: or one of also_acceptable) and its evidence shares a place with the"
    " deviation's citations; a candidate that hits none is neutral on a clause of"
    " acceptable_extra or of a defect's clause_ref, less every also_acceptable clause"
    " (P53 b), and invented otherwise"
)
TPS_RULE: Final = (
    "completion tokens of the chat calls (the server's count, every attempt) over the wall"
    " time of those calls, prompt processing included"
)
SPLIT_RULE: Final = (
    "D152: case 1 tunes; cases 2, 3 and 6 are the holdout, scored only at a decision point"
    " with --split holdout, every look recorded"
)
NO_CANDIDATES: Final = (
    "the case model holds no candidate deviation: ingest-v1 proposes none (package 1.7 is not"
    " built), so no deviation can be found and none can be invented"
)

PROBLEMS: Final[Mapping[str, str]] = {
    "no_facts": "the case model holds no fact: an empty extraction scores 0, never a pass",
    "no_key_facts": "the key expects no fact: there is nothing to score against",
}


class StopError(Exception):
    """The sheet stops before a score: the message (ids, paths, our own words; never case
    text) and the exit code."""

    def __init__(self, message: str, code: int = EXIT_FAILED) -> None:
        super().__init__(message)
        self.code = code


# --- The command ---------------------------------------------------------------------------------


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """``score-sheet CASE_ID`` on the top-level ``commands``."""
    sheet = commands.add_parser(
        "score-sheet",
        help="what a stored case model found of its answer key (score sheet v1, plan 1.8)",
    )
    sheet.add_argument(
        "case_id", metavar="CASE_ID", type=_case_id, help="a case under HUGIN_CASES_DIR"
    )
    sheet.add_argument(
        "--run",
        type=_run_id,
        help="the ingest run's id (default: the latest run that stored the case)",
    )
    sheet.add_argument(
        "--split",
        choices=["holdout"],
        help="score a holdout case (D152): only at a decision point; the look is recorded",
    )


def _case_id(value: str) -> str:
    if not re.fullmatch(ID_PATTERN, value):
        raise argparse.ArgumentTypeError("not a case id")
    return value


def _run_id(value: str) -> str:
    if not re.fullmatch(RUN_ID_PATTERN, value):
        raise argparse.ArgumentTypeError("not a run id")
    return value


def split_refusal(case_id: str, asked: str | None) -> str | None:
    """Why ``case_id`` may not be scored with ``--split asked`` (D152); None when it may."""
    split = SPLITS.get(case_id)
    if split == "holdout" and asked != "holdout":
        return (
            f"{case_id} is in the holdout (D152): it is scored only at a decision point, with"
            " --split holdout, and every look is recorded"
        )
    if asked == "holdout" and split != "holdout":
        holdout = ", ".join(c for c, s in SPLITS.items() if s == "holdout")
        return f"{case_id} is not in the holdout (D152: {holdout})"
    return None


def run_command(args: argparse.Namespace, settings: Settings, out: TextIO, err: TextIO) -> int:
    """``score-sheet`` (module docstring)."""
    case_id: str = args.case_id
    refused = split_refusal(case_id, args.split)
    if refused is not None:
        print(f"refused: {refused}", file=err)
        return EXIT_CONFIG
    try:
        inputs = read_inputs(settings, case_id, args.run)
        sheet = make_sheet(inputs, split=SPLITS.get(case_id), now=datetime.now(UTC))
        directory = settings.score_runs_dir / sheet.run_id
        write_run(directory, sheet)
    except StopError as exc:
        print(f"error: {exc}", file=err)
        return exc.code
    except OSError as exc:
        print(f"error: score sheet files: {exc.strerror or type(exc).__name__}", file=err)
        return EXIT_FAILED
    print(render(sheet.manifest, sheet.summary), file=out)
    print(labelled("run", sheet.run_id), file=out)
    print(labelled("files", str(directory)), file=out)
    problems = sheet.summary["problems"]
    if problems:
        for code in problems:
            print(f"error: case {case_id}: {PROBLEMS[code]}", file=err)
        return EXIT_FAILED
    return 0


@dataclass(frozen=True, slots=True)
class Inputs:
    case: CaseInput
    key: CaseKey
    key_path: Path
    record_path: Path
    record: RunRecord
    model: CaseModel


def read_inputs(settings: Settings, case_id: str, run_id: str | None) -> Inputs:
    """The case, its key, the run record and the stored case model, checked against each
    other; ``StopError`` when one cannot be had or they do not belong together."""
    with ExitStack() as stack:
        try:
            store = stack.enter_context(_open_store())
        except (GraphConfigError, SecretFileExposedError) as exc:
            raise StopError(str(exc), EXIT_CONFIG) from exc
        try:
            case = load_case(settings.cases_dir / case_id)
            key = read_key(settings.cases_dir, case_id)
            path, record = find_record(settings.ingest_runs_dir, case_id, run_id)
        except (CaseLoadError, KeyReadError, RecordError) as exc:
            raise StopError(str(exc)) from exc
        if not record.stored:
            raise StopError(f"run {record.run_id} did not store case {case_id}")
        model = _read_model(store, case_id)
    check_inputs(case, key, record, model)
    return Inputs(case, key, key_path(settings.cases_dir, case_id), path, record, model)


def _open_store() -> AbstractContextManager[CaseStore]:
    # Imported here, as hugin.ingest.closing does: the CLI module imports every command.
    from hugin.__main__ import open_case_store  # noqa: PLC0415

    return open_case_store()


def _read_model(store: CaseStore, case_id: str) -> CaseModel:
    try:
        return store.read(case_id)
    except CaseNotFoundError as exc:
        raise StopError(f"no case {case_id} in the store") from exc
    except STORE_ERRORS as exc:
        raise StopError(f"the store: {store_error(exc)}") from exc
    except (GraphMappingError, ValidationError) as exc:  # their messages may hold values
        raise StopError(f"the stored case does not read back ({type(exc).__name__})") from exc


def check_inputs(case: CaseInput, key: CaseKey, record: RunRecord, model: CaseModel) -> None:
    """The four inputs belong together: the stored case was read from today's source texts,
    its facts are the ones the record names, and every key citation lies in its source."""
    case_id = case.case_id
    today = {s.source_id: s.content_sha256 for s in case.sources}
    stored = {s.source_id: s.content_sha256 for s in model.sources}
    if model.case_id != case_id or record.case_id != case_id:
        raise StopError(f"the stored case or run record is not of case {case_id}")
    if stored != today:
        changed = sorted(i for i in today.keys() | stored.keys() if today.get(i) != stored.get(i))
        raise StopError(
            f"case {case_id}: the stored case was read from other texts than the sources have"
            f" now ({', '.join(changed)}); ingest it again"
        )
    if {f.fact_id for f in model.facts} != {p.fact_id for p in record.provenance}:
        raise StopError(
            f"the stored case {case_id} is not the one run {record.run_id} stored (the facts"
            " differ); name the run that stored it with --run"
        )
    texts = {s.source_id: case.content_of(s.source_id) for s in case.sources}
    items = [(f.id, f.citations) for f in key.facts] + [(d.id, d.citations) for d in key.deviations]
    for item_id, citations in items:
        for citation in citations:
            text = texts.get(citation.source_id)
            if text is None or citation.char_end > len(text):
                raise StopError(
                    f"the key of {case_id}: {item_id} cites outside {citation.source_id};"
                    f" run scripts/casebuild/run check_all {case_id}"
                )


# --- The sheet -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Sheet:
    run_id: str
    rows: list[Json]
    summary: Json
    manifest: Json


def make_sheet(inputs: Inputs, *, split: Split | None, now: datetime) -> Sheet:
    """Score the inputs and build the three files' content."""
    case, model = inputs.case, inputs.model
    texts = {s.source_id: case.content_of(s.source_id) for s in case.sources}
    facts = score_facts(inputs.key.facts, model.facts, texts)
    deviations = score_deviations(inputs.key, model)
    run_id = new_run_id(now)
    summary = build_summary(
        run_id=run_id,
        case=case,
        split=split,
        facts=facts,
        deviations=deviations,
        record=inputs.record,
        facts_stored=len(model.facts),
    )
    manifest = build_manifest(
        run_id=run_id, created_at=now, split=split, inputs=inputs, summary=summary
    )
    return Sheet(run_id, result_rows(run_id, facts, deviations), summary, manifest)


def problems_of(facts: FactScore, facts_stored: int) -> list[str]:
    """Why a sheet is no score (``PROBLEMS``); empty when it is one."""
    found = []
    if facts_stored == 0:
        found.append("no_facts")
    if not facts.expected:
        found.append("no_key_facts")
    return found


def rate(hits: int, total: int) -> Json:
    return {"hits": hits, "total": total}


# --- results.jsonl -------------------------------------------------------------------------------


def result_rows(run_id: str, facts: FactScore, deviations: DeviationScore) -> list[Json]:
    """One row per item, by id; no text."""
    rows: list[Json] = []
    for k in facts.key_facts:
        rows.append(
            {
                "run_id": run_id,
                "item": "key_fact",
                "id": k.key_id,
                "kind": k.kind,
                "neutral": k.neutral,
                "sources": list(k.sources),
                "found": k.found,
                "found_with_values": k.found_with_values,
                "matched_by": list(k.matched_by),
                "agreeing": list(k.agreeing),
                "other_kind": list(k.other_kind),
                "found_in": list(k.found_in),
            }
        )
    for f in facts.facts:
        rows.append(
            {
                "run_id": run_id,
                "item": "fact",
                "id": f.fact_id,
                "kind": f.kind,
                "sources": list(f.sources),
                "outcome": f.outcome,
                "matches": list(f.matches),
                "other_kind": list(f.other_kind),
                "values": f.values,
                "numbers": f.numbers,
                "numbers_missing": f.numbers_missing,
            }
        )
    for d in deviations.key_deviations:
        rows.append(
            {
                "run_id": run_id,
                "item": "key_deviation",
                "id": d.key_id,
                "clause_id": d.clause_id,
                "category": d.category,
                "found": d.found,
                "found_lenient": d.found_lenient,
                "hit_by": list(d.hit_by),
                "lenient_by": list(d.lenient_by),
            }
        )
    for c in deviations.candidates:
        rows.append(
            {
                "run_id": run_id,
                "item": "candidate",
                "id": c.deviation_id,
                "clause_id": c.clause_id,
                "outcome": c.outcome,
                "deviations": list(c.deviations),
            }
        )
    return rows


# --- summary.json --------------------------------------------------------------------------------


def build_summary(
    *,
    run_id: str,
    case: CaseInput,
    split: Split | None,
    facts: FactScore,
    deviations: DeviationScore,
    record: RunRecord,
    facts_stored: int,
) -> Json:
    """Every count of the sheet; see the module's docstring."""
    return {
        "run_id": run_id,
        "case_id": case.case_id,
        "split": split,
        "problems": problems_of(facts, facts_stored),
        "facts": _facts(facts, case, record),
        "deviations": _deviations(deviations),
        "time": time_summary(record, {s.source_id: s.doc_type for s in case.sources}),
        "citations_before_write": (
            None
            if record.citations is None
            else {"spans": record.citations.spans, "failures": len(record.citations.failures)}
        ),
    }


def _facts(score: FactScore, case: CaseInput, record: RunRecord) -> Json:
    expected = score.expected
    neutral = [k for k in score.key_facts if k.neutral]
    outcomes = Counter(f.outcome for f in score.facts)
    dropped: Counter[str] = Counter()
    for source in record.sources:
        dropped.update(source.facts_dropped)
    missed_pairs = [
        [k.key_id, fact_id] for k in expected if not k.found for fact_id in k.other_kind
    ]
    return {
        "expected": len(expected),
        "neutral_in_key": len(neutral),
        "found": rate(sum(k.found for k in expected), len(expected)),
        "found_with_values": rate(sum(k.found_with_values for k in expected), len(expected)),
        "same_place_any_kind": rate(sum(k.same_place for k in expected), len(expected)),
        "neutral_found": rate(sum(k.found for k in neutral), len(neutral)),
        "extracted": len(score.facts),
        "matched": outcomes["matched"],
        "neutral": outcomes["neutral"],
        "unmatched": outcomes["unmatched"],
        "values_differ": sum(f.values == "differ" for f in score.facts),
        "values_unchecked": sum(f.values == "unchecked" for f in score.facts),
        "missed_ids": [k.key_id for k in expected if not k.found],
        "unmatched_ids": [f.fact_id for f in score.facts if f.outcome == "unmatched"],
        "values_differ_ids": [f.fact_id for f in score.facts if f.values == "differ"],
        "values_unchecked_ids": [f.fact_id for f in score.facts if f.values == "unchecked"],
        "missed_same_place_other_kind": missed_pairs,
        "dropped_by_ingest": {
            "total": sum(dropped.values()),
            "by_reason": dict(sorted(dropped.items())),
        },
        "by_kind": _by_kind(score),
        "by_source": _by_source(score, case),
    }


def _by_kind(score: FactScore) -> list[Json]:
    kinds = sorted({k.kind for k in score.expected} | {f.kind for f in score.facts})
    entries = []
    for kind in kinds:
        keys = [k for k in score.expected if k.kind == kind]
        extracted = [f for f in score.facts if f.kind == kind]
        entries.append(
            {
                "kind": kind,
                "found": rate(sum(k.found for k in keys), len(keys)),
                "extracted": len(extracted),
                "unmatched": sum(f.outcome == "unmatched" for f in extracted),
            }
        )
    return entries


def _by_source(score: FactScore, case: CaseInput) -> list[Json]:
    """Per source: the expected key facts that cite it and how many of them a matching fact
    found there; the extracted facts that cite it and how many of them are unmatched."""
    entries = []
    for source in case.sources:
        sid = source.source_id
        keys = [k for k in score.expected if sid in k.sources]
        extracted = [f for f in score.facts if sid in f.sources]
        entries.append(
            {
                "source_id": sid,
                "doc_type": source.doc_type,
                "found": rate(sum(sid in k.found_in for k in keys), len(keys)),
                "extracted": len(extracted),
                "unmatched": sum(f.outcome == "unmatched" for f in extracted),
            }
        )
    return entries


def _deviations(score: DeviationScore) -> Json:
    planted = score.key_deviations
    outcomes = Counter(c.outcome for c in score.candidates)
    return {
        "planted": len(planted),
        "candidates": len(score.candidates),
        "found": rate(sum(d.found for d in planted), len(planted)),
        "found_lenient": rate(sum(d.found_lenient for d in planted), len(planted)),
        "hit": outcomes["hit"],
        "lenient": outcomes["lenient"],
        "neutral": outcomes["neutral"],
        "invented": outcomes["invented"],
        "missed_ids": [d.key_id for d in planted if not d.found],
        "invented_ids": [c.deviation_id for c in score.candidates if c.outcome == "invented"],
        "neutral_clauses": sorted(score.neutral_clauses),
    }


def chat_calls(source: SourceRun) -> list[CallMade]:
    """The chat calls of one document: each part's call and its correction call."""
    calls = [part.call for part in source.parts]
    return calls + [part.correction for part in source.parts if part.correction is not None]


def tokens_per_second(completion: int | None, chat_ms: int) -> float | None:
    if completion is None or chat_ms <= 0:
        return None
    return round(completion / (chat_ms / 1000), 2)


def _sum(values: Sequence[int | None]) -> int | None:
    if any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def time_summary(record: RunRecord, doc_types: Mapping[str, str]) -> Json:
    """Time per case and per document, tokens per second (plan 1.8), from the run record."""
    documents: list[Json] = []
    all_calls: list[CallMade] = []
    for source in record.sources:
        calls = chat_calls(source)
        all_calls += calls
        chat_ms = sum(call.latency_ms for call in calls)
        completion = _sum([call.completion_tokens for call in calls])
        documents.append(
            {
                "source_id": source.source_id,
                "doc_type": doc_types.get(source.source_id),
                "rendering": source.rendering,
                "status": source.status,
                "seconds": source.seconds,
                "calls": len(source.call_ids),
                "chat_calls": len(calls),
                "chat_ms": chat_ms,
                "prompt_tokens": _sum([call.prompt_tokens for call in calls]),
                "completion_tokens": completion,
                "tokens_per_second": tokens_per_second(completion, chat_ms),
                "facts_kept": source.facts_kept,
            }
        )
    merge = record.merge
    batches = merge.batches if merge is not None else ()
    merge_ms = sum(batch.latency_ms for batch in batches)
    merge_completion = _sum([batch.completion_tokens for batch in batches])
    chat_ms = sum(call.latency_ms for call in all_calls) + merge_ms
    completion = _sum([call.completion_tokens for call in all_calls] + [merge_completion])
    return {
        "run_seconds": round((record.ended - record.started).total_seconds(), 3),
        "documents_seconds": round(sum(s.seconds or 0 for s in record.sources), 3),
        "merge_seconds": None if merge is None else merge.seconds,
        "chat_calls": len(all_calls) + len(batches),
        "chat_seconds": round(chat_ms / 1000, 3),
        "completion_tokens": completion,
        "tokens_per_second": tokens_per_second(completion, chat_ms),
        "merge": {
            "calls": len(batches),
            "chat_ms": merge_ms,
            "completion_tokens": merge_completion,
            "tokens_per_second": tokens_per_second(merge_completion, merge_ms),
        },
        "documents": documents,
    }


# --- manifest.json -------------------------------------------------------------------------------


def build_manifest(
    *, run_id: str, created_at: datetime, split: Split | None, inputs: Inputs, summary: Json
) -> Json:
    """What made the numbers; see the module's docstring."""
    case, key, record, model = inputs.case, inputs.key, inputs.record, inputs.model
    return {
        "format": FORMAT,
        "run_id": run_id,
        "created_at": created_at.isoformat(),
        "command": COMMAND,
        "split": split,
        "split_rule": SPLIT_RULE,
        "case": {
            "case_id": case.case_id,
            "data_origin": case.data_origin,
            "sources": len(case.sources),
            "key": {
                "path": shown_path(inputs.key_path),
                "sha256": key.sha256,
                "key_format": key.key_format,
                "author": key.author,
            },
        },
        "ingest_run": {
            "run_id": record.run_id,
            "record": shown_path(inputs.record_path),
            "started": record.started.isoformat(),
            "ended": record.ended.isoformat(),
            "stored": record.stored,
            "model_id": record.model.model_id,
            "config_version": record.model.config_version,
            "versions": record.versions.model_dump(),
        },
        "case_model": {
            "facts": len(model.facts),
            "observations": len(model.observations),
            "candidates": len(model.deviations),
        },
        "status": "scored" if not summary["problems"] else "not_a_score",
        "rules": {
            "facts": FACT_RULE,
            "values": VALUE_RULE,
            "neutral": NEUTRAL_RULE,
            "unmatched": UNMATCHED_RULE,
            "deviations": DEVIATION_RULE,
            "tokens_per_second": TPS_RULE,
        },
        "code": code_version(),
    }


def shown_path(path: Path) -> str:
    """A path under the repository relative to it; another path by its name only (as the
    retrieval sheet shows paths)."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return path.name


def code_version(root: Path = REPO_ROOT) -> Json:
    """The commit checked out (from ``.git``, no ``git`` process; None when unreadable) and
    the SHA-256 of the ``hugin`` package's sources: the retrieval sheet's ``code_version``,
    which this module does not import (it would load the retrieval store and ``psycopg``)."""
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"git_commit": _git_commit(root / ".git"), "source_sha256": digest.hexdigest()}


def _git_commit(git: Path) -> str | None:
    try:
        head = (git / "HEAD").read_text(encoding="ascii").strip()
        if not head.startswith("ref: "):
            return head
        ref = head.removeprefix("ref: ")
        loose = git / ref
        if loose.is_file():
            return loose.read_text(encoding="ascii").strip()
        for line in (git / "packed-refs").read_text(encoding="ascii").splitlines():
            if line.endswith(f" {ref}"):
                return line.split(" ", 1)[0]
    except (OSError, UnicodeDecodeError):
        return None
    return None


# --- Files ---------------------------------------------------------------------------------------


def write_run(directory: Path, sheet: Sheet) -> None:
    """The run's three files in a new directory, owner only (``var/`` is sensitive storage);
    refuses a directory that exists."""
    make_private_dirs(directory.parent)
    directory.mkdir(mode=0o700)
    with _owner_only(directory / RESULTS_NAME) as handle:
        for row in sheet.rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    for name, data in ((SUMMARY_NAME, sheet.summary), (MANIFEST_NAME, sheet.manifest)):
        with _owner_only(directory / name) as handle:
            handle.write(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def _owner_only(path: Path) -> TextIO:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    return os.fdopen(fd, "w", encoding="utf-8")


# --- The printed sheet ---------------------------------------------------------------------------


def fmt_rate(value: Json) -> str:
    """``hits/total``, with a percentage from ``PERCENT_FROM`` items on (counts first)."""
    hits, total = value["hits"], value["total"]
    if total >= PERCENT_FROM:
        return f"{hits}/{total} ({100 * hits / total:.0f}%)"
    return f"{hits}/{total}"


def render(manifest: Json, summary: Json) -> str:
    """The sheet as markdown, from the run's files."""
    lines = _header(manifest, summary)
    lines += _fact_table(summary["facts"])
    lines += _kind_table(summary["facts"])
    lines += _document_table(summary)
    lines += _deviation_lines(summary["deviations"])
    lines += _id_lists(summary)
    return "\n".join(lines)


def _header(manifest: Json, summary: Json) -> list[str]:
    case = manifest["case"]
    run = manifest["ingest_run"]
    versions = run["versions"]
    origin = case["data_origin"]
    invented = " (an invented case, not a hospital's)" if origin == "synthetic" else ""
    split = manifest["split"]
    split_text = {
        "tuning": "tuning (D152)",
        "holdout": "**holdout**: a recorded look at the holdout (D152)",
        None: "none (not in D152's split)",
    }[split]
    expected = summary["facts"]["expected"]
    one = f" One key fact is {100 / expected:.1f} points." if expected else ""
    problems = summary["problems"]
    status = (
        "scored (weak numbers are printed as they are)"
        if not problems
        else "**NOT A SCORE**: " + "; ".join(PROBLEMS[code] for code in problems)
    )
    return [
        f"# Score sheet: {case['case_id']}, run {summary['run_id']}",
        "",
        f"- Case {case['case_id']}, data origin **{origin}**{invented}; split {split_text}.",
        f"- Ingest run {run['run_id']}: model {run['model_id']} (config"
        f" {run['config_version'][:12]}), {versions['prompt']} {versions['prompt_sha256'][:12]},"
        f" {versions['resolver']}, {versions['grid_render']}; stored"
        f" {'yes' if run['stored'] else 'no'}.",
        f"- Key {case['key']['sha256'][:12]}, written with the case by its author"
        f" ({case['key']['author']}): the case and its key come from one hand, so these numbers"
        " are an upper bound.",
        f"- Facts: {FACT_RULE}.",
        f"- Values: {VALUE_RULE}.",
        f"- Neutral: {NEUTRAL_RULE}. Unmatched: {UNMATCHED_RULE}.",
        f"- Counts first: a percentage only from {PERCENT_FROM} items on.{one}",
        f"- Status: {status}.",
        "",
    ]


def _fact_table(facts: Json) -> list[str]:
    dropped = facts["dropped_by_ingest"]
    reasons = ", ".join(f"{code} {n}" for code, n in dropped["by_reason"].items() if n)
    neutral = facts["neutral_found"]
    rows = [
        ("key facts found (kind and place)", fmt_rate(facts["found"])),
        ("found with agreeing values", fmt_rate(facts["found_with_values"])),
        ("found on place alone, any kind", fmt_rate(facts["same_place_any_kind"])),
        ("neutral key facts found (outside the total)", f"{neutral['hits']} of {neutral['total']}"),
        ("extracted facts (stored)", str(facts["extracted"])),
        ("matched", str(facts["matched"])),
        ("neutral", str(facts["neutral"])),
        ("unmatched (to review; not called invented)", str(facts["unmatched"])),
        ("matched, with a number not in the key's evidence", str(facts["values_differ"])),
        (
            "matched, values not checked (the reader raised; not agreeing)",
            str(facts["values_unchecked"]),
        ),
        (
            "dropped by ingest before the store",
            f"{dropped['total']}" + (f" ({reasons})" if reasons else ""),
        ),
    ]
    lines = ["## Facts", "", "| measure | count |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in rows]
    return [*lines, ""]


def _kind_table(facts: Json) -> list[str]:
    lines = [
        "## Facts by kind",
        "",
        "| kind | key facts found | extracted | unmatched |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {e['kind']} | {fmt_rate(e['found'])} | {e['extracted']} | {e['unmatched']} |"
        for e in facts["by_kind"]
    ]
    return [*lines, ""]


def _n(value: object) -> str:
    return "?" if value is None else str(value)


def _seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _document_table(summary: Json) -> list[str]:
    time = summary["time"]
    by_source = {e["source_id"]: e for e in summary["facts"]["by_source"]}
    lines = [
        "## By document: facts, time, tokens per second",
        "",
        f"Tokens per second: {TPS_RULE}.",
        "",
        "| source | doc type | status | key facts found here | extracted | unmatched | seconds"
        " | chat calls | completion tokens | tokens/s |",
        "|" + "---|" * 10,
    ]
    for doc in time["documents"]:
        facts = by_source.get(doc["source_id"])
        found = fmt_rate(facts["found"]) if facts else "-"
        lines.append(
            f"| {doc['source_id']} | {doc['doc_type'] or '-'} | {doc['status']} | {found} |"
            f" {facts['extracted'] if facts else '-'} | {facts['unmatched'] if facts else '-'} |"
            f" {_seconds(doc['seconds'])} | {doc['chat_calls']} | {_n(doc['completion_tokens'])}"
            f" | {_n(doc['tokens_per_second'])} |"
        )
    merge = time["merge"]
    lines.append(
        f"| merge | - | - | - | - | - | {_seconds(time['merge_seconds'])} | {merge['calls']} |"
        f" {_n(merge['completion_tokens'])} | {_n(merge['tokens_per_second'])} |"
    )
    lines += [
        "",
        f"Case: {_seconds(time['run_seconds'])} s from the run's start to its end, documents"
        f" {_seconds(time['documents_seconds'])} s; {time['chat_calls']} chat calls in"
        f" {_seconds(time['chat_seconds'])} s, {_n(time['completion_tokens'])} completion tokens,"
        f" {_n(time['tokens_per_second'])} tokens per second.",
    ]
    cited = summary["citations_before_write"]
    if cited is not None:
        lines.append(
            f"Citations checked before the write: {cited['spans']} spans,"
            f" {cited['failures']} failures (check-citations rechecks the stored case)."
        )
    return [*lines, ""]


def _deviation_lines(deviations: Json) -> list[str]:
    lines = ["## Deviations", ""]
    planted = deviations["planted"]
    if not deviations["candidates"]:
        lines += [
            f"Planted {planted}; found {fmt_rate(deviations['found'])}. {NO_CANDIDATES[0].upper()}"
            f"{NO_CANDIDATES[1:]}.",
            "",
        ]
        return lines
    lines += [
        f"Rule: {DEVIATION_RULE}.",
        "",
        "| measure | count |",
        "|---|---|",
        f"| planted deviations found | {fmt_rate(deviations['found'])} |",
        f"| found, lenient gold (also_acceptable) | {fmt_rate(deviations['found_lenient'])} |",
        f"| candidates | {deviations['candidates']} |",
        f"| hit / lenient / neutral / invented | {deviations['hit']} / {deviations['lenient']}"
        f" / {deviations['neutral']} / {deviations['invented']} |",
        "",
    ]
    return lines


def _ids(values: Sequence[str]) -> str:
    return ", ".join(values) if values else "none"


def _id_lists(summary: Json) -> list[str]:
    facts = summary["facts"]
    deviations = summary["deviations"]
    pairs = facts["missed_same_place_other_kind"]
    return [
        "## Items by id",
        "",
        f"- Key facts missed: {_ids(facts['missed_ids'])}.",
        f"- Missed key facts a fact of another kind shares a place with: "
        f"{_ids([f'{key} ({fact})' for key, fact in pairs])}.",
        f"- Unmatched extracted facts (to review): {_ids(facts['unmatched_ids'])}.",
        f"- Matched facts with a number not in the key's evidence: "
        f"{_ids(facts['values_differ_ids'])}.",
        f"- Matched facts whose values could not be checked (not agreeing): "
        f"{_ids(facts['values_unchecked_ids'])}.",
        f"- Planted deviations missed: {_ids(deviations['missed_ids'])}.",
        f"- Invented candidates: {_ids(deviations['invented_ids'])}.",
        "",
    ]
