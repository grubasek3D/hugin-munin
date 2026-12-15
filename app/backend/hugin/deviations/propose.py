"""Stage 1 of package 1.7: the code checks over one case model, proposed through the gate
(design note ``tech/candidates-v1.md`` §3, §4, §6, §10; step A3).

``propose_candidates`` takes a case model, the loaded typing, the procedures and the grid
parser's results, and returns the case model with the tool's candidates added through
``hugin.case.candidates`` (``propose_candidate``, then ``add_candidates``: the gate, the
only path), the candidates themselves, and a ``ChecksReport`` for the run record. It makes
no model call, opens no store, writes no file, re-parses no source and logs nothing.

For each clause of the corpus, in corpus order: an untyped clause, a ``needs_reading`` clause
(stage 2 reads it) and a ``not_checkable`` clause are reported and skipped; a clause whose
typing words fail ``statements.entry_wording`` is ``label_refused``; any other is checked by
its kind (``checks``, ``grid_adapters``). Its departures merge into episodes
(``checks.episodes``), and each episode is one candidate:

- id ``d.<clause>.<anchor id>`` from content, the episode's first anchor, so a rerun on the
  same case model gives the same ids (an id over ``ID_PATTERN``'s 64 characters ends in
  ``h`` and 16 hex digits of the anchor's SHA-256 instead);
- evidence: the ids of every item, context included, and the grid findings' spans as its
  citations;
- statement: the template of ``statements``; provenance ``ByTool(component="candidates-v1",
  run_id=...)``, with no model id or prompt version (stage 1 has no model step).

Seams. Step A4 appends the returned model's new candidates to the store; step A5 loads the
case, the typing and the procedures, re-parses the grid sources (refusing drift), picks the
run id and the case's zone, writes ``report.to_record()`` into the run record and logs its
lines. Stage 2 passes ``matches``: its tagged ``EventMatch`` per event replaces the stem match
of that event (``events.match_event`` with ``guard=False`` is the loose prefilter it starts
from); a reading step adds candidates of ``needs_reading`` clauses through the same gate.

Errors: ``ChecksInputError`` for inputs that do not belong together (codes and ids only). No
input makes the gate refuse (``CandidateRefusedError``): episodes resting on the same evidence
are merged (``same_evidence_merged``), a candidate whose id or pair is taken already (by the
case model's own candidates) is dropped and counted in the report (``dropped``), every grid
span is checked against the case model's sources, and evidence comes only from the case model.
A refusal would be a bug.
"""

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from typing import Final, Literal

from hugin.case.candidates import Pair, add_candidates, candidate_pair, propose_candidate
from hugin.case.model import CandidateDeviation, CaseModel
from hugin.case.values import ID_PATTERN, ByTool, TextSpan, iter_models
from hugin.deviations.checks import (
    ClauseResult,
    Evidence,
    GridItem,
    Item,
    check_frequency,
    check_interval,
    check_order,
    check_presence,
    check_threshold,
    episodes,
    item_minutes,
)
from hugin.deviations.events import CaseIndex, EventMatch, Occurrences, match_event, occurrences
from hugin.deviations.grid_adapters import check_grid, named_observation_ids
from hugin.deviations.report import (
    CandidateReport,
    ChecksReport,
    ClauseReport,
    ClauseState,
    DroppedCandidate,
    EventReport,
    GridSourceReport,
)
from hugin.deviations.statements import entry_wording, statement
from hugin.deviations.typing_format import (
    ClauseEntry,
    FrequencyEntry,
    GridEntry,
    IntervalEntry,
    NeedsReadingEntry,
    NotCheckableEntry,
    OrderEntry,
    PresenceEntry,
    ThresholdEntry,
)
from hugin.deviations.typing_loader import ClauseTyping, clause_text_sha256
from hugin.deviations.wording import wording_problems
from hugin.grid.result import GridResult
from hugin.retrieval.procedures import Procedure

COMPONENT: Final = "candidates-v1"
_ID: Final = re.compile(ID_PATTERN)
_HASHED_ANCHOR: Final = 16

type InputCode = Literal["typing_mismatch", "grid_drift", "unknown_match"]


class ChecksInputError(ValueError):
    """Inputs that do not belong together: a typing checked against other procedures
    (``typing_mismatch``), a grid result whose source or observations the case model does
    not hold (``grid_drift``), a match naming an item or an event it does not hold
    (``unknown_match``). ``item`` is an id, so the message holds no case text."""

    def __init__(self, code: InputCode, item: str | None = None) -> None:
        super().__init__(code, item)
        self.code: InputCode = code
        self.item = item

    def __str__(self) -> str:
        return f"{COMPONENT}: {self.code}" + ("" if self.item is None else f" ({self.item})")


class StatementError(ValueError):
    """A statement failed the final screen: a bug, since every part was screened."""

    def __init__(self, deviation_id: str, codes: Sequence[str]) -> None:
        super().__init__(deviation_id, tuple(codes))
        self.deviation_id, self.codes = deviation_id, tuple(codes)

    def __str__(self) -> str:
        return f"statement of {self.deviation_id}: {', '.join(self.codes)}"


@dataclass(frozen=True, slots=True)
class Proposal:
    """The case model with the candidates added through the gate, the candidates, the
    report."""

    model: CaseModel
    candidates: tuple[CandidateDeviation, ...]
    report: ChecksReport


def deviation_id(clause_id: str, anchor_id: str) -> str:
    """``d.<clause>.<anchor>``, or, when that is no id, ``dh.<clause>.<16 hex digits of the
    anchor's SHA-256>``: a plain id starts with ``d.``, so the two forms never meet."""
    plain = f"d.{clause_id}.{anchor_id}"
    if _ID.fullmatch(plain):
        return plain
    digest = hashlib.sha256(anchor_id.encode("utf-8")).hexdigest()[:_HASHED_ANCHOR]
    return f"dh.{clause_id}.{digest}"


# --- Inputs -------------------------------------------------------------------------------------


def _check_corpus(typing: ClauseTyping, procedures: Sequence[Procedure]) -> None:
    clauses = {c.id: c for p in procedures for c in p.clauses}
    if tuple(clauses) != typing.clause_ids:
        raise ChecksInputError("typing_mismatch")
    for clause_id, entry in typing.entries.items():
        if entry.text_sha256 != clause_text_sha256(clauses[clause_id]):
            raise ChecksInputError("typing_mismatch", clause_id)


def _check_grids(results: Sequence[GridResult], index: CaseIndex) -> None:
    """Every result's source and named observations are the case model's, and every span it
    holds was computed on the text the case model cites (so the gate cannot refuse a grid
    candidate's citations as ``unknown_source``)."""
    hashes = {source.source_id: source.content_sha256 for source in index.model.sources}
    for result in results:
        spans = [m for m in iter_models(result) if isinstance(m, TextSpan)]
        if (
            result.source_id not in hashes
            or not named_observation_ids(result) <= set(index.observations)
            or any(
                span.source_id not in hashes
                or span.content_sha256 not in (None, hashes[span.source_id])
                for span in spans
            )
        ):
            raise ChecksInputError("grid_drift", result.source_id)


def _matches(
    index: CaseIndex, typing: ClauseTyping, given: Mapping[str, EventMatch]
) -> dict[str, EventMatch]:
    found: dict[str, EventMatch] = {}
    for event_id, event in typing.events.items():
        match = given.get(event_id)
        if match is None:
            match = match_event(index, event_id, event)
        elif not (
            match.event_id == event_id
            and {*match.fact_ids, *match.unclear_fact_ids, *match.refused_fact_ids}
            <= set(index.facts)
            and {*match.observation_ids, *match.refused_observation_ids} <= set(index.observations)
        ):
            raise ChecksInputError("unknown_match", event_id)
        found[event_id] = match
    if not set(given) <= set(typing.events):
        raise ChecksInputError("unknown_match")
    return found


# --- Checks -------------------------------------------------------------------------------------


def check_clause(
    clause_id: str,
    entry: ClauseEntry,
    found: Mapping[str, Occurrences],
    index: CaseIndex,
    grid_results: Sequence[GridResult],
) -> ClauseResult | None:
    """The check of ``entry``'s kind, or ``None`` for a kind stage 1 does not check."""
    result: ClauseResult | None = None
    match entry:
        case IntervalEntry():
            result = check_interval(clause_id, entry, found)
        case OrderEntry():
            result = check_order(clause_id, entry, found)
        case PresenceEntry():
            result = check_presence(clause_id, entry, found)
        case ThresholdEntry():
            result = check_threshold(clause_id, entry, found, index)
        case FrequencyEntry():
            result = check_frequency(clause_id, entry, index)
        case GridEntry():
            result = check_grid(clause_id, entry, grid_results, index)
        case NeedsReadingEntry() | NotCheckableEntry():
            pass  # stage 2 reads a needs_reading clause; a not_checkable one is never checked
    return result


def _candidate(
    clause_id: str,
    entry: ClauseEntry,
    episode: Sequence[Item],
    provenance: ByTool,
    zone: tzinfo,
) -> tuple[CandidateDeviation, CandidateReport]:
    evidence = sum((item.evidence for item in episode), Evidence())
    did = deviation_id(clause_id, episode[0].anchor_id)
    text = statement(clause_id, entry, episode, zone)
    # The §5.4 stems over the whole statement: the conditions it quotes are the clause's words.
    problems = wording_problems(text, person=False, extended=False)
    if problems:
        raise StatementError(did, problems)
    candidate = propose_candidate(
        deviation_id=did,
        clause_id=clause_id,
        statement=text,
        produced_by=provenance,
        fact_ids=evidence.fact_ids,
        observation_ids=evidence.observation_ids,
        citations=evidence.citations,
    )
    minutes = [item_minutes(item) for item in episode]
    report = CandidateReport(
        deviation_id=did,
        clause_id=clause_id,
        kind=entry.kind,
        forms=tuple(item.form for item in episode),
        minutes=tuple(None if m is None else (m.low, m.high) for m in minutes),
        fact_ids=evidence.fact_ids,
        observation_ids=evidence.observation_ids,
        context_ids=evidence.context_ids,
        source_ids=tuple(dict.fromkeys(i.source_id for i in episode if isinstance(i, GridItem))),
    )
    return candidate, report


def same_evidence_merged(found: Sequence[Sequence[Item]]) -> list[tuple[Item, ...]]:
    """Episodes of one clause that rest on the same facts and observations are one proposal
    (the gate's pair): merged into one, every item kept, in time order. Several missed rounds
    between the same two columns, more than a horizon apart, are one candidate listing every
    due time (second rework, independent test)."""
    merged: dict[tuple[frozenset[str], frozenset[str]], list[Item]] = {}
    for episode in found:
        evidence = sum((item.evidence for item in episode), Evidence())
        key = (frozenset(evidence.fact_ids), frozenset(evidence.observation_ids))
        merged.setdefault(key, []).extend(episode)
    return [tuple(sorted(items, key=_time_order)) for items in merged.values()]


def _time_order(item: Item) -> tuple[int, datetime, str]:
    """Timed items by time, then untimed ones, each by anchor."""
    if item.at is None:
        return 1, datetime.min.replace(tzinfo=UTC), item.anchor_id
    return 0, item.at.lo, item.anchor_id


def _sifted(
    made: Sequence[tuple[CandidateDeviation, CandidateReport]],
    taken: set[str],
    pairs: set[Pair],
    dropped: list[DroppedCandidate],
) -> list[tuple[CandidateDeviation, CandidateReport]]:
    """The candidates the gate will take; one whose id or pair is taken already is dropped
    and counted, never passed on: the gate's refusal is all or nothing."""
    kept = []
    for candidate, report in made:
        pair = candidate_pair(candidate)
        code: Literal["repeated_id", "repeated_pair"] | None = None
        if candidate.deviation_id in taken:
            code = "repeated_id"
        elif pair in pairs:
            code = "repeated_pair"
        if code is not None:
            dropped.append(DroppedCandidate(candidate.deviation_id, candidate.clause_id, code))
            continue
        taken.add(candidate.deviation_id)
        pairs.add(pair)
        kept.append((candidate, report))
    return kept


def _event_report(match: EventMatch, found: Occurrences) -> EventReport:
    return EventReport(
        event_id=match.event_id,
        matched_fact_ids=match.fact_ids,
        matched_observation_ids=match.observation_ids,
        refused_fact_ids=match.refused_fact_ids,
        refused_observation_ids=match.refused_observation_ids,
        unclear_fact_ids=match.unclear_fact_ids,
        occurrences=len(found.timed) + len(found.untimed),
        timed=len(found.timed),
        untimed_ids=tuple(o.anchor_id for o in found.untimed),
        approximate_ids=tuple(o.anchor_id for o in found.untimed if o.approximate),
    )


def propose_candidates(
    model: CaseModel,
    typing: ClauseTyping,
    procedures: Sequence[Procedure],
    grid_results: Sequence[GridResult],
    *,
    run_id: str,
    zone: tzinfo,
    matches: Mapping[str, EventMatch] | None = None,
    role_words_are_person_words: bool = False,
) -> Proposal:
    """Run every typed clause's check and propose its episodes (see the module's docstring).
    ``zone`` is the case's clock, on which statements print times.
    ``role_words_are_person_words``: the label screen's switch (``statements.label_problems``);
    ``False`` for the first run, ``True`` applies D209 to event labels too."""
    _check_corpus(typing, procedures)
    index = CaseIndex.of(model)
    _check_grids(grid_results, index)
    matched = _matches(index, typing, matches or {})
    found = {
        event_id: occurrences(index, matched[event_id], event.label)
        for event_id, event in typing.events.items()
    }
    provenance = ByTool(component=COMPONENT, run_id=run_id)
    candidates: list[CandidateDeviation] = []
    clause_reports: list[ClauseReport] = []
    candidate_reports: list[CandidateReport] = []
    # What the gate would refuse, set aside before it: the case model's own candidates and
    # those made so far (ids and pairs). A refusal by the gate would end the whole run.
    taken = {d.deviation_id for d in model.deviations}
    pairs = {candidate_pair(d) for d in model.deviations}
    dropped: list[DroppedCandidate] = []
    for clause_id in typing.clause_ids:
        entry = typing.entries.get(clause_id)
        if entry is None:
            reason = typing.untyped[clause_id]
            clause_reports.append(ClauseReport(clause_id, None, "untyped", reason=reason))
            continue
        refused = entry_wording(
            entry, typing.events, role_words_are_person_words=role_words_are_person_words
        )
        if refused:
            clause_reports.append(
                ClauseReport(clause_id, entry.kind, "label_refused", refused=refused)
            )
            continue
        result = check_clause(clause_id, entry, found, index, grid_results)
        if result is None:
            state: ClauseState = (
                "not_read" if isinstance(entry, NeedsReadingEntry) else "not_checkable"
            )
            clause_reports.append(ClauseReport(clause_id, entry.kind, state))
            continue
        made = [
            _candidate(clause_id, entry, episode, provenance, zone)
            for episode in same_evidence_merged(episodes(result.items, result.horizon))
        ]
        made = _sifted(made, taken, pairs, dropped)
        candidates += [candidate for candidate, _ in made]
        candidate_reports += [report for _, report in made]
        clause_reports.append(
            ClauseReport(
                clause_id,
                entry.kind,
                "checked",
                counts=result.counts,
                by_source=result.by_source,
                candidate_ids=tuple(report.deviation_id for _, report in made),
            )
        )
    proposed = add_candidates(model, candidates, clauses=frozenset(typing.clause_ids))
    report = ChecksReport(
        component=COMPONENT,
        run_id=run_id,
        typing_sha256=typing.typing_sha256,
        clauses=tuple(clause_reports),
        events=tuple(_event_report(matched[e], found[e]) for e in typing.events),
        candidates=tuple(candidate_reports),
        grid_sources=tuple(
            GridSourceReport(r.source_id, r.convention, r.gaps_withheld, len(r.withheld))
            for r in grid_results
        ),
        role_words_are_person_words=role_words_are_person_words,
        dropped=tuple(dropped),
    )
    return Proposal(proposed, tuple(candidates), report)
