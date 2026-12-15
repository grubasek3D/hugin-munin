"""What a run of the stage-1 checks reports, for the run record of step A5 (design note
``tech/candidates-v1.md`` §7; package 1.7, step A3).

Ids, codes, counts and minutes only: never a statement, a label, a quote, a value or a matched
word (§7: the record "never holds a statement, a sentence, a quote or a matched word"), so the
whole report may be written to the record and named in a log line. ``ChecksReport.to_record``
gives it as plain JSON types.

- Per clause: its kind and state (``checked``; ``untyped`` with the loader's reason;
  ``not_read``: a ``needs_reading`` clause, read only in stage 2; ``not_checkable``;
  ``label_refused``: the typing's words for it failed ``statements.entry_wording``, with each
  place and code), the check's counts (``checks.CountKey``), for a grid clause the findings
  and departures per grid document (``by_source``), and the candidates it gave.
- Per event: the items matched, the items the negation guard refused, stage 2's unclear items,
  the occurrences, and the anchors of the untimed ones (those untimed because approximate
  also apart).
- Per candidate: its id, clause, kind, the form and minutes of each item, its evidence ids,
  which of them are context, and for a grid candidate the grid documents of its items.
- Per grid source: whether its gaps were withheld and how many order-sheet parts were.
- At run level: the label screen's setting (``role_words_are_person_words``), and the
  candidates set aside before the gate because their id or pair was taken (``dropped``).
"""

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

type ClauseState = Literal["checked", "untyped", "not_read", "not_checkable", "label_refused"]


@dataclass(frozen=True, slots=True)
class ClauseReport:
    clause_id: str
    kind: str | None
    state: ClauseState
    reason: str | None = None
    refused: tuple[tuple[str, str], ...] = ()
    counts: Mapping[str, int] = field(default_factory=dict)
    by_source: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    candidate_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EventReport:
    event_id: str
    matched_fact_ids: tuple[str, ...] = ()
    matched_observation_ids: tuple[str, ...] = ()
    refused_fact_ids: tuple[str, ...] = ()
    refused_observation_ids: tuple[str, ...] = ()
    unclear_fact_ids: tuple[str, ...] = ()
    occurrences: int = 0
    timed: int = 0
    untimed_ids: tuple[str, ...] = ()
    approximate_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CandidateReport:
    deviation_id: str
    clause_id: str
    kind: str
    forms: tuple[str, ...]
    minutes: tuple[tuple[int, int] | None, ...]
    fact_ids: tuple[str, ...]
    observation_ids: tuple[str, ...]
    context_ids: tuple[str, ...]
    source_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DroppedCandidate:
    """A candidate set aside before the gate: its id (``repeated_id``) or its clause and
    evidence (``repeated_pair``) were taken already, by the case model's own candidates or an
    earlier one of this run."""

    deviation_id: str
    clause_id: str
    code: Literal["repeated_id", "repeated_pair"]


@dataclass(frozen=True, slots=True)
class GridSourceReport:
    source_id: str
    convention: str | None
    gaps_withheld: bool
    parts_withheld: int


@dataclass(frozen=True, slots=True)
class ChecksReport:
    component: str
    run_id: str
    typing_sha256: str
    clauses: tuple[ClauseReport, ...]
    events: tuple[EventReport, ...]
    candidates: tuple[CandidateReport, ...]
    grid_sources: tuple[GridSourceReport, ...]
    # The label screen's setting of the run (``statements.label_problems``).
    role_words_are_person_words: bool = False
    # Candidates set aside before the gate (``DroppedCandidate``), never in ``candidates``.
    dropped: tuple[DroppedCandidate, ...] = ()

    def to_record(self) -> dict[str, object]:
        """The report as JSON types (lists, dicts, strings, numbers, booleans, null)."""
        return _plain(dataclasses.asdict(self))  # type: ignore[return-value]

    def clause(self, clause_id: str) -> ClauseReport:
        return next(c for c in self.clauses if c.clause_id == clause_id)

    def event(self, event_id: str) -> EventReport:
        return next(e for e in self.events if e.event_id == event_id)


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_plain(item) for item in value]
    return value
