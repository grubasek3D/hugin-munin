"""Event matching (design note ``tech/candidates-v1.md`` §3; package 1.7, step A3).

An event of the typing's catalogue is reported by facts (a fact selector) or by grid
observations (an observation selector):

- **Facts.** The fact's kind is one of the selector's kinds, its status one of its statuses
  (a fact with no status counts as ``unknown``; ``not_done`` is never listed, so it never
  matches), and every stem group hits: one of the group's stems starts a word of the fact's
  statement after ``fold`` (NFC, lower case). No stems: any fact of the kinds and statuses.
- **Observations.** The parameter is the selector's, the value is not the blank mark „—”, and
  the value lies in the band (both bounds included; the cell read as one number) or the stem
  groups hit the value's words. A selector with neither matches any value.
- **The negation guard.** A stem hit with ``nie``, ``brak`` or ``bez`` up to three words before
  it, in the same clause of the sentence (a comma, semicolon, colon, dash or sentence-ending
  full stop ends one), does not count (``wording.NEGATION_WORDS``, ``wording.clause_words``).
  An item whose groups all hit, but one of them only behind a negation, is *refused by the
  guard*: counted, never matched.

``match_event`` returns an ``EventMatch``: ids only. It is the seam for stage 2 (§5.1): the
model's tags can confirm or replace a stem match by building another ``EventMatch`` (its
``unclear`` facts never satisfy a window), and ``guard=False`` gives the loose prefilter.

``occurrences`` turns a match into the event's occurrences. Facts linked ``same_event_as`` or
``contradicts`` (in either direction, transitively) are one occurrence: its time spans every
usable time of its members, so a contradiction gives a range (§3), and it is timed when one
member is. A linked fact with status ``not_done`` adds neither an id nor a time. Each matched
observation is an occurrence of its own, timed by its column. An occurrence's anchor is the
smallest matched fact id of its group, or the observation's id: ids from content, the same in
every rerun on one case model.

Nothing here keeps a statement, a value or a matched word: matches and occurrences hold ids
and times.
"""

import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Final, Literal

from hugin.case.model import CaseModel, Fact, Observation
from hugin.deviations.times import When, is_approximate, span_of, when_of
from hugin.deviations.typing_format import Event, FactSelector, ObservationSelector
from hugin.deviations.wording import clause_words, negated
from hugin.grid.cells import is_blank
from hugin.ingest.values import read_values

LINKS_ONE_EVENT: Final = frozenset({"same_event_as", "contradicts"})
NO_STATUS: Final = "unknown"
NEVER_MATCHES: Final = "not_done"
# A minus before a cell's number: the hyphen-minus and U+2212 MINUS SIGN.
_SIGNS: Final = frozenset({"-", chr(0x2212)})

type StemOutcome = Literal["match", "refused", "none"]


# --- Numbers in a cell or a statement -----------------------------------------------------------


def cell_number(value: str) -> Decimal | None:
    """The one number of a cell (``37,4``, ``6``, ``-200``), or ``None``: no number or more
    than one (``120/80``). A sign before it counts here, unlike in the value check of IN11."""
    found = read_values(value)
    if len(found) != 1:
        return None
    number = next(
        (r[0].value for r in found[0].readings if len(r) == 1 and r[0].kind == "number"), None
    )
    if not isinstance(number, Decimal):
        return None
    before = value[: found[0].start].strip()
    return -number if before in _SIGNS else number


def statement_numbers(statement: str) -> tuple[Decimal, ...]:
    """The plain numbers of a statement, in order: every reading of a number is a number, so a
    date (``15.03.2026``), a clock time and a short date (``15.03``) are left out. A minus sign
    right before a number, not after a word or a digit, keeps it negative ("-1"; "37-38" is
    two positive numbers)."""
    text = unicodedata.normalize("NFC", statement)
    found: list[Decimal] = []
    for value in read_values(text):
        readings = value.readings
        if readings and all(a.kind == "number" for r in readings for a in r):
            first = readings[0]
            if len(first) == 1 and isinstance(first[0].value, Decimal):
                found.append(-first[0].value if _signed(text, value.start) else first[0].value)
    return tuple(found)


def _signed(text: str, start: int) -> bool:
    sign = start - 1
    return sign >= 0 and text[sign] in _SIGNS and (sign == 0 or not text[sign - 1].isalnum())


# --- The case model, indexed once ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CaseIndex:
    """What the checks look up in one case model: items by id, the fact groups of
    ``LINKS_ONE_EVENT``, and the latest column time of each grid source."""

    model: CaseModel
    facts: Mapping[str, Fact]
    observations: Mapping[str, Observation]
    groups: Mapping[str, tuple[str, ...]]
    last_column: Mapping[str, When]

    @classmethod
    def of(cls, model: CaseModel) -> "CaseIndex":
        facts = {fact.fact_id: fact for fact in model.facts}
        observations = {o.observation_id: o for o in model.observations}
        last: dict[str, When] = {}
        for observation in model.observations:
            when = when_of(observation.time)
            source = observation.cell.source_id
            if when is not None and (source not in last or when.lo > last[source].lo):
                last[source] = when
        return cls(model, facts, observations, _groups(model.facts), last)


def _groups(facts: Sequence[Fact]) -> dict[str, tuple[str, ...]]:
    """Each fact id to the sorted ids of its group (union-find over the links)."""
    parent = {fact.fact_id: fact.fact_id for fact in facts}

    def root(fact_id: str) -> str:
        while parent[fact_id] != fact_id:
            parent[fact_id] = parent[parent[fact_id]]
            fact_id = parent[fact_id]
        return fact_id

    for fact in facts:
        for link in fact.links:
            if link.relation in LINKS_ONE_EVENT and link.fact_id in parent:
                parent[root(fact.fact_id)] = root(link.fact_id)
    members: dict[str, list[str]] = {}
    for fact_id in parent:
        members.setdefault(root(fact_id), []).append(fact_id)
    return {fid: tuple(sorted(members[root(fid)])) for fid in parent}


# --- Matching -------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EventMatch:
    """Which items report an event, by id. ``refused_*``: refused by the negation guard.
    ``unclear_fact_ids``: stage 2's "unclear" tags, context only (empty in stage 1)."""

    event_id: str
    fact_ids: tuple[str, ...] = ()
    observation_ids: tuple[str, ...] = ()
    refused_fact_ids: tuple[str, ...] = ()
    refused_observation_ids: tuple[str, ...] = ()
    unclear_fact_ids: tuple[str, ...] = ()


def stem_outcome(
    found: Sequence[tuple[str, int]], groups: Sequence[Sequence[str]], guard: bool
) -> StemOutcome:
    """Every group must hit; a group whose every hit is negated makes the item refused.
    ``found``: the words and their sentence clauses (``wording.clause_words``)."""
    refused = False
    for group in groups:
        hits = [at for at, (word, _) in enumerate(found) if any(word.startswith(s) for s in group)]
        if not hits:
            return "none"
        if guard and all(negated(found, at) for at in hits):
            refused = True
    return "refused" if refused else "match"


def _fact_outcome(fact: Fact, selector: FactSelector, guard: bool) -> StemOutcome:
    if fact.kind not in selector.kinds or (fact.status or NO_STATUS) not in selector.statuses:
        return "none"
    if fact.status == NEVER_MATCHES:  # the selector cannot list it; kept as a second lock
        return "none"
    return stem_outcome(clause_words(fact.statement), selector.stems, guard)


def _observation_outcome(
    observation: Observation, selector: ObservationSelector, guard: bool
) -> StemOutcome:
    if observation.parameter_id != selector.parameter_id or is_blank(observation.value):
        return "none"
    if selector.has_band:
        number = cell_number(observation.value)
        if number is None:
            return "none"
        low_ok = selector.min is None or number >= Decimal(str(selector.min))
        high_ok = selector.max is None or number <= Decimal(str(selector.max))
        return "match" if low_ok and high_ok else "none"
    return stem_outcome(clause_words(observation.value), selector.stems, guard)


def match_event(index: CaseIndex, event_id: str, event: Event, *, guard: bool = True) -> EventMatch:
    """The stem match of stage 1 over the whole case model; ``guard=False``: no negation guard
    (stage 2's loose prefilter, §5.1)."""
    matched: list[str] = []
    refused: list[str] = []
    if event.facts is not None:
        for fact in index.model.facts:
            outcome = _fact_outcome(fact, event.facts, guard)
            if outcome != "none":
                (matched if outcome == "match" else refused).append(fact.fact_id)
        return EventMatch(event_id, fact_ids=tuple(matched), refused_fact_ids=tuple(refused))
    assert event.observations is not None  # an event has exactly one selector (typing_format)
    for observation in index.model.observations:
        outcome = _observation_outcome(observation, event.observations, guard)
        if outcome != "none":
            (matched if outcome == "match" else refused).append(observation.observation_id)
    return EventMatch(
        event_id, observation_ids=tuple(matched), refused_observation_ids=tuple(refused)
    )


# --- Occurrences ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Occurrence:
    """One occurrence of an event: a group of facts, or one observation. ``when`` is ``None``
    when no member has a usable time; ``approximate`` says the only times were approximate."""

    event_id: str
    anchor_id: str
    fact_ids: tuple[str, ...]
    observation_ids: tuple[str, ...]
    when: When | None
    approximate: bool = False

    @property
    def ids(self) -> tuple[str, ...]:
        return (*self.fact_ids, *self.observation_ids)


@dataclass(frozen=True, slots=True)
class Occurrences:
    """An event's occurrences: ``timed`` in time order, ``untimed`` by anchor id, and the
    ``unclear`` fact ids (stage 2), which never satisfy a window."""

    event_id: str
    label: str
    timed: tuple[Occurrence, ...]
    untimed: tuple[Occurrence, ...]
    unclear_ids: tuple[str, ...] = ()

    @property
    def context_ids(self) -> tuple[str, ...]:
        """What an absence names as context: the untimed and the unclear matches."""
        return _unique([i for o in self.untimed for i in o.ids] + list(self.unclear_ids))


def occurrences(index: CaseIndex, match: EventMatch, label: str) -> Occurrences:
    """The occurrences of a match (see the module's docstring). A matched fact with status
    ``not_done`` (only a hand-built match can hold one) is left out."""
    matched = {f for f in match.fact_ids if index.facts[f].status != NEVER_MATCHES}
    found: list[Occurrence] = []
    seen: set[tuple[str, ...]] = set()
    for fact_id in sorted(matched):
        group = index.groups.get(fact_id, (fact_id,))
        if group in seen:
            continue
        seen.add(group)
        members = tuple(m for m in group if index.facts[m].status != NEVER_MATCHES)
        stamps = [index.facts[m].effective for m in members]
        when = span_of(w for w in map(when_of, stamps) if w is not None)
        found.append(
            Occurrence(
                event_id=match.event_id,
                anchor_id=fact_id,  # the smallest matched id of the group: ids are sorted
                fact_ids=members,
                observation_ids=(),
                when=when,
                approximate=when is None and any(map(is_approximate, stamps)),
            )
        )
    for observation_id in match.observation_ids:
        time = index.observations[observation_id].time
        found.append(
            Occurrence(
                event_id=match.event_id,
                anchor_id=observation_id,
                fact_ids=(),
                observation_ids=(observation_id,),
                when=when_of(time),
                approximate=is_approximate(time),
            )
        )
    timed = sorted((o for o in found if o.when is not None), key=_time_order)
    untimed = sorted((o for o in found if o.when is None), key=lambda o: o.anchor_id)
    return Occurrences(
        match.event_id, label, tuple(timed), tuple(untimed), tuple(match.unclear_fact_ids)
    )


def _time_order(occurrence: Occurrence) -> tuple[When, str]:
    assert occurrence.when is not None  # only timed occurrences are sorted by time
    return occurrence.when, occurrence.anchor_id


def _unique(ids: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(ids))
