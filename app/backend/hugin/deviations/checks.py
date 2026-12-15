"""The code checks (design note ``tech/candidates-v1.md`` §4; package 1.7, step A3).

One function per clause kind; the grid kind is in ``grid_adapters``. Each takes the clause's
entry and the occurrences of its events (``events.occurrences``) and returns a
``ClauseResult``: the departures as structured items (anchor id, evidence ids, computed
minutes or ranges, context ids) and counts (``CountKey``), never text. Statements are made
later, from the items (``statements``).

Common rules (§4):

- Only timed occurrences count (``times.When``). An untimed match is context: it never
  satisfies a window and never opens one; the opening events it could have been are counted
  as ``untimed``.
- A range (a coarse precision, a contradiction) gives a range of minutes. A departure must
  hold at every reading; when only some readings depart, the anchor is ``not_decidable``.
- A horizon (``horizon_minutes``, default 360) bounds every look forward, and backward for an
  ``interval, before``.
- An occurrence never answers itself: where a check pairs two events, an occurrence that
  shares a fact or an observation with the one it is paired against lends its time to that
  one only. For the other end it counts as an untimed match: named as context, never
  decisive (a death fact that also says "rodzinę powiadomiono" does not show when the family
  was told; A3 rework).

The exact rule of each kind is in its function's docstring.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Final, Literal

from hugin.case.values import TextSpan
from hugin.case.vocabularies import vocabularies
from hugin.deviations.events import CaseIndex, Occurrence, Occurrences, cell_number
from hugin.deviations.events import statement_numbers as _statement_numbers
from hugin.deviations.times import Minutes, When, minutes_between, when_of
from hugin.deviations.typing_format import (
    DEFAULT_HORIZON_MINUTES,
    FrequencyEntry,
    IntervalEntry,
    OrderEntry,
    PresenceEntry,
    ThresholdEntry,
)

type CountKey = Literal[
    "departure",  # an item, before episodes merge
    "within",  # within the limit at every reading
    "not_decidable",  # some readings depart, some do not
    "untimed",  # an opening event with no usable time: it opens no window
    "no_from",  # interval: no `from` within the horizon of a trigger (after) or a `to` (before)
    "later_from",  # interval without a trigger: a timed `from` after the first, not judged
    "from_after",  # interval, before: no earlier `from`, only one after the `to`
    "no_first",  # order: no `first` matched at all, so the `then` is not judged
    "first_untimed",  # order: `first` matched, but none of its matches has a usable time
    "beyond_horizon",  # order: the first `first` comes after the horizon of a `then`
    "last_column",  # frequency: no later measurement and the chart ends within the limit
    "no_band",  # frequency: a value in no band
    "no_number",  # threshold: no number read
    "ambiguous_number",  # threshold: a statement with several numbers, none read
    "no_evidence",  # grid: a finding that names no observation
    "no_minutes",  # grid: a verbal order with no write-up time
    "with_reason",  # grid: "nie podano" with a reason
    "gaps_withheld",  # grid: a source whose gaps the parser withheld
    "parts_withheld",  # grid: an order-sheet table or row whose checks the parser withheld
    "filtered_out",  # grid: a finding of a document type the entry's document_types leaves out
]
COUNT_KEYS: Final = (
    "departure",
    "within",
    "not_decidable",
    "untimed",
    "no_from",
    "later_from",
    "from_after",
    "no_first",
    "first_untimed",
    "beyond_horizon",
    "last_column",
    "no_band",
    "no_number",
    "ambiguous_number",
    "no_evidence",
    "no_minutes",
    "with_reason",
    "gaps_withheld",
    "parts_withheld",
    "filtered_out",
)


# --- What a check returns -----------------------------------------------------------------------


def _unique(ids: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(ids))


@dataclass(frozen=True, slots=True)
class Evidence:
    """What a candidate rests on. ``context_ids`` are also in ``fact_ids`` or
    ``observation_ids``: the untimed or unclear matches an absence names. ``citations``: the
    candidate's own spans (grid findings, §6)."""

    fact_ids: tuple[str, ...] = ()
    observation_ids: tuple[str, ...] = ()
    context_ids: tuple[str, ...] = ()
    citations: tuple[TextSpan, ...] = ()

    def __add__(self, other: "Evidence") -> "Evidence":
        return Evidence(
            _unique((*self.fact_ids, *other.fact_ids)),
            _unique((*self.observation_ids, *other.observation_ids)),
            _unique((*self.context_ids, *other.context_ids)),
            tuple(dict.fromkeys((*self.citations, *other.citations))),
        )

    @property
    def ids(self) -> tuple[str, ...]:
        return (*self.fact_ids, *self.observation_ids)


def evidence_of(
    *found: Occurrence | None,
    context: Occurrences | None = None,
    shared: Sequence[Occurrence] = (),
) -> Evidence:
    """The ids of occurrences, and the context of an absence: ``context``'s untimed and
    unclear matches, and ``shared``, the matches that share an item with the other end."""
    items = [o for o in found if o is not None]
    facts = [i for o in (*items, *shared) for i in o.fact_ids]
    observations = [i for o in (*items, *shared) for i in o.observation_ids]
    context_ids: list[str] = [i for o in shared for i in o.ids]
    if context is not None:
        for untimed in context.untimed:
            facts += untimed.fact_ids
            observations += untimed.observation_ids
        facts += context.unclear_ids
        context_ids += context.context_ids
    return Evidence(_unique(facts), _unique(observations), _unique(context_ids))


@dataclass(frozen=True, slots=True)
class Point:
    """One side of a relation as a statement names it: the event's label and its time."""

    label: str
    when: When | None


@dataclass(frozen=True, slots=True)
class IntervalItem:
    """``end`` came ``minutes`` after ``start``, over ``limit`` at every reading."""

    anchor_id: str
    at: When | None
    evidence: Evidence
    start: Point
    end: Point
    minutes: Minutes
    limit: int
    form: Literal["interval"] = "interval"


@dataclass(frozen=True, slots=True)
class AbsenceItem:
    """No timed ``expected`` within ``window`` minutes of ``opened_by``; ``later`` is the first
    one after the window, within the horizon, if any."""

    anchor_id: str
    at: When | None
    evidence: Evidence
    expected: str
    opened_by: Point
    window: int
    later: Point | None = None
    later_minutes: Minutes | None = None
    untimed: int = 0
    form: Literal["absence"] = "absence"


@dataclass(frozen=True, slots=True)
class OrderItem:
    """``then`` certainly came before ``first``, the earliest timed ``first``."""

    anchor_id: str
    at: When | None
    evidence: Evidence
    then: Point
    first: Point
    minutes: Minutes
    untimed: int = 0  # the untimed `first` matches named as context
    form: Literal["order"] = "order"


@dataclass(frozen=True, slots=True)
class ThresholdItem:
    """The subject's number (``low`` to ``high`` over its readings) breaks the limit at every
    reading."""

    anchor_id: str
    at: When | None
    evidence: Evidence
    subject: Point
    low: Decimal
    high: Decimal
    at_least: Decimal | None
    at_most: Decimal | None
    untimed: int = 0  # the untimed subject matches named as context
    form: Literal["threshold"] = "threshold"


@dataclass(frozen=True, slots=True)
class FrequencyItem:
    """After a measurement of ``value`` (in a band with ``limit``), the next one came
    ``minutes`` later (``next_at``), or none came and the chart goes on to ``last_column``."""

    anchor_id: str
    at: When | None
    evidence: Evidence
    parameter: str
    value: Decimal
    limit: int
    next_at: When | None = None
    minutes: Minutes | None = None
    last_column: When | None = None
    untimed: int = 0  # numeric measurements without a usable time, named as context
    form: Literal["frequency"] = "frequency"


type GridForm = str  # a finding name of grid-parser-v1 (typing_format.GRID_FINDINGS)


@dataclass(frozen=True, slots=True)
class GridItem:
    """A parser finding taken as a departure (``grid_adapters``)."""

    anchor_id: str
    at: When | None
    evidence: Evidence
    finding: GridForm
    chart: str
    source_id: str  # the grid document: a grid entry names no document, a later filter may
    due: When | None = None
    before: When | None = None
    after: When | None = None
    column: When | None = None
    minutes: Minutes | None = None
    limit: int | None = None
    parameter: str | None = None

    @property
    def form(self) -> str:
        return self.finding


type Item = IntervalItem | AbsenceItem | OrderItem | ThresholdItem | FrequencyItem | GridItem


def item_minutes(item: Item) -> Minutes | None:
    """The minutes an item computed, for the report."""
    match item:
        case IntervalItem() | OrderItem() | FrequencyItem() | GridItem():
            return item.minutes
        case AbsenceItem():
            return item.later_minutes
        case ThresholdItem():
            return None


@dataclass(frozen=True, slots=True)
class ClauseResult:
    """A checked clause: its departures and its counts (only the counts that happened, and
    ``departure`` always). ``by_source``: for a grid clause, per grid document, the findings
    of its kind (``findings``) and the departures among them (``departure``)."""

    clause_id: str
    kind: str
    horizon: int
    items: tuple[Item, ...] = ()
    counts: Mapping[str, int] = field(default_factory=dict)
    by_source: Mapping[str, Mapping[str, int]] = field(default_factory=dict)


def clause_result(
    clause_id: str,
    kind: str,
    horizon: int,
    items: Sequence[Item],
    counts: Counter[str],
    by_source: Mapping[str, Mapping[str, int]] | None = None,
) -> ClauseResult:
    counts["departure"] = len(items)
    kept = {key: value for key, value in counts.items() if value or key == "departure"}
    sources = {} if by_source is None else {k: dict(v) for k, v in by_source.items()}
    return ClauseResult(clause_id, kind, horizon, tuple(items), kept, sources)


def horizon_of(entry: IntervalEntry | OrderEntry | PresenceEntry | FrequencyEntry) -> int:
    return DEFAULT_HORIZON_MINUTES if entry.horizon_minutes is None else entry.horizon_minutes


def _point(occurrence: Occurrence, label: str) -> Point:
    return Point(label, occurrence.when)


def _when(occurrence: Occurrence) -> When:
    assert occurrence.when is not None  # only timed occurrences reach a computation
    return occurrence.when


def _apart(one: Occurrence, other: Occurrence) -> bool:
    """The two occurrences share no fact and no observation: one never answers itself."""
    return not set(one.ids) & set(other.ids)


def _judge(minutes: Minutes, limit: int, counts: Counter[str]) -> bool:
    """``True`` for a departure; otherwise counts the anchor as within or not decidable."""
    if minutes.over(limit):
        return True
    counts["within" if minutes.within(limit) else "not_decidable"] += 1
    return False


# --- interval ---------------------------------------------------------------------------------


def check_interval(
    clause_id: str, entry: IntervalEntry, found: Mapping[str, Occurrences]
) -> ClauseResult:
    """``after`` (the default). Without a ``trigger`` the one anchor is the first matching
    ``from``, the earliest timed one (later ones are counted ``later_from``, never judged).
    With a ``trigger`` the clause is evaluated after each timed trigger: its anchor is the
    first timed ``from`` that can lie at or after the trigger and within the horizon of it (a
    trigger with none is ``no_from``). That ``from`` must certainly lie at or after the trigger
    (its first minute not before the trigger's last) and certainly within the horizon of it:
    one that only possibly does leaves the trigger ``not_decidable``, because in the reading
    where it does not, no ``from`` follows the trigger within the horizon at all (second
    rework, independent test and its oracle). Triggers whose evaluation
    reaches the same ``from`` give one item with every such trigger in its evidence: they
    always lie within one horizon, so their episode would merge them anyway. Then the first
    timed ``to`` that can lie at or after the anchor, within the horizon: a departure when the
    minutes from the anchor exceed the limit at every reading (interval form). No timed ``to``
    within the horizon: a departure in the absence form, with the untimed and unclear ``to``
    matches as context.

    ``before``: each timed ``to`` is paired with the nearest earlier ``from``: the latest
    timed one that can lie at or before it, within the horizon before it. A departure when that
    ``from`` precedes the ``to`` by more than the limit at every reading. No earlier ``from``
    within the horizon gives nothing: ``from_after`` when a timed ``from`` lies after the
    ``to`` within the horizon (the order is wrong, which an ``order`` clause checks), else
    ``no_from`` (the ``from`` is missing, earlier than the horizon, or not extracted; a missing
    act is not "too early", and an extraction miss must not read as one). A nearest ``from``
    that only possibly lies within the horizon is ``not_decidable`` (second rework)."""
    if entry.direction == "before":
        return _interval_before(clause_id, entry, found)
    horizon, limit = horizon_of(entry), entry.within_minutes
    froms, tos = found[entry.from_], found[entry.to]
    counts: Counter[str] = Counter()
    anchors: dict[str, tuple[Occurrence, list[Occurrence]]] = {}
    if entry.trigger is None:
        counts["untimed"] += len(froms.untimed)
        counts["later_from"] += len(froms.timed[1:])
        anchors = {f.anchor_id: (f, []) for f in froms.timed[:1]}
    else:
        triggers = found[entry.trigger]
        counts["untimed"] += len(triggers.untimed)
        for trigger in triggers.timed:
            at = _when(trigger)
            start = next(
                (
                    f
                    for f in froms.timed
                    if _when(f).hi >= at.lo
                    and _when(f).lo <= at.plus(horizon)
                    and _apart(f, trigger)
                ),
                None,
            )
            if start is None:
                counts["no_from"] += 1
                continue
            # Only possibly after the trigger, or only possibly within its horizon: in some
            # reading no ``from`` follows the trigger within the horizon at all.
            if _when(start).lo < at.hi or _when(start).hi > at.first_plus(horizon):
                counts["not_decidable"] += 1
                continue
            anchors.setdefault(start.anchor_id, (start, []))[1].append(trigger)
    items: list[Item] = []
    for start, triggers_of in anchors.values():
        at = _when(start)
        end = next(
            (
                t
                for t in tos.timed
                if _when(t).hi >= at.lo and _when(t).lo <= at.plus(horizon) and _apart(t, start)
            ),
            None,
        )
        opened = _when(triggers_of[0]) if triggers_of else at
        if end is None:
            shared = [t for t in tos.timed if not _apart(t, start)]
            evidence = evidence_of(*triggers_of, start, context=tos, shared=shared)
            items.append(
                AbsenceItem(
                    start.anchor_id,
                    opened,
                    evidence,
                    expected=tos.label,
                    opened_by=_point(start, froms.label),
                    window=limit,
                    untimed=len(tos.untimed),
                )
            )
            continue
        minutes = minutes_between(at, _when(end))
        if _judge(minutes, limit, counts):
            items.append(
                IntervalItem(
                    start.anchor_id,
                    opened,
                    evidence_of(*triggers_of, start, end),
                    _point(start, froms.label),
                    _point(end, tos.label),
                    minutes,
                    limit,
                )
            )
    return clause_result(clause_id, "interval", horizon, items, counts)


def _interval_before(
    clause_id: str, entry: IntervalEntry, found: Mapping[str, Occurrences]
) -> ClauseResult:
    horizon, limit = horizon_of(entry), entry.within_minutes
    froms, tos = found[entry.from_], found[entry.to]
    counts: Counter[str] = Counter({"untimed": len(tos.untimed)})
    items: list[Item] = []
    for end in tos.timed:
        at = _when(end)
        earliest = at.minus(horizon)
        paired = [f for f in froms.timed if _apart(f, end)]
        before = [f for f in paired if _when(f).lo <= at.hi and _when(f).hi >= earliest]
        if not before:
            after = any(at.hi < _when(f).lo <= at.plus(horizon) for f in paired)
            counts["from_after" if after else "no_from"] += 1
            continue
        start = max(before, key=lambda f: (_when(f).hi, _when(f).lo, f.anchor_id))
        if _when(start).lo < at.last_minus(horizon):
            # Only possibly within the horizon before the ``to``: in the reading where it is
            # earlier, no ``from`` lies within the horizon at all.
            counts["not_decidable"] += 1
            continue
        minutes = minutes_between(_when(start), at)
        if _judge(minutes, limit, counts):
            items.append(
                IntervalItem(
                    end.anchor_id,
                    at,
                    evidence_of(start, end),
                    _point(start, froms.label),
                    _point(end, tos.label),
                    minutes,
                    limit,
                )
            )
    return clause_result(clause_id, "interval", horizon, items, counts)


# --- order ------------------------------------------------------------------------------------


def check_order(
    clause_id: str, entry: OrderEntry, found: Mapping[str, Occurrences]
) -> ClauseResult:
    """Against the earliest timed ``first``: each timed ``then`` that certainly precedes it (the
    latest minute of the ``then`` before the earliest minute of the ``first``) is a departure,
    when that ``first`` certainly lies within the horizon after the ``then`` (certainly beyond
    it: ``beyond_horizon``; only possibly within it: ``not_decidable``). A ``then`` that
    certainly follows it is within; one that may lie on either side of it (the same minute, or
    a range around it) is not decidable.

    A missing end gives no candidate (A3 rework): no ``then`` gives nothing to judge; an
    untimed ``then`` is counted ``untimed``; no ``first`` matched at all makes every timed
    ``then`` ``no_first``, and a ``first`` matched only without a usable time makes it
    ``first_untimed``. "Then before first" needs both ends in time; a missing ``first`` is an
    absence, which this kind does not claim, and is often an extraction miss. Where a timed
    ``first`` exists, its untimed and unclear matches are context of the departure: they cannot
    be placed before the ``then``, so they never rescue it, and the reviewer sees them."""
    horizon = horizon_of(entry)
    firsts, thens = found[entry.first], found[entry.then]
    counts: Counter[str] = Counter({"untimed": len(thens.untimed)})
    items: list[Item] = []
    for then in thens.timed:
        candidates = [f for f in firsts.timed if _apart(f, then)]
        shared = [f for f in firsts.timed if not _apart(f, then)]
        if not candidates:
            matched = firsts.untimed or firsts.unclear_ids or shared
            counts["first_untimed" if matched else "no_first"] += 1
            continue
        first = candidates[0]
        first_at = _when(first)
        at = _when(then)
        if not at.certainly_before(first_at):
            counts["within" if first_at.certainly_before(at) else "not_decidable"] += 1
        elif first_at.lo > at.plus(horizon):
            counts["beyond_horizon"] += 1
        elif first_at.hi > at.first_plus(horizon):  # only possibly within the horizon
            counts["not_decidable"] += 1
        else:
            items.append(
                OrderItem(
                    then.anchor_id,
                    at,
                    evidence_of(then, first, context=firsts, shared=shared),
                    _point(then, thens.label),
                    _point(first, firsts.label),
                    minutes_between(at, first_at),
                    untimed=len(firsts.untimed),
                )
            )
    return clause_result(clause_id, "order", horizon, items, counts)


# --- presence ---------------------------------------------------------------------------------


def check_presence(
    clause_id: str, entry: PresenceEntry, found: Mapping[str, Occurrences]
) -> ClauseResult:
    """For each timed trigger: a timed ``expect`` that certainly starts in the window (from the
    trigger to ``within_minutes`` after it, at every reading) makes it within; one that only
    can start there makes it not decidable; none is a departure in the absence form. The
    absence names the first timed ``expect`` after the window and within the horizon, if any,
    and the untimed and unclear ``expect`` matches as context.

    An ``expect`` at the trigger's own minute counts as within (A3 rework): a chart column and a
    call written at the same minute read, to a clinician, as a call made on the score. But an
    ``expect`` occurrence that shares a fact or an observation with the trigger never counts,
    neither in the window nor as the later record; it is named as context, like an untimed
    match: a death fact that also says "rodzinę powiadomiono" does not show when the family was
    told (typing review, 2026-12-13)."""
    horizon, window = horizon_of(entry), entry.within_minutes
    triggers, expects = found[entry.trigger], found[entry.expect]
    counts: Counter[str] = Counter({"untimed": len(triggers.untimed)})
    items: list[Item] = []
    for trigger in triggers.timed:
        at = _when(trigger)
        others = [e for e in expects.timed if _apart(e, trigger)]
        shared = [e for e in expects.timed if not _apart(e, trigger)]
        possible = [e for e in others if _when(e).hi >= at.lo and _when(e).lo <= at.plus(window)]
        if any(_when(e).lo >= at.hi and _when(e).hi <= at.first_plus(window) for e in possible):
            counts["within"] += 1
            continue
        if possible:
            counts["not_decidable"] += 1
            continue
        later = next(
            (e for e in others if at.plus(window) < _when(e).lo <= at.plus(horizon)),
            None,
        )
        items.append(
            AbsenceItem(
                trigger.anchor_id,
                at,
                evidence_of(trigger, later, context=expects, shared=shared),
                expected=expects.label,
                opened_by=_point(trigger, triggers.label),
                window=window,
                later=None if later is None else _point(later, expects.label),
                later_minutes=None if later is None else minutes_between(at, _when(later)),
                untimed=len(expects.untimed),
            )
        )
    return clause_result(clause_id, "presence", horizon, items, counts)


# --- threshold --------------------------------------------------------------------------------


def _numbers(index: CaseIndex, occurrence: Occurrence, counts: Counter[str]) -> list[Decimal]:
    """The numbers an occurrence's members give: a cell read as one number; a statement
    with exactly one plain number. A statement with several gives none (counted)."""
    found: list[Decimal] = []
    ambiguous = False
    for fact_id in occurrence.fact_ids:
        numbers = set(_statement_numbers(index.facts[fact_id].statement))
        if len(numbers) == 1:
            found += numbers
        ambiguous |= len(numbers) > 1
    for observation_id in occurrence.observation_ids:
        number = cell_number(index.observations[observation_id].value)
        if number is not None:
            found.append(number)
    if not found:
        counts["ambiguous_number" if ambiguous else "no_number"] += 1
    return found


def _decimal(bound: float | None) -> Decimal | None:
    return None if bound is None else Decimal(str(bound))


def check_threshold(
    clause_id: str, entry: ThresholdEntry, found: Mapping[str, Occurrences], index: CaseIndex
) -> ClauseResult:
    """For each timed occurrence of the subject: its numbers (``_numbers``) from the lowest to
    the highest reading. A departure when every reading breaks the limit (all below
    ``at_least``, or all above ``at_most``); within when none does; otherwise not decidable.

    Untimed occurrences are context, never decisive (design note §4, "only timed events
    count"; second rework, the main session's choice): they are counted ``untimed`` and named
    as context of every candidate of the clause. A threshold has no window, but a subject
    without a time cannot be placed in the stay the clause is about (a night shift)."""
    subject = found[entry.subject]
    at_least, at_most = _decimal(entry.at_least), _decimal(entry.at_most)
    counts: Counter[str] = Counter({"untimed": len(subject.untimed)})
    items: list[Item] = []
    for occurrence in subject.timed:
        numbers = _numbers(index, occurrence, counts)
        if not numbers:
            continue
        low, high = min(numbers), max(numbers)
        breaks = (at_least is not None and high < at_least) or (
            at_most is not None and low > at_most
        )
        holds = (at_least is None or low >= at_least) and (at_most is None or high <= at_most)
        if breaks:
            items.append(
                ThresholdItem(
                    occurrence.anchor_id,
                    occurrence.when,
                    evidence_of(occurrence, context=subject),
                    _point(occurrence, subject.label),
                    low,
                    high,
                    at_least,
                    at_most,
                    untimed=len(subject.untimed),
                )
            )
        else:
            counts["within" if holds else "not_decidable"] += 1
    return clause_result(clause_id, "threshold", DEFAULT_HORIZON_MINUTES, items, counts)


# --- frequency --------------------------------------------------------------------------------


def parameter_name(parameter_id: str) -> str:
    """The grid list's Polish name of a parameter (or row class)."""
    grid = vocabularies().grid
    names = {p.id: p.name_pl for p in grid.parameters} | {c.id: c.name_pl for c in grid.row_classes}
    return names.get(parameter_id, parameter_id)


@dataclass(frozen=True, slots=True)
class _Measured:
    observation_id: str
    source_id: str
    when: When | None
    value: Decimal


def _measured(index: CaseIndex, parameter_id: str) -> list[_Measured]:
    found = []
    for observation in index.model.observations:
        if observation.parameter_id != parameter_id:
            continue
        value = cell_number(observation.value)
        if value is not None:
            found.append(
                _Measured(
                    observation.observation_id,
                    observation.cell.source_id,
                    when_of(observation.time),
                    value,
                )
            )
    return found


def _band_limit(entry: FrequencyEntry, value: Decimal) -> int | None:
    for band in entry.bands:
        if (band.min is None or value >= Decimal(str(band.min))) and (
            band.max is None or value <= Decimal(str(band.max))
        ):
            return band.within_minutes
    return None


def _when_of(measured: _Measured) -> When:
    assert measured.when is not None  # only timed measurements reach a computation
    return measured.when


def check_frequency(clause_id: str, entry: FrequencyEntry, index: CaseIndex) -> ClauseResult:
    """Over every observation of the parameter whose value reads as one number (a „—” or a
    text is no measurement), from every grid source. For each timed value in a band (a value
    in no band is ``no_band``):

    - The measurements that may be the next one are the timed ones that can lie after it in
      some reading (their last minute after its first minute); one in the same minute is not
      the next. A departure only when every one of them certainly lies more than the band's
      limit after it: at every reading, the next measurement is late. Within when a
      measurement that certainly follows it lies within the limit at every reading. Otherwise
      ``not_decidable``: a coarse column that overlaps this one may be the next measurement and
      lie within the limit (second rework, independent test).
    - With none: a departure when the measurement's own chart has a column more than the limit
      after it (the chart went on, no further measurement of the parameter was extracted);
      otherwise ``last_column``, never judged. The claim is about the extracted record:
      numeric measurements of the parameter without a usable time are named as its context,
      never decisive (counted ``untimed``).

    The horizon only bounds episodes here: the next measurement is the next one, however
    late."""
    name = parameter_name(entry.parameter_id)
    every = _measured(index, entry.parameter_id)
    measured = sorted(
        (m for m in every if m.when is not None), key=lambda m: (_when_of(m), m.observation_id)
    )
    untimed = [m.observation_id for m in every if m.when is None]
    counts: Counter[str] = Counter({"untimed": len(untimed)})
    items: list[Item] = []
    for this in measured:
        limit = _band_limit(entry, this.value)
        if limit is None:
            counts["no_band"] += 1
            continue
        at = _when_of(this)
        after = [m for m in measured if m is not this and _when_of(m).hi > at.lo]
        evidence = Evidence(observation_ids=(this.observation_id,))
        if after:
            item = _next_measurement(this, after, limit, name, counts)
            if item is not None:
                items.append(item)
            continue
        last = index.last_column.get(this.source_id)
        if last is None or not minutes_between(at, last).over(limit):
            counts["last_column"] += 1
            continue
        column = _column_ids(index, this.source_id, last)
        context = Evidence(observation_ids=tuple(untimed), context_ids=tuple(untimed))
        items.append(
            FrequencyItem(
                this.observation_id,
                at,
                evidence + Evidence(observation_ids=column) + context,
                name,
                this.value,
                limit,
                last_column=last,
                untimed=len(untimed),
            )
        )
    horizon = horizon_of(entry)
    return clause_result(clause_id, "frequency", horizon, items, counts)


def _next_measurement(
    this: _Measured, after: Sequence[_Measured], limit: int, name: str, counts: Counter[str]
) -> FrequencyItem | None:
    """The departure after ``this`` when every possible next measurement is late; else the
    count (see ``check_frequency``)."""
    at = _when_of(this)
    soonest = min(after, key=lambda m: (_when_of(m).lo, _when_of(m).hi, m.observation_id))
    # At least the soonest first minute after this one's last; at most the earliest last
    # minute of a measurement after it, from this one's first.
    minutes = Minutes(
        low=minutes_between(at, _when_of(soonest)).low,
        high=min(minutes_between(at, _when_of(m)).high for m in after),
    )
    if minutes.over(limit):
        return FrequencyItem(
            this.observation_id,
            at,
            Evidence(observation_ids=(this.observation_id, soonest.observation_id)),
            name,
            this.value,
            limit,
            next_at=_when_of(soonest),
            minutes=minutes,
        )
    certain = [m for m in after if _when_of(m).lo > at.hi]
    within = any(minutes_between(at, _when_of(m)).within(limit) for m in certain)
    counts["within" if within else "not_decidable"] += 1
    return None


def _column_ids(index: CaseIndex, source_id: str, when: When) -> tuple[str, ...]:
    return tuple(
        o.observation_id
        for o in index.model.observations
        if o.cell.source_id == source_id and when_of(o.time) == when
    )


# --- episodes (§4) ----------------------------------------------------------------------------


def episodes(items: Sequence[Item], horizon: int) -> list[tuple[Item, ...]]:
    """Items of one clause whose times fall within one horizon of the episode's first item
    merge into one episode, in time order; an untimed item is an episode of its own."""
    timed = sorted((i for i in items if i.at is not None), key=_item_order)
    merged: list[list[Item]] = []
    for item in timed:
        assert item.at is not None
        if merged and merged[-1][0].at is not None and item.at.lo <= merged[-1][0].at.plus(horizon):
            merged[-1].append(item)
        else:
            merged.append([item])
    untimed = sorted((i for i in items if i.at is None), key=lambda i: i.anchor_id)
    return [tuple(group) for group in merged] + [(item,) for item in untimed]


def _item_order(item: Item) -> tuple[When, str]:
    assert item.at is not None
    return item.at, item.anchor_id
