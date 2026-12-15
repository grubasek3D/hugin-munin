"""Stage-1 statements: the Polish templates of design note ``tech/candidates-v1.md`` §6
(package 1.7, step A3).

A statement is filled only from the typing's event labels, the vocabulary's parameter names,
the chart names, times printed by code on the case's clock, minutes and numbers computed by
code, and the clause's id, limit, ``limit_word`` and ``not_checked`` conditions. No fact
statement, quote or cell text enters it, so no case text does, and V13 holds by
construction (the schema still checks it). No template says late, failed or should have,
and none names a cause; ``tests/test_deviations_checks.py`` scans every template, chart and
parameter name with ``wording.wording_problems``. Event labels, conditions and the limit word
are typing text: ``entry_wording`` screens them before a clause is checked.

Times print on the case's clock; when the times a statement prints lie on both sides of a
change of the UTC offset, each carries „czas letni” or „czas zimowy”, so that 02:50 summer time
before 02:40 winter time, or 01:50 to 03:10 in spring (20 minutes), reads right. An absence
of a grid or a frequency finding is worded as a claim about the extracted record („w
wyodrębnionych danych nie znaleziono …”), never as a fact about the care („brak rundy”).

The lines of each item of an episode, in time order, as many as fit (at most ``MAX_LISTED``
items, and the whole statement within ``LONG_CHARS`` less ``STAGE_2_RESERVE``), then a count
of the items not listed, then the suffixes: the untimed matches of the expected event and the
absence note, once when an item is an absence (the untimed count also for an order's
``first``), the interpretation („Przyjęto {L} min jako
„{word}”.”) and the conditions not checked („Nie sprawdzono: …”.). The first item is always
listed. The reading template of §6 belongs to stage 2 (step B3): stage 1 reads no clause.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime, tzinfo
from decimal import Decimal
from typing import Final

from hugin.case.values import LONG_CHARS
from hugin.deviations.checks import (
    AbsenceItem,
    FrequencyItem,
    GridItem,
    IntervalItem,
    Item,
    OrderItem,
    Point,
    ThresholdItem,
)
from hugin.deviations.times import Minutes, When, format_minutes, format_when
from hugin.deviations.typing_format import ClauseEntry, Event
from hugin.deviations.wording import WordingCode, wording_problems

MAX_LISTED: Final = 12
# Room kept free in a statement (``LONG_CHARS``) for stage 2's line „Odczyt modelu: „…”" (a
# sentence of at most 300 characters, §5.4) and the count of items not listed.
STAGE_2_RESERVE: Final = 400

# --- The templates (§6) -------------------------------------------------------------------------

INTERVAL: Final = "Między: {a} ({ta}) a: {b} ({tb}) upłynęło {m} min; {clause} podaje {limit} min."
ABSENCE: Final = (
    "W wyodrębnionych faktach nie znaleziono zapisu: {e} w ciągu {w} min od: {t} ({tt})."
)
ABSENCE_NOTE: Final = "Dotyczy wyodrębnionych faktów, nie samego przebiegu opieki."
LATER: Final = "Pierwszy późniejszy zapis: {e} ({te}), {m} min od: {t}."
UNTIMED: Final = "Nie uwzględniono zapisów bez czasu: {e}, liczba: {n}."
ORDER: Final = (
    "Czas czynności „{b}” ({tb}) jest wcześniejszy niż czas czynności „{a}” ({ta}); {clause}"
    " podaje odwrotną kolejność."
)
THRESHOLD: Final = "{e} ({te}): {v}; {clause} podaje {limit}."
MEASUREMENT: Final = "pomiar: {p}, wartość {v}"
MEASUREMENT_OF: Final = "pomiar: {p}"
NEXT_MEASUREMENT: Final = "kolejny pomiar"
NO_NEXT_MEASUREMENT: Final = (
    "Po: {a} ({ta}), w wyodrębnionych obserwacjach karty nie znaleziono kolejnego pomiaru"
    " w ciągu {limit} min; ostatnia kolumna karty: {tl}; {clause} podaje {limit} min."
)
_NOT_FOUND: Final = "{chart}: w wyodrębnionych danych nie znaleziono"
MISSED_ROUND: Final = (
    _NOT_FOUND + " zapisu rundy należnej na {due}; najbliższe kolumny: {before} i {after}."
)
MISSED_ROUND_BEFORE: Final = (
    _NOT_FOUND + " zapisu rundy należnej na {due}; najbliższa wcześniejsza kolumna: {before}."
)
MISSED_ROUND_AFTER: Final = (
    _NOT_FOUND + " zapisu rundy należnej na {due}; najbliższa późniejsza kolumna: {after}."
)
GRID: Final[Mapping[str, str]] = {
    "not_measured": _NOT_FOUND + " pomiaru: {p} w rundzie należnej na {due}.",
    "entry_delay": (
        "{chart}: wpis do kolumny {t} wprowadzono po {m} min; {clause} podaje {limit} min."
    ),
    "verbal_order": (
        "{chart}: zlecenie ustne z {t} zapisano po {m} min; {clause} podaje {limit} min."
    ),
    "not_executed": _NOT_FOUND + " zapisu wykonania dawki należnej na {due}.",
    "unsigned": "{chart}: wpis wykonania bez podpisu ({t}).",
    "execution_without_time": "{chart}: wpis wykonania bez godziny ({t}).",
    "recorded_not_given": "{chart}: wpis o niepodaniu dawki bez zapisanego powodu ({t}).",
    "executed_outside_window": "{chart}: wpis wykonania poza okresem zlecenia ({t}).",
    "executed_more_than_once": (
        "{chart}: więcej niż jeden wpis wykonania zlecenia jednorazowego ({t})."
    ),
    "verbal_unsigned": "{chart}: zlecenie ustne bez podpisu ({t}).",
}
# The two findings whose time stands inside the sentence, when the column's time is unknown.
GRID_NO_TIME: Final[Mapping[str, str]] = {
    "entry_delay": (
        "{chart}: wpis do kolumny o nieustalonym czasie wprowadzono po {m} min; {clause} podaje"
        " {limit} min."
    ),
    "verbal_order": (
        "{chart}: zlecenie ustne o nieustalonym czasie zapisano po {m} min; {clause} podaje"
        " {limit} min."
    ),
}
MORE: Final = "Pozostałe pozycje tego epizodu: {n}."
INTERPRETATION: Final = "Przyjęto {limit} jako „{word}”."
NOT_CHECKED: Final = "Nie sprawdzono: {conditions}."
NO_TIME: Final = "czas nieustalony"
SUMMER: Final = "czas letni"
WINTER: Final = "czas zimowy"
AT_LEAST: Final = "co najmniej {x}"
AT_MOST: Final = "co najwyżej {y}"
BETWEEN: Final = "od {x} do {y}"

TEMPLATES: Final = (
    INTERVAL,
    ABSENCE,
    ABSENCE_NOTE,
    LATER,
    UNTIMED,
    ORDER,
    THRESHOLD,
    MEASUREMENT,
    MEASUREMENT_OF,
    NEXT_MEASUREMENT,
    NO_NEXT_MEASUREMENT,
    MISSED_ROUND,
    MISSED_ROUND_BEFORE,
    MISSED_ROUND_AFTER,
    *GRID.values(),
    *GRID_NO_TIME.values(),
    MORE,
    INTERPRETATION,
    NOT_CHECKED,
    NO_TIME,
    SUMMER,
    WINTER,
    AT_LEAST,
    AT_MOST,
    BETWEEN,
)


# --- Filling them -------------------------------------------------------------------------------


def format_number(value: Decimal) -> str:
    """A number as Polish writes it: ``3``, ``37,4``."""
    return format(value.normalize(), "f").replace(".", ",")


def capitalised(text: str) -> str:
    """A label at the start of a sentence: its first letter in capitals."""
    return text[:1].upper() + text[1:]


def _whens(item: Item) -> list[When | None]:
    """Every time a statement line of ``item`` prints."""
    match item:
        case IntervalItem():
            return [item.start.when, item.end.when]
        case AbsenceItem():
            return [item.opened_by.when, None if item.later is None else item.later.when]
        case OrderItem():
            return [item.then.when, item.first.when]
        case ThresholdItem():
            return [item.subject.when]
        case FrequencyItem():
            return [item.at, item.next_at, item.last_column]
        case GridItem():
            return [item.due, item.before, item.after, item.column]


def straddles_a_clock_change(items: Sequence[Item], zone: tzinfo) -> bool:
    """The times the statement prints lie on both sides of a change of the zone's UTC offset
    (the spring or the autumn change): then each carries its label, czas letni or zimowy."""
    offsets = {
        moment.astimezone(zone).utcoffset()
        for item in items
        for when in _whens(item)
        if when is not None
        for moment in (when.lo, when.hi)
    }
    return len(offsets) > 1


class _Writer:
    def __init__(self, clause_id: str, zone: tzinfo, labelled: bool = False) -> None:
        self.clause, self.zone, self.labelled = clause_id, zone, labelled

    def at(self, when: When | None) -> str:
        if when is None:
            return NO_TIME
        return format_when(when, self.zone, self._label if self.labelled else None)

    def _label(self, moment: datetime) -> str:
        """Summer or winter time on the case's clock; a fixed offset where the zone has no
        rule of its own."""
        local = moment.astimezone(self.zone)
        dst = local.dst()
        if dst is None:
            return f"UTC{local:%z}"
        return SUMMER if dst else WINTER

    def interval(
        self, a: str, ta: When | None, b: str, tb: When | None, m: Minutes, limit: int
    ) -> str:
        return INTERVAL.format(
            a=a,
            ta=self.at(ta),
            b=b,
            tb=self.at(tb),
            m=format_minutes(m),
            clause=self.clause,
            limit=limit,
        )

    def point_interval(self, start: Point, end: Point, m: Minutes, limit: int) -> str:
        return self.interval(start.label, start.when, end.label, end.when, m, limit)

    def absence(self, item: AbsenceItem) -> list[str]:
        opened = item.opened_by
        lines = [
            ABSENCE.format(e=item.expected, w=item.window, t=opened.label, tt=self.at(opened.when))
        ]
        if item.later is not None and item.later_minutes is not None:
            lines.append(
                LATER.format(
                    e=item.later.label,
                    te=self.at(item.later.when),
                    m=format_minutes(item.later_minutes),
                    t=opened.label,
                )
            )
        return lines

    def order(self, item: OrderItem) -> str:
        return ORDER.format(
            b=item.then.label,
            tb=self.at(item.then.when),
            a=item.first.label,
            ta=self.at(item.first.when),
            clause=self.clause,
        )

    def threshold(self, item: ThresholdItem) -> str:
        low, high = format_number(item.low), format_number(item.high)
        return THRESHOLD.format(
            e=capitalised(item.subject.label),
            te=self.at(item.subject.when),
            v=low if low == high else BETWEEN.format(x=low, y=high),
            clause=self.clause,
            limit=threshold_limit(item.at_least, item.at_most),
        )

    def frequency(self, item: FrequencyItem) -> str:
        measured = MEASUREMENT.format(p=item.parameter, v=format_number(item.value))
        if item.next_at is not None and item.minutes is not None:
            return self.interval(
                measured, item.at, NEXT_MEASUREMENT, item.next_at, item.minutes, item.limit
            )
        return NO_NEXT_MEASUREMENT.format(
            a=measured,
            ta=self.at(item.at),
            limit=item.limit,
            tl=self.at(item.last_column),
            clause=self.clause,
        )

    def grid(self, item: GridItem) -> str:
        if item.finding == "missed_round":
            template = MISSED_ROUND
            if item.before is None:
                template = MISSED_ROUND_AFTER
            elif item.after is None:
                template = MISSED_ROUND_BEFORE
            return template.format(
                chart=item.chart,
                due=self.at(item.due),
                before=self.at(item.before),
                after=self.at(item.after),
            )
        no_time = item.column is None and item.finding in GRID_NO_TIME
        template = GRID_NO_TIME[item.finding] if no_time else GRID[item.finding]
        return template.format(
            chart=item.chart,
            due=self.at(item.due),
            t=self.at(item.column),
            p=item.parameter or "",
            m="" if item.minutes is None else format_minutes(item.minutes),
            clause=self.clause,
            limit="" if item.limit is None else item.limit,
        )

    def lines(self, item: Item) -> list[str]:
        match item:
            case IntervalItem():
                return [self.point_interval(item.start, item.end, item.minutes, item.limit)]
            case AbsenceItem():
                return self.absence(item)
            case OrderItem():
                return [self.order(item)]
            case ThresholdItem():
                return [self.threshold(item)]
            case FrequencyItem():
                return [self.frequency(item)]
            case GridItem():
                return [self.grid(item)]


def threshold_limit(at_least: Decimal | None, at_most: Decimal | None) -> str:
    if at_least is not None and at_most is not None:
        return BETWEEN.format(x=format_number(at_least), y=format_number(at_most))
    if at_least is not None:
        return AT_LEAST.format(x=format_number(at_least))
    assert at_most is not None  # a threshold has at least one bound (typing_format)
    return AT_MOST.format(y=format_number(at_most))


def _limits(items: Sequence[Item]) -> str | None:
    """The limit an interpretation suffix names: minutes, or a threshold's bounds."""
    minutes: list[int] = []
    for item in items:
        match item:
            case IntervalItem() | FrequencyItem():
                minutes.append(item.limit)
            case AbsenceItem():
                minutes.append(item.window)
            case GridItem() if item.limit is not None:
                minutes.append(item.limit)
            case ThresholdItem():
                return threshold_limit(item.at_least, item.at_most)
    if not minutes:
        return None
    return ", ".join(f"{m} min" for m in sorted(set(minutes)))


def _untimed_count(item: Item) -> int:
    match item:
        case AbsenceItem() | OrderItem() | ThresholdItem() | FrequencyItem():
            return item.untimed
        case _:
            return 0


def _untimed_label(item: Item) -> str:
    """What the untimed matches an item names are matches of."""
    match item:
        case AbsenceItem():
            return item.expected
        case OrderItem():
            return item.first.label
        case ThresholdItem():
            return item.subject.label
        case FrequencyItem():
            return MEASUREMENT_OF.format(p=item.parameter)
        case _:
            return ""


def _suffixes(entry: ClauseEntry, items: Sequence[Item]) -> list[str]:
    tail: list[str] = []
    absences = [item for item in items if isinstance(item, AbsenceItem)]
    # The untimed matches an absence, an order, a threshold or a frequency item names: one
    # count per clause, so one line per statement.
    untimed = [
        (_untimed_label(item), _untimed_count(item)) for item in items if _untimed_count(item)
    ]
    if untimed:
        tail.append(UNTIMED.format(e=untimed[0][0], n=untimed[0][1]))
    if absences:
        tail.append(ABSENCE_NOTE)
    word = entry.interpretation_word()
    limit = _limits(items)
    if word is not None and limit is not None:
        tail.append(INTERPRETATION.format(limit=limit, word=word))
    conditions = getattr(entry, "not_checked", ())
    if conditions:
        tail.append(NOT_CHECKED.format(conditions="; ".join(conditions)))
    return tail


def statement(clause_id: str, entry: ClauseEntry, items: Sequence[Item], zone: tzinfo) -> str:
    """The statement of one episode of ``clause_id`` (see the module's docstring)."""
    writer = _Writer(clause_id, zone, straddles_a_clock_change(items, zone))
    tail = _suffixes(entry, items)
    budget = LONG_CHARS - STAGE_2_RESERVE - sum(len(line) + 1 for line in tail)
    lines: list[str] = []
    listed = 0
    for item in items:
        more = writer.lines(item)
        size = sum(len(line) + 1 for line in more)
        if listed and (listed == MAX_LISTED or sum(len(x) + 1 for x in lines) + size > budget):
            break
        lines += more
        listed += 1
    if listed < len(items):
        lines.append(MORE.format(n=len(items) - listed))
    return "\n".join([*lines, *tail])


# --- Screening the typing's words -----------------------------------------------------------------


def label_problems(
    label: str, *, role_words_are_person_words: bool = False
) -> tuple[WordingCode, ...]:
    """The screen of an event label (§10 invariant 2): V13, judgement stems, and person words.

    ``role_words_are_person_words=False`` is the setting of the first run (A3 rework,
    2026-12-13, the main session's choice, flagged for the user): a role word may stand in a
    label ("powiadomienie lekarza dyżurnego"), because a label is written from the clause's own
    text and reviewed with the typing, and D209's rule that role words count as person words
    applies to stage 2's model sentence. A form of address still counts, and in both settings
    so does a word that may be a name (``wording.may_be_a_name``: a capitalised word after the
    first, or a word in capitals, unless an allowed term such as NEWS2 or OAiIT). ``True``
    restores D209 for labels too."""
    return wording_problems(label, role_words=role_words_are_person_words, names=True)


def entry_wording(
    entry: ClauseEntry,
    events: Mapping[str, Event],
    *,
    role_words_are_person_words: bool = False,
) -> tuple[tuple[str, WordingCode], ...]:
    """What in the typing a clause's statement would print and must not: (where, code), where
    is the event id of a label, ``not_checked`` or ``limit_word``. A label is screened by
    ``label_problems``; a condition and the limit word, which come from the clause's own text,
    for V13 and judgement stems."""
    found: list[tuple[str, WordingCode]] = []
    for _, event_id in entry.event_refs():
        problems = label_problems(
            events[event_id].label, role_words_are_person_words=role_words_are_person_words
        )
        found += [(event_id, code) for code in problems]
    for condition in getattr(entry, "not_checked", ()):
        problems = wording_problems(condition, person=False, extended=False)
        found += [("not_checked", code) for code in problems]
    word = entry.interpretation_word()
    if word is not None:
        problems = wording_problems(word, person=False, extended=False)
        found += [("limit_word", code) for code in problems]
    return tuple(dict.fromkeys(found))
