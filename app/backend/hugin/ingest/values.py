"""IN11 (b): the value check of ``ingest-resolve-v2`` (design note ``tech/in11-grid-content-v1.md``
§3; user decision D172 of 2026-11-15).

The numbers in a fact's statement must stand in the text its references resolved to: the
citation spans, and the words code printed with them (``hugin.ingest.answer`` gathers that
text; never the model's own words). "Strict on value, lenient on form": two forms of one
value match, two values never do.

**What counts as a number** (§3.1), read from the text after NFC:

- a date ``11.02.2026`` (day, month, year); also ``2026-02-11`` and ``11 lutego 2026`` with a
  Polish month name in the genitive, two other forms of one date (a choice of the build);
- a short date ``11.02`` or ``11 lutego`` (day and month; compared against any date or
  short date); a short date needs a two-digit month or a month name;
- a clock time ``0:20``, ``00:20`` (hour and minute) or ``7:40:15`` (with its seconds);
  a colon after it is punctuation when no digit follows (``9:50: temp.`` holds ``9:50``);
  ``0.20`` is read also as a clock when its hour is 0 to 23 and its two-digit minutes 0 to 59;
- a number ``112``, ``37,4``, ``37.4``, ``1 000`` (a space before a group of three digits;
  read also as its groups apart, so ``112 124`` is never only one hundred twelve thousand),
  compared as a decimal value: ``37,40`` = ``37,4``, ``08`` = ``8``;
- a range or a ratio (``37-38`` with any dash, ``110/70``): each side is a number of its own.
  ``4/10`` is read both as the ratio and as ``4`` with the unit ``/10``.

Not numbers: digits glued to a letter or an underscore on either side (``SpO2``, ``x2``,
``CO2``, ``B12``, ``2x``, ``${lekarz_1}``), unless what follows is a unit of the table
(``5mg``); digits after a letter and a hyphen (``Z-08``, ``ICD-10``); Roman numerals; number
words. Only the ASCII digits ``0`` to ``9`` make a number: any other digit (``²``, ``¹``, a
fullwidth or an Arabic-Indic digit) is a word character like a letter, so ASCII digits glued
to it are no number either (``m²``, ``10⁹``; review F1, 2026-11-17: ``str.isdigit`` took
them and one such character crashed the check). A sign or dash before a number is ignored.
A number never stands inside a longer one: ``4`` is not in ``14``, ``4:25`` not in ``14:25``
(the same edge rule as D73 and P11).

**Units** (§3.2): a unit counts when it follows its number, after at most one space, and is a
form of the closed table ``UNITS``, which maps each form to one unit with no conversion
(``1 g`` is not ``1000 mg``). Micrograms written with the micro sign or a Greek mu are
``mcg``. A grid cell's numbers take the cell's ``Observation.unit`` (from its row label) when
they have none of their own. When the statement gives a known unit, the number must stand with
the same unit or with no known unit (then the unit is counted unchecked); with another known
unit only, it is a unit miss.

Nothing here logs; the results keep case text out of their ``repr``.
"""

import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Final, Literal

# --- The unit table (§3.2) -----------------------------------------------------------------------

# Each written form, mapped to its one unit. Closed: a form that is not here is no known unit.
UNITS: Final[Mapping[str, str]] = {
    "°C": "°C",
    "*C": "°C",
    "st. C": "°C",
    "stopni": "°C",
    "stopnia": "°C",
    "/min": "/min",
    "/min.": "/min",
    "ud./min": "/min",
    "ud./min.": "/min",
    "uderzeń na minutę": "/min",
    "oddechów na minutę": "/min",
    "mmHg": "mmHg",
    "%": "%",
    "mg": "mg",
    "g": "g",
    "mcg": "mcg",
    "\u00b5g": "mcg",  # U+00B5 MICRO SIGN
    "\u03bcg": "mcg",  # U+03BC GREEK SMALL LETTER MU
    "kg": "kg",
    "ml": "ml",
    "l": "l",
    "l/min": "l/min",
    "ml/h": "ml/h",
    "mg/h": "mg/h",
    "mcg/kg/min": "mcg/kg/min",
    "j.": "j.",
    "j./h": "j./h",
    "pkt": "pkt",
    "/10": "/10",
    "mg/dl": "mg/dl",
    "mg%": "mg%",
    "cmH2O": "cmH2O",
    "kPa": "kPa",
    "mmol/l": "mmol/l",
}
# Longest first, so that ``mg/dl`` is not read as ``mg``.
_FORMS: Final = tuple(sorted(UNITS, key=lambda form: (-len(form), form)))
_UNIT_GAP: Final = " \u00a0\u202f"  # at most one of these between a number and its unit

MONTHS: Final[Mapping[str, int]] = {
    "stycznia": 1,
    "lutego": 2,
    "marca": 3,
    "kwietnia": 4,
    "maja": 5,
    "czerwca": 6,
    "lipca": 7,
    "sierpnia": 8,
    "września": 9,
    "października": 10,
    "listopada": 11,
    "grudnia": 12,
}


def unit_of(form: str | None) -> str | None:
    """The unit a written form names (a cell's ``Observation.unit`` too), or None when the
    form is not in the table."""
    if form is None:
        return None
    return UNITS.get(unicodedata.normalize("NFC", form).strip())


# --- Atoms and values ----------------------------------------------------------------------------

type AtomKind = Literal["date", "short_date", "clock", "clock_s", "number"]


@dataclass(frozen=True, slots=True)
class Atom:
    """One value as compared: a date (day, month, year), a short date (day, month), a clock
    time (hour, minute), a clock time with seconds, or a number (its decimal value) with its
    unit, if a known one follows it."""

    kind: AtomKind
    value: tuple[int, ...] | Decimal
    unit: str | None = None


@dataclass(frozen=True, slots=True)
class Value:
    """One number of a text as written, at ``[start, end)``, and its readings: each a tuple of
    atoms that must all stand for the value to stand. Several readings are several forms the
    words can have (``0.20``: the number or the clock; ``4/10``: the ratio or ``4`` with the
    unit ``/10``)."""

    start: int
    end: int
    readings: tuple[tuple[Atom, ...], ...] = field(repr=False)


type Miss = Literal["value", "unit"]


@dataclass(frozen=True, slots=True)
class Missing:
    """A number of the statement that does not stand in the checked text: ``value`` (nowhere)
    or ``unit`` (only with another known unit). ``written`` is the statement's words for it,
    for the correction message only."""

    miss: Miss
    written: str = field(repr=False)
    unit: str | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class Checked:
    """The value check of one statement: how many numbers it holds, how many of them stood
    only with no known unit beside them (``units_unchecked``), and the missing ones."""

    values: int
    units_unchecked: int
    missing: tuple[Missing, ...]


NOTHING_CHECKED: Final = Checked(0, 0, ())


# --- Reading numbers (§3.1) ----------------------------------------------------------------------

# The digits every pattern below reads (``[0-9]``). ``str.isdigit`` is true for any Unicode
# digit (superscripts, fullwidth or Arabic-Indic digits), which no pattern reads (review F1).
_DIGITS: Final = frozenset("0123456789")
_CLOCK_MINUTES: Final = 2  # ``0.20`` is a clock only with two digits after the dot
_LAST_HOUR: Final = 23
_LAST_MINUTE: Final = 59
_LAST_DAY: Final = 31
_LAST_MONTH: Final = 12


def _month_name(groups: Sequence[str | None]) -> list[list[Atom]]:
    month = MONTHS.get((groups[1] or "").lower())
    if month is None:
        # IGNORECASE also takes dotless i (U+0131) or I with dot (U+0130) for a month's i,
        # which ``lower()`` does not give back: such a word is no month, so no date.
        return []
    day = int(groups[0] or 0)
    if groups[2] is None:
        return [[Atom("short_date", (day, month))]]
    return [[Atom("date", (day, month, int(groups[2])))]]


def _iso_date(groups: Sequence[str | None]) -> list[list[Atom]]:
    year, month, day = (int(g or 0) for g in groups)
    return [[Atom("date", (day, month, year))]]


def _date(groups: Sequence[str | None]) -> list[list[Atom]]:
    day, month, year = (int(g or 0) for g in groups)
    return [[Atom("date", (day, month, year))]]


def _clock(groups: Sequence[str | None]) -> list[list[Atom]]:
    kind: AtomKind = "clock_s" if len(groups) == 3 else "clock"  # noqa: PLR2004 (h, m, s)
    return [[Atom(kind, tuple(int(g or 0) for g in groups))]]


def _grouped(groups: Sequence[str | None]) -> list[list[Atom]]:
    """``1 000``: the grouped number, or its groups as numbers apart."""
    pieces = [groups[0] or "", *(groups[1] or "").split()]
    whole = Decimal("".join(pieces))
    return [[Atom("number", whole)], [Atom("number", Decimal(p)) for p in pieces]]


def _dotted(groups: Sequence[str | None]) -> list[list[Atom]]:
    """``37.4``: the number; ``0.20`` also the clock, ``11.02`` also the short date."""
    whole, part = groups[0] or "", groups[1] or ""
    hour, minute = int(whole), int(part)
    readings = [[Atom("number", Decimal(f"{whole}.{part}"))]]
    if len(part) == _CLOCK_MINUTES and hour <= _LAST_HOUR and minute <= _LAST_MINUTE:
        readings.append([Atom("clock", (hour, minute))])
    if len(part) == _CLOCK_MINUTES and 1 <= hour <= _LAST_DAY and 1 <= minute <= _LAST_MONTH:
        readings.append([Atom("short_date", (hour, minute))])
    return readings


def _number(groups: Sequence[str | None]) -> list[list[Atom]]:
    whole, part = groups[0] or "", groups[1] if len(groups) > 1 else None
    return [[Atom("number", Decimal(whole if part is None else f"{whole}.{part}"))]]


type _Reader = Callable[[Sequence[str | None]], list[list[Atom]]]

_MONTH_WORDS = "|".join(MONTHS)
# In order: the first that matches at a number's first digit reads it. ``True``: a number,
# which may take a unit; a date or a clock time takes none.
_PATTERNS: Final[tuple[tuple[re.Pattern[str], _Reader, bool], ...]] = (
    (
        re.compile(
            rf"([0-9]{{1,2}})[ \u00a0]({_MONTH_WORDS})(?!\w)(?:[ \u00a0]([0-9]{{4}})(?![0-9]))?",
            re.IGNORECASE,
        ),
        _month_name,
        False,
    ),
    (re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})(?![0-9])"), _iso_date, False),
    (re.compile(r"([0-9]{1,2})\.([0-9]{1,2})\.([0-9]{4})(?![0-9])"), _date, False),
    (re.compile(r"([0-9]{1,2}):([0-9]{2}):([0-9]{2})(?![0-9])"), _clock, False),
    # A colon after the minutes ends the clock unless a digit follows it (``9:50: temp.``;
    # review fix 2026-11-17: it was read as two bare numbers, 14 facts of case 1 dropped).
    (re.compile(r"([0-9]{1,2}):([0-9]{2})(?![0-9]|:[0-9])"), _clock, False),
    (
        re.compile(r"([0-9]{1,3})((?:[ \u00a0\u202f][0-9]{3})+)(?![0-9]|[.,][0-9])"),
        _grouped,
        True,
    ),
    (re.compile(r"([0-9]+)\.([0-9]+)(?![0-9]|[.,:][0-9])"), _dotted, True),
    (re.compile(r"([0-9]+)(?:,([0-9]+))?(?![0-9]|[.,:][0-9])"), _number, True),
    # Digits no form above takes (``11.02.26``, ``12:5``): read as a whole number.
    (re.compile(r"([0-9]+)"), _number, True),
)


def read_values(text: str, default_unit: str | None = None) -> list[Value]:
    """Every number of ``text`` (after NFC), in order. ``default_unit``: the unit of a number
    that has no known unit of its own (a grid cell's ``Observation.unit``, as a unit of the
    table)."""
    text = unicodedata.normalize("NFC", text)
    found: list[Value] = []
    at = 0
    while at < len(text):
        if text[at] not in _DIGITS:
            at += 1
            continue
        value = None if _glued_before(text, at) else _read_at(text, at, default_unit)
        if value is None:  # digits that continue a word or an identifier
            at = _skip_run(text, at)
            continue
        found.append(value)
        at = value.end
    return found


def _glued_before(text: str, at: int) -> bool:
    """The digits at ``at`` continue a word or an identifier: a letter, a digit or an
    underscore right before them, or a hyphen after a letter (``Z-08``, ``ICD-10``)."""
    if at == 0:
        return False
    before = text[at - 1]
    if _word_char(before):
        return True
    return before == "-" and at > 1 and (text[at - 2].isalpha() or text[at - 2] == "_")


def _word_char(char: str) -> bool:
    return char.isalnum() or char == "_"


def _skip_run(text: str, at: int) -> int:
    """Past the word or identifier at ``at``: letters, digits, underscores, and a dot or comma
    between digits (``J18.9``, ``B12``)."""
    while at < len(text):
        char = text[at]
        inner = char in ".," and at + 1 < len(text) and text[at + 1] in _DIGITS
        if not (_word_char(char) or inner):
            break
        at += 1
    return at


def _read_at(text: str, at: int, default_unit: str | None) -> Value | None:
    """The number at ``at``, or None when letters glued after it make it part of a word."""
    for pattern, reader, takes_unit in _PATTERNS:
        match = pattern.match(text, at)
        if match is None:
            continue
        readings = reader(match.groups())
        if not readings:  # the pattern matched but the text is no date: try the next pattern
            continue
        if not takes_unit:  # a date or a clock time: no unit, any word may follow
            return Value(at, match.end(), _with_unit(readings, None, None))
        unit, end = _unit_after(text, match.end())
        if unit is None and _glued_after(text, end):
            return None
        return Value(at, end, _with_unit(readings, unit or default_unit, unit))
    raise AssertionError("unreachable: a digit always reads as a number")  # pragma: no cover


def _unit_after(text: str, end: int) -> tuple[str | None, int]:
    """The known unit right after a number (after at most one space) and where it ends."""
    starts = [end]
    if end < len(text) and text[end] in _UNIT_GAP:
        starts.append(end + 1)
    for start in starts:
        for form in _FORMS:
            if text.startswith(form, start) and not _glued_after(text, start + len(form), form):
                return UNITS[form], start + len(form)
    return None, end


def _glued_after(text: str, end: int, form: str | None = None) -> bool:
    """A letter, digit or underscore right after ``end`` continues the word; after a form
    that ends in a dot, anything may follow."""
    if form is not None and form.endswith("."):
        return False
    return end < len(text) and _word_char(text[end])


def _with_unit(
    readings: list[list[Atom]], unit: str | None, own: str | None
) -> tuple[tuple[Atom, ...], ...]:
    """The readings with ``unit`` on each reading's last number; ``4/10`` read as ``4`` with
    the unit ``/10`` is also read as the ratio of two numbers."""
    out = []
    for reading in readings:
        last = reading[-1]
        if last.kind == "number" and unit is not None:
            out.append((*reading[:-1], Atom("number", last.value, unit)))
        else:
            out.append(tuple(reading))
    if own == "/10":
        out += [(*r, Atom("number", Decimal(10))) for r in readings if r[-1].kind == "number"]
    return tuple(out)


# --- The check (§3.3, §3.4) ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Evidence:
    """A piece of the checked text and the unit its unit-less numbers take (a grid cell's
    ``Observation.unit`` as a unit of the table; none elsewhere)."""

    text: str = field(repr=False)
    unit: str | None = None


def check_values(statement: str, evidence: Iterable[Evidence]) -> Checked:
    """The value check of one statement against the checked text (§3.3)."""
    values = read_values(statement)
    if not values:
        return NOTHING_CHECKED
    atoms = [atom for piece in evidence for atom in _atoms(piece)]
    numbers: dict[Decimal, set[str | None]] = {}
    others: set[tuple[AtomKind, object]] = set()
    for atom in atoms:
        if atom.kind == "number" and isinstance(atom.value, Decimal):
            numbers.setdefault(atom.value, set()).add(atom.unit)
        else:
            others.add((atom.kind, atom.value))
            if atom.kind == "date" and isinstance(atom.value, tuple):
                others.add(("short_date", atom.value[:2]))
    text = unicodedata.normalize("NFC", statement)
    unchecked = 0
    missing: list[Missing] = []
    for value in values:
        outcomes = [_stands(reading, numbers, others) for reading in value.readings]
        passed = [n for n in outcomes if n is not None and n >= 0]
        if passed:
            unchecked += min(passed) > 0
            continue
        written = text[value.start : value.end]
        if -1 in outcomes:
            missing.append(Missing("unit", written, _stated_unit(value)))
        else:
            missing.append(Missing("value", written))
    return Checked(len(values), unchecked, tuple(missing))


def _atoms(piece: Evidence) -> list[Atom]:
    return [atom for v in read_values(piece.text, piece.unit) for r in v.readings for atom in r]


def _stands(
    reading: Sequence[Atom],
    numbers: Mapping[Decimal, set[str | None]],
    others: set[tuple[AtomKind, object]],
) -> int | None:
    """Whether every atom of a reading stands: the number of its units left unchecked (0 or
    more) when it does, -1 when a number stands only with another known unit, None when an
    atom stands nowhere."""
    unchecked = 0
    unit_miss = False
    for atom in reading:
        if atom.kind != "number" or not isinstance(atom.value, Decimal):
            if (atom.kind, atom.value) not in others:
                return None
            continue
        units = numbers.get(atom.value)
        if units is None:
            return None
        if atom.unit is None or atom.unit in units:
            continue
        if None in units:
            unchecked += 1
        else:
            unit_miss = True
    return -1 if unit_miss else unchecked


def _stated_unit(value: Value) -> str | None:
    return next((a.unit for r in value.readings for a in r if a.unit is not None), None)
