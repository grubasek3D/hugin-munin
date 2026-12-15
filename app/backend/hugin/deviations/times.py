"""Times as the checks compare them (design note ``tech/candidates-v1.md`` §4; step A3).

A time counts only with both bounds and not approximate (§1, decision 8: an approximate time
is skipped and counted). ``When`` is the earliest and the latest whole minute it can mean, in
UTC: a minute or a second is one minute (``lo == hi``; seconds are dropped), a coarser
precision (hour, part of the day, day, month) is a range from the first to the last minute of
its unit. A computation over ranges gives a range (``Minutes``), and a departure must hold at
every reading, that is at the reading most favourable to the care given: the widest reading
of ``hugin.case.values.check_order``, on minutes. Comparisons are on the real time line, so a
clock change or midnight between two times changes nothing; statements print each time on
the case's clock (``format_when``).
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo
from typing import Final

from hugin.case.values import TimeStamp

_MINUTE: Final = timedelta(minutes=1)
# The typing's minutes have no upper bound yet (the loader will cap them, at about 14 days):
# a shift past what a datetime holds stops at its ends instead of raising OverflowError.
_LAST: Final = datetime.max.replace(tzinfo=UTC)
_FIRST: Final = datetime.min.replace(tzinfo=UTC)
_DASH: Final = chr(0x2013)  # EN DASH between the ends of a range
_WHOLE_DAY: Final = (0, 0, 23, 59)  # the first and the last minute of a day: printed as a date


def _minute(at: datetime) -> datetime:
    return at.astimezone(UTC).replace(second=0, microsecond=0)


@dataclass(frozen=True, slots=True, order=True)
class When:
    """The first and the last whole minute a time can mean (UTC, both included)."""

    lo: datetime
    hi: datetime

    @property
    def exact(self) -> bool:
        return self.lo == self.hi

    def plus(self, minutes: int) -> datetime:
        """The latest minute ``minutes`` after this time can reach."""
        return shift(self.hi, minutes)

    def first_plus(self, minutes: int) -> datetime:
        """The earliest minute ``minutes`` after this time can reach."""
        return shift(self.lo, minutes)

    def minus(self, minutes: int) -> datetime:
        """The earliest minute ``minutes`` before this time can reach."""
        return shift(self.lo, -minutes)

    def last_minus(self, minutes: int) -> datetime:
        """The latest minute ``minutes`` before this time can reach."""
        return shift(self.hi, -minutes)

    def certainly_before(self, other: "When") -> bool:
        return self.hi < other.lo


def shift(at: datetime, minutes: int) -> datetime:
    """``at`` moved by ``minutes`` (UTC), held at the ends of the datetime range."""
    try:
        return at + minutes * _MINUTE
    except OverflowError:
        return _LAST if minutes > 0 else _FIRST


def when_of(stamp: TimeStamp | None) -> When | None:
    """The usable time of ``stamp``, or ``None``: no stamp, an open bound, or approximate."""
    if stamp is None or stamp.start is None or stamp.end is None or stamp.approximate:
        return None
    lo = _minute(stamp.start)
    if stamp.precision in ("second", "minute"):
        return When(lo, lo)
    return When(lo, _minute(stamp.end))


def when_at(at: datetime) -> When:
    """An exact instant (a due round, a dose time) as a one-minute ``When``."""
    minute = _minute(at)
    return When(minute, minute)


def is_approximate(stamp: TimeStamp | None) -> bool:
    return stamp is not None and stamp.approximate


def span_of(whens: Iterable[When]) -> When | None:
    """One time for several readings of one event (``same_event_as``, ``contradicts``): from
    the earliest to the latest reading, so that every reading stays possible."""
    found = list(whens)
    if not found:
        return None
    return When(min(w.lo for w in found), max(w.hi for w in found))


@dataclass(frozen=True, slots=True)
class Minutes:
    """Whole minutes from one time to another: the least and the most any reading gives."""

    low: int
    high: int

    @property
    def exact(self) -> bool:
        return self.low == self.high

    def over(self, limit: int) -> bool:
        """Over ``limit`` at every reading: a departure."""
        return self.low > limit

    def within(self, limit: int) -> bool:
        """Within ``limit`` at every reading."""
        return self.high <= limit


def minutes_between(first: When, then: When) -> Minutes:
    """From ``first`` to ``then``: at least ``then.lo - first.hi``, at most ``then.hi -
    first.lo``."""
    return Minutes(
        low=int((then.lo - first.hi) / _MINUTE), high=int((then.hi - first.lo) / _MINUTE)
    )


def format_when(when: When, zone: tzinfo, label: Callable[[datetime], str] | None = None) -> str:
    """``16.03.2026 01:05``; a range with an en dash between its first and last minute, both
    dates printed when they differ; a whole day as its date, ``16.03.2026``. With ``label``
    (across a clock change) each printed minute is followed by its label, ``, czas letni``."""
    lo, hi = when.lo.astimezone(zone), when.hi.astimezone(zone)
    first = f"{lo:%d.%m.%Y %H:%M}"
    if label is not None:
        if when.exact:
            return f"{first}, {label(when.lo)}"
        return f"{first}, {label(when.lo)} {_DASH} {hi:%d.%m.%Y %H:%M}, {label(when.hi)}"
    if when.exact:
        return first
    if lo.date() == hi.date() and (lo.hour, lo.minute, hi.hour, hi.minute) == _WHOLE_DAY:
        return f"{lo:%d.%m.%Y}"
    if lo.date() == hi.date():
        return f"{first}{_DASH}{hi:%H:%M}"
    return f"{first} {_DASH} {hi:%d.%m.%Y %H:%M}"


def format_minutes(minutes: Minutes) -> str:
    if minutes.exact:
        return str(minutes.low)
    return f"od {minutes.low} do {minutes.high}"
