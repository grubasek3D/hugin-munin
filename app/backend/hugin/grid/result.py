"""What ``grid-parser-v1`` returns for one source (style sheet 3.2.12).

- ``observations``: one ``Observation`` of the case model per data cell (per entry in a G2
  day cell), each with the span of its cell;
- ``text_segments``: the text lines, which are not parsed (3.2.2);
- ``period`` and ``specs``: what the key lines say;
- ``gaps``: the gaps code computes against the ordered frequency (3.2.9);
- ``longest_intervals``: per measured parameter, the longest stretch between two columns
  that measure it;
- ``entry_delays``: per ``Wpisano`` cell, the minutes from its column's head (D11);
- ``order_checks``: the execution checks of an order sheet (G2, 3.4.4);
- ``gaps_withheld`` and ``withheld``: what errors stopped the computation of, for the whole
  file and, in an order sheet, for one table or order row (user, 2026-10-27);
- ``report``: fixed codes with positions, never source text, so the report may go to an
  application log (data-handling rule).

Gaps and checks name observations by id and times as datetimes; they carry no source text
except a cited span. They live in this result only: the case model has no type for them
(provisional decision, step log ``03-grid-parser.md``).

Every gap, longest interval and order check has a stable ``id`` derived from its content
(user, B4 question 4, 2026-10-27; forms in ``tech/ingest-v1.md`` 3.4): its kind, the spec or
the order's table and row, the parameter, and the due time on the case's clock, never its
place in a list. A parser fix that adds or removes another item does not move it. The ids
are what the model cites for a computed line of ``grid-render-v1``.
"""

from datetime import datetime, tzinfo
from typing import Annotated, Final, Literal

from pydantic import AwareDatetime, Field

from hugin.case.model import Observation
from hugin.case.values import CaseBase, CitedTimeStamp, Id, TextSpan

COMPONENT: Final = "grid-parser-v1"

type Convention = Literal["G1", "G1-OAiIT", "G2", "G3", "G4"]

# The codes of 3.2.12, and seven of our own (marked): a code is fixed, so a key can plant it and
# a test can expect it.
type ErrorCode = Literal[
    "convention",
    "key_line",
    "cell_count",
    "empty_cell",
    "time_order",
    "clock_change",
    "frequency_overlap",
    "order_columns",
    "order_time",
    # Ours: a header row that starts with another convention's label (a run of lines with
    # "|" under no label is text, P4), or a column head that is not a date and time (or
    # date, or date and part of the day).
    "column_head",
    # Ours: a line, a cell or a value longer than the parser or the case model holds, too
    # much work (due rounds), or a report cut at its cap.
    "too_long",
    # Ours: a cell whose corrections leave no current value (the sheet writes „—” there), or
    # only invisible characters.
    "no_value",
    # Ours: the parser stopped on a value the case model or date arithmetic refuses; the
    # source gives nothing. A safety net at the parser's boundary (review 3r S2).
    "unparsed",
]
type NoticeCode = Literal[
    "unknown_label",
    "unit",
    "value_shape",
    "bracket",
    "signature",
    "unsigned",
    "illegible",
    "rows_differ",
    "duplicate_label",
    "frequency_label",
    "entry_delay",
    "entry_count",
    "correction",
    # Ours: the manifest's origin_medium disagrees with the paper header (3.2.10).
    "origin_medium",
    # Ours: a tab character (3.2.2: a grid document contains none).
    "tab",
    # Ours: the first line of a stretch of lines with "|" read as text: the lines of a run
    # above its first line that starts with a convention's label, or a run with no such line
    # (3.2.2, P4). A page header, or a table whose label is misspelt ("Godzina"), which then
    # gives nothing. One per stretch; a key line is no text. A notice, so the gaps stay: the
    # stretch gives no observation, so it can make no false measurement, and withholding the
    # gaps of every printout whose page header holds "|" would hide its real gaps (user,
    # 2026-11-12, G1 question 1).
    "pipe_text",
]
type ReportCode = ErrorCode | NoticeCode

ERROR_CODES: Final = frozenset(
    {
        "convention",
        "key_line",
        "cell_count",
        "empty_cell",
        "time_order",
        "clock_change",
        "frequency_overlap",
        "order_columns",
        "order_time",
        "column_head",
        "too_long",
        "no_value",
        "unparsed",
    }
)
# Errors that void a table, a row or a cell, or cut the work or the report: with any of
# them the gaps and the longest intervals are withheld, because what was voided could hold
# the round or the measurement (review 3r S3).
VOIDING_CODES: Final = frozenset(
    {
        "column_head",
        "time_order",
        "clock_change",
        "cell_count",
        "empty_cell",
        "too_long",
        "no_value",
    }
)

type CorrectionField = Literal["reason", "date", "person"]


def parameter_key(parameter_id: str) -> str:
    """The parameter part of a computed id: the parameter id without ``par.``."""
    return parameter_id.removeprefix("par.")


def local_stamp(at: datetime, zone: tzinfo) -> str:
    """The time part of a computed id: ``YYYYMMDDHHMM`` of ``at`` on the case's clock.

    A due round is computed in elapsed time from its spec's start, so its offset is the
    start's; read on the case's clock, a round after a clock change shows the hour the ward
    clock shows (ingest-v1 3.4: "the due time on the local clock"). In the autumn change two
    rounds can show one wall-clock time: the second gets a ``b``, as timetables write 2A and
    2B, so that the id stays unique."""
    local = at.astimezone(zone)
    return f"{local:%Y%m%d%H%M}" + ("b" if local.fold else "")


class ReportItem(CaseBase):
    """A finding about the source, by code and position only (1-based line, and code point
    column in that line). ``minutes`` is the delay of an ``entry_delay``; ``fields`` the
    parts a ``correction`` has."""

    code: ReportCode
    line: int = Field(ge=1)
    column: int = Field(ge=1)
    parameter_id: Annotated[str, Field(max_length=128)] | None = None
    minutes: int | None = None
    fields: tuple[CorrectionField, ...] | None = None

    @property
    def is_error(self) -> bool:
        return self.code in ERROR_CODES


class Period(CaseBase):
    """``Okres karty``: the period the file covers, both times as written. Every use excludes
    the end: a spec, a due round or an order window stops before it (3.2.9)."""

    start: AwareDatetime
    end: AwareDatetime
    span: TextSpan


class FrequencySpec(CaseBase):
    """One spec of ``Zlecona częstość pomiarów`` (3.2.9), after the label lookup.
    ``every_minutes`` is ``None`` for ``rano i wieczorem``. The spec runs from ``start``
    (included) to ``end`` (excluded), cut at the end of the period."""

    index: int = Field(ge=1)
    parameter_ids: tuple[str, ...]
    every_minutes: int | None
    start: AwareDatetime
    end: AwareDatetime
    span: TextSpan


class ColumnRef(CaseBase):
    """A column of the time axis: its head and the observations in it."""

    time: CitedTimeStamp
    observation_ids: tuple[Id, ...]


class MissedRound(CaseBase):
    """A due round whose window holds no filled column: no column at all (``no_column``,
    the electronic case) or only columns with nothing measured (``empty_column``, a paper
    column left empty). ``before`` and ``after`` are the nearest columns outside the window,
    so that a candidate deviation can rest on their observations."""

    id: Id  # <prefix>.mr.f<spec>.<due>
    kind: Literal["missed_round"] = "missed_round"
    subtype: Literal["no_column", "empty_column"]
    spec: int
    parameter_ids: tuple[str, ...]
    due: AwareDatetime
    window_start: AwareDatetime
    window_end: AwareDatetime
    before: ColumnRef | None
    after: ColumnRef | None
    empty_columns: tuple[ColumnRef, ...] = ()


class NotMeasured(CaseBase):
    """A due round whose window has a filled column, but the parameter is „—” in every
    column of the window: the printed „—”, never a missed round."""

    id: Id  # <prefix>.nm.<parameter>.<due>
    kind: Literal["not_measured"] = "not_measured"
    spec: int
    parameter_id: str
    due: AwareDatetime
    window_start: AwareDatetime
    window_end: AwareDatetime
    observation_ids: tuple[Id, ...]


class NotCharted(CaseBase):
    """A parameter of a spec with no row in the file; it is not checked further."""

    id: Id  # <prefix>.nc.<parameter>
    kind: Literal["not_charted"] = "not_charted"
    spec: int
    parameter_id: str


type ComputedGap = Annotated[MissedRound | NotMeasured | NotCharted, Field(discriminator="kind")]


class LongestInterval(CaseBase):
    """The longest stretch between two consecutive columns that measure a parameter, in
    minutes, from the start of one column's time to the start of the next."""

    id: Id  # <prefix>.li.<parameter>
    parameter_id: str
    minutes: int = Field(ge=0)
    start: Id
    end: Id


class EntryDelay(CaseBase):
    """The minutes from a column's head to the time in its ``Wpisano`` cell, negative when the
    entry came first; in every grid with clock heads that has a ``Wpisano`` row (G1, OAiIT,
    G4). ``observation_id`` is the ``Wpisano`` cell, so its column is the column's.

    The structured twin of the report's ``entry_delay`` item, which stays as it was: the
    rendering prints the delay after the cell, so that the model reads it instead of
    subtracting two times (user, D11 (a), 2026-10-27). A ``Wpisano`` that is no time, or that
    falls in a clock change, gives none."""

    observation_id: Id
    minutes: int


class WithheldPart(CaseBase):
    """A part of an order sheet (G2) whose due-dose checks were not computed because an error
    voided it, so that it does not simply vanish from the result. ``table``: a whole table
    gave nothing (a bad header row or day head, or the cell bound). ``order``: one order row,
    which either gave nothing (``cell_count``, a bad ``Nr``, ``order_time``, ``too_long``) or
    lost its due-dose checks to an error in one of its cells while keeping its observations
    and per-entry checks. ``table`` and ``row`` count from 1 as in observation ids (``row`` is
    ``None`` for a table); ``line`` is the 1-based source line of the table's header row or of
    the order's row, so the part can be found without observations."""

    part: Literal["table", "order"]
    table: int = Field(ge=1)
    row: int | None = Field(default=None, ge=1)
    line: int = Field(ge=1)


type OrderCheckKind = Literal[
    "not_executed",
    "recorded_not_given",
    "executed_outside_window",
    "executed_more_than_once",
    "unsigned",
    "execution_without_time",
    "verbal_order",
    "verbal_unsigned",
]

# The two letters of each check kind in a check's id (ingest-v1 3.4).
CHECK_CODES: Final[dict[OrderCheckKind, str]] = {
    "not_executed": "ne",
    "recorded_not_given": "rn",
    "executed_outside_window": "ow",
    "executed_more_than_once": "em",
    "unsigned": "us",
    "execution_without_time": "wt",
    "verbal_order": "vo",
    "verbal_unsigned": "vu",
}


class OrderCheck(CaseBase):
    """A check of an order sheet (3.4.4). ``order_id`` is the observation of the order's
    ``Zlecenie`` cell, or of its ``Zlecono`` cell when ``Zlecenie`` gave nothing (an error):
    every row that gives a check has a ``Zlecono`` observation, so the id always names an
    observation of the result. ``observation_ids`` are the cells the check is about. ``due`` is the
    dose or order time a ``not_executed`` refers to; ``minutes`` the delay of a verbal order
    to its write-up; ``reason`` the span of a ``nie podano`` reason.

    ``id`` is ``<prefix>.<code>.t<table>r<row>.<due>`` when the check has a due time, else
    ``<prefix>.<code>.t<table>r<row>.c<column>[e<entry>]`` after the first cell it names. The
    order's row goes into it, not its ``Nr``: a repeated ``Nr`` is only a notice."""

    id: Id
    kind: OrderCheckKind
    order_id: Id
    observation_ids: tuple[Id, ...] = ()
    due: AwareDatetime | None = None
    minutes: int | None = None
    reason: TextSpan | None = None


class GridResult(CaseBase):
    source_id: Id
    component: Literal["grid-parser-v1"] = COMPONENT
    convention: Convention | None
    observations: tuple[Observation, ...] = ()
    text_segments: tuple[TextSpan, ...] = ()
    period: Period | None = None
    specs: tuple[FrequencySpec, ...] = ()
    gaps: tuple[ComputedGap, ...] = ()
    longest_intervals: tuple[LongestInterval, ...] = ()
    entry_delays: tuple[EntryDelay, ...] = ()
    order_checks: tuple[OrderCheck, ...] = ()
    # True when errors stopped the gap computation: then "no gap" means "not computed". In
    # G1, OAiIT, G3 and G4 also after a key line or spec that could not be used; in G2 when
    # the file has no valid period, so no dose is due.
    gaps_withheld: bool = False
    # G2 only: the tables and order rows whose due-dose checks an error withheld.
    withheld: tuple[WithheldPart, ...] = ()
    report: tuple[ReportItem, ...] = ()

    @property
    def errors(self) -> tuple[ReportItem, ...]:
        return tuple(item for item in self.report if item.is_error)

    @property
    def notices(self) -> tuple[ReportItem, ...]:
        return tuple(item for item in self.report if not item.is_error)
