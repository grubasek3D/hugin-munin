"""Convention G2: the physician order sheet (style sheet 3.4).

One row per order: ``Nr | Zlecenie | Godz. podania | Zlecono | Odstawiono`` and one column per
day. The order's four cells take the order time as their time (3.4.3); each entry of a day
cell is an observation of its own, with its own span. The execution checks of 3.4.4 are
computed against the order window and the planned hours.
"""

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Final

from hugin.case.model import Observation
from hugin.case.values import SHORT_CHARS, ByTool, CitedTimeStamp, RoleRef
from hugin.grid.cells import (
    BLANK,
    MAX_CELL_CHARS,
    Cell,
    Entry,
    GridText,
    Line,
    Parameter,
    Table,
    check_value,
    is_blank,
    is_empty,
    is_signature,
    lexicon,
    parse_clock,
    parse_date,
    parse_datetime,
    read_entry,
    row_cells,
    split_cells,
)
from hugin.grid.result import (
    CHECK_CODES,
    COMPONENT,
    OrderCheck,
    OrderCheckKind,
    Period,
    WithheldPart,
    local_stamp,
)

ORDER_NUMBER = re.compile(r"Z-\d{1,4}", re.ASCII)
_DT = r"\d{2}\.\d{2}\.\d{4} \d{1,2}:\d{2}"
_ZLECONO = re.compile(
    rf"(?P<time>{_DT})(?P<verbal> ustnie(?:, wpisano (?P<written>{_DT}))?)?(?: (?P<sig>.+))?",
    re.ASCII,
)
_ODSTAWIONO = re.compile(rf"(?P<time>{_DT})(?: (?P<sig>.+))?", re.ASCII)
_HOURS = re.compile(r"\d{1,2}:\d{2}(?:, \d{1,2}:\d{2})*", re.ASCII)
# 3.4.2: a time, "nie podano" with an optional reason, a signature; each optional, in order.
_ENTRY = re.compile(
    rf"(?:(?P<time>{_DT}|\d{{1,2}}:\d{{2}})(?: |$))?"
    r"(?:(?P<not_given>nie podano)(?: \((?P<reason>[^();]*)\))?(?: |$))?"
    r"(?P<sig>.+)?",
    re.ASCII,
)
AS_NEEDED: Final = "doraźnie"
ONCE: Final = "jednorazowo"
FIXED_HEADERS: Final = ("Nr", "Zlecenie", "Godz. podania", "Zlecono", "Odstawiono")


@dataclass
class _Entry:
    """One entry of a day cell, read."""

    observation_id: str
    cell: Cell
    blank: bool
    at: datetime | None = None  # its own time, when it gives one
    signed: bool = False
    not_given: bool = False
    reason: Cell | None = None


@dataclass
class _Day:
    index: int  # 0-based day column
    day: date
    stamp: CitedTimeStamp
    blank_id: str | None = None  # the observation of a day cell „—”
    entries: list[_Entry] = field(default_factory=list)
    cell: Cell | None = None


@dataclass
class OrderSheet:
    observations: list[Observation] = field(default_factory=list)
    checks: list[OrderCheck] = field(default_factory=list)
    # Tables and order rows whose due-dose checks an error withheld (user, 2026-10-27): a
    # voided part is marked, so that it does not simply vanish from the result.
    withheld: list[WithheldPart] = field(default_factory=list)

    def withhold_table(self, table: Table) -> None:
        self.withheld.append(
            WithheldPart(part="table", table=table.index, line=table.header.number)
        )

    def withhold_order(self, table: Table, row: int, line: Line) -> None:
        self.withheld.append(
            WithheldPart(part="order", table=table.index, row=row, line=line.number)
        )


def read_order_sheet(source: GridText, tables: list[Table], period: Period | None) -> OrderSheet:
    sheet = OrderSheet()
    previous: date | None = None
    numbers: set[str] = set()
    for position, table in enumerate(tables):
        header = split_cells(table.header)
        if not source.take_cells(table, len(header)):
            for skipped in tables[position:]:  # this table and every later one give nothing
                sheet.withhold_table(skipped)
            break
        if tuple(cell.text for cell in header[:5]) != FIXED_HEADERS:
            source.add("order_columns", table.header.start)
            sheet.withhold_table(table)
            continue
        days = _days(source, header[5:], previous)
        if days is None:
            sheet.withhold_table(table)
            continue
        if days:
            previous = days[-1].day
        for number, line in enumerate(table.rows, start=1):
            cells = row_cells(source, line, len(header))
            withheld = cells is None or _Order(
                source, sheet, table.index, number, cells, days, period
            ).read(numbers)
            if withheld:
                sheet.withhold_order(table, number, line)
    return sheet


def _days(source: GridText, heads: list[Cell], previous: date | None) -> list[_Day] | None:
    days: list[_Day] = []
    for index, cell in enumerate(heads):
        day = parse_date(cell.text)
        if day is None:
            source.add("column_head", cell.start)
            return None
        if previous is not None and day <= previous:
            source.add("time_order", cell.start)
            return None
        stamp = source.day(cell.start, cell.end, day)
        if stamp is None:
            source.add("clock_change", cell.start)
            return None
        previous = day
        days.append(_Day(index, day, stamp))
    return days


class _Order:
    """One row of the sheet: its observations and its checks."""

    def __init__(
        self,
        source: GridText,
        sheet: OrderSheet,
        table: int,
        number: int,
        cells: list[Cell],
        days: list[_Day],
        period: Period | None,
    ) -> None:
        self.source, self.sheet, self.cells, self.period = source, sheet, cells, period
        self.days = [_Day(d.index, d.day, d.stamp) for d in days]
        self.prefix = f"{source.id_prefix}.t{table}.r{number}"
        # The order's table and row in a check's id (ingest-v1 3.4), not its Nr.
        self.row_key = f"t{table}r{number}"
        lex = lexicon()
        ids = dict(lex.order_columns)
        self.ids = [ids[header] for header in FIXED_HEADERS[1:]]
        self.execution = lex.execution_id
        self.label = cells[0].text
        # The observation that names the order in its checks: the Zlecenie cell, or the
        # Zlecono cell when Zlecenie gave nothing (set in ``read``, before any check).
        self.order_id = self.oid(1)

    def oid(self, column: int, entry: int | None = None) -> str:
        return f"{self.prefix}.c{column}" + ("" if entry is None else f".e{entry}")

    def add(
        self,
        column: int,
        entry_number: int | None,
        cell: Cell,
        entry: Entry,
        at: CitedTimeStamp,
        author: RoleRef | None,
    ) -> str:
        observation = Observation(
            observation_id=self.oid(column, entry_number),
            cell=self.source.span(cell.start, cell.end),
            time=at,
            parameter=self.label,
            parameter_id=self.ids[column - 1] if column <= len(self.ids) else self.execution,
            value=entry.value.text,
            author=author,
            corrections=entry.corrections,
            produced_by=ByTool(component=COMPONENT),
        )
        self.sheet.observations.append(observation)
        return observation.observation_id

    def check(self, kind: OrderCheckKind, *ids: str, **fields: object) -> None:
        self.sheet.checks.append(
            OrderCheck.model_validate(
                {
                    "id": self.check_id(kind, ids, fields.get("due")),
                    "kind": kind,
                    "order_id": self.order_id,
                    "observation_ids": ids,
                    **fields,
                }
            )
        )

    def check_id(self, kind: OrderCheckKind, ids: tuple[str, ...], due: object) -> str:
        """The check's stable id: the due time on the case's clock when it has one, else the
        first cell it names (``c<column>[e<entry>]``). One check per kind, row and due time or
        cell, so the id is unique in the result."""
        if isinstance(due, datetime):
            tail = local_stamp(due, self.source.zone)
        else:
            first = ids[0] if ids else self.order_id
            tail = first.removeprefix(f"{self.prefix}.").replace(".", "")
        return f"{self.source.id_prefix}.{CHECK_CODES[kind]}.{self.row_key}.{tail}"

    # --- the row ---------------------------------------------------------------------------

    def read(self, numbers: set[str]) -> bool:
        """Read the row; ``True`` when an error withheld its due-dose checks, whether the row
        gave nothing or lost only those checks."""
        source, cells = self.source, self.cells
        nr = cells[0]
        if not nr.text:
            source.add("empty_cell", nr.start)
            return True
        if len(nr.text) > SHORT_CHARS or any(len(c.text) > MAX_CELL_CHARS for c in cells):
            source.add("too_long", nr.start)
            return True
        if not ORDER_NUMBER.fullmatch(nr.text):
            source.add("unknown_label", nr.start)
        if nr.text in numbers:
            source.add("duplicate_label", nr.start)
        numbers.add(nr.text)
        errors = source.errors
        ordered = self._ordered()
        if ordered is None:
            return True
        entry, order_at, stamp, author, verbal, written = ordered
        text = self._entry(1, cells[1])
        if text is not None:
            check_value(source, text.value, Parameter(self.ids[0], "order", "tekst", None))
            self.add(1, None, cells[1], text, stamp, author)
        hours = self._hours(stamp, author)
        zlecono = self.add(3, None, cells[3], entry, stamp, author)
        if text is None:
            self.order_id = zlecono  # never name an observation the row did not give
        stop_at = self._stopped(stamp)
        if verbal:
            minutes = None if written is None else _minutes(written - order_at)
            self.check("verbal_order", zlecono, minutes=minutes)
            if author is None:
                self.check("verbal_unsigned", zlecono)
        window = self._window(order_at, stop_at)
        self._executions(hours)
        self._planned_clock(hours)
        # A cell of the row voided by an error could hold the plan or the execution: then no
        # dose of this order is judged due, missed or outside its window (review 3r S3).
        voided = source.errors > errors
        self._checks(hours, order_at, None if voided else window)
        return voided

    def _entry(self, column: int, cell: Cell) -> Entry | None:
        if is_empty(cell.text):
            self.source.add("empty_cell", cell.start, self.ids[column - 1])
            return None
        return read_entry(self.source, cell, self.ids[column - 1])

    def _ordered(
        self,
    ) -> tuple[Entry, datetime, CitedTimeStamp, RoleRef | None, bool, datetime | None] | None:
        """The ``Zlecono`` cell: order time, verbal flag, write-up time, signature. Without an
        order time the row gives nothing (``order_time``)."""
        source, cell = self.source, self.cells[3]
        entry = self._entry(3, cell)
        value = None if entry is None else entry.value
        match = None if value is None else _ZLECONO.fullmatch(value.text)
        naive = None if match is None else parse_datetime(match.group("time"))
        if entry is None or value is None or match is None or naive is None:
            source.add("order_time", cell.start, self.ids[2])
            return None
        order_at = source.local(naive)
        if order_at is None:
            source.add("clock_change", value.start, self.ids[2])
            return None
        start = value.start + match.start("time")
        stamp = source.minute(start, start + len(match.group("time")), order_at, "stated_in_text")
        author = self._signature(value, match, self.ids[2])
        written = None
        if match.group("written"):
            naive_written = parse_datetime(match.group("written"))
            written = None if naive_written is None else source.local(naive_written)
            if written is None:
                source.add("value_shape", value.start + match.start("written"), self.ids[2])
        return entry, order_at, stamp, author, match.group("verbal") is not None, written

    def _signature(self, value: Cell, match: re.Match[str], pid: str) -> RoleRef | None:
        signature = match.group("sig")
        if signature is None:
            return None
        if not is_signature(signature):
            self.source.add("signature", value.start + match.start("sig"), pid)
        return RoleRef(as_written=signature)

    def _hours(
        self, stamp: CitedTimeStamp, author: RoleRef | None
    ) -> str | list[tuple[time, Cell]]:
        """``Godz. podania``: the planned hours with their cells, or the mode (``doraźnie``,
        ``jednorazowo``, „—”). A cell of another shape plans nothing (``value_shape``)."""
        source, cell = self.source, self.cells[2]
        if is_empty(cell.text):
            source.add("empty_cell", cell.start, self.ids[1])
            return BLANK
        if len(cell.text) > SHORT_CHARS:  # the case model's bound (review 3r S2)
            source.add("too_long", cell.start, self.ids[1])
            return BLANK
        # No corrections in this cell (3.4.2): its whole text is the value.
        entry = Entry((), cell)
        self.add(2, None, cell, entry, stamp, author)
        if is_blank(cell.text):
            return BLANK
        if cell.text in (AS_NEEDED, ONCE):
            return cell.text
        hours = planned_hours(cell)
        if hours is None:
            source.add("value_shape", cell.start, self.ids[1])
            return BLANK
        return hours

    def _stopped(self, stamp: CitedTimeStamp) -> datetime | None:
        """``Odstawiono``: „—”, or a time and an optional signature."""
        source, cell = self.source, self.cells[4]
        entry = self._entry(4, cell)
        if entry is None:
            return None
        value = entry.value
        if is_blank(value.text):
            self.add(4, None, cell, entry, stamp, None)
            return None
        match = _ODSTAWIONO.fullmatch(value.text)
        naive = None if match is None else parse_datetime(match.group("time"))
        stop_at = None if naive is None else source.local(naive)
        if match is None or stop_at is None:
            source.add("value_shape", value.start, self.ids[3])
            self.add(4, None, cell, entry, stamp, None)
            return None
        start = value.start + match.start("time")
        at = source.minute(start, start + len(match.group("time")), stop_at, "stated_in_text")
        self.add(4, None, cell, entry, at, self._signature(value, match, self.ids[3]))
        return stop_at

    def _window(
        self, order_at: datetime, stop_at: datetime | None
    ) -> tuple[datetime, datetime] | None:
        """From the order time (never before the period) to the stop or the period's end;
        ``None`` without a period (reported ``key_line``): then nothing is due."""
        if self.period is None:
            return None
        # The period's end is excluded, as for the frequency (review 3r B1).
        end = self.period.end
        if stop_at is not None:
            end = min(end, stop_at)
        return max(order_at, self.period.start), end

    # --- day cells -------------------------------------------------------------------------

    def _executions(self, hours: str | list[tuple[time, Cell]]) -> None:
        for day in self.days:
            column = 5 + day.index
            cell = self.cells[column]
            day.cell = cell
            if is_empty(cell.text):
                self.source.add("empty_cell", cell.start, self.execution)
                continue
            if is_blank(cell.text):
                day.blank_id = self.add(column, 1, cell, Entry((), cell), day.stamp, None)
                continue
            pieces = split_entries(cell)
            matched = isinstance(hours, list) and len(pieces) == len(hours)
            if isinstance(hours, list) and not matched:
                self.source.add("entry_count", cell.start, self.execution)
            for number, piece in enumerate(pieces, start=1):
                planned = hours[number - 1] if matched and isinstance(hours, list) else None
                self._entry_of(day, column, number, piece, planned)

    def _entry_of(
        self, day: _Day, column: int, number: int, piece: Cell, planned: tuple[time, Cell] | None
    ) -> None:
        source = self.source
        oid = self.oid(column, number)
        if is_empty(piece.text):
            source.add("empty_cell", piece.start, self.execution)
            return
        entry = read_entry(source, piece, self.execution)
        if entry is None:
            return
        value = entry.value
        read = _Entry(oid, piece, blank=is_blank(value.text))
        stamp: CitedTimeStamp | None = None
        author = None
        match = None if read.blank else _ENTRY.fullmatch(value.text)
        if match is not None:
            stamp = self._entry_time(day, value, match)
            read.at = None if stamp is None else stamp.start
            author = self._signature(value, match, self.execution)
            read.signed = author is not None
            read.not_given = match.group("not_given") is not None
            if match.group("reason"):
                start = value.start + match.start("reason")
                read.reason = Cell(start, match.group("reason"))
        if stamp is None and planned is not None:
            hour, hour_cell = planned
            at = source.local(datetime.combine(day.day, hour))
            if at is not None:
                stamp = source.minute(hour_cell.start, hour_cell.end, at, "derived")
        self.add(column, number, piece, entry, stamp or day.stamp, author)
        day.entries.append(read)

    def _entry_time(self, day: _Day, value: Cell, match: re.Match[str]) -> CitedTimeStamp | None:
        written = match.group("time")
        if written is None:
            return None
        start = value.start + match.start("time")
        naive = parse_datetime(written)
        basis = "stated_in_text"
        if naive is None:
            clock = parse_clock(written)
            if clock is None:
                self.source.add("value_shape", start, self.execution)
                return None
            naive, basis = datetime.combine(day.day, clock), "derived"
        at = self.source.local(naive)
        if at is None:
            self.source.add("clock_change", start, self.execution)
            return None
        return self.source.minute(start, start + len(written), at, basis)

    # --- checks (3.4.4) ---------------------------------------------------------------------

    def _checks(
        self,
        hours: str | list[tuple[time, Cell]],
        order_at: datetime,
        window: tuple[datetime, datetime] | None,
    ) -> None:
        executions = self._entry_checks()
        if window is None:
            return
        start, end = window
        if isinstance(hours, list):
            self._planned(hours, start, end)
        elif hours == ONCE:
            if start <= order_at < end and not executions:
                cells = [d.blank_id for d in self.days if d.blank_id]
                cells += [e.observation_id for d in self.days for e in d.entries]
                self.check("not_executed", *cells, due=order_at)
            if len(executions) > 1:
                self.check("executed_more_than_once", *(e.observation_id for e in executions))
        else:
            for entry in executions:
                if entry.at is not None and not start <= entry.at < end:
                    self.check("executed_outside_window", entry.observation_id)

    def _entry_checks(self) -> list[_Entry]:
        """Checks of each entry on its own; returns the executions (not „—”, not „nie
        podano”). A „nie podano” entry is not an execution, so it is not checked for time."""
        executions: list[_Entry] = []
        for entry in (entry for day in self.days for entry in day.entries if not entry.blank):
            if not entry.signed:
                self.check("unsigned", entry.observation_id)
            if entry.not_given:
                reason = None
                if entry.reason is not None:
                    reason = self.source.span(entry.reason.start, entry.reason.end)
                self.check("recorded_not_given", entry.observation_id, reason=reason)
                continue
            if entry.at is None:
                self.check("execution_without_time", entry.observation_id)
            executions.append(entry)
        return executions

    def _planned_clock(self, hours: str | list[tuple[time, Cell]]) -> None:
        """A planned hour that does not exist, or exists twice, on a day of the sheet (a
        clock change, ``local`` gives None) is ``clock_change``, as an entry's own time is:
        the row's due-dose checks are withheld. Without it the dose was never due, and a
        signed entry for it read as executed outside the window (review F8, 2026-11-17)."""
        if not isinstance(hours, list):
            return
        for day in self.days:
            for hour, cell in hours:
                if self.source.local(datetime.combine(day.day, hour)) is None:
                    self.source.add("clock_change", cell.start, self.ids[1])

    def _planned(self, hours: list[tuple[time, Cell]], start: datetime, end: datetime) -> None:
        for day in self.days:
            matched = len(day.entries) == len(hours)
            for index, (hour, _) in enumerate(hours):
                dose = self.source.local(datetime.combine(day.day, hour))
                due = dose is not None and start <= dose < end
                if day.blank_id is not None:
                    if due:
                        self.check("not_executed", day.blank_id, due=dose)
                    continue
                if not matched:
                    continue  # entry_count: the entries are matched to no hour
                entry = day.entries[index]
                if entry.blank and due:
                    self.check("not_executed", entry.observation_id, due=dose)
                elif not due and entry.signed and not entry.blank and not entry.not_given:
                    self.check("executed_outside_window", entry.observation_id, due=dose)


def planned_hours(cell: Cell) -> list[tuple[time, Cell]] | None:
    """The planned hours of a ``Godz. podania`` cell, each with the cell of its own text, or
    ``None`` when the cell is no list of strictly increasing ``H:MM`` (3.4.2). The parser and
    the rendering (``grid-render-v1``, the planned hour before an entry) read a plan by this
    one rule."""
    if not _HOURS.fullmatch(cell.text):
        return None
    hours: list[tuple[time, Cell]] = []
    offset = cell.start
    for piece in cell.text.split(", "):
        clock = parse_clock(piece)
        if clock is None:
            return None
        hours.append((clock, Cell(offset, piece)))
        offset += len(piece) + 2
    clocks = [hour for hour, _ in hours]
    return hours if clocks == sorted(set(clocks)) else None


def written_up(zlecono: str) -> bool:
    """Whether the current value of a ``Zlecono`` cell says when a verbal order was written up
    (``ustnie, wpisano <time>``), readable or not: the rendering tells a write-up time that is
    missing from one it cannot read, which the check alone does not."""
    match = _ZLECONO.fullmatch(zlecono)
    return match is not None and match.group("written") is not None


def split_entries(cell: Cell) -> list[Cell]:
    """The entries of a day cell, split on ``; `` outside brackets, each without the spaces
    at its ends, as a cell is (3.2.3; review 3r S4)."""
    pieces: list[Cell] = []
    depth, start, index, text = 0, 0, 0, cell.text
    while index < len(text):
        char = text[index]
        if char == "[":
            depth += 1
        elif char == "]":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith("; ", index):
            pieces.append(_stripped(cell.start + start, text[start:index]))
            start = index = index + 2
            continue
        index += 1
    pieces.append(_stripped(cell.start + start, text[start:]))
    return pieces


def _stripped(start: int, piece: str) -> Cell:
    lead = len(piece) - len(piece.lstrip(" "))
    return Cell(start + lead, piece.strip(" "))


def _minutes(delta: timedelta) -> int:
    return round(delta.total_seconds() / 60)
