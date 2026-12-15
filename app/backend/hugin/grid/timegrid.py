"""Grids whose columns are the time axis: G1 (and the OAiIT variant), G3 and G4.

Each column is one round; each data cell one observation, whose time is its column head and
whose author is the column's ``Podpis`` (3.2.4, 3.2.7). The ordered frequency is checked
round by round (3.2.9): a due window with no filled column is a missed round, a filled
window with „—” for a parameter is ``not_measured``, a parameter with no row is
``not_charted``.
"""

import bisect
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from itertools import pairwise
from typing import Final, Literal

from hugin.case.model import Observation
from hugin.case.values import SHORT_CHARS, ByTool, CitedTimeStamp, RoleRef
from hugin.grid.cells import (
    MAX_CELL_CHARS,
    Cell,
    Entry,
    GridText,
    Label,
    Parameter,
    Table,
    check_unit,
    check_value,
    is_blank,
    is_empty,
    lexicon,
    parse_datetime,
    parse_label,
    read_entry,
    row_cells,
    split_cells,
)
from hugin.grid.result import (
    COMPONENT,
    ColumnRef,
    ComputedGap,
    EntryDelay,
    FrequencySpec,
    LongestInterval,
    MissedRound,
    NotCharted,
    NotMeasured,
    Period,
    local_stamp,
    parameter_key,
)

PODPIS: Final = "par.podpis"
WPISANO: Final = "par.wpisano"
_PART_HEAD = re.compile(r"(\d{2}\.\d{2}\.\d{4}) (rano|wieczór)", re.ASCII)
_PARTS: Final = ("rano", "wieczór")

type Head = Literal["datetime", "date_part_of_day"]


@dataclass
class Column:
    """One round of the time axis and what its cells hold, by parameter id."""

    table: int
    head: Cell
    time: CitedTimeStamp
    key: tuple[datetime, int]  # orders the axis: the start in UTC, then the part of the day
    ids: list[str] = field(default_factory=list)
    cells: dict[str, list[str]] = field(default_factory=dict)
    measured: dict[str, list[str]] = field(default_factory=dict)
    filled: bool = False

    @property
    def start(self) -> datetime:
        assert self.time.start is not None  # every head has a start
        return self.time.start

    def ref(self) -> ColumnRef:
        return ColumnRef(time=self.time, observation_ids=tuple(self.ids))


@dataclass
class TimeGrid:
    observations: list[Observation] = field(default_factory=list)
    columns: list[Column] = field(default_factory=list)
    # Parameter ids with a row in the file, and the role of each.
    charted: dict[str, str] = field(default_factory=dict)
    delays: list[EntryDelay] = field(default_factory=list)


def read_time_grid(source: GridText, tables: Sequence[Table], label: str, head: Head) -> TimeGrid:
    grid = TimeGrid()
    unknown: set[str] = set()
    first_rows: tuple[str, ...] | None = None
    previous: tuple[datetime, int] | None = None
    for table in tables:
        if not source.take_cells(table, len(split_cells(table.header))):
            break
        columns = _columns(source, table, label, head, previous)
        if columns is None:
            continue
        previous = columns[-1].key if columns else previous
        rows = _rows(source, table, len(columns) + 1, unknown)
        signature = tuple(cells[0].text for _, lab, cells in rows if not _is_class(lab))
        if first_rows is None:
            first_rows = signature
        elif signature != first_rows:
            source.add("rows_differ", table.header.start)
        _observations(source, grid, table, columns, rows, head)
        grid.columns.extend(columns)
    return grid


def _is_class(label: Label) -> bool:
    return label.parameter is not None and label.parameter.role == "class"


def _columns(
    source: GridText,
    table: Table,
    label: str,
    head: Head,
    previous: tuple[datetime, int] | None,
) -> list[Column] | None:
    """The columns of a table, or ``None`` when its header breaks the grammar (the table
    then gives no observations)."""
    cells = split_cells(table.header)
    if cells[0].text != label:
        source.add("column_head", cells[0].start)
        return None
    columns: list[Column] = []
    for cell in cells[1:]:
        column = _column(source, table.index, cell, head)
        if column is None:
            return None
        if previous is not None and column.key <= previous:
            source.add("time_order", cell.start)
            return None
        previous = column.key
        columns.append(column)
    return columns


def _column(source: GridText, table: int, cell: Cell, head: Head) -> Column | None:
    if head == "datetime":
        naive = parse_datetime(cell.text)
        if naive is None:
            source.add("column_head", cell.start)
            return None
        at = source.local(naive)
        if at is None:
            source.add("clock_change", cell.start)
            return None
        stamp = source.minute(cell.start, cell.end, at, "stated_in_text")
        return Column(table, cell, stamp, (at, 0))
    match = _PART_HEAD.fullmatch(cell.text)
    day = None if match is None else _date(match.group(1))
    if match is None or day is None:
        source.add("column_head", cell.start)
        return None
    part = match.group(2)
    bounds = part_bounds(source, day, part)
    if bounds is None:
        source.add("clock_change", cell.start)
        return None
    stamp = CitedTimeStamp(
        as_written=cell.text,
        start=bounds[0],
        end=bounds[1],
        precision="part_of_day",
        basis="stated_in_text",
        span=source.span(cell.start, cell.end),
    )
    return Column(table, cell, stamp, (bounds[0], _PARTS.index(part)))


def _date(text: str) -> date | None:
    naive = parse_datetime(f"{text} 0:00")
    return None if naive is None else naive.date()


def part_bounds(source: GridText, day: date, part: str) -> tuple[datetime, datetime] | None:
    """The first and the last second of a part of the day (both included), on the case's
    clock (bounds from the parameter list, LOCAL)."""
    first, last = lexicon().parts_of_day[part]
    start = source.local(datetime.combine(day, first))
    end = source.local(datetime.combine(day, last.replace(second=59)))
    if start is None or end is None:
        return None
    return start, end


type Row = tuple[int, Label, list[Cell]]


def _rows(source: GridText, table: Table, width: int, unknown: set[str]) -> list[Row]:
    rows: list[Row] = []
    seen: set[str] = set()
    for number, line in enumerate(table.rows, start=1):
        cells = row_cells(source, line, width)
        if cells is None:
            continue
        first = cells[0]
        if not first.text:
            source.add("empty_cell", first.start)
            continue
        if len(first.text) > SHORT_CHARS:
            source.add("too_long", first.start)
            continue
        label = parse_label(first)
        pid = None if label.parameter is None else label.parameter.id
        if label.parameter is None and label.text not in unknown:
            unknown.add(label.text)
            source.add("unknown_label", first.start)
        check_unit(source, label, first.start)
        if label.text in seen:
            source.add("duplicate_label", first.start, pid)
        seen.add(label.text)
        rows.append((number, label, cells))
    return rows


def _observations(
    source: GridText,
    grid: TimeGrid,
    table: Table,
    columns: list[Column],
    rows: list[Row],
    head: Head,
) -> None:
    entries = _entries(source, rows)
    authors = _authors(source, rows, entries, len(columns))
    for number, label, cells in rows:
        parameter = label.parameter
        if parameter is not None:
            grid.charted.setdefault(parameter.id, parameter.role)
        for index, column in enumerate(columns):
            entry = entries.get((number, index))
            if entry is None:
                continue
            measured = check_value(source, entry.value, parameter)
            observation = Observation(
                observation_id=f"{source.id_prefix}.t{table.index}.r{number}.c{index + 1}",
                cell=source.span(cells[index + 1].start, cells[index + 1].end),
                time=column.time,
                parameter=label.text,
                parameter_id=None if parameter is None else parameter.id,
                value=entry.value.text,
                unit=label.unit,
                author=authors[index],
                corrections=entry.corrections,
                produced_by=ByTool(component=COMPONENT),
            )
            grid.observations.append(observation)
            column.ids.append(observation.observation_id)
            if parameter is not None:
                _record(column, parameter, observation.observation_id, measured)
                if parameter.id == WPISANO and measured and head == "datetime":
                    minutes = _entry_delay(source, column, entry)
                    if minutes is not None:
                        grid.delays.append(
                            EntryDelay(observation_id=observation.observation_id, minutes=minutes)
                        )


def _entries(source: GridText, rows: list[Row]) -> dict[tuple[int, int], Entry]:
    """Every data cell read, by (row number, column index); cells that give nothing are
    reported and left out."""
    entries: dict[tuple[int, int], Entry] = {}
    for number, label, cells in rows:
        pid = None if label.parameter is None else label.parameter.id
        for index, cell in enumerate(cells[1:]):
            if len(cell.text) > MAX_CELL_CHARS:
                source.add("too_long", cell.start, pid)
                continue
            if is_empty(cell.text):
                source.add("empty_cell", cell.start, pid)
                continue
            entry = read_entry(source, cell, pid)
            if entry is not None:
                entries[number, index] = entry
    return entries


def _record(column: Column, parameter: Parameter, observation_id: str, measured: bool) -> None:
    """A measured cell fills its column only in a measurement row (3.2.9)."""
    column.cells.setdefault(parameter.id, []).append(observation_id)
    if measured:
        column.measured.setdefault(parameter.id, []).append(observation_id)
        if parameter.role == "measurement":
            column.filled = True


def _authors(
    source: GridText, rows: list[Row], entries: dict[tuple[int, int], Entry], width: int
) -> list[RoleRef | None]:
    """Each column's author: its ``Podpis`` cell, unless the blank mark (``unsigned``)."""
    authors: list[RoleRef | None] = [None] * (width)
    signed = [
        number for number, label, _ in rows if label.parameter and label.parameter.id == PODPIS
    ]
    if not signed:
        return authors
    for index in range(width):
        entry = entries.get((signed[0], index))
        if entry is None:
            continue
        if is_blank(entry.value.text):
            source.add("unsigned", entry.value.start, PODPIS)
        else:
            authors[index] = RoleRef(as_written=entry.value.text)
    return authors


def _entry_delay(source: GridText, column: Column, entry: Entry) -> int | None:
    """The minutes from the column's head to its ``Wpisano`` time, also reported."""
    naive = parse_datetime(entry.value.text)
    if naive is None:
        return None  # reported as value_shape
    written = source.local(naive)
    if written is None:
        source.add("clock_change", entry.value.start, WPISANO)
        return None
    minutes = round((written - column.start).total_seconds() / 60)
    source.add("entry_delay", entry.value.start, WPISANO, minutes=minutes)
    return minutes


# --- The ordered frequency (3.2.9) --------------------------------------------------------------


# Due rounds one source may have, all specs together (our bound, review 3r B2): a week of
# rounds every 5 minutes for ten specs. Counted before any round is made.
MAX_DUE_ROUNDS: Final = 20_000


@dataclass(frozen=True, slots=True)
class Round:
    due: datetime
    window_start: datetime
    window_end: datetime  # excluded


def due_rounds(
    source: GridText, spec: FrequencySpec, period: Period, budget: int
) -> list[Round] | None:
    """The due rounds of a spec inside the period, or ``None`` when they would be more than
    ``budget``. The count comes from arithmetic first, so a spec that starts years before
    the period, or a period of years, costs nothing (review 3r B2).

    Every bound is excluded at the end: the spec's ``do`` and the end of ``Okres karty``.
    A round due exactly at the period's end belongs to the next part of a split grid
    (3.2.11), never to this one (review 3r B1)."""
    end = min(spec.end, period.end)
    start = max(spec.start, period.start)
    if spec.every_minutes is not None:
        step = timedelta(minutes=spec.every_minutes)
        # The first due time at or after the period's start: od + ceil((start - od) / N) * N.
        first = spec.start + -(-(start - spec.start) // step) * step
        if first >= end:
            return []
        count = -(-(end - first) // step)
        if count > budget:
            return None
        dues = [first + index * step for index in range(count)]
        return [Round(due, due, min(due + step, end)) for due in dues]
    first_day, last_day = start.date(), (end - timedelta(seconds=1)).date()
    if 2 * ((last_day - first_day).days + 1) > budget:
        return None
    rounds: list[Round] = []
    day = first_day
    while day <= last_day:
        for part in _PARTS:
            bounds = part_bounds(source, day, part)
            # A part counts when its clock bounds overlap the period and the spec, both
            # (review 3r S1: a part that ended before the period began is not due).
            if bounds is not None and bounds[0] < end and bounds[1] >= start:
                rounds.append(Round(bounds[0], bounds[0], bounds[1] + timedelta(seconds=1)))
        day += timedelta(days=1)
    return rounds


def overlapping(specs: Sequence[FrequencySpec]) -> list[tuple[FrequencySpec, str]]:
    """Specs that name a parameter an earlier spec names for an overlapping period."""
    found: list[tuple[FrequencySpec, str]] = []
    for later_index, later in enumerate(specs):
        for earlier in specs[:later_index]:
            if earlier.start < later.end and later.start < earlier.end:
                found.extend(
                    (later, pid) for pid in later.parameter_ids if pid in earlier.parameter_ids
                )
    return found


def compute_gaps(
    source: GridText,
    grid: TimeGrid,
    specs: Sequence[FrequencySpec],
    rounds: dict[int, list[Round]],
) -> list[ComputedGap]:
    """Gaps per spec and due round. The columns are sorted once and each window is found by
    bisection, so the cost is near-linear in rounds plus cells (review 3r B2). A G3 column
    starts at the start of its part of the day, so the same search finds it.

    Each gap's id comes from its content (ingest-v1 3.4): one missed round per spec and due
    time, one ``not_measured`` per parameter and due time (specs that overlap give no gaps),
    one ``not_charted`` per parameter."""
    prefix, zone = source.id_prefix, source.zone
    gaps: list[ComputedGap] = []
    charted_out: set[str] = set()
    columns = sorted(grid.columns, key=lambda column: column.key)
    starts = [column.start for column in columns]
    for spec in specs:
        charted = []
        for pid in spec.parameter_ids:
            if pid in grid.charted:
                charted.append(pid)
            elif pid not in charted_out:
                charted_out.add(pid)
                gaps.append(
                    NotCharted(
                        id=f"{prefix}.nc.{parameter_key(pid)}", spec=spec.index, parameter_id=pid
                    )
                )
        if not charted:
            continue  # a parameter with no row is not checked further (3.2.9)
        for due in rounds.get(spec.index, []):
            stamp = local_stamp(due.due, zone)
            low = bisect.bisect_left(starts, due.window_start)
            high = bisect.bisect_left(starts, due.window_end)
            inside = columns[low:high]
            if not any(column.filled for column in inside):
                gaps.append(
                    MissedRound(
                        id=f"{prefix}.mr.f{spec.index}.{stamp}",
                        subtype="empty_column" if inside else "no_column",
                        spec=spec.index,
                        parameter_ids=tuple(charted),
                        due=due.due,
                        window_start=due.window_start,
                        window_end=due.window_end,
                        before=columns[low - 1].ref() if low else None,
                        after=columns[high].ref() if high < len(columns) else None,
                        empty_columns=tuple(column.ref() for column in inside),
                    )
                )
                continue
            for pid in charted:
                if not any(column.measured.get(pid) for column in inside):
                    gaps.append(
                        NotMeasured(
                            id=f"{prefix}.nm.{parameter_key(pid)}.{stamp}",
                            spec=spec.index,
                            parameter_id=pid,
                            due=due.due,
                            window_start=due.window_start,
                            window_end=due.window_end,
                            observation_ids=tuple(_flatten(c.cells.get(pid, []) for c in inside)),
                        )
                    )
    return gaps


def _flatten(lists: Iterable[list[str]]) -> list[str]:
    return [item for items in lists for item in items]


def longest_intervals(source: GridText, grid: TimeGrid) -> list[LongestInterval]:
    """For each measurement parameter with a row, the longest stretch between two
    consecutive columns that measure it (needs two such columns); one per parameter, so the
    parameter is its id."""
    found: list[LongestInterval] = []
    columns = sorted(grid.columns, key=lambda column: column.key)
    for pid, role in grid.charted.items():
        if role != "measurement":
            continue
        measured = [c for c in columns if c.measured.get(pid)]
        best: tuple[int, Column, Column] | None = None
        for first, second in pairwise(measured):
            minutes = round((second.start - first.start).total_seconds() / 60)
            if best is None or minutes > best[0]:
                best = (minutes, first, second)
        if best is not None:
            minutes, first, second = best
            found.append(
                LongestInterval(
                    id=f"{source.id_prefix}.li.{parameter_key(pid)}",
                    parameter_id=pid,
                    minutes=minutes,
                    start=first.measured[pid][0],
                    end=second.measured[pid][0],
                )
            )
    return found
