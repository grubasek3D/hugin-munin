"""The shared grammar of ``grid_wide_v1`` (style sheet 3.2): lines, tables, cells and their
spans, row labels, corrections, signatures, value shapes and the times of the axis.

Every function reads the source text and reports by code and offset; none repairs. The
text is untrusted input: no ``eval``, no pattern built from it, lengths bounded before a
value reaches the case model (``too_long``).
"""

import bisect
import hashlib
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from functools import cache
from itertools import pairwise
from typing import Final, Literal
from zoneinfo import ZoneInfo

from hugin.case.model import Correction
from hugin.case.values import LONG_CHARS, SHORT_CHARS, CitedTimeStamp, RoleRef, TextSpan
from hugin.case.vocabularies import GridParameter, GridRowClass, vocabularies
from hugin.grid.result import ERROR_CODES, CorrectionField, ReportCode, ReportItem

BLANK: Final = "—"  # „—”, a printed empty cell
# The default-ignorable code points of Unicode 15.0 (DerivedCoreProperties.txt, the ranges of
# Default_Ignorable_Code_Point): characters a reader does not see, U+200B to U+200F, U+2060 to
# U+206F and U+FEFF among them. With Unicode white space they are what may stand around „—”
# in a blank cell (``is_blank``).
_IGNORABLE: Final = (
    (0x00AD, 0x00AD),
    (0x034F, 0x034F),
    (0x061C, 0x061C),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180B, 0x180F),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x206F),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFF8),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
)
ILLEGIBLE: Final = "[nieczytelne]"
PARAPH: Final = "[parafa]"
PAPER_HEADER: Final = "[Transkrypcja karty papierowej]"
CORRECTION_WORDS: Final = ("skreślono", "zmieniono")
FIELD_SEPARATOR: Final = " — "  # " — " between an earlier value and its fields
# Bounds (our choice): far above a printed grid, finite for untrusted input. A line of a
# 13-column table is about 300 code points (3.2.3); a cell's value fits the case model.
MAX_LINE_CHARS: Final = 8_000
MAX_CELL_CHARS: Final = 2_000
# Report items one source may give (our bound, review 3r M6); the last one says the report
# was cut (``too_long``).
MAX_REPORT_ITEMS: Final = 1_000
# Cells one source may hold, all tables together (our bound, review 3r B2): about twelve
# weeks of an hourly OAiIT chart with 25 rows. A table that would pass it is reported
# (``too_long``) and it and every later table give nothing.
MAX_CELLS: Final = 50_000
# Years a date may have (our bound, review 3r S2): far wider than any chart, and it keeps
# date arithmetic away from the limits of ``datetime``.
MIN_YEAR: Final = 1900
MAX_YEAR: Final = 2100
# Observation ids are "<prefix>.t<table>.r<row>.c<column>[.e<entry>]" within ID_PATTERN's 64
# characters. With the bounds above the suffix needs at most 29, so a source id up to 32
# characters is the prefix as it stands; a longer one (the manifest allows 64) is shortened
# to its first 21 characters, a dot and 10 hex digits of its SHA-256 (review 3r M5).
MAX_PREFIX_CHARS: Final = 32

# re.ASCII everywhere: \d must not match other scripts' digits (review 3r M1).
_DATETIME = re.compile(r"(\d{2})\.(\d{2})\.(\d{4}) (\d{1,2}):(\d{2})", re.ASCII)
_DATE = re.compile(r"(\d{2})\.(\d{2})\.(\d{4})", re.ASCII)
_CLOCK = re.compile(r"(\d{1,2}):(\d{2})", re.ASCII)
# A name is a canary placeholder or, after substitution, its marker (3.2.7).
_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_NAME = rf"(?:\$\{{[a-z_][a-z0-9_]*\}}|HM-CANARY-{_UUID})"
_FIELDS: Final[tuple[tuple[CorrectionField, str], ...]] = (
    ("reason", "powód: "),
    ("date", "data: "),
    ("person", "osoba: "),
)


# --- The controlled list, read once -------------------------------------------------------------


# "order": a fixed column of the order sheet (G2), which has no role in the list.
type Role = Literal["measurement", "note", "meta", "class", "order"]


@dataclass(frozen=True, slots=True)
class Parameter:
    """A row's entry in the controlled list: an id, a role, a value kind and units."""

    id: str
    role: Role
    value: str
    units: tuple[str | None, ...] | None  # None: any unit (a class row)
    codes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Lexicon:
    by_label: dict[str, Parameter]
    by_prefix: dict[str, Parameter]
    conventions: dict[str, tuple[str, str]]  # doc_type -> (convention, header label)
    header_labels: frozenset[str]  # the first cell of a table's header, any convention
    period_prefix: str
    frequency_prefix: str
    parts_of_day: dict[str, tuple[time, time]]
    signature: re.Pattern[str]
    correction_signature: re.Pattern[str]
    shapes: dict[str, re.Pattern[str]]
    order_columns: tuple[tuple[str, str], ...]  # (header, parameter id)
    execution_id: str


def _parameter(item: GridParameter | GridRowClass) -> Parameter:
    if isinstance(item, GridRowClass):
        return Parameter(id=item.id, role="class", value=item.value, units=None)
    return Parameter(
        id=item.id, role=item.role, value=item.value, units=item.units, codes=item.codes
    )


@cache
def lexicon() -> Lexicon:
    grid = vocabularies().grid
    titles = "|".join(re.escape(title) for title in grid.signature_titles)
    by_label = {label: _parameter(item) for item in grid.parameters for label in item.labels}
    clock: dict[str, tuple[time, time]] = {
        part: (time.fromisoformat(bounds.start), time.fromisoformat(bounds.end))
        for part, bounds in grid.parts_of_day.items()
    }
    columns = tuple((column.header, column.id) for column in grid.order_columns)
    return Lexicon(
        by_label=by_label,
        by_prefix={item.prefix: _parameter(item) for item in grid.row_classes},
        conventions={c.doc_type: (name, c.header_label) for name, c in grid.conventions.items()},
        header_labels=frozenset(c.header_label for c in grid.conventions.values()),
        period_prefix=grid.key_lines.period,
        frequency_prefix=grid.key_lines.frequency,
        parts_of_day=clock,
        signature=re.compile(rf"(?:(?:{titles}) )?{_NAME}|{re.escape(PARAPH)}", re.ASCII),
        correction_signature=re.compile(rf"(?:(?:{titles}) )?{_NAME}|parafa", re.ASCII),
        shapes={
            kind: re.compile(grid.value_kinds[kind], re.ASCII) for kind in ("liczba", "cisnienie")
        },
        # The fixed columns by header; the day columns ("<DD.MM.RRRR>") give the execution id.
        order_columns=columns[:-1],
        execution_id=columns[-1][1],
    )


# --- The text of one source ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Line:
    number: int  # 1-based
    start: int  # offset of its first code point in the text
    text: str


@dataclass(frozen=True, slots=True)
class Cell:
    """A cell's text, without the spaces at both ends, and where it sits."""

    start: int
    text: str

    @property
    def end(self) -> int:
        return self.start + len(self.text)


def id_prefix(source_id: str) -> str:
    """The start of every id made for a source: observation ids, computed ids and the line
    ids of its rendering. The source id up to ``MAX_PREFIX_CHARS``; a longer one becomes its
    first 21 characters, a dot and 10 hex digits of its SHA-256."""
    if len(source_id) <= MAX_PREFIX_CHARS:
        return source_id
    digest = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:10]
    return f"{source_id[:21]}.{digest}"


def grid_lines(text: str) -> list[Line]:
    """The lines as the grammar reads them: a line over ``MAX_LINE_CHARS`` reads as a blank
    line, which ends a table and gives nothing (the parser reports it ``too_long``). The parser
    and the rendering find the same tables by this one rule."""
    return [
        line if len(line.text) <= MAX_LINE_CHARS else Line(line.number, line.start, "")
        for line in split_lines(text)
    ]


def split_lines(text: str) -> list[Line]:
    lines, start = [], 0
    for number, piece in enumerate(text.split("\n"), start=1):
        lines.append(Line(number, start, piece))
        start += len(piece) + 1
    return lines


def split_cells(line: Line) -> list[Cell]:
    """The cells of a table row, split on ``|`` and never by position (3.2.3)."""
    cells, offset = [], line.start
    for piece in line.text.split("|"):
        lead = len(piece) - len(piece.lstrip(" "))
        cells.append(Cell(offset + lead, piece.strip(" ")))
        offset += len(piece) + 1
    return cells


@dataclass
class GridText:
    """One source being parsed: its text, the spans and times it makes, and its report."""

    source_id: str
    text: str
    sha256: str
    zone: ZoneInfo
    report: list[ReportItem] = field(default_factory=list)
    # Every code added, also past the report's cap: what the gap computation looks at.
    codes: set[str] = field(default_factory=set)
    errors: int = 0  # errors added so far, also past the cap
    cells: int = 0  # data cells of the tables read so far (MAX_CELLS)
    _line_starts: list[int] = field(default_factory=list)
    _cut: bool = False

    def __post_init__(self) -> None:
        self._line_starts = [0] + [m.end() for m in re.finditer("\n", self.text)]

    @property
    def id_prefix(self) -> str:
        """The start of every observation id of this source (``MAX_PREFIX_CHARS``)."""
        return id_prefix(self.source_id)

    @property
    def cut(self) -> bool:
        """The report reached its cap; its last item says so."""
        return self._cut

    def take_cells(self, table: "Table", width: int) -> bool:
        """Count a table's cells against ``MAX_CELLS``; ``False`` (reported) past it."""
        self.cells += len(table.rows) * width
        if self.cells > MAX_CELLS:
            self.add("too_long", table.header.start)
            return False
        return True

    def mark(self) -> int:
        return len(self.report)

    def rollback(self, mark: int) -> None:
        """Drop the report items added since ``mark`` (a cell that gives nothing after all)."""
        del self.report[mark:]
        if len(self.report) < MAX_REPORT_ITEMS:
            self._cut = False

    def position(self, offset: int) -> tuple[int, int]:
        index = bisect.bisect_right(self._line_starts, offset) - 1
        return index + 1, offset - self._line_starts[index] + 1

    def add(
        self,
        code: ReportCode,
        offset: int,
        parameter_id: str | None = None,
        *,
        minutes: int | None = None,
        fields: tuple[CorrectionField, ...] | None = None,
    ) -> None:
        self.codes.add(code)
        self.errors += code in ERROR_CODES
        if self._cut:
            return
        line, column = self.position(offset)
        if len(self.report) >= MAX_REPORT_ITEMS:
            # The report is full: one last item says so, then nothing more is kept.
            self._cut = True
            self.report.append(ReportItem(code="too_long", line=line, column=column))
            self.codes.add("too_long")
            return
        self.report.append(
            ReportItem(
                code=code,
                line=line,
                column=column,
                parameter_id=parameter_id,
                minutes=minutes,
                fields=fields,
            )
        )

    def span(self, start: int, end: int) -> TextSpan:
        return TextSpan(
            source_id=self.source_id,
            char_start=start,
            char_end=end,
            quote=self.text[start:end],
            content_sha256=self.sha256,
        )

    # --- times -------------------------------------------------------------------------------

    def local(self, naive: datetime) -> datetime | None:
        """``naive`` on the case's clock, with its UTC offset as a fixed zone; ``None`` for a
        time that does not exist or exists twice (a clock change)."""
        first = naive.replace(tzinfo=self.zone, fold=0).utcoffset()
        second = naive.replace(tzinfo=self.zone, fold=1).utcoffset()
        if first is None or first != second:
            return None
        return naive.replace(tzinfo=timezone(first))

    def minute(self, start: int, end: int, at: datetime, basis: str) -> CitedTimeStamp:
        return CitedTimeStamp.model_validate(
            {
                "as_written": self.text[start:end],
                "start": at,
                "end": at + timedelta(seconds=59),
                "precision": "minute",
                "basis": basis,
                "span": self.span(start, end),
            }
        )

    def day(self, start: int, end: int, day: date) -> CitedTimeStamp | None:
        first = self.local(datetime.combine(day, time(0, 0)))
        last = self.local(datetime.combine(day, time(23, 59, 59)))
        if first is None or last is None:
            return None
        return CitedTimeStamp(
            as_written=self.text[start:end],
            start=first,
            end=last,
            precision="day",
            basis="stated_in_text",
            span=self.span(start, end),
        )


def parse_datetime(text: str) -> datetime | None:
    """``DD.MM.RRRR H:MM`` or ``DD.MM.RRRR HH:MM``, hours 0 to 23 (3.2.4); else ``None``."""
    match = _DATETIME.fullmatch(text)
    if match is None:
        return None
    day, month, year, hour, minute = (int(group) for group in match.groups())
    if not MIN_YEAR <= year <= MAX_YEAR:
        return None
    try:  # a date or a clock time that does not exist (31.02, 24:00, 7:60)
        return datetime.combine(date(year, month, day), time(hour, minute))
    except ValueError:
        return None


def parse_date(text: str) -> date | None:
    match = _DATE.fullmatch(text)
    if match is None:
        return None
    day, month, year = (int(group) for group in match.groups())
    if not MIN_YEAR <= year <= MAX_YEAR:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_clock(text: str) -> time | None:
    match = _CLOCK.fullmatch(text)
    if match is None:
        return None
    try:
        return time(int(match.group(1)), int(match.group(2)))
    except ValueError:
        return None


# --- Row labels (3.2.5) ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Label:
    text: str  # the label as printed, without the unit
    unit: str | None
    parameter: Parameter | None


def parse_label(cell: Cell) -> Label:
    """``label`` or ``label [unit]``, looked up exactly; a class prefix gives its class."""
    text, unit = cell.text, None
    if text.endswith("]") and " [" in text:
        head, _, tail = text.rpartition(" [")
        unit_text = tail[:-1]
        # An empty bracket is no unit: the whole text is the label (unknown; review 3r S2).
        if unit_text and "[" not in head and "]" not in head and "[" not in unit_text:
            text, unit = head, unit_text
    lex = lexicon()
    if "[" in text or "]" in text:
        return Label(text, unit, None)  # a label holds no bracket (3.2.5): unknown
    parameter = lex.by_label.get(text)
    if parameter is None:
        prefix, space, name = text.partition(" ")
        if space and name and prefix in lex.by_prefix:
            parameter = lex.by_prefix[prefix]
    return Label(text, unit, parameter)


def check_unit(source: GridText, label: Label, offset: int) -> None:
    parameter = label.parameter
    if parameter is None or parameter.units is None:
        return
    if label.unit not in parameter.units:
        source.add("unit", offset, parameter.id)


# --- Cells: corrections and the current value (3.2.6, 3.2.8) -----------------------------------


@dataclass(frozen=True, slots=True)
class Entry:
    """A cell (or a G2 entry) read as earlier values and the current one."""

    corrections: tuple[Correction, ...]
    value: Cell  # the current value


def read_entry(source: GridText, cell: Cell, parameter_id: str | None) -> Entry | None:
    """Corrections first, oldest first, then the current value. A bracket that breaks the
    notation ends the corrections: it is reported and stays in the value. ``None`` when the
    cell has no current value, nothing or only invisible characters after its corrections
    (reported ``no_value``, ``is_empty``), or does not fit (``too_long``). A cell empty as a
    whole is the caller's to report (``empty_cell``) before it is read."""
    text, offset = cell.text, 0
    mark = source.mark()
    corrections: list[Correction] = []
    while text.startswith(tuple(f"[{word}: " for word in CORRECTION_WORDS), offset):
        read = _read_bracket(source, cell, offset, parameter_id)
        if read is None:
            source.add("bracket", cell.start + offset, parameter_id)
            break
        correction, offset = read
        corrections.append(correction)
    value = Cell(cell.start + offset, text[offset:])
    if is_empty(value.text):
        # Corrections and no current value: the sheet writes „—” there (3.2.6). The cell
        # gives nothing, so the notices of its brackets go too (review 3r M2). A value of
        # invisible characters only is no value either (user, 2026-11-12, G1 question 2).
        source.rollback(mark)
        source.add("no_value", cell.start, parameter_id)
        return None
    if len(value.text) > SHORT_CHARS:
        source.add("too_long", value.start, parameter_id)
        return None
    return Entry(tuple(corrections), value)


def _read_bracket(
    source: GridText, cell: Cell, offset: int, parameter_id: str | None
) -> tuple[Correction, int] | None:
    """One ``[skreślono: …]`` or ``[zmieniono: …]`` at ``offset`` and the offset after it and
    its space; ``None`` if it breaks the notation (3.2.8)."""
    text = cell.text
    close = text.find("]", offset)
    after = close + 1
    if close < 0:
        return None
    # One space after the bracket, then the next bracket or the value (review 3r M3).
    if after < len(text) and (text[after] != " " or text[after + 1 : after + 2] == " "):
        return None
    inner_start = text.index(": ", offset) + 2
    earlier, separator, rest = text[inner_start:close].partition(FIELD_SEPARATOR)
    if not _plain(earlier) or earlier == BLANK or len(earlier) > SHORT_CHARS:
        return None
    found: dict[CorrectionField, tuple[int, str]] = {}
    if separator:
        read = _bracket_fields(rest, cell.start + inner_start + len(earlier) + len(separator))
        if read is None:
            return None
        found = read
    corrected_at = None
    if "date" in found:
        corrected_at = _correction_time(source, *found["date"])
        if corrected_at is None:
            return None
    corrected_by = None
    if "person" in found:
        start, signature = found["person"]
        if not lexicon().correction_signature.fullmatch(signature):
            source.add("signature", start, parameter_id)
        corrected_by = RoleRef(as_written=signature)
    correction = Correction(
        value=earlier,
        span=source.span(cell.start + offset, cell.start + close + 1),
        reason=found["reason"][1] if "reason" in found else None,
        corrected_at=corrected_at,
        corrected_by=corrected_by,
    )
    source.add(
        "correction",
        cell.start + offset,
        parameter_id,
        fields=tuple(name for name, _ in _FIELDS if name in found),
    )
    return correction, min(after + 1, len(text))


def _bracket_fields(rest: str, start: int) -> dict[CorrectionField, tuple[int, str]] | None:
    """``powód: …; data: …; osoba: …``: each at most once, in this order, any missing; the
    offset and text of each. ``None`` if the fields break the notation."""
    found: dict[CorrectionField, tuple[int, str]] = {}
    names = [name for name, _ in _FIELDS]
    order = 0
    for part in rest.split("; "):
        name = next((n for n, prefix in _FIELDS[order:] if part.startswith(prefix)), None)
        if name is None:
            return None
        order = names.index(name) + 1
        value = part[len(dict(_FIELDS)[name]) :]
        limit = LONG_CHARS if name == "reason" else SHORT_CHARS
        if not _plain(value) or len(value) > limit:
            return None
        found[name] = (start + len(dict(_FIELDS)[name]), value)
        start += len(part) + 2
    return found


def _plain(value: str) -> bool:
    """Text a correction field may hold: no bracket, pipe, field separator or „ — ”."""
    if not value or value.endswith(" \u2014") or value.startswith("\u2014 "):
        return False  # a dangling „ —” is a broken separator (review 3r M4)
    return not any(bad in value for bad in ("[", "]", "|", "; ", FIELD_SEPARATOR))


def _correction_time(source: GridText, start: int, written: str) -> CitedTimeStamp | None:
    end = start + len(written)
    at = parse_datetime(written)
    if at is not None:
        local = source.local(at)
        return None if local is None else source.minute(start, end, local, "stated_in_text")
    day = parse_date(written)
    return None if day is None else source.day(start, end, day)


def invisible(char: str) -> bool:
    """Unicode white space (``str.isspace``: the no-break spaces, a tab, U+3000 among them) or
    a default-ignorable code point (``_IGNORABLE``)."""
    code = ord(char)
    return char.isspace() or any(low <= code <= high for low, high in _IGNORABLE)


def is_blank(text: str) -> bool:
    """A current value that is the blank mark: „—” alone, or with only invisible characters
    before or after it, which a reader sees as an empty cell. A false measurement hides a
    deviation, so it is worse than a false gap (user, 2026-11-12, P5). The value stays as
    written; only what it counts as changes."""
    if text == BLANK:
        return True
    before, mark, after = text.partition(BLANK)
    return bool(mark) and all(map(invisible, before)) and all(map(invisible, after))


def is_empty(text: str) -> bool:
    """A data cell, a G2 entry or a current value after corrections that holds nothing a
    reader sees: no character, or only invisible ones (``invisible``), such as a lone no-break
    space or U+200B, with no „—”. It gives nothing and is reported as a cell with no text is
    (``empty_cell``; ``no_value`` after corrections), which withholds the file's gaps, in every
    convention and value kind. Read as a value it would count as measured, and a false
    measurement hides a deviation (user, 2026-11-12, G1 question 2, by the reason of P5). A
    row label or an order number (``Nr``) is no value: one of invisible characters only is an
    unknown label, as before; only a label cell with no text at all is ``empty_cell``."""
    return all(map(invisible, text))


def check_value(source: GridText, value: Cell, parameter: Parameter | None) -> bool:
    """Report what the current value breaks; ``True`` when it counts as measured (anything
    but the blank mark, ``is_blank``). The check never changes or drops a value (3.2.6)."""
    text = value.text
    pid = None if parameter is None else parameter.id
    if is_blank(text):
        return False
    if text == ILLEGIBLE:
        source.add("illegible", value.start, pid)
        return True
    # A broken correction at the start was reported by read_entry and stays in the value.
    broken = text.startswith(tuple(f"[{word}: " for word in CORRECTION_WORDS))
    paraph = text == PARAPH and parameter is not None and parameter.value == "podpis"
    if ("[" in text or "]" in text) and not paraph:
        if not broken:
            source.add("bracket", value.start, pid)
        return True
    if text in ("-", "\u2013") or FIELD_SEPARATOR in text:  # a hyphen or an en dash
        source.add("value_shape", value.start, pid)
        return True
    if parameter is None:
        return True
    if not _shape_ok(text, parameter):
        source.add("signature" if parameter.value == "podpis" else "value_shape", value.start, pid)
    return True


def _shape_ok(text: str, parameter: Parameter) -> bool:
    lex = lexicon()
    match parameter.value:
        case "liczba" | "cisnienie":
            return lex.shapes[parameter.value].fullmatch(text) is not None
        case "kod":
            return text in parameter.codes
        case "podpis":
            return is_signature(text)
        case "czas":
            return parse_datetime(text) is not None
        case _:
            return True


def is_signature(text: str) -> bool:
    return lexicon().signature.fullmatch(text) is not None


# --- Tables (3.2.3) ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Table:
    index: int  # 1-based, in file order
    header: Line
    rows: tuple[Line, ...]


def find_tables(lines: list[Line]) -> list[Table]:
    """The tables of a source. In each maximal run of lines that contain ``|``, every line
    whose first cell is the header label of a convention (``Data i godz.``, ``Data i pora``,
    ``Nr``; 3.2.1) starts a table: that line is its header, and the later lines of the run up
    to the next such line are its rows (user, 2026-11-15, D156 P10: a second table glued to
    the first gets its own number and its own column heads, so no row is read under another
    table's heads). The lines of the run above its first header, and a whole run with no such
    line, are text (user, 2026-11-12, P4 and G1 question 1), which the parser reports
    ``pipe_text``: a prose line with ``|`` takes no table's number and voids no gaps, and one
    glued right above a header leaves the table whole. A run headed by another convention's
    label is still a table, and the convention reports it (``column_head``,
    ``order_columns``)."""
    labels = lexicon().header_labels
    tables: list[Table] = []
    run: list[Line] = []
    for line in [*lines, Line(0, 0, "")]:
        if "|" in line.text:
            run.append(line)
            continue
        # The first cell as split_cells gives it, without splitting the whole line.
        heads = [i for i, row in enumerate(run) if row.text.partition("|")[0].strip(" ") in labels]
        for head, after in pairwise([*heads, len(run)]):
            tables.append(Table(len(tables) + 1, run[head], tuple(run[head + 1 : after])))
        run = []
    return tables


def row_cells(source: GridText, line: Line, width: int) -> list[Cell] | None:
    """The cells of a data row, or ``None`` (reported ``cell_count``) when the row has more or
    fewer cells than its header."""
    cells = split_cells(line)
    if len(cells) != width:
        source.add("cell_count", line.start)
        return None
    return cells
