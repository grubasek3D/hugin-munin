"""``grid-render-v1``: the text the model reads for a grid source, and the id table that
resolves the model's references back to spans of the source (``tech/ingest-v1.md`` 3.1, 3.3,
3.4, 4.1, 4.3, 4.4; style sheet 3.8 with the user's conditions B2 and B5).

The rendering is a deterministic function of the parse and the source text. Every line
between the fences starts with an id in square brackets, so no text of the source can stand
at the start of a line or close the data block (the structural half of the prompt-injection
posture, ingest-v1 section 10). In source order: the text lines of the text segments, as
``text-lines-v1`` renders them (``<prefix>.L<n>``); the key lines (``<prefix>.okres``, one
line per spec ``<prefix>.f<k>``); each table where it stands, as one line per column (G1,
OAiIT, G3, G4: ``<prefix>.t<T>.c<C>``) or per order (G2: ``<prefix>.t<T>.r<R>``). Then one
computed line per gap, longest interval and order check, under its stable id.

No source text is left out (user, 2026-10-27, "popołudnie, 4"): every line that holds text
and that no id of the rendering shows whole is printed as an ordinary text line
``<prefix>.L<n>``, cited the prose way. That covers a second or late ``Okres karty``, a
frequency line that gave nothing or lost a spec, a row with the wrong number of cells or a
cell that gave nothing, a table the parser voided, a line over the grammar's bound, and a
whole file that did not parse. Such a line stands in its place; one of a table that is
rendered stands right after that table's lines. A run of lines with ``|`` under no
convention's label is no table (user, 2026-11-12, P4), and the lines of a run above its first
line that starts with a label are none of the table (G1 question 1): they are text lines of a
text segment, rendered as any other. A form feed is printed as a space (the same decision); the
source text and every span keep it.

The model cites a column line and a row label, an order line and a column name or day head
(with the entry number when the day has several), or a computed line; ``IdTable.resolve``
turns that into spans of the source. A citation is always a whole cell (the observation's
``cell``, brackets included: user, 2026-10-27, question 8), a head, a key line's span, or a
computed line's evidence. A key line's citation is always the whole period or spec span:
words the model gives with it are ignored and counted by the caller (user, "popołudnie, 4").
Only a text line takes a quote, which the caller locates with ``GridRendering.text_lines``
(``hugin.case.lines``, ``quote-locate-v1``).

A column line cited without a label and with a quote (step IN11 (a), ``ingest-resolve-v2``;
design note ``tech/in11-grid-content-v1.md`` §2): ``IdTable.locate`` searches the quote in the
line's printed words after its id, by the unchanged ``quote-locate-v1`` matching rule, and
cites the whole cells whose printed values the located span touches. The renderer keeps,
with each column line, its printed words and a **segment map** of what it printed where:
the head, each cell's value as written (corrections first, or „—”), and between them glue
(a row label, ``#k``, a unit, an entry delay, `` | ``, ``; ``), which is cited by nothing.
A separator inside a value belongs to the value. ``IdTable.resolve`` is unchanged: the echo
probe reads it, and a label still decides over a quote.

The id table holds labels, which are case text: it lives in memory only and is never
written anywhere (ingest-v1 3.4).
"""

import bisect
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, tzinfo
from typing import Final, Literal
from zoneinfo import ZoneInfo

from hugin.case.lines import (
    Located,
    SourceLines,
    clean_ref,
    occurrences,
    prepare_quote,
    printable,
)
from hugin.case.manifest import Source
from hugin.case.model import Observation
from hugin.case.values import TextSpan
from hugin.case.vocabularies import vocabularies
from hugin.grid.cells import (
    Cell,
    Line,
    Table,
    find_tables,
    grid_lines,
    id_prefix,
    is_blank,
    is_empty,
    lexicon,
    split_cells,
    split_lines,
)
from hugin.grid.orders import FIXED_HEADERS, planned_hours, split_entries, written_up
from hugin.grid.parser import GRID_RENDERING
from hugin.grid.result import (
    ColumnRef,
    GridResult,
    LongestInterval,
    MissedRound,
    NotCharted,
    NotMeasured,
    OrderCheck,
    parameter_key,
)

RENDERING: Final = "grid-render-v1"
BLANK_MARK: Final = "„—”"  # how a printed „—” cell reads in the rendering
OPEN: Final = "<<<"
CLOSE: Final = ">>>"
# The renderer's own words (Polish, as the model reads them).
WITHHELD_FILE: Final = "UWAGA: luk nie policzono, plik ma błąd parsera."
WITHHELD_TABLE: Final = "UWAGA: tabela w linii {line} nie dała odczytu, ma błąd parsera."
WITHHELD_ROW: Final = "UWAGA: wiersz zlecenia w linii {line} nie dał odczytu, ma błąd parsera."
WITHHELD_CHECKS: Final = "UWAGA: kontroli dawek tego zlecenia nie policzono, wiersz ma błąd parsera"
SPEC_WORDS: Final = "Zlecona częstość pomiarów, zlecenie {index}: "
HOURS_COLUMN: Final = FIXED_HEADERS.index("Godz. podania")

_CELL_ID = re.compile(r"t(\d+)\.r(\d+)\.c(\d+)(?:\.e(\d+))?", re.ASCII)

type LineKind = Literal["text", "period", "spec", "column", "order", "computed"]
type ResolvedKind = Literal["text", "period", "spec", "cell", "head", "computed"]
type Refusal = Literal["unknown_line", "unknown_label", "entry_needed", "unknown_entry"]
type Ignored = Literal["label", "entry"]
# Why a quote on a column line did not locate (IN11 (a), §2.5): it stands nowhere in the line,
# it touches glue only, or its occurrences touch different cells (or a head and a cell).
type Unlocatable = Literal["not_in_line", "no_cell", "several_cells"]


# --- The id table -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Slot:
    """What one label of a column or order line names: the observation of each entry, by its
    number (``1`` for a cell of one entry), and whether the cell has several entries, so that
    a reference must say which."""

    entries: Mapping[int, str]
    several: bool = False


@dataclass(frozen=True, slots=True)
class Segment:
    """What a column line printed at ``[start, end)`` of its words after the id (IN11 (a)):
    the column's head (``observation_id`` None) or one cell's value as written. The printed
    words between segments are glue, which no quote cites on its own."""

    start: int
    end: int
    observation_id: str | None = None


@dataclass(frozen=True, slots=True)
class IdLine:
    """One rendered line that a reference can name.

    ``spans``: a text line's text without the whitespace at its ends (none for a line longer
    than a quote); a key line's span; a column's head; a computed line's evidence. ``line``: a
    text line's 1-based source line. ``slots``: a column or order line's labels as printed,
    which are their own lookup key (``label_key``). ``head_of``: a column's first observation,
    whose time is the head. ``printed``: a column or computed line's words after its id, as
    printed (a form feed as a space); ``segments``: a column line's segment map over them, in
    line order (IN11 (a)). Both hold case text and live in memory only."""

    kind: LineKind
    spans: tuple[TextSpan, ...] = ()
    line: int | None = None
    slots: Mapping[str, Slot] = field(default_factory=dict)
    head_of: str | None = None
    printed: str = field(default="", repr=False)
    segments: tuple[Segment, ...] = field(default=(), repr=False)


@dataclass(frozen=True, slots=True)
class Resolved:
    """A reference that names spans of the source. ``kind`` says what was named, for the run
    record's provenance (ingest-v1 section 9): ``cell`` and ``head`` carry an observation id,
    ``text`` its source line (where the caller locates a quote), ``computed`` the evidence of
    the computed line ``line_id``. ``ignored``: the fields of the reference this kind of line
    takes none of, so that the caller can count them as it counts an ignored quote.

    ``observation_ids``: every observation named, in line order, one per span of a ``cell``
    (several when a located quote touches several cells, IN11 (a)) and the column's first
    observation for a ``head``; ``observation_id`` is the first of them. ``located``: the
    reference came from a quote located in a column line (``IdTable.locate``)."""

    line_id: str
    kind: ResolvedKind
    spans: tuple[TextSpan, ...]
    observation_id: str | None = None
    line: int | None = None
    ignored: tuple[Ignored, ...] = ()
    observation_ids: tuple[str, ...] = ()
    located: bool = False


@dataclass(frozen=True, slots=True)
class Refused:
    """A reference that names nothing (ingest-v1 4.3): its code, for the correction call."""

    line_id: str
    code: Refusal


@dataclass(frozen=True, slots=True)
class Unlocated:
    """A quote on a column line that ``IdTable.locate`` did not locate, and why (IN11 (a),
    §2.5). The caller falls back to the column head and counts the reason."""

    line_id: str
    reason: Unlocatable


@dataclass(frozen=True, slots=True)
class IdTable:
    """Line ids of one rendering, and the observations' cells by observation id.

    ``printed``: what the rendering prints for each observation's cell, by observation id:
    the words after its row label, column name or day head (and after a day entry's ``eN``
    and planned hour), so the cell as written with its unit or entry delay. It is what the
    model saw of that cell; the value echo measure compares the model's copy with it
    (``hugin.eval.echo``, B4 question 2). Resolution does not read it."""

    source_id: str
    lines: Mapping[str, IdLine]
    cells: Mapping[str, TextSpan]
    printed: Mapping[str, str] = field(default_factory=dict)
    # IN11 (b): per observation, the words the rendering printed with its cell that the value
    # check may read besides the cell (``context_words``). Case text, in memory only.
    context: Mapping[str, tuple[str, ...]] = field(default_factory=dict, repr=False)

    def resolve(
        self, line: str, label: str | None = None, entry: int | None = None
    ) -> Resolved | Refused:
        """Resolve one reference ``{line, label, entry}`` (ingest-v1 4.1, 4.3, 4.4). The line
        id loses its spaces and one pair of square brackets; a label is compared exactly, after
        NFC and stripping its ends. ``label`` and ``entry`` are ignored on a line that takes
        none, and named in ``Resolved.ignored``; a quote is the caller's business (located on a
        text line, ignored and counted on every other)."""
        key = clean_ref(line)
        found = self.lines.get(key)
        if found is None:
            return Refused(key, "unknown_line")
        name = label_key(label)
        match found.kind:
            case "text":
                extra = _ignored(label=bool(name), entry=entry is not None)
                return Resolved(key, "text", found.spans, line=found.line, ignored=extra)
            case "period" | "spec" | "computed":
                extra = _ignored(label=bool(name), entry=entry is not None)
                return Resolved(key, found.kind, found.spans, ignored=extra)
            case "column" if not name:
                extra = _ignored(label=False, entry=entry is not None)
                return Resolved(
                    key,
                    "head",
                    found.spans,
                    observation_id=found.head_of,
                    ignored=extra,
                    observation_ids=() if found.head_of is None else (found.head_of,),
                )
            case "column":  # a column cell has one entry
                return self._cell(key, found, name, None, _ignored(False, entry is not None))
            case "order":
                return self._cell(key, found, name, entry, ())

    def _cell(
        self, key: str, found: IdLine, name: str, entry: int | None, ignored: tuple[Ignored, ...]
    ) -> Resolved | Refused:
        slot = found.slots.get(name)
        if slot is None:
            return Refused(key, "unknown_label")
        if entry is None and slot.several:
            return Refused(key, "entry_needed")
        observation_id = slot.entries.get(min(slot.entries) if entry is None else entry)
        if observation_id is None:
            return Refused(key, "unknown_entry")
        cell = self.cells[observation_id]
        return Resolved(
            key,
            "cell",
            (cell,),
            observation_id=observation_id,
            ignored=ignored,
            observation_ids=(observation_id,),
        )

    def locate(self, line: str, quote: str) -> Resolved | Unlocated:
        """IN11 (a): a quote on a column line without a label, located in the line's printed
        words after its id by ``quote-locate-v1``'s matching rule (NFC, ends stripped, exact
        first, else whitespace runs matching whitespace runs; nothing folded, nothing fuzzy),
        never in another line.

        Each occurrence touches the segments it overlaps by one character or more. One that
        touches a value names those cells, whole, in line order; one that touches the head
        and no value names the head; one that touches glue only names nothing. The quote is
        located when the occurrences that name anything all name the same: cells give a
        ``cell`` reference (one span per cell), the head a ``head`` reference as ``resolve``
        gives it. Otherwise ``Unlocated``: ``not_in_line``, ``no_cell`` (glue only) or
        ``several_cells``. ``ValueError`` for a line that is not a column line."""
        key = clean_ref(line)
        found = self.lines.get(key)
        if found is None or found.kind != "column":
            raise ValueError("locate searches column lines only")
        places = occurrences(found.printed, prepare_quote(quote))
        if not places:
            return Unlocated(key, "not_in_line")
        named = list(dict.fromkeys(_named(found.segments, place) for place in places))
        named = [item for item in named if item]
        match named:
            case []:
                return Unlocated(key, "no_cell")
            case [(None,)]:
                return Resolved(
                    key,
                    "head",
                    found.spans,
                    observation_id=found.head_of,
                    observation_ids=() if found.head_of is None else (found.head_of,),
                    located=True,
                )
            case [cells]:
                ids = tuple(oid for oid in cells if oid is not None)
                return Resolved(
                    key,
                    "cell",
                    tuple(self.cells[oid] for oid in ids),
                    observation_id=ids[0],
                    observation_ids=ids,
                    located=True,
                )
        return Unlocated(key, "several_cells")

    def context_words(self, observation_id: str) -> tuple[str, ...]:
        """The words printed with a cell that the value check may read besides the cell (IN11
        (b), §3.3): its column's head (a G2 day head), in G2 its planned hour, and its entry
        delay. Case text, in memory only."""
        return self.context.get(observation_id, ())

    def labels(self, line: str) -> tuple[str, ...]:
        """The labels a column or order line has, as printed, for an ``unknown_label``
        correction; none for any other line."""
        found = self.lines.get(clean_ref(line))
        return () if found is None else tuple(found.slots)


def _named(segments: Sequence[Segment], place: tuple[int, int]) -> tuple[str | None, ...]:
    """What one occurrence of a quote names (``IdTable.locate``): the cells whose values it
    touches, in line order; else ``(None,)`` when it touches the head; else nothing (glue)."""
    start, end = place
    touched = [s for s in segments if start < s.end and s.start < end]
    cells = tuple(s.observation_id for s in touched if s.observation_id is not None)
    if cells:
        return cells
    return (None,) if touched else ()


def label_key(label: str | None) -> str:
    """A label as looked up: NFC, the whitespace at its ends stripped. A printed label is its
    own key, so a label that the source writes with a no-break space at its end is reachable
    (review R2, item 1)."""
    return "" if label is None else unicodedata.normalize("NFC", label).strip()


def _ignored(label: bool, entry: bool) -> tuple[Ignored, ...]:
    found: list[Ignored] = []
    if label:
        found.append("label")
    if entry:
        found.append("entry")
    return tuple(found)


@dataclass(frozen=True, slots=True)
class GridRendering:
    """The text the model reads (one block: header, notes, fenced lines) and its id table.
    ``text_lines`` are the source's text lines as ``text-lines-v1`` shows them in this
    rendering, where a quote on a text line is located (``SourceLines.locate``,
    ``quote-locate-v1``): the lines of the text segments and every line the rendering would
    otherwise leave out."""

    source_id: str
    text: str
    table: IdTable
    text_lines: SourceLines


# --- Rendering ----------------------------------------------------------------------------------


def render_grid(source: Source, result: GridResult, timezone: str) -> GridRendering:
    """Render one parsed grid source. ``timezone`` is the case's: a due time is printed on
    its clock. ``ValueError`` if the result is not this loaded grid source's."""
    if source.rendering != GRID_RENDERING or source.content is None:
        raise ValueError(f"{source.source_id}: not a loaded {GRID_RENDERING} source")
    if result.source_id != source.source_id:
        raise ValueError(f"{result.source_id}: the result of another source")
    return _Renderer(source, source.content, result, ZoneInfo(timezone)).run()


@dataclass(frozen=True, slots=True)
class _Cell:
    """An observation and where it stands: table, row, column and entry from its id."""

    observation: Observation
    table: int
    row: int
    column: int
    entry: int | None


class _Renderer:
    def __init__(self, source: Source, text: str, result: GridResult, zone: ZoneInfo) -> None:
        self.source, self.text, self.result, self.zone = source, text, result, zone
        self.prefix = id_prefix(result.source_id)
        self.lines: dict[str, IdLine] = {}
        self.printed: dict[str, str] = {}
        self.context: dict[str, tuple[str, ...]] = {}
        self.cells: dict[str, _Cell] = {
            o.observation_id: self._place(o) for o in result.observations
        }
        self.by_table: dict[int, list[_Cell]] = {}
        # The observations of one cell (a G2 day cell may hold several), by table, row, column.
        self.by_cell: dict[tuple[int, int, int], list[_Cell]] = {}
        for cell in self.cells.values():
            self.by_table.setdefault(cell.table, []).append(cell)
            self.by_cell.setdefault((cell.table, cell.row, cell.column), []).append(cell)
        self.tables = {table.index: table for table in find_tables(grid_lines(text))}
        self.heads = {index: split_cells(self.tables[index].header) for index in self.by_table}
        self.shapes: dict[tuple[int, int, int], tuple[bool, int | None]] = {}
        self.labels = _file_labels(result.observations)
        self.delays = {d.observation_id: d.minutes for d in result.entry_delays}
        self.with_rows = {(c.table, c.row) for c in self.cells.values()}
        self.columns = {(c.table, c.column) for c in self.cells.values()}
        # Order rows that kept their observations but lost their due-dose checks.
        self.marked_rows = {
            (part.table, part.row)
            for part in result.withheld
            if part.part == "order" and (part.table, part.row) in self.with_rows
        }
        self.source_lines = split_lines(text)
        segments = _segment_lines(self.source_lines, result.text_segments)
        unread = self._unread(segments)
        # A line a rendered table leaves unread follows that table's lines; any other stands
        # in its place.
        owner = {
            line.number: index
            for index in self.by_table
            for line in (self.tables[index].header, *self.tables[index].rows)
        }
        self.after_table: dict[int, list[int]] = {}
        for number in sorted(unread):
            if number in owner:
                self.after_table.setdefault(owner[number], []).append(number)
        self.in_place = (segments | unread) - set(owner)
        # Every text line, read or not, rendered by text-lines-v1 itself (ingest-v1 3.3, item 1):
        # the same ids, the same blank lines, the same quote locator.
        self.text_lines = SourceLines(result.source_id, text, shown=segments | unread)

    def _place(self, observation: Observation) -> _Cell:
        rest = observation.observation_id.removeprefix(f"{self.prefix}.")
        match = _CELL_ID.fullmatch(rest)
        if match is None:  # the parser makes every id in this form
            raise ValueError(f"{observation.observation_id}: not an observation id of the parser")
        table, row, column, entry = match.groups()
        number = None if entry is None else int(entry)
        return _Cell(observation, int(table), int(row), int(column), number)

    # --- what the rendering would leave out (user, "popołudnie, 4") ---------------------------

    def _unread(self, segments: set[int]) -> set[int]:
        """The source lines that hold text and that no id of the rendering shows whole: they
        are printed as text lines, so that no text of the source is lost to the model. A blank
        line holds no text and stays out."""
        result, lines = self.result, self.source_lines
        shown = set(segments)
        if result.period is not None:
            shown.add(_line_of(lines, result.period.span))  # the period's span is its line
        if result.specs:
            line = lines[_line_of(lines, result.specs[0].span) - 1]
            pieces = line.text[len(lexicon().frequency_prefix) :].split("; ")
            if [spec.index for spec in result.specs] == list(range(1, len(pieces) + 1)):
                shown.add(line.number)  # every spec of the line is printed
        for index in self.by_table:
            table = self.tables[index]
            if self._header_shown(index):
                shown.add(table.header.number)
            shown.update(
                line.number
                for row, line in enumerate(table.rows, start=1)
                if self._row_shown(index, row, line)
            )
        return {line.number for line in lines if line.text.strip() and line.number not in shown}

    def _header_shown(self, table: int) -> bool:
        """Every head of the table is printed: a column (or a G2 day) with an observation."""
        first = len(FIXED_HEADERS) if self.result.convention == "G2" else 1
        return all((table, c) in self.columns for c in range(first, len(self.heads[table])))

    def _row_shown(self, table: int, row: int, line: Line) -> bool:
        """Every cell of the row that holds text is printed: it gave an observation, and in a
        G2 day cell every entry that holds text gave one. A cell or entry of invisible
        characters only holds no text: like an empty one, it gives nothing (``is_empty``)."""
        cells = split_cells(line)
        if len(cells) != len(self.heads[table]) or (table, row) not in self.with_rows:
            return False
        g2 = self.result.convention == "G2"
        for column, cell in enumerate(cells[1:], start=1):
            found = self.by_cell.get((table, row, column), [])
            if is_empty(cell.text):
                continue
            if not g2 or column < len(FIXED_HEADERS):
                if not found:
                    return False
                continue
            pieces = [cell] if is_blank(cell.text) else split_entries(cell)
            numbers = {c.entry or 1 for c in found}
            if any(
                not is_empty(piece.text) and k not in numbers
                for k, piece in enumerate(pieces, start=1)
            ):
                return False
        return True

    # --- the block ---------------------------------------------------------------------------

    def run(self) -> GridRendering:
        result = self.result
        notes = [WITHHELD_FILE] if result.gaps_withheld else []
        for part in result.withheld:
            if part.part == "table":
                notes.append(WITHHELD_TABLE.format(line=part.line))
            elif (part.table, part.row) not in self.with_rows:
                notes.append(WITHHELD_ROW.format(line=part.line))
        body = self._source_lines()
        computed = self._computed_lines()
        header = (
            f"ŹRÓDŁO {result.source_id} | {self.source.doc_type} | "
            f"{self.source.source_kind} | {RENDERING}"
        )
        rendered = [header, *notes, OPEN, *body, *(["", *computed] if computed else []), CLOSE]
        # A form feed of the source prints as a space (user, "popołudnie, 4").
        table = IdTable(
            source_id=result.source_id,
            lines=self.lines,
            cells={oid: c.observation.cell for oid, c in self.cells.items()},
            printed={oid: printable(words) for oid, words in self.printed.items()},
            context={
                oid: tuple(printable(w) for w in words) for oid, words in self.context.items()
            },
        )
        text = printable("\n".join(rendered))
        return GridRendering(result.source_id, text, table, self.text_lines)

    def _put(self, line_id: str, line: IdLine) -> str:
        if line_id in self.lines:  # ids are unique by construction; a repeat is a bug
            raise ValueError(f"{line_id}: two rendered lines with one id")
        self.lines[line_id] = line
        return f"[{line_id}]"

    # --- source lines, in source order ---------------------------------------------------------

    def _source_lines(self) -> list[str]:
        result = self.result
        lines = self.source_lines
        period_at = None if result.period is None else _line_of(lines, result.period.span)
        specs_at = None if not result.specs else _line_of(lines, result.specs[0].span)
        tables_at = {self.tables[t].header.number: t for t in sorted(self.by_table)}
        out: list[str] = []
        for line in lines:
            if line.number in self.in_place:
                out.append(self._text_line(line.number))
            if line.number == period_at and result.period is not None:
                span = result.period.span
                out.append(
                    f"{self._put(f'{self.prefix}.okres', IdLine('period', (span,)))} {span.quote}"
                )
            if line.number == specs_at:
                for spec in result.specs:
                    tag = self._put(f"{self.prefix}.f{spec.index}", IdLine("spec", (spec.span,)))
                    out.append(f"{tag} {SPEC_WORDS.format(index=spec.index)}{spec.span.quote}")
            if line.number in tables_at:
                index = tables_at[line.number]
                if result.convention == "G2":
                    out += self._order_lines(self.tables[index], self.by_table[index])
                else:
                    out += self._column_lines(index, self.by_table[index])
                out += [self._text_line(n) for n in self.after_table.get(index, [])]
        return out

    def _text_line(self, number: int) -> str:
        """As ``text-lines-v1`` renders it: the id, a space and the line verbatim; a blank line
        renders empty and has no id. Its span without a quote is the whole line without the
        whitespace at its ends (``quote-locate-v1``, rule 2); a line longer than a quote has
        none, and only a quote inside it can be cited."""
        line_id = self.text_lines.lines[number - 1].id
        if line_id is not None:
            whole = self.text_lines.locate(line_id, None)
            assert isinstance(whole, Located)  # a line with an id always has itself
            try:
                spans: tuple[TextSpan, ...] = (self.text_lines.span(whole),)
            except ValueError:  # pydantic's ValidationError: a span over QUOTE_CHARS
                spans = ()
            self._put(line_id, IdLine("text", spans, line=number))
        return self.text_lines.render_line(number)

    # --- G1, OAiIT, G3, G4: one line per column ------------------------------------------------

    def _column_lines(self, table: int, cells: list[_Cell]) -> list[str]:
        labels = _row_labels(cells)
        columns: dict[int, list[_Cell]] = {}
        for cell in cells:
            columns.setdefault(cell.column, []).append(cell)
        out = []
        for column, items in sorted(columns.items()):
            items.sort(key=lambda c: c.row)
            head = items[0].observation.time
            slots = {labels[c.row]: Slot({1: c.observation.observation_id}) for c in items}
            # The words after the id, with their segment map (IN11 (a)): the head, then each
            # cell as "label value[ unit][ (delay)]", where only the value is a segment.
            words = f"{head.as_written}"
            segments = [Segment(0, len(words))] if head.as_written else []
            for k, c in enumerate(items):
                oid = c.observation.observation_id
                words += f"{' | ' if k == 0 else '; '}{labels[c.row]} "
                value = len(_as_written(c.observation))
                segments.append(Segment(len(words), len(words) + value, oid))
                words += self._print(c, self._value(c.observation))
                self.context[oid] = self._around(c, head.as_written)
            line = IdLine(
                "column",
                () if head.span is None else (head.span,),
                slots=slots,
                head_of=items[0].observation.observation_id,
                printed=printable(words),
                segments=tuple(segments),
            )
            tag = self._put(f"{self.prefix}.t{table}.c{column}", line)
            out.append(f"{tag} {words}")
        return out

    def _around(self, cell: _Cell, head: str | None, hour: str | None = None) -> tuple[str, ...]:
        """The words printed with a cell that the value check may read (IN11 (b), §3.3): its
        column's head or day head, its planned hour, its entry delay."""
        words = [w for w in (head, hour) if w]
        minutes = self.delays.get(cell.observation.observation_id)
        if minutes is not None:
            words.append(_delay(minutes))
        return tuple(words)

    def _value(self, observation: Observation) -> str:
        """A cell as written, its corrections first; then its unit, or the entry delay after a
        ``Wpisano`` time (D11 (a)). „—” reads „—” and has no unit."""
        printed = _as_written(observation)
        if is_blank(observation.value):
            return printed
        if observation.unit:
            printed += f" {observation.unit}"
        minutes = self.delays.get(observation.observation_id)
        if minutes is not None:
            printed += f" ({_delay(minutes)})"
        return printed

    def _print(self, cell: _Cell, words: str) -> str:
        """Keep ``words`` as what the rendering prints for ``cell`` (``IdTable.printed``)."""
        self.printed[cell.observation.observation_id] = words
        return words

    # --- G2: one line per order --------------------------------------------------------------

    def _order_lines(self, table: Table, cells: list[_Cell]) -> list[str]:
        rows: dict[int, list[_Cell]] = {}
        for cell in cells:
            rows.setdefault(cell.row, []).append(cell)
        out = []
        for row, items in sorted(rows.items()):
            items.sort(key=lambda c: (c.column, c.entry or 0))
            out.append(self._order_line(table, row, items))
        return out

    def _shape(self, table: int, row: int, column: int) -> tuple[bool, int | None]:
        """A day cell's shape (``_day_shape``), computed once per cell (review R2, item 3)."""
        key = (table, row, column)
        if key not in self.shapes:
            cells = split_cells(self.tables[table].rows[row - 1])
            self.shapes[key] = _day_shape(cells, column, self.by_cell.get(key, []))
        return self.shapes[key]

    def _order_line(self, table: Table, row: int, items: list[_Cell]) -> str:
        heads = self.heads[table.index]
        plan = None
        slots: dict[str, Slot] = {}
        parts = [items[0].observation.parameter]
        days: dict[int, list[_Cell]] = {}
        for cell in items:
            observation = cell.observation
            if cell.column < len(FIXED_HEADERS):
                name = FIXED_HEADERS[cell.column]
                slots[name] = Slot({1: observation.observation_id})
                parts.append(f"{name}: {self._print(cell, _as_written(observation))}")
                if cell.column == HOURS_COLUMN:  # the planned hours, if it has them
                    plan = planned_hours(Cell(observation.cell.char_start, observation.value))
            else:
                days.setdefault(cell.column, []).append(cell)
        for column, entries in days.items():
            head = heads[column].text
            several, pieces = self._shape(table.index, row, column)
            # 3.4.2: the k-th entry belongs to the k-th planned hour when their numbers match;
            # a lone „—” (nothing signed that day) has no hour.
            hours = plan if plan is not None and pieces == len(plan) else None
            printed = []
            for cell in entries:
                number = cell.entry or 1  # the entry's number in its id, not its place here
                words = f"e{number} " if several else ""
                hour = None if hours is None else hours[number - 1][1].text
                if hour is not None:
                    words += f"({hour}) "
                printed.append(words + self._print(cell, _as_written(cell.observation)))
                self.context[cell.observation.observation_id] = self._around(cell, head, hour)
            numbers = {c.entry or 1: c.observation.observation_id for c in entries}
            slots[head] = Slot(numbers, several)
            parts.append(f"{head}: " + "; ".join(printed))
        if (table.index, row) in self.marked_rows:
            parts.append(WITHHELD_CHECKS)
        tag = self._put(f"{self.prefix}.t{table.index}.r{row}", IdLine("order", slots=slots))
        return f"{tag} " + " | ".join(parts)

    # --- computed lines ------------------------------------------------------------------------

    def _computed_lines(self) -> list[str]:
        result = self.result
        out = [self._gap(gap) for gap in result.gaps]
        out += [self._interval(interval) for interval in result.longest_intervals]
        out += [self._check(check) for check in result.order_checks]
        for line in out:  # each line's words after its id (IN11 (b), §3.3 item 4)
            tag, _, words = line.partition(" ")
            line_id = tag[1:-1]
            self.lines[line_id] = replace(self.lines[line_id], printed=printable(words))
        return out

    def _computed(self, line_id: str, evidence: Iterable[TextSpan | None]) -> str:
        unique: dict[tuple[int, int], TextSpan] = {}
        for span in evidence:
            if span is not None:
                unique.setdefault((span.char_start, span.char_end), span)
        return self._put(line_id, IdLine("computed", tuple(unique.values())))

    def _spec(self, index: int) -> TextSpan | None:
        return next((s.span for s in self.result.specs if s.index == index), None)

    def _gap(self, gap: MissedRound | NotMeasured | NotCharted) -> str:
        spec = f"zlecenie [{self.prefix}.f{gap.spec}]"
        match gap:
            case MissedRound():
                columns = [gap.before, gap.after, *gap.empty_columns]
                evidence = [self._spec(gap.spec), *(c.time.span for c in columns if c)]
                tag = self._computed(gap.id, evidence)
                words = (
                    f"{tag} LUKA missed_round ({gap.subtype}): {spec}, runda należna "
                    f"{self._when(gap.due)}, okno do {self._when(gap.window_end)}, parametry: "
                    f"{', '.join(self._label(p) for p in gap.parameter_ids)}; "
                    f"{self._neighbours(gap.before, gap.after)}"
                )
                if gap.empty_columns:
                    empty = ", ".join(self._column(c) for c in gap.empty_columns)
                    words += f"; puste kolumny okna: {empty}"
                return words
            case NotMeasured():
                blanks = [self.cells[i] for i in gap.observation_ids if i in self.cells]
                evidence = [self._spec(gap.spec), *(c.observation.cell for c in blanks)]
                tag = self._computed(gap.id, evidence)
                where = _unique(self._column_of(c) for c in blanks)
                return (
                    f"{tag} LUKA not_measured: {self._label(gap.parameter_id)}, {spec}, runda "
                    f"należna {self._when(gap.due)}, okno do {self._when(gap.window_end)}; "
                    f"w kolumnach okna „—”: {', '.join(where)}"
                )
            case NotCharted():
                tag = self._computed(gap.id, [self._spec(gap.spec)])
                return (
                    f"{tag} LUKA not_charted: {self._label(gap.parameter_id)}, {spec}; karta "
                    "nie ma wiersza tego parametru"
                )

    def _interval(self, interval: LongestInterval) -> str:
        first, second = self.cells[interval.start], self.cells[interval.end]
        evidence = [first.observation.time.span, second.observation.time.span]
        tag = self._computed(interval.id, evidence)
        return (
            f"{tag} NAJDŁUŻSZY ODSTĘP {self._label(interval.parameter_id)}: {interval.minutes} "
            f"min, między {self._column_of(first)} i {self._column_of(second)}"
        )

    def _check(self, check: OrderCheck) -> str:
        order = self.cells[check.order_id]
        named = [self.cells[i] for i in check.observation_ids if i in self.cells]
        evidence = [order.observation.cell, *(c.observation.cell for c in named)]
        tag = self._computed(check.id, evidence)
        words = (
            f"{tag} SPRAWDZENIE {check.kind}: [{self.prefix}.t{order.table}.r{order.row}] "
            f"{order.observation.parameter}"
        )
        if check.due is not None:
            words += f", należne {self._when(check.due)}"
        else:
            entries = [self._entry_name(c) for c in named if c.column >= len(FIXED_HEADERS)]
            if entries:
                words += f", {'wpis' if len(entries) == 1 else 'wpisy'}: {', '.join(entries)}"
        if check.kind == "verbal_order":
            zlecono = named[0].observation.value if named else ""
            words += f", {_write_up(check.minutes, zlecono)}"
        return words

    def _entry_name(self, cell: _Cell) -> str:
        """A day entry as its order line prints its place: the day head, and ``eN`` when the
        day has several entries."""
        head = self.heads[cell.table][cell.column].text
        several, _ = self._shape(cell.table, cell.row, cell.column)
        return f"{head} e{cell.entry or 1}" if several else head

    # --- small words ---------------------------------------------------------------------------

    def _when(self, at: datetime) -> str:
        return _clock(at, self.zone)

    def _label(self, parameter_id: str) -> str:
        return self.labels.get(parameter_id) or _list_label(parameter_id)

    def _column_of(self, cell: _Cell) -> str:
        line_id = f"{self.prefix}.t{cell.table}.c{cell.column}"
        return f"[{line_id}] {cell.observation.time.as_written}"

    def _column(self, ref: ColumnRef) -> str:
        """A column a gap names: its line and head; a column with no observation has no line,
        so only its head."""
        if ref.observation_ids and ref.observation_ids[0] in self.cells:
            return self._column_of(self.cells[ref.observation_ids[0]])
        return ref.time.as_written or ""

    def _neighbours(self, before: ColumnRef | None, after: ColumnRef | None) -> str:
        if before is not None and after is not None:
            return f"sąsiednie kolumny {self._column(before)} i {self._column(after)}"
        if before is not None:
            return f"sąsiednia kolumna przed oknem {self._column(before)}, po oknie brak kolumny"
        if after is not None:
            return f"sąsiednia kolumna po oknie {self._column(after)}, przed oknem brak kolumny"
        return "brak kolumn przed oknem i po nim"


# --- helpers ------------------------------------------------------------------------------------


def _as_written(observation: Observation) -> str:
    """The cell as the source writes it, with „—” as the blank mark after any corrections. A
    blank value prints as the mark alone, without the invisible characters the source may
    write around it (``is_blank``): the model reads what the parser counted."""
    quote = observation.cell.quote
    if is_blank(observation.value):  # the value is the end of the cell's text
        return quote[: len(quote) - len(observation.value)] + BLANK_MARK
    return quote


def _delay(minutes: int) -> str:
    return f"wpis po {minutes} min" if minutes >= 0 else f"wpis {-minutes} min przed"


def _write_up(minutes: int | None, zlecono: str) -> str:
    """When a verbal order was written up: before or after the order, or that the time of
    writing is missing, or that it cannot be read (review R2, item 5)."""
    if minutes is not None:
        if minutes < 0:
            return f"wpisano {-minutes} min przed zleceniem"
        return f"wpisano {minutes} min po zleceniu"
    return "czas wpisania nieczytelny" if written_up(zlecono) else "bez czasu wpisania"


def _clock(at: datetime, zone: tzinfo) -> str:
    """``DD.MM.RRRR H:MM`` on the case's clock, as the sources write a time. A time that the
    autumn clock change shows twice says so the second time (review R2, item 7), as its id
    has a ``b``."""
    local = at.astimezone(zone)
    again = " (po zmianie czasu)" if local.fold else ""
    return f"{local:%d.%m.%Y} {local.hour}:{local.minute:02d}{again}"


def _day_shape(row: list[Cell], column: int, entries: Sequence[_Cell]) -> tuple[bool, int | None]:
    """Whether a day cell has several entries, and how many entries the parser split it into
    (3.4.2), so that the planned hours can be matched as the parser matched them. ``None``
    for a lone „—”, which no hour is matched to, and when the source row does not hold the
    cell its observations come from; then the observations alone decide."""
    cell = row[column] if column < len(row) else None
    if cell is None or not all(
        cell.start <= e.observation.cell.char_start <= e.observation.cell.char_end <= cell.end
        for e in entries
    ):
        return len(entries) > 1, None
    if is_blank(cell.text):
        return False, None
    pieces = len(split_entries(cell))
    return pieces > 1, pieces


def _segment_lines(lines: list[Line], segments: Sequence[TextSpan]) -> set[int]:
    """The source lines inside a text segment: each run of text lines between its first and
    its last line that is not blank. Found by bisection, so that a file of thousands of
    segments costs its lines once."""
    starts = [line.start for line in lines]
    found: set[int] = set()
    for segment in segments:
        low = bisect.bisect_left(starts, segment.char_start)
        high = bisect.bisect_left(starts, segment.char_end)
        found.update(line.number for line in lines[low:high])
    return found


def _line_of(lines: list[Line], span: TextSpan) -> int:
    starts = [line.start for line in lines]
    return lines[bisect.bisect_right(starts, span.char_start) - 1].number


def _row_labels(cells: list[_Cell]) -> dict[int, str]:
    """Each row's label as printed in a table, which is also its lookup key: the label as
    written, NFC and without the whitespace at its ends, a form feed as a space; from the k-th
    row of a label that repeats on that key, ``label #k``; never equal to another row's (review
    R2, item 1: a label ``temp.`` with a no-break space at its end is ``temp.`` and, after a
    row ``temp.``, ``temp. #2``). A label that is only whitespace is ``#1``, ``#2``, so that it
    is not the empty label of a head."""
    first: dict[int, str] = {}
    for cell in sorted(cells, key=lambda c: c.row):
        first.setdefault(cell.row, label_key(printable(cell.observation.parameter)))
    bases = set(first.values())
    printed: dict[int, str] = {}
    seen: dict[str, int] = {}
    taken: set[str] = set()
    for row, base in first.items():
        seen[base] = seen.get(base, 0) + 1
        if seen[base] == 1 and base and base not in taken:
            name = base
        else:
            k = max(seen[base], 2) if base else seen[base]
            while (name := f"{base} #{k}".strip()) in taken or name in bases:
                k += 1
        printed[row] = name
        taken.add(name)
    return printed


def _file_labels(observations: Iterable[Observation]) -> dict[str, str]:
    """Each parameter by the first label the file uses for it."""
    labels: dict[str, str] = {}
    for observation in observations:
        if observation.parameter_id is not None:
            labels.setdefault(observation.parameter_id, observation.parameter)
    return labels


def _list_label(parameter_id: str) -> str:
    """A parameter the file has no row for, by the first label of the controlled list."""
    for parameter in vocabularies().grid.parameters:
        if parameter.id == parameter_id:
            return parameter.labels[0]
    return parameter_key(parameter_id)


def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))
