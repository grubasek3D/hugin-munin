"""``grid-parser-v1``: a source with ``rendering: grid_wide_v1`` read into a ``GridResult``.

The manifest decides the convention, never the content (3.2.1): ``doc_type`` gives G1, the
OAiIT variant, G2, G3 or G4. Then the lines are sorted into table rows, key lines and text
lines (3.2.2; a run of lines with ``|`` is a table only from its first line that starts with
a convention's header label, ``find_tables``), the key lines give the period and the ordered
frequency (3.2.9), and the tables are read by their convention. Nothing is refused: what
breaks the grammar is reported by a fixed code and position, and the part it names gives
nothing.
"""

import re
from collections.abc import Sequence
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from hugin.case.manifest import CaseInput, Source
from hugin.case.model import Observation
from hugin.case.values import QUOTE_CHARS
from hugin.grid.cells import (
    MAX_LINE_CHARS,
    PAPER_HEADER,
    GridText,
    Line,
    Table,
    find_tables,
    grid_lines,
    lexicon,
    parse_date,
    parse_datetime,
    split_lines,
)
from hugin.grid.orders import read_order_sheet
from hugin.grid.result import (
    VOIDING_CODES,
    ComputedGap,
    Convention,
    FrequencySpec,
    GridResult,
    LongestInterval,
    Period,
    ReportItem,
)
from hugin.grid.timegrid import (
    MAX_DUE_ROUNDS,
    Head,
    Round,
    TimeGrid,
    compute_gaps,
    due_rounds,
    longest_intervals,
    overlapping,
    read_time_grid,
)

GRID_RENDERING = "grid_wide_v1"

_DT = r"\d{2}\.\d{2}\.\d{4} \d{1,2}:\d{2}"
_D = r"\d{2}\.\d{2}\.\d{4}"
_EVERY = re.compile(
    rf"(?P<labels>.+?) co (?P<n>[1-9][0-9]{{0,3}}) (?P<unit>h|min) od (?P<od>{_DT})"
    rf"(?: do (?P<do>{_DT}))?",
    re.ASCII,
)
_TWICE = re.compile(
    rf"(?P<labels>.+?) rano i wieczorem od (?P<od>{_D})(?: do (?P<do>{_D}))?", re.ASCII
)
_PERIOD_REQUIRED: frozenset[Convention] = frozenset({"G1", "G1-OAiIT", "G2", "G3"})
_FREQUENCY_ALLOWED: frozenset[Convention] = frozenset({"G1", "G1-OAiIT", "G3"})


def parse_case(case: CaseInput) -> tuple[GridResult, ...]:
    """Every grid source of a case, in manifest order."""
    return tuple(
        parse_source(source, case.timezone)
        for source in case.sources
        if source.rendering == GRID_RENDERING
    )


def observations_of(results: Sequence[GridResult]) -> tuple[Observation, ...]:
    return tuple(o for result in results for o in result.observations)


def parse_source(source: Source, timezone: str) -> GridResult:
    """Parse one loaded source. ``ValueError`` if it is not a loaded grid source (a caller's
    mistake); everything in its text is reported, never raised.

    The text's known failures are reported where they happen. As a last guard, a value the
    case model refuses (``ValidationError``) or date arithmetic out of range
    (``OverflowError``) stops the parse with the error ``unparsed``, and the source gives
    nothing (review 3r S2). No other exception is caught: any other is a bug."""
    if source.rendering != GRID_RENDERING or source.content is None:
        raise ValueError(f"{source.source_id}: not a loaded {GRID_RENDERING} source")
    text = GridText(source.source_id, source.content, source.content_sha256, ZoneInfo(timezone))
    found = lexicon().conventions.get(source.doc_type)
    if found is None:
        text.add("convention", 0)
        return GridResult(source_id=source.source_id, convention=None, report=tuple(text.report))
    convention, header_label = found
    name: Convention = convention  # type: ignore[assignment]  # keys of the vocabulary
    try:
        return _Parse(text, name, header_label, source.origin_medium).run()
    except (ValidationError, OverflowError):
        stopped = ReportItem(code="unparsed", line=1, column=1)
        return GridResult(
            source_id=source.source_id,
            convention=name,
            gaps_withheld=True,
            report=(*text.report, stopped),
        )


class _Parse:
    def __init__(self, text: GridText, convention: Convention, label: str, medium: str) -> None:
        self.text, self.convention, self.label, self.medium = text, convention, label, medium
        # A frequency line or spec that could not be used: its rounds go unchecked, so the
        # gaps of the file are withheld as for an error that voids a part (user, 2026-10-27).
        self.frequency_lost = False

    def run(self) -> GridResult:
        text = self.text
        lines = self._lines()
        tables = find_tables(lines)
        first_table = tables[0].header.number if tables else len(lines) + 1
        period_line, frequency_line, segments = self._sort(lines, tables, first_table)
        self._medium(lines, first_table)
        period = None if period_line is None else self._period(period_line)
        if period_line is None and self.convention in _PERIOD_REQUIRED:
            text.add("key_line", tables[0].header.start if tables else 0)
        specs: list[FrequencySpec] = []
        if frequency_line is not None:
            if self.convention not in _FREQUENCY_ALLOWED:
                text.add("key_line", frequency_line.start)
                self.frequency_lost = True
            elif period is None:
                text.add("key_line", frequency_line.start)  # specs end at the period's end
                self.frequency_lost = True
            else:
                specs = self._specs(frequency_line, period)
        result: dict[str, object] = {}
        if self.convention == "G2":
            sheet = read_order_sheet(text, tables, period)
            result |= {
                "observations": sheet.observations,
                "order_checks": sheet.checks,
                # Without a valid period no dose is due, so no due-dose check is computed.
                "gaps_withheld": period is None,
                "withheld": sheet.withheld,
            }
        else:
            head: Head = "date_part_of_day" if self.convention == "G3" else "datetime"
            grid = read_time_grid(text, tables, self.label, head)
            gaps, overlap = self._gaps(grid, specs, period, frequency_line)
            intervals: list[LongestInterval] = longest_intervals(text, grid)
            # A voided table, row or cell could hold the round or the measurement, so with
            # any such error nothing is computed from what survived (review 3r S3).
            voided = bool(text.codes & VOIDING_CODES)
            if voided:
                gaps, intervals = [], []
            if self.frequency_lost:
                gaps = []  # the intervals do not rest on the frequency, so they stay
            result |= {
                "observations": grid.observations,
                "gaps": gaps,
                "longest_intervals": intervals,
                "entry_delays": grid.delays,
                "gaps_withheld": voided or overlap or self.frequency_lost,
            }
        return GridResult.model_validate(
            {
                "source_id": text.source_id,
                "convention": self.convention,
                "text_segments": [text.span(start, end) for start, end in segments],
                "period": period,
                "specs": specs,
                "report": text.report,
                **result,
            }
        )

    def _lines(self) -> list[Line]:
        for line in split_lines(self.text.text):
            if "\t" in line.text:
                self.text.add("tab", line.start + line.text.index("\t"))
            if len(line.text) > MAX_LINE_CHARS:
                # Reported, then read as a blank line: it ends a table, gives nothing.
                self.text.add("too_long", line.start)
        return grid_lines(self.text.text)

    def _sort(
        self, lines: list[Line], tables: list[Table], first_table: int
    ) -> tuple[Line | None, Line | None, list[tuple[int, int]]]:
        """Key lines (at most once each, before the first table) and the text segments:
        each run of consecutive text lines, without blank lines at its ends, cut at line
        ends to fit a quote (review 3r B2: one span per run, not per line). A line with
        ``|`` outside every table is a text line, or a key line when it starts with a key
        line's prefix (3.2.2: a key line is a line outside a table). The first text line of
        each stretch of text lines with ``|`` is reported ``pipe_text`` (``find_tables``)."""
        lex = lexicon()
        rows = {line.number for table in tables for line in (table.header, *table.rows)}
        keys: dict[str, Line] = {}
        runs: list[list[Line]] = [[]]
        piped = False  # the line before is a text line with "|"
        for line in lines:
            prefix = next(
                (p for p in (lex.period_prefix, lex.frequency_prefix) if line.text.startswith(p)),
                None,
            )
            in_table = line.number in rows
            pipe_text = not in_table and prefix is None and "|" in line.text
            if pipe_text and not piped:
                self.text.add("pipe_text", line.start)
            piped = pipe_text
            if in_table or prefix is not None:
                runs.append([])  # a table row or a key line ends a run of text lines
            else:
                runs[-1].append(line)
            if in_table or prefix is None:
                continue
            if line.number > first_table or prefix in keys:
                self.text.add("key_line", line.start)
                self.frequency_lost |= prefix == lex.frequency_prefix
                continue
            keys[prefix] = line
        segments = [span for run in runs for span in _segments(run)]
        return keys.get(lex.period_prefix), keys.get(lex.frequency_prefix), segments

    def _medium(self, lines: list[Line], first_table: int) -> None:
        """The paper header and the manifest's ``origin_medium`` agree (3.2.10)."""
        if self.medium not in ("electronic", "paper"):
            return
        paper = any(line.text == PAPER_HEADER for line in lines[: first_table - 1])
        if paper != (self.medium == "paper"):
            self.text.add("origin_medium", 0)

    def _period(self, line: Line) -> Period | None:
        text = self.text
        body = line.text[len(lexicon().period_prefix) :]
        first, separator, second = body.partition(" - ")
        bounds = [parse_datetime(first), parse_datetime(second)]
        if not separator or None in bounds:
            text.add("key_line", line.start)
            return None
        start, end = (None if b is None else text.local(b) for b in bounds)
        if start is None or end is None:
            text.add("clock_change", line.start)
            return None
        if end <= start:
            text.add("key_line", line.start)
            return None
        return Period(start=start, end=end, span=text.span(line.start, line.start + len(line.text)))

    def _specs(self, line: Line, period: Period) -> list[FrequencySpec]:
        prefix = lexicon().frequency_prefix
        offset = line.start + len(prefix)
        specs: list[FrequencySpec] = []
        for index, body in enumerate(line.text[len(prefix) :].split("; "), start=1):
            spec = self._spec(index, body, offset, period)
            if spec is None:
                self.frequency_lost = True  # key_line, or every label refused (frequency_label)
            else:
                specs.append(spec)
            offset += len(body) + 2
        return specs

    def _spec(self, index: int, body: str, offset: int, period: Period) -> FrequencySpec | None:
        text = self.text
        twice = self.convention == "G3"
        match = (_TWICE if twice else _EVERY).fullmatch(body)
        if match is None:
            text.add("key_line", offset)
            return None
        written_end = match.group("do")
        if twice:
            # Dates: from the start of "od" to the end of "do", both days included.
            first = parse_date(match.group("od"))
            last = None if written_end is None else parse_date(written_end)
            start = None if first is None else _midnight(text, first)
            stop = None if last is None else _midnight(text, last + timedelta(days=1))
            every = None
        else:
            start = _local(text, parse_datetime(match.group("od")))
            stop = None if written_end is None else _local(text, parse_datetime(written_end))
            every = int(match.group("n")) * (60 if match.group("unit") == "h" else 1)
        # The spec runs to its "do" or to the end of the period, both excluded, and never
        # past that end: a split part never owes the round due at its end (3.2.11; review
        # 3r B1, which replaces the "minute included" reading of the first version).
        end = period.end if stop is None else min(stop, period.end)
        if start is None or (written_end is not None and stop is None) or end <= start:
            text.add("key_line", offset)
            return None
        ids = self._spec_labels(match.group("labels"), offset)
        if not ids:
            return None
        return FrequencySpec(
            index=index,
            parameter_ids=ids,
            every_minutes=every,
            start=start,
            end=end,
            span=text.span(offset, offset + len(body)),
        )

    def _spec_labels(self, labels: str, offset: int) -> tuple[str, ...]:
        """Each label must name a measurement of the list; others are reported and dropped."""
        ids: list[str] = []
        lex = lexicon()
        for label in labels.split(", "):
            parameter = lex.by_label.get(label)
            if parameter is None or parameter.role != "measurement":
                self.text.add(
                    "frequency_label", offset, None if parameter is None else parameter.id
                )
            elif parameter.id not in ids:
                ids.append(parameter.id)
            offset += len(label) + 2
        return tuple(ids)

    def _gaps(
        self,
        grid: TimeGrid,
        specs: list[FrequencySpec],
        period: Period | None,
        frequency_line: Line | None,
    ) -> tuple[list[ComputedGap], bool]:
        """The gaps, and whether an overlap of specs withheld them."""
        if not specs or period is None or frequency_line is None:
            return [], False
        clashes = overlapping(specs)
        for _, pid in clashes:
            self.text.add("frequency_overlap", frequency_line.start, pid)
        if clashes:
            return [], True
        rounds: dict[int, list[Round]] = {}
        budget = MAX_DUE_ROUNDS
        for spec in specs:
            due = due_rounds(self.text, spec, period, budget)
            if due is None:
                # Too much work: reported, and then no gaps at all (too_long voids).
                self.text.add("too_long", spec.span.char_start)
                return [], False
            rounds[spec.index] = due
            budget -= len(due)
        return compute_gaps(self.text, grid, specs, rounds), False


def _segments(run: list[Line]) -> list[tuple[int, int]]:
    """(start, end) of a run of text lines, cut at line ends to at most QUOTE_CHARS."""
    lines = [line for line in run if line.text]
    if not lines:
        return []
    found: list[tuple[int, int]] = []
    start = lines[0].start
    end = lines[0].start + len(lines[0].text)
    for line in lines[1:]:
        line_end = line.start + len(line.text)
        if line_end - start > QUOTE_CHARS:
            found.append((start, end))
            start = line.start
        end = line_end
    found.append((start, end))
    return found


def _local(text: GridText, naive: datetime | None) -> datetime | None:
    return None if naive is None else text.local(naive)


def _midnight(text: GridText, day: date) -> datetime | None:
    return text.local(datetime.combine(day, time(0, 0)))
