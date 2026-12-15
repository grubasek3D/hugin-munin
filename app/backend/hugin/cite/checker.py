"""The checks of citation-checker-v1 (§4): span checks 1 to 5 and ``check_spans`` for any list
of owned spans (the answer key); checks 6 to 10 and ``check_stored`` for a case model ingest
stored, with its run record.

One rule decides a span: its quote equals the source text at its offsets, code point for code
point, on the text the loader gives today (V9). Nothing is folded and nothing is fuzzy: the
checker adds no normalisation of its own. The text was made once, by the loader: line endings
to ``\\n``, then NFC (``nfc-lf-v1``; ``eml-v1+nfc-lf-v1`` for an e-mail), with offsets in code
points on the result (D6). So a quote that differs from the text only in its whitespace, its
quotation marks, dashes or case, or its Unicode form, fails like any other.

A span gets the code of the first check it fails, or none:

1. ``unknown_source``: its ``source_id`` is a source of the loaded case.
2. ``stale_source``: the span's own ``content_sha256``, when present, is the hash of its
   source in the loaded case; and when the case model's source stamps are given, the stamp
   of its source has that hash and the source's ``text_normalisation``.
3. ``not_at_offsets``: ``0 <= char_start < char_end <= len(text)`` and
   ``text[char_start:char_end] == quote``.
4. ``context_mismatch``: ``prefix`` and ``suffix``, when present, stand right before and
   right after it.
5. ``grid_not_a_cell``: on a grid source (``rendering: grid_wide_v1``), a span is exactly a
   cell of a table row as the grammar cuts it (style sheet 3.2.3: the text between two
   separators without its end spaces; header cells and row labels are cells), an entry of a
   G2 day cell, the period line or one frequency spec; or it lies within one line of a text
   segment. A key citation and a time span may also lie inside one cell (the key's ``sub``
   form, a G2 entry's time). Cells are cut by the parser's own splitter on today's text;
   entries, key lines and text segments are what ``grid-parser-v1`` gives today.

Checks 6 to 10 need a stored case model and the record of the run that made it
(``hugin.ingest.record``, ``ingest-run-v1``), whose provenance says where each fact citation
came from. Each grid source is parsed once more, today (``grid-parser-v1``), and rendered
when a computed reference needs its evidence (``grid-render-v1``):

6. ``observation_drift``: the case model's observations equal the fresh parse's, compared as
   pydantic objects by observation id; one missing on either side has drifted too. The
   observations are copied from the parser into the store, so a parser change can move a
   stored case away from its source's parse without any quote changing.
7. ``computed_withheld``: a computed reference that names a gap (``<prefix>.mr``, ``.nm``,
   ``.nc``) on a source whose fresh parse withheld its gaps. A withheld file holds no gaps, so
   check 8 would fail too; this code says why.
8. ``computed_unknown``: a computed reference names a gap, a longest interval or an order
   check of the fresh parse of the source its id names.
9. ``computed_evidence``: the fact's citations the reference gave are exactly the evidence
   the renderer attaches to that id today (compared as places, ``source_id`` and offsets;
   their quotes are checks 1 to 4's).
10. ``provenance``: every citation of a stored fact has an entry in the run record with its
    offsets, and every entry names a citation the stored fact has. A fact counts as the
    run's only when its ``produced_by`` names the run's id. A citation number that two
    references of one entry give with different offsets fails at that index (user D156,
    P30): no reference's offsets win over another's.

A span gets the first of codes 1 to 5 and ``provenance`` that applies. Codes 6 to 9 are about
an observation or a computed reference, not one span (``hugin.cite.report``).

A parser or renderer version that differs from the run's is a notice, ``version_changed``,
not a failure (user, 2026-10-27, question 2): computed ids are derived from content and
survive parser fixes, and checks 6 to 9 show whether anything really moved.
"""

import bisect
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from pydantic import Field

from hugin.case.manifest import CaseInput, Source
from hugin.case.model import CaseModel, Fact, SourceStamp
from hugin.case.values import ByTool, CaseBase, Id, TextSpan, iter_models
from hugin.cite.report import InputName, InputResult, Notice, SpanCode, SpanFailure
from hugin.grid.cells import (
    MAX_LINE_CHARS,
    Line,
    find_tables,
    id_prefix,
    split_cells,
    split_lines,
)
from hugin.grid.parser import GRID_RENDERING, parse_source
from hugin.grid.render import RENDERING, GridRendering, render_grid
from hugin.grid.result import COMPONENT, GridResult

if TYPE_CHECKING:  # the record imports this package for its ``InputResult``
    from hugin.ingest.record import FactProvenance, Reference, RunRecord

# What check 5 asks of a span on a grid source, by what the span is.
type SpanRole = Literal["citation", "key_citation", "time", "internal"]
_INSIDE_A_CELL: frozenset[SpanRole] = frozenset({"key_citation", "time"})

type _Interval = tuple[int, int]
# Where a span stands: its source and its offsets.
type _Place = tuple[str, int, int]

# The kinds of computed gap in a computed id, ``<prefix>.<kind>.…`` (``hugin.grid.result``:
# ``MissedRound``, ``NotMeasured``, ``NotCharted``). Longest intervals (``li``) and order
# checks are computed lines too, but no gap: a withheld file still has them.
_GAP_KINDS: Final = frozenset({"mr", "nm", "nc"})


class OwnedSpan(CaseBase):
    """A span to check, and who holds it.

    ``owner`` is the id of the item that holds the span (a key item, a fact, an observation)
    and ``index`` the span's 1-based place among that item's spans; the report names a failure
    by both. ``role`` says what check 5 asks of a span on a grid source:

    - ``citation``: a citation the tool stored. Exactly a cell, a G2 entry, the period line or
      a spec, or within one text line; never inside a cell (ingest-v1 section 4.3).
    - ``key_citation``: a citation of an answer key. The same, or inside one cell (user,
      2026-10-27: the key's ``sub`` citations).
    - ``time``: the span of a fact's time. As a key citation: a G2 entry's time and a planned
      hour lie inside their cells.
    - ``internal``: an observation's own span (its cell, its time, a correction). Check 5 is
      not run on it: check 6, a fresh parse compared with the stored observations, covers it.
    """

    owner: Id
    index: int = Field(ge=1)
    span: TextSpan
    role: SpanRole


@dataclass(frozen=True, slots=True)
class GridShape:
    """What check 5 accepts on one grid source, from today's text and today's parse."""

    exact: frozenset[_Interval]  # cells, G2 entries, the period line, the specs
    cells: tuple[_Interval, ...]  # every non-empty cell, in text order
    segments: tuple[_Interval, ...]  # runs of text lines, in text order

    def accepts(self, span: TextSpan, inside_a_cell: bool) -> bool:
        where = (span.char_start, span.char_end)
        if where in self.exact:
            return True
        if "\n" not in span.quote and _within(self.segments, where):
            return True
        return inside_a_cell and _within(self.cells, where)


def grid_shape(source: Source, timezone: str, parsed: GridResult | None = None) -> GridShape:
    """The cells, entries, key lines and text segments of a loaded grid source; ``parsed``
    is its parse when the caller has made it today."""
    text = source.content or ""
    # A line the parser cannot hold is read as a blank line: it ends a table and is no cell.
    lines = [
        Line(line.number, line.start, "") if len(line.text) > MAX_LINE_CHARS else line
        for line in split_lines(text)
    ]
    cells = [
        (cell.start, cell.end)
        for table in find_tables(lines)
        for row in (table.header, *table.rows)
        for cell in split_cells(row)
        if cell.text
    ]
    if parsed is None:
        parsed = parse_source(source, timezone)
    keys = [] if parsed.period is None else [parsed.period.span]
    keys += [spec.span for spec in parsed.specs]
    entries = [o.cell for o in parsed.observations] + keys
    return GridShape(
        exact=frozenset(cells) | {(s.char_start, s.char_end) for s in entries},
        cells=tuple(cells),
        segments=tuple((s.char_start, s.char_end) for s in parsed.text_segments),
    )


def _within(intervals: tuple[_Interval, ...], where: _Interval) -> bool:
    """``where`` lies inside one of ``intervals``, which are disjoint and in text order: only
    the last interval that starts at or before it can hold it."""
    start, end = where
    index = bisect.bisect_right(intervals, start, key=lambda interval: interval[0]) - 1
    return index >= 0 and end <= intervals[index][1]


class _Checker:
    """One loaded case, with what each check needs, computed once per source."""

    def __init__(self, case: CaseInput, stamps: Iterable[SourceStamp] | None) -> None:
        self.case = case
        self.sources = {source.source_id: source for source in case.sources}
        self.stamps = None if stamps is None else {s.source_id: s for s in stamps}
        self.grids: dict[str, GridShape] = {}
        self.parses: dict[str, GridResult] = {}
        self.renderings: dict[str, GridRendering] = {}
        # Longest first: a source's id prefix may begin another's.
        self.prefixes = sorted(
            ((id_prefix(source_id) + ".", source) for source_id, source in self.sources.items()),
            key=lambda item: -len(item[0]),
        )

    def first_failure(self, owned: OwnedSpan) -> SpanCode | None:
        span = owned.span
        source = self.sources.get(span.source_id)
        if source is None:
            return "unknown_source"
        if self._stale(span, source):
            return "stale_source"
        text = source.content or ""
        start, end = span.char_start, span.char_end
        if not (0 <= start < end <= len(text) and text[start:end] == span.quote):
            return "not_at_offsets"
        if not _context_stands(span, text):
            return "context_mismatch"
        if (
            owned.role != "internal"
            and source.rendering == GRID_RENDERING
            and not self._grid(source).accepts(span, owned.role in _INSIDE_A_CELL)
        ):
            return "grid_not_a_cell"
        return None

    def failures(self, owned: Sequence[OwnedSpan]) -> list[SpanFailure]:
        """Checks 1 to 5 on each span: the first code that applies."""
        failures = []
        for o in owned:
            code = self.first_failure(o)
            if code is not None:
                failures.append(
                    SpanFailure(owner=o.owner, index=o.index, source_id=o.span.source_id, code=code)
                )
        return failures

    def _stale(self, span: TextSpan, source: Source) -> bool:
        if span.content_sha256 is not None and span.content_sha256 != source.content_sha256:
            return True
        if self.stamps is None:
            return False
        stamp = self.stamps.get(source.source_id)
        return stamp is None or (stamp.content_sha256, stamp.text_normalisation) != (
            source.content_sha256,
            source.text_normalisation,
        )

    def _grid(self, source: Source) -> GridShape:
        shape = self.grids.get(source.source_id)
        if shape is None:
            shape = grid_shape(source, self.case.timezone, self.parse(source))
            self.grids[source.source_id] = shape
        return shape

    def parse(self, source: Source) -> GridResult:
        """Today's parse of a grid source."""
        parsed = self.parses.get(source.source_id)
        if parsed is None:
            parsed = self.parses[source.source_id] = parse_source(source, self.case.timezone)
        return parsed

    def rendering(self, source: Source) -> GridRendering:
        """Today's rendering of a grid source, for the evidence of its computed lines."""
        rendering = self.renderings.get(source.source_id)
        if rendering is None:
            rendering = render_grid(source, self.parse(source), self.case.timezone)
            self.renderings[source.source_id] = rendering
        return rendering

    def grid_sources(self) -> list[Source]:
        return [s for s in self.case.sources if s.rendering == GRID_RENDERING]

    def source_of(self, line_id: str) -> Source | None:
        """The source whose id prefix starts ``line_id`` (a line or computed id of ingest)."""
        for prefix, source in self.prefixes:
            if line_id.startswith(prefix):
                return source
        return None


def _context_stands(span: TextSpan, text: str) -> bool:
    start, end = span.char_start, span.char_end
    if span.prefix is not None and (
        start < len(span.prefix) or text[start - len(span.prefix) : start] != span.prefix
    ):
        return False
    return span.suffix is None or text[end : end + len(span.suffix)] == span.suffix


def _unique(owned: Sequence[OwnedSpan]) -> None:
    if len({(o.owner, o.index) for o in owned}) != len(owned):
        raise ValueError("two spans share one owner and index")


def check_spans(
    case: CaseInput,
    spans: Iterable[OwnedSpan],
    *,
    stamps: Iterable[SourceStamp] | None = None,
    name: InputName = "key",
) -> InputResult:
    """Checks 1 to 5 on every span, against the case as ``load_case`` gives it (B8).

    ``stamps`` are the case model's source stamps when the spans come from one (check 2); the
    answer key has none. Raises ``ValueError`` when two spans have one owner and index: the
    report could not tell them apart. Pure: no I/O, nothing logged.
    """
    owned = tuple(spans)
    _unique(owned)
    failures = _Checker(case, stamps).failures(owned)
    return InputResult(name=name, spans=len(owned), failures=tuple(failures))


# --- A stored case model and its run (checks 6 to 10) ---------------------------------------------


def owned_spans(model: CaseModel) -> tuple[OwnedSpan, ...]:
    """Every span of a case model, with its owner and what check 5 asks of it (§4): a fact's
    citations (``citation``; so citation ``n`` is span ``n`` of its fact), then the spans of
    its times (``time``); every span of an observation (``internal``: its cell, its time, its
    corrections; check 6 covers them). Indexes count from 1 per owner."""
    owned: list[OwnedSpan] = []
    for fact in model.facts:
        spans: list[tuple[TextSpan, SpanRole]] = [(span, "citation") for span in fact.citations]
        spans += [
            (stamp.span, "time")
            for stamp in (fact.recorded, fact.effective)
            if stamp is not None and stamp.span is not None
        ]
        owned += _owned(fact.fact_id, spans)
    for observation in model.observations:
        found = [m for m in iter_models(observation) if isinstance(m, TextSpan)]
        owned += _owned(observation.observation_id, [(span, "internal") for span in found])
    return tuple(owned)


def _owned(owner: str, spans: Sequence[tuple[TextSpan, SpanRole]]) -> list[OwnedSpan]:
    return [
        OwnedSpan.model_validate({"owner": owner, "index": index, "span": span, "role": role})
        for index, (span, role) in enumerate(spans, start=1)
    ]


def check_stored(case: CaseInput, model: CaseModel, record: "RunRecord") -> InputResult:
    """Checks 1 to 10 on a case model ingest stored and the record of its run (§4, §8).

    Checks 1 to 5 run on every span of ``model`` (``owned_spans``) with its source stamps,
    checks 6 to 10 as the module says; the result counts the spans, the observations compared
    and the computed references checked, and holds the ``version_changed`` notices. Ingest
    runs it before its write on the record it is about to write; the ``check-citations``
    command on a stored case and the record of the run that stored it.

    Raises ``ValueError`` when the model or the record is of another case than ``case``, or
    two spans share one owner and index. Pure: no I/O, nothing logged.
    """
    if model.case_id != case.case_id or record.case_id != case.case_id:
        raise ValueError("the case model or the run record is of another case")
    owned = owned_spans(model)
    _unique(owned)
    checker = _Checker(case, model.sources)
    failures = checker.failures(owned)
    failed = {(f.owner, f.index) for f in failures}
    entries = _entries(model, record)
    observations, drifted = _drift(checker, model)
    computed, computed_failures = _computed(checker, model, entries)
    failures += drifted + computed_failures + _provenance(checker, model, record, entries, failed)
    return InputResult(
        name="stored",
        spans=len(owned),
        failures=tuple(failures),
        observations=observations,
        computed=computed,
        notices=version_notices(record),
    )


def version_notices(record: "RunRecord") -> tuple[Notice, ...]:
    """``version_changed`` for the parser and the renderer, when today's is not the run's."""
    versions = record.versions
    found = []
    if versions.grid_parser != COMPONENT:
        found.append(Notice(component="grid_parser", at_run=versions.grid_parser, today=COMPONENT))
    if versions.grid_render != RENDERING:
        found.append(Notice(component="grid_render", at_run=versions.grid_render, today=RENDERING))
    return tuple(found)


def _entries(model: CaseModel, record: "RunRecord") -> dict[str, "FactProvenance"]:
    """The record's provenance of each stored fact the run produced. A fact another run or a
    person produced has none here, even when an entry carries its id."""
    entries = {entry.fact_id: entry for entry in record.provenance}
    return {
        fact.fact_id: entries[fact.fact_id]
        for fact in model.facts
        if fact.fact_id in entries and _of_run(fact, record.run_id)
    }


def _of_run(fact: Fact, run_id: str) -> bool:
    return isinstance(fact.produced_by, ByTool) and fact.produced_by.run_id == run_id


def _drift(checker: _Checker, model: CaseModel) -> tuple[int, list[SpanFailure]]:
    """Check 6: the observations compared (both sides, by id) and those that drifted."""
    fresh = {
        o.observation_id: o
        for source in checker.grid_sources()
        for o in checker.parse(source).observations
    }
    stored = {o.observation_id: o for o in model.observations}
    ids = [*fresh, *(observation_id for observation_id in stored if observation_id not in fresh)]
    drifted = []
    for observation_id in ids:
        was, now = stored.get(observation_id), fresh.get(observation_id)
        if was != now:
            cell = (was if was is not None else fresh[observation_id]).cell
            drifted.append(
                SpanFailure(
                    owner=observation_id,
                    index=None,
                    source_id=cell.source_id,
                    code="observation_drift",
                )
            )
    return len(ids), drifted


def _computed(
    checker: _Checker, model: CaseModel, entries: Mapping[str, "FactProvenance"]
) -> tuple[int, list[SpanFailure]]:
    """Checks 7 to 9 on every computed reference of the run's stored facts."""
    count, failures = 0, []
    for fact in model.facts:
        entry = entries.get(fact.fact_id)
        if entry is None:
            continue
        for ref in entry.references:
            if ref.kind != "computed":
                continue
            count += 1
            source = checker.source_of(ref.line_id)
            code = _computed_failure(checker, source, fact, ref)
            if code is not None:
                where = fact.citations[0].source_id if source is None else source.source_id
                failures.append(
                    SpanFailure(owner=fact.fact_id, index=ref.ref, source_id=where, code=code)
                )
    return count, failures


def _computed_failure(
    checker: _Checker, source: Source | None, fact: Fact, ref: "Reference"
) -> Literal["computed_withheld", "computed_unknown", "computed_evidence"] | None:
    if source is None or source.rendering != GRID_RENDERING:
        return "computed_unknown"
    parsed = checker.parse(source)
    if parsed.gaps_withheld and _names_a_gap(ref.line_id, source.source_id):
        return "computed_withheld"
    computed_ids = {item.id for item in (*parsed.gaps, *parsed.longest_intervals)}
    computed_ids |= {check.id for check in parsed.order_checks}
    if ref.line_id not in computed_ids:
        return "computed_unknown"
    line = checker.rendering(source).table.lines.get(ref.line_id)
    evidence = set() if line is None or line.kind != "computed" else set(map(_place, line.spans))
    count = len(fact.citations)
    held = {_place(fact.citations[n - 1]) for n in ref.citations if 1 <= n <= count}
    return None if held == evidence else "computed_evidence"


def _names_a_gap(line_id: str, source_id: str) -> bool:
    kind = line_id.removeprefix(id_prefix(source_id) + ".").split(".", 1)[0]
    return kind in _GAP_KINDS


def _place(span: TextSpan) -> _Place:
    return (span.source_id, span.char_start, span.char_end)


def _provenance(
    checker: _Checker,
    model: CaseModel,
    record: "RunRecord",
    entries: Mapping[str, "FactProvenance"],
    failed: set[tuple[str, int | None]],
) -> list[SpanFailure]:
    """Check 10, from both sides: each citation of a stored fact has an entry with its
    offsets (a citation that failed checks 1 to 5 keeps that code); each entry names
    citations the stored fact has (the fact as a whole: no index)."""
    failures = []
    for fact in model.facts:
        entry = entries.get(fact.fact_id)
        given = {} if entry is None else _given(entry)
        for n, span in enumerate(fact.citations, start=1):
            if (fact.fact_id, n) not in failed and given.get(n) != (span.char_start, span.char_end):
                failures.append(_unprovenanced(fact.fact_id, n, span.source_id))
        if entry is not None and not _names_its_citations(entry, len(fact.citations)):
            failures.append(_unprovenanced(fact.fact_id, None, fact.citations[0].source_id))
    stored = {fact.fact_id for fact in model.facts}
    for entry in record.provenance:
        if entry.fact_id not in stored:
            sources = [checker.source_of(ref.line_id) for ref in entry.references]
            where = next((source.source_id for source in sources if source is not None), None)
            failures.append(_unprovenanced(entry.fact_id, None, where))
    return failures


def _given(entry: "FactProvenance") -> dict[int, tuple[int, int] | None]:
    """The offsets the record gives for each citation number of a fact; None for a number
    that two references give with different offsets (P30), which no citation matches. Lists
    of unequal length are ``_names_its_citations``'s failure, not a reason to stop here."""
    given: dict[int, tuple[int, int] | None] = {}
    for ref in entry.references:
        for n, span in zip(ref.citations, ref.spans, strict=False):
            offsets = (span[0], span[1])
            given[n] = offsets if given.get(n, offsets) == offsets else None
    return given


def _names_its_citations(entry: "FactProvenance", count: int) -> bool:
    """The entry counts the fact's citations right, and names each of them by a number it has
    and with one pair of offsets."""
    return entry.citations == count and all(
        len(ref.citations) == len(ref.spans) and all(1 <= n <= count for n in ref.citations)
        for ref in entry.references
    )


def _unprovenanced(fact_id: str, index: int | None, source_id: str | None) -> SpanFailure:
    return SpanFailure(owner=fact_id, index=index, source_id=source_id, code="provenance")
