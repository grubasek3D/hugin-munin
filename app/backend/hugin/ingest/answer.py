"""Ingest step 5: the answer the model gives for one document, and how code resolves it
(design note ``tech/ingest-v1.md`` §4, §5.2, §5.3; §16 decisions 2 to 5).

**The answer schema** (§5.2) is what the server's JSON-schema mode forces and the provider's
validate-or-retry keeps: ``DocumentFacts`` for the document call, ``CorrectedFacts`` for the
one correction call. It carries types, the 22 kinds and the statuses as enums, and lengths,
and nothing more. The rules a pydantic validator would add (the fact-kind rules of the case
model, V13 on the tool's own words, ``local`` against its precision) are checked here, per
fact, after a schema-valid answer: a model that copies a ``${...}`` placeholder into one
statement (6 of 6 probe runs on s04) then costs one correction of that fact, not a whole new
answer.

**Resolution** (§4): every reference becomes spans of the source, and the stored quote is
always the source's text at those offsets, never the model's string.

- A prose source (``text-lines-v1``): the line id and the quote go to the quote locator
  (``hugin.case.lines``, ``quote-locate-v1``).
- A grid source (``grid-render-v1``): the reference goes to the renderer's id table
  (``hugin.grid.render.IdTable``). A text line of the grid is then located the prose way, in
  the rendering's ``text_lines``. A cell, a head and a key line (the period, a frequency spec)
  give their whole span, and a quote on them is ignored and counted (§4.3; check 5 of
  citation-checker-v1 accepts nothing inside a key line or a cell as a citation). A computed
  line gives its evidence spans (§4.4).
- **IN11 (a)** (``ingest-resolve-v2``; design note ``tech/in11-grid-content-v1.md`` §2, user D130
  and D172): a column line cited with a quote and no label is not resolved to its head straight
  away. ``IdTable.locate`` searches the quote in that line's printed words by
  ``quote-locate-v1``'s matching rule and cites the whole cells whose values the located
  span touches (or the head, when it touches the head and no value), counted as located. A
  quote that does not locate (``not_in_line``, ``no_cell``, ``several_cells``) leaves the
  column head, as before, and is counted by its reason; it calls for no correction itself.
- The citations of a fact are its references' spans in the model's order, then the evidence
  of its computed references, without duplicates (§4.6).

**Times** (§4.5). On a fact that cites cells or heads of a grid, the time is the parser's:
the ``Observation.time`` the cited cells share, or, when they have several, the one whose
words equal ``when.as_written``; without ``as_written`` such a fact has no time. The cell's
own text can give the time instead (user, 2026-11-12, P12: „NZK 6:10” in the 6:15 column):
when ``as_written`` names one time (a single ``H:MM``, or a single ``DD.MM.RRRR`` and no
clock) and stands in the text of the cited cells outside the parser's own time words, it
must stand there exactly once and pass the prose checks below; the time is then
``stated_in_text`` with the span of those words. If it stands there but fails a check
(``time_format``, ``time_mismatch``, ``clock_change``, ``time_several_in_evidence``), the
failure goes to the correction call and the fact keeps the parser's time meanwhile, and
after it if it still fails (``times_replaced`` in the tally). Words that name no single
time, or stand in no cited cell (a column head, say), leave the parser's time silently. An
order's
``Odstawiono: „—”`` gives no time (user, 2026-10-27, "popołudnie, 4"): beside other cells
the fact takes theirs, beside text lines or computed lines it reads them as below, and
resting on such cells alone it has none. A blank planned dose keeps the parser's planned
hour (``basis: derived``), and any other blank cell keeps its time. On any other
fact (a prose source, a grid fact that cites no cell) ``as_written`` must occur exactly
once inside the fact's evidence by the locator's rule, ``local`` must fit its precision, and
a single ``H:MM`` or ``DD.MM.RRRR`` in ``as_written`` must agree with ``local``. Code then
builds the ``CitedTimeStamp`` on the case's clock. On a grid, the period and the spec lines
are not searched: a time span inside them is not citable (check 5 again).

**P11 and P12** (user D156, ``ingest-resolve-v2``). A clock time found inside a longer number
does not count in prose either (``„4:25”`` in ``„14:25”``): the prose search uses the same
edge rule as the cell search (D73). A time from a cell's text with a clock and no date must
fall on the date that puts it nearest the cell's parser time (its midpoint for an interval):
the day before, the same day and the day after are tried, and ``local`` must name that date,
else ``time_mismatch`` (rule ``cell_text``) with a correction naming the date; a tie of 12
hours is a mismatch too. Words with a date keep the date check of ``agrees``.

**The value check** (IN11 (b), ``hugin.ingest.values``): the numbers in a fact's statement must
stand in the text its references resolved to (§3.3): every citation span; for each cited grid
cell or head, its parser time words, and for a cell also the words printed with it (its
column's head or day head, its entry delay, its planned hour); for a computed reference, its
printed line without the bracketed ids. Never the model's own words. A cell's numbers take its
``Observation.unit``. A miss goes to the correction call; a fact still missing a number after
it is not stored (``value_not_in_evidence``; D172 question 1 (a)). It runs on every fact,
prose and grid (question 3 (a)). A check that raises (a bug in it, review F1 2026-11-17)
costs that one fact, not the run: the fact is not stored (``value_check_failed``, with the
exception's class in ``FactResolution.value_error``), goes to no correction call (there is
nothing the model could correct), is counted in the run record and logged by ids.

**Failure codes.** A reference: ``unknown_line``, ``several_in_line``, ``not_in_line`` (the
locator), ``unknown_label``, ``entry_needed``, ``unknown_entry`` (the id table), ``too_long``
(a whole-line span over the case model's ``QUOTE_CHARS``). A time: ``time_format``,
``clock_change``, ``time_mismatch``, ``time_not_in_evidence``, ``time_several_in_evidence``.
A fact: ``attribute_rule``, ``diagnosis_role_rule``, ``statement_identity`` (V13), and the
value check's ``value_not_in_evidence`` and ``value_check_failed``. After the correction
call a failed reference and a failed time are dropped; a fact is dropped when a fact rule
still fails, when no reference resolved (``no_citation``, V11), when its value check raised,
or when a number of its statement is still missing (§5.3).

**The correction round keeps a fact's identity** (``ingest-resolve-v3``; review of the first
live score sheet, 2026-11-17, pending the owner's confirmation): a corrected fact replaces
the first version only when it is the same fact (``refusal``). It must keep the first
version's kind (``kind_changed``); it must not take the statement of another fact of the same
answer in place of its own (``copies_another_fact``; statements compared after NFC with
whitespace runs collapsed); no line on which a reference of the first version resolved may
hold only failing references in it (``reference_broken``); at least one of its references
must resolve (``resolves_nothing``); and it must cite, with a reference that resolves, a line
the first version cited (``no_shared_line``). A first version with no resolving reference
(every reference failed, whatever the code) may also be corrected on another line when its
correction keeps the statement word for word: a line fix of the same fact. A refused
correction leaves the first version, finalised as a fact the model did not correct: its
failed references and time are dropped, never replaced. Refusals are counted by reason. The
rule has an off-switch (``IDENTITY_RULE``), and ``RESOLVER`` says when it is off.

Nothing here logs or raises with case text in the message, and the result objects keep case
text (statements, quotes, labels) out of their ``repr``. The correction message holds case
text by design: it goes to the model, so only to the call log.
"""

import calendar
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from functools import cache
from typing import Final, Literal, Self
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hugin.case.lines import (
    Located,
    NotLocated,
    SourceLines,
    clean_ref,
    line_prefix,
    occurrences,
    prepare_quote,
)
from hugin.case.manifest import Source
from hugin.case.model import (
    DiagnosisRole,
    Fact,
    FactKind,
    FactStatus,
    Observation,
    PatientAttribute,
)
from hugin.case.text import identity_problem
from hugin.case.values import CitedTimeStamp, ProducedBy, TextSpan
from hugin.grid.cells import is_blank, lexicon
from hugin.grid.parser import GRID_RENDERING
from hugin.grid.render import GridRendering, IdTable, Refused, Resolved, Unlocatable, Unlocated
from hugin.grid.result import GridResult
from hugin.ingest.values import (
    NOTHING_CHECKED,
    Checked,
    Evidence,
    Missing,
    check_values,
    unit_of,
)

logger = logging.getLogger(__name__)

# The off-switch of the correction round's identity rule (``refusal``; pending the owner's
# confirmation). Set it to False to take every correction as v2 did: ``refusal`` then returns
# None, and RESOLVER names the switched-off rule, so no run record claims a rule that did not
# run. Keep the record's ``corrections_refused`` field (its counts stay empty): a full revert
# of v3 makes the v3 records that hold the field unreadable (``extra="forbid"``).
IDENTITY_RULE: Final = True
# The resolver's version (in11-grid-content-v1 §5): v2 is IN11 (a), the value check with its
# unit table, P11 and P12; v3 adds the correction round's identity rule (``refusal``) and
# reads a clock before a colon in the time check. A run record written before v2 reads
# ``ingest-resolve-v1``.
RESOLVER: Final = "ingest-resolve-v3" if IDENTITY_RULE else "ingest-resolve-v3-off"

# --- The answer schema (§5.2) ------------------------------------------------------------------

MAX_FACTS: Final = 150
MAX_REFS: Final = 40
STATEMENT_CHARS: Final = 400
LINE_CHARS: Final = 96
LABEL_CHARS: Final = 256
QUOTE_CHARS: Final = 400
MAX_ENTRY: Final = 99
AS_WRITTEN_CHARS: Final = 64
# Wall-clock forms of `local`: a month, a day, a day and a minute, a day and a second. ASCII
# digits only; which form fits which precision is checked per fact (time_format).
LOCAL_PATTERN: Final = r"^[0-9]{4}-[0-9]{2}(-[0-9]{2}(T[0-9]{2}:[0-9]{2}(:[0-9]{2})?)?)?$"

type WhenPrecision = Literal["second", "minute", "hour", "part_of_day", "day", "month"]


class AnswerBase(BaseModel):
    """A part of a model's answer: frozen, no unknown field (``additionalProperties: false``
    in the schema the server forces), and no input echoed in a validation error."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class Ref(AnswerBase):
    """One reference (§4.1), the same shape for every kind of line. ``line`` is required.
    A prose line takes ``quote`` (null: the whole line); a column line takes ``label`` (null
    or empty: the column head); an order line takes ``label`` (a column name or a day head)
    and ``entry`` when that day has several entries; a computed line takes nothing more."""

    line: str = Field(min_length=1, max_length=LINE_CHARS, repr=False)
    label: str | None = Field(default=None, max_length=LABEL_CHARS, repr=False)
    entry: int | None = Field(default=None, ge=1, le=MAX_ENTRY)
    quote: str | None = Field(default=None, min_length=1, max_length=QUOTE_CHARS, repr=False)


class When(AnswerBase):
    """The time a fact refers to, as the model reads it (§4.5)."""

    as_written: str = Field(min_length=1, max_length=AS_WRITTEN_CHARS, repr=False)
    local: str = Field(pattern=LOCAL_PATTERN)
    precision: WhenPrecision
    approximate: bool


class AnswerFact(AnswerBase):
    """One fact as the model writes it. ``statement`` is the tool's own words: V13 and the
    fact-kind rules are checked by ingest, not here (§5.2)."""

    kind: FactKind
    statement: str = Field(min_length=1, max_length=STATEMENT_CHARS, repr=False)
    status: FactStatus | None = None
    attribute: PatientAttribute | None = None
    diagnosis_role: DiagnosisRole | None = None
    when: When | None = None
    evidence: tuple[Ref, ...] = Field(min_length=1, max_length=MAX_REFS)


class DocumentFacts(AnswerBase):
    """The answer of one document call: its facts, in the model's order (numbered from 1)."""

    facts: tuple[AnswerFact, ...] = Field(max_length=MAX_FACTS)


class CorrectedFact(AnswerBase):
    """A corrected fact, by its number in the first answer."""

    number: int = Field(ge=1, le=MAX_FACTS)
    fact: AnswerFact


class CorrectedFacts(AnswerBase):
    """The answer of the correction call: only the corrected facts (§5.3)."""

    facts: tuple[CorrectedFact, ...] = Field(max_length=MAX_FACTS)


# --- Codes and results -------------------------------------------------------------------------

type RefCode = Literal[
    "unknown_line",
    "several_in_line",
    "not_in_line",
    "unknown_label",
    "entry_needed",
    "unknown_entry",
    "too_long",
]
type TimeCode = Literal[
    "time_format",
    "clock_change",
    "time_mismatch",
    "time_not_in_evidence",
    "time_several_in_evidence",
]
type FactCode = Literal["attribute_rule", "diagnosis_role_rule", "statement_identity"]
type ValueCode = Literal["value_not_in_evidence", "value_check_failed"]
type RefusalCode = Literal[
    "kind_changed", "copies_another_fact", "reference_broken", "resolves_nothing", "no_shared_line"
]
type DropCode = FactCode | ValueCode | Literal["no_citation"]
type ProvenanceKind = Literal["prose", "keyline", "cell", "head", "computed"]
# Which time rule ran: the words in the evidence, the parser's time of the cited cells, or
# the words in the text of the cited cells (P12; the fact then keeps the parser's time).
type TimeRule = Literal["text", "cells", "cell_text"]

REF_CODES: Final[frozenset[str]] = frozenset(
    {
        "unknown_line",
        "several_in_line",
        "not_in_line",
        "unknown_label",
        "entry_needed",
        "unknown_entry",
        "too_long",
    }
)
TIME_CODES: Final[frozenset[str]] = frozenset(
    {
        "time_format",
        "clock_change",
        "time_mismatch",
        "time_not_in_evidence",
        "time_several_in_evidence",
    }
)
FACT_CODES: Final[frozenset[str]] = frozenset(
    {"attribute_rule", "diagnosis_role_rule", "statement_identity"}
)
VALUE_CODES: Final[frozenset[str]] = frozenset({"value_not_in_evidence", "value_check_failed"})
DROP_CODES: Final[frozenset[str]] = FACT_CODES | VALUE_CODES | {"no_citation"}
UNLOCATED_CODES: Final[frozenset[str]] = frozenset({"not_in_line", "no_cell", "several_cells"})


@dataclass(frozen=True, slots=True)
class Provenance:
    """What one reference resolved to, for the run record (§9): ids, numbers and offsets only.

    ``ref``: the reference's number in the fact's evidence (from 1). ``citations``: the
    numbers (from 1) of the fact's citations it gave, after duplicates were merged; for a
    computed line, its evidence. ``line_id``: the line the reference names in the table; for
    a prose reference, the line its span lies in (``corrected`` when the model cited another
    one). ``line``: a prose span's 1-based source line. ``observation_id``: the cell's
    observation, or for a head the column's first observation. ``quote_ignored``: a quote on
    a grid reference that takes none (§4.3).

    IN11 (a): ``observation_ids`` every cell the reference cites, in line order
    (``observation_id`` is the first); ``located`` a quote on a column line located in it;
    ``unlocated`` why such a quote was not (the reference is then the column head)."""

    ref: int
    kind: ProvenanceKind
    line_id: str
    citations: tuple[int, ...]
    line: int | None = None
    observation_id: str | None = None
    corrected: bool = False
    quote_ignored: bool = False
    observation_ids: tuple[str, ...] = ()
    located: bool = False
    unlocated: Unlocatable | None = None


@dataclass(frozen=True, slots=True)
class RefFailure:
    """A reference that did not resolve. ``ref`` is its number in the evidence; the other
    fields serve the correction message: ``count`` (how often the quote stands in the line),
    ``labels`` (what an ``unknown_label`` line has), ``entries`` (how many entries the day of
    an ``entry_needed`` or ``unknown_entry`` reference has)."""

    ref: int
    code: RefCode
    reference: Ref = field(repr=False)
    count: int = 0
    labels: tuple[str, ...] = field(default=(), repr=False)
    entries: int = 0


@dataclass(frozen=True, slots=True)
class TimeFailure:
    """A time that did not resolve; ``count`` for ``time_several_in_evidence``. With the rule
    ``cell_text`` the fact keeps the parser's time of its cells in ``effective``. ``day``: a
    ``time_mismatch`` of P12's day rule, with the ``expected`` date (none for a tie of 12
    hours), for the correction message."""

    code: TimeCode
    rule: TimeRule
    count: int = 0
    day: bool = False
    expected: date | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class FactResolution:
    """One fact of an answer, resolved: its citations, their provenance, its time, and what
    failed. The fact is kept when at least one reference resolved and no fact rule failed;
    a failed reference or time is then dropped, never stored. A time failed in a cell's text
    (rule ``cell_text``) leaves the parser's time of the cells in ``effective``.
    ``value_error``: the class of the exception the value check raised on this fact (then
    ``values`` is ``NOTHING_CHECKED`` and the fact is not kept, ``value_check_failed``)."""

    number: int
    answer: AnswerFact = field(repr=False)
    citations: tuple[TextSpan, ...]
    provenance: tuple[Provenance, ...]
    effective: CitedTimeStamp | None
    ref_failures: tuple[RefFailure, ...] = ()
    time_failure: TimeFailure | None = None
    fact_failures: tuple[FactCode, ...] = ()
    values: Checked = NOTHING_CHECKED
    value_error: str | None = None

    @property
    def value_failures(self) -> tuple[Missing, ...]:
        """The numbers of the statement that stand nowhere in the checked text (IN11 (b))."""
        return self.values.missing

    @property
    def failed(self) -> bool:
        """Anything to correct. A value check that raised is nothing the model can correct."""
        return bool(
            self.ref_failures or self.time_failure or self.fact_failures or self.value_failures
        )

    @property
    def drop_reason(self) -> DropCode | None:
        """Why the fact cannot be stored as it stands, or None when it can: a fact rule, no
        citation, a value check that raised, then a number the citations do not hold."""
        if self.fact_failures:
            return self.fact_failures[0]
        if not self.citations:
            return "no_citation"
        if self.value_error is not None:
            return "value_check_failed"
        if self.value_failures:
            return "value_not_in_evidence"
        return None

    @property
    def kept(self) -> bool:
        return self.drop_reason is None

    def to_fact(self, fact_id: str, produced_by: ProducedBy) -> Fact:
        """The case-model fact, a new proposal. ``ValueError`` for a fact that is not kept."""
        if not self.kept:
            raise ValueError(f"fact {self.number} is not kept ({self.drop_reason})")
        answer = self.answer
        return Fact(
            fact_id=fact_id,
            kind=answer.kind,
            statement=answer.statement,
            status=answer.status,
            attribute=answer.attribute,
            diagnosis_role=answer.diagnosis_role,
            citations=self.citations,
            effective=self.effective,
            produced_by=produced_by,
        )


@dataclass(frozen=True, slots=True)
class Tally:
    """The counts of one document's final resolution, for the run record and the CLI line
    (§9): facts kept and dropped by reason; references and times dropped by reason, over
    every fact; lines corrected and grid quotes ignored, over every resolved reference;
    numbers of a correction answer that named no failing fact or repeated one. A time that
    failed in a cell's text while the fact kept the parser's time is no dropped time: it is
    counted by reason in ``times_replaced``.

    IN11: ``quotes_located`` the quotes on column lines located there, ``quotes_unlocated``
    those that were not, by reason (``quotes_ignored`` keeps its meaning: a quote on a
    reference that takes none); ``values_checked`` the numbers of the statements checked,
    ``units_unchecked`` those that stood only without a known unit beside them.

    ``corrections_refused``: corrected facts that were not the fact they correct, by reason
    (``refusal``); the first version stood instead."""

    facts: int
    kept: int
    facts_dropped: Mapping[str, int]
    references_dropped: Mapping[str, int]
    times_dropped: Mapping[str, int]
    lines_corrected: int
    quotes_ignored: int
    corrections_ignored: int
    times_replaced: Mapping[str, int] = field(default_factory=dict)
    quotes_located: int = 0
    quotes_unlocated: Mapping[str, int] = field(default_factory=dict)
    values_checked: int = 0
    units_unchecked: int = 0
    corrections_refused: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DocumentResolution:
    """Every fact of one document's answer, resolved, in the answer's order. ``grid``: the
    source is a grid (the correction message then says which lines hold no citable time).
    After a correction call, ``corrected`` holds the numbers whose corrected fact was taken,
    and ``refused`` the numbers whose corrected fact was refused, with the reason."""

    source_id: str
    facts: tuple[FactResolution, ...]
    grid: bool = False
    corrected: frozenset[int] = frozenset()
    corrections_ignored: int = 0
    refused: Mapping[int, RefusalCode] = field(default_factory=dict)

    @property
    def failing(self) -> tuple[FactResolution, ...]:
        return tuple(fact for fact in self.facts if fact.failed)

    @property
    def kept(self) -> tuple[FactResolution, ...]:
        return tuple(fact for fact in self.facts if fact.kept)

    def tally(self) -> Tally:
        dropped = Counter(f.drop_reason for f in self.facts if f.drop_reason is not None)
        refs = Counter(failure.code for f in self.facts for failure in f.ref_failures)
        failed = [(f.time_failure, f.effective) for f in self.facts if f.time_failure is not None]
        times = Counter(failure.code for failure, kept in failed if kept is None)
        replaced = Counter(failure.code for failure, kept in failed if kept is not None)
        provenance = [p for f in self.facts for p in f.provenance]
        unlocated = Counter(p.unlocated for p in provenance if p.unlocated is not None)
        return Tally(
            facts=len(self.facts),
            kept=len(self.kept),
            facts_dropped=dict(sorted(dropped.items())),
            references_dropped=dict(sorted(refs.items())),
            times_dropped=dict(sorted(times.items())),
            lines_corrected=sum(p.corrected for p in provenance),
            quotes_ignored=sum(p.quote_ignored for p in provenance),
            corrections_ignored=self.corrections_ignored,
            times_replaced=dict(sorted(replaced.items())),
            quotes_located=sum(p.located for p in provenance),
            quotes_unlocated=dict(sorted(unlocated.items())),
            values_checked=sum(f.values.values for f in self.facts),
            units_unchecked=sum(f.values.units_unchecked for f in self.facts),
            corrections_refused=dict(sorted(Counter(self.refused.values()).items())),
        )


def fact_id(source_id: str, number: int) -> str:
    """``f.<prefix>.<nnn>``: the fact's number in extraction order per source (§8)."""
    return f"f.{line_prefix(source_id)}.{number:03d}"


# --- The resolver ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Hit:
    """A reference that resolved, before its spans are merged into the fact's citations. A
    ``cell`` has one observation id per span; a ``head`` the column's first observation."""

    ref: int
    kind: ProvenanceKind
    line_id: str
    spans: tuple[TextSpan, ...]
    line: int | None = None
    observation_ids: tuple[str, ...] = ()
    corrected: bool = False
    quote_ignored: bool = False
    located: bool = False
    unlocated: Unlocatable | None = None


class _NoTimeError(Exception):
    """A time that does not resolve, inside the resolver only."""

    def __init__(
        self, code: TimeCode, count: int = 0, day: bool = False, expected: date | None = None
    ) -> None:
        super().__init__(code)
        self.code: TimeCode = code
        self.count = count
        self.day = day
        self.expected = expected


_PROVENANCE: Final[Mapping[str, ProvenanceKind]] = {
    "text": "prose",
    "period": "keyline",
    "spec": "keyline",
    "cell": "cell",
    "head": "head",
    "computed": "computed",
}


@dataclass(frozen=True, slots=True)
class _Grid:
    rendering: GridRendering
    observations: Mapping[str, Observation]
    # The period and spec spans: whole-span citations, never searched for a time.
    key_spans: frozenset[tuple[int, int]]


class DocumentResolver:
    """Resolves the model's answers for one source of a case. Build it with ``prose`` or
    ``grid``; ``resolve`` the document answer, then ``correct`` it with the correction
    answer, if there was a correction call."""

    def __init__(self, source: Source, timezone_name: str, grid: _Grid | None) -> None:
        if source.content is None:
            raise ValueError(f"{source.source_id}: not a loaded source")
        self.source_id = source.source_id
        self.text = source.content
        self.content_sha256 = source.content_sha256
        self.zone = ZoneInfo(timezone_name)
        self._grid = grid
        self.lines = (
            SourceLines(source.source_id, source.content)
            if grid is None
            else grid.rendering.text_lines
        )

    @classmethod
    def prose(cls, source: Source, timezone_name: str) -> Self:
        """A source the model reads in ``text-lines-v1``: every source that is not a grid."""
        if source.rendering == GRID_RENDERING:
            raise ValueError(f"{source.source_id}: a grid source resolves through its rendering")
        return cls(source, timezone_name, None)

    @classmethod
    def grid(
        cls, source: Source, result: GridResult, rendering: GridRendering, timezone_name: str
    ) -> Self:
        """A grid source, with its parse and its ``grid-render-v1`` rendering."""
        if source.rendering != GRID_RENDERING:
            raise ValueError(f"{source.source_id}: not a grid source")
        if not source.source_id == result.source_id == rendering.source_id:
            raise ValueError(f"{source.source_id}: the parse or rendering of another source")
        keys = frozenset(
            (span.char_start, span.char_end)
            for line in rendering.table.lines.values()
            if line.kind in ("period", "spec")
            for span in line.spans
        )
        observations = {o.observation_id: o for o in result.observations}
        return cls(source, timezone_name, _Grid(rendering, observations, keys))

    @property
    def table(self) -> IdTable | None:
        return None if self._grid is None else self._grid.rendering.table

    # --- documents -------------------------------------------------------------------------

    def resolve(self, answer: DocumentFacts) -> DocumentResolution:
        return DocumentResolution(
            self.source_id,
            tuple(self.resolve_fact(n, fact) for n, fact in enumerate(answer.facts, start=1)),
            grid=self._grid is not None,
        )

    def correct(self, first: DocumentResolution, answer: CorrectedFacts) -> DocumentResolution:
        """The final resolution after the correction call (§5.3): each failing fact the
        model answered again, by number, is resolved anew and takes the first version's place
        when it is the same fact (``refusal``); a refused one, and a failing fact the model
        left out, stay as they were. A number that names no failing fact, or repeats one, is
        ignored and counted."""
        if first.source_id != self.source_id:
            raise ValueError(f"{first.source_id}: the resolution of another source")
        failing = {fact.number: fact for fact in first.failing}
        statements = {fact.number: statement_key(fact.answer.statement) for fact in first.facts}
        seen: set[int] = set()
        again: dict[int, FactResolution] = {}
        refused: dict[int, RefusalCode] = {}
        ignored = 0
        for item in answer.facts:
            if item.number not in failing or item.number in seen:
                ignored += 1
                continue
            seen.add(item.number)
            corrected = self.resolve_fact(item.number, item.fact)
            others = frozenset(key for n, key in statements.items() if n != item.number)
            reason = refusal(failing[item.number], corrected, others)
            if reason is None:
                again[item.number] = corrected
            else:
                refused[item.number] = reason
        return DocumentResolution(
            self.source_id,
            tuple(again.get(fact.number, fact) for fact in first.facts),
            grid=first.grid,
            corrected=first.corrected | frozenset(again),
            corrections_ignored=first.corrections_ignored + ignored,
            refused={**first.refused, **refused},
        )

    # --- one fact --------------------------------------------------------------------------

    def resolve_fact(self, number: int, answer: AnswerFact) -> FactResolution:
        hits: list[_Hit] = []
        failures: list[RefFailure] = []
        for ref_number, ref in enumerate(answer.evidence, start=1):
            outcome = self._reference(ref_number, ref)
            if isinstance(outcome, RefFailure):
                failures.append(outcome)
            else:
                hits.append(outcome)
        citations, provenance = _merge(hits)
        effective, time_failure = self._time(answer.when, hits, citations)
        values, value_error = self._values(number, answer, hits)
        return FactResolution(
            number=number,
            answer=answer,
            citations=citations,
            provenance=provenance,
            effective=effective,
            ref_failures=tuple(failures),
            time_failure=time_failure,
            fact_failures=fact_rules(answer),
            values=values,
            value_error=value_error,
        )

    def _values(
        self, number: int, answer: AnswerFact, hits: Sequence[_Hit]
    ) -> tuple[Checked, str | None]:
        """The value check of one fact, and the class of what it raised, if it raised: a bug
        in the check costs this fact (``value_check_failed``), never the whole run (review F1).
        Fail-closed: such a fact is not stored. Only ids and the class are logged: an
        exception's message may quote the statement or the cited text."""
        evidence = self._checked_text(hits)
        try:
            return check_values(answer.statement, evidence), None
        except Exception as exc:  # degrade one fact: recorded, logged, counted
            name = type(exc).__name__
            logger.error(  # noqa: TRY400 (no traceback: its message may quote case text)
                "value check raised %s on fact %d of %s; the fact is dropped (value_check_failed)",
                name,
                number,
                self.source_id,
            )
            return NOTHING_CHECKED, name

    # --- references (§4.2 to §4.4) -----------------------------------------------------------

    def _reference(self, number: int, ref: Ref) -> _Hit | RefFailure:
        if self._grid is None:
            return self._text_line(number, ref, ref.line)
        table = self._grid.rendering.table
        found = table.resolve(ref.line, ref.label, ref.entry)
        # A whitespace-only quote is a quote too (user, review R4 M1: not the whole line).
        quoted = ref.quote is not None
        match found:
            case Refused(code=code):
                return self._refused(number, ref, table, code)
            case Resolved(kind="text"):
                return self._text_line(number, ref, found.line_id)
            case Resolved(kind="head") if ref.quote is not None:
                return self._located(number, ref.quote, table, found)
        return _Hit(
            number,
            _PROVENANCE[found.kind],
            found.line_id,
            found.spans,
            observation_ids=found.observation_ids,
            quote_ignored=quoted,
        )

    @staticmethod
    def _located(number: int, quote: str, table: IdTable, head: Resolved) -> _Hit:
        """IN11 (a): a quote on a column line without a label, located in the line; one that
        does not locate leaves the column head and its reason."""
        found = table.locate(head.line_id, quote)
        match found:
            case Unlocated(reason=reason):
                return _Hit(
                    number,
                    "head",
                    head.line_id,
                    head.spans,
                    observation_ids=head.observation_ids,
                    unlocated=reason,
                )
            case Resolved():
                return _Hit(
                    number,
                    _PROVENANCE[found.kind],
                    found.line_id,
                    found.spans,
                    observation_ids=found.observation_ids,
                    located=True,
                )
        raise AssertionError("unreachable")  # pragma: no cover

    def _text_line(self, number: int, ref: Ref, line_id: str) -> _Hit | RefFailure:
        located = self.lines.locate(line_id, ref.quote)
        match located:
            case NotLocated(reason=reason, count=count):
                return RefFailure(number, reason, ref, count=count)
            case Located():
                try:
                    span = self.lines.span(located)
                except ValueError:  # pydantic's ValidationError: a span over QUOTE_CHARS
                    return RefFailure(number, "too_long", ref)
                where = self.lines.lines[located.line - 1].id or line_id
                return _Hit(
                    number,
                    "prose",
                    where,
                    (span,),
                    line=located.line,
                    corrected=located.corrected,
                )
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    def _refused(number: int, ref: Ref, table: IdTable, code: RefCode) -> RefFailure:
        labels = table.labels(ref.line) if code == "unknown_label" else ()
        entries = 0
        if code in ("entry_needed", "unknown_entry"):
            line = table.lines.get(clean_ref(ref.line))
            slot = None if line is None else line.slots.get(_label_key(ref.label))
            entries = 0 if slot is None else len(slot.entries)
        return RefFailure(number, code, ref, labels=labels, entries=entries)

    # --- times (§4.5) ----------------------------------------------------------------------

    def _time(
        self, when: When | None, hits: Sequence[_Hit], citations: Sequence[TextSpan]
    ) -> tuple[CitedTimeStamp | None, TimeFailure | None]:
        grid = self._grid
        cells = [
            grid.observations[observation_id]
            for h in hits
            if grid is not None and h.kind in ("cell", "head")
            for observation_id in h.observation_ids
        ]
        timed = [o for o in cells if not gives_no_time(o)]
        if timed:
            parsers = _cells_time(timed, when)
            if when is None:
                return parsers
            return self._cell_text_time(when, hits, timed, parsers)
        if when is None:
            return None, None
        # Only Odstawiono: „—” among the cells: the fact's other evidence, if any, is read
        # the prose way; resting on those cells alone, it has no time (user, "popołudnie, 4").
        silent = {_bounds(o.cell) for o in cells}
        searched = [span for span in citations if _bounds(span) not in silent]
        if cells and not searched:
            return None, None
        return self._text_time(when, searched)

    def _text_time(
        self, when: When, citations: Sequence[TextSpan]
    ) -> tuple[CitedTimeStamp | None, TimeFailure | None]:
        try:
            return self._text_stamp(when, citations), None
        except _NoTimeError as refusal:
            return None, TimeFailure(refusal.code, "text", refusal.count)

    def _text_stamp(self, when: When, citations: Sequence[TextSpan]) -> CitedTimeStamp | None:
        """The time of a fact that cites no cell, in the order of the checks: the form of
        ``local``, the time check, the case's clock, the words in the evidence."""
        needle = prepare_quote(when.as_written)
        local = _checked_local(when, needle)
        start_at, end_at = self._placed(when, local)
        if not citations:
            return None  # nothing to search: the references' failures say why
        keys = frozenset() if self._grid is None else self._grid.key_spans
        searched = [s for s in citations if _bounds(s) not in keys]
        # P11: a clock time inside a longer number is no place of it, in prose too (D73).
        found = self._in_evidence(needle, searched, whole_numbers=True)
        if not found:
            raise _NoTimeError("time_not_in_evidence")
        if len(found) > 1:
            raise _NoTimeError("time_several_in_evidence", len(found))
        return self._stamp(when, found[0], start_at, end_at)

    def _cell_text_time(
        self,
        when: When,
        hits: Sequence[_Hit],
        timed: Sequence[Observation],
        parsers: tuple[CitedTimeStamp | None, TimeFailure | None],
    ) -> tuple[CitedTimeStamp | None, TimeFailure | None]:
        """The time written in the text of the cited cells (user, 2026-11-12, P12: „NZK 6:10”
        in the 6:15 column takes 6:10), else ``parsers``, the parser's time of those cells.

        The rule applies when ``as_written`` names one time (``names_one_time``) and stands
        in the cited cells outside the parser's own time words. A column head is not
        searched, and words on the parser's time inside a cell (an order's ``Zlecono`` and
        ``Odstawiono``, a day entry) do not count: they are the parser's time, which the
        parser's rule already gives. Where the rule applies, the checks are the prose ones in
        their order: the form of ``local``, the time check, the case's clock, the words
        exactly once. A failure keeps the parser's time and goes to the correction call."""
        needle = prepare_quote(when.as_written)
        if not names_one_time(needle):
            return parsers
        timed_ids = {o.observation_id for o in timed}
        spans = [
            span
            for hit in hits
            if hit.kind == "cell"
            for observation_id, span in zip(hit.observation_ids, hit.spans, strict=True)
            if observation_id in timed_ids
        ]
        own_words = [_bounds(o.time.span) for o in timed if o.time.span is not None]
        found = self._in_evidence(needle, spans, outside=own_words, whole_numbers=True)
        if not found:
            return parsers
        try:
            return self._found_stamp(when, needle, found, timed), None
        except _NoTimeError as refusal:
            failure = TimeFailure(
                refusal.code, "cell_text", refusal.count, refusal.day, refusal.expected
            )
            return parsers[0], failure

    def _found_stamp(
        self,
        when: When,
        needle: str,
        found: Sequence[tuple[int, int]],
        timed: Sequence[Observation],
    ) -> CitedTimeStamp:
        """The checks of a time whose words were found in a cell, in the prose order, with
        P12's day rule after the time check."""
        local = _checked_local(when, needle)
        self._on_its_day(needle, local, found[0], timed)
        start_at, end_at = self._placed(when, local)
        if len(found) > 1:
            raise _NoTimeError("time_several_in_evidence", len(found))
        return self._stamp(when, found[0], start_at, end_at)

    def _on_its_day(
        self,
        needle: str,
        local: "LocalTime",
        place: tuple[int, int],
        timed: Sequence[Observation],
    ) -> None:
        """P12: words with a clock and no date name the clock on the day that puts it nearest
        the parser's time of the cell they stand in (its minute, or the middle of a longer
        interval: an hour, a part of the day): the day before, the same day or the day after.
        ``local`` must name that day; a tie of 12 hours names none. Words with a date are
        checked by ``agrees``; a cell whose parser time has no start is not checked."""
        if _DATE.search(needle) or local.clock is None or local.day is None:
            return
        cell = next((o for o in timed if o.cell.char_start <= place[0] < o.cell.char_end), None)
        stamp = None if cell is None else cell.time
        if stamp is None or stamp.start is None:
            return
        at = stamp.start
        if stamp.end is not None and stamp.precision not in ("second", "minute"):
            at += (stamp.end - stamp.start) / 2  # an hour, a part of the day: its middle
        parser = at.astimezone(self.zone).replace(tzinfo=None)
        tried = {
            day: abs(datetime.combine(day, local.clock) - parser)
            for day in (parser.date() + timedelta(days=d) for d in (-1, 0, 1))
        }
        nearest = min(tried.values())
        days = [day for day, distance in tried.items() if distance == nearest]
        expected = days[0] if len(days) == 1 else None
        if expected != local.day:
            raise _NoTimeError("time_mismatch", day=True, expected=expected)

    def _stamp(
        self,
        when: When,
        place: tuple[int, int],
        start_at: datetime | None,
        end_at: datetime | None,
    ) -> CitedTimeStamp:
        """The time the words at ``place`` state, with ``local`` on the case's clock."""
        start, end = place
        try:
            return CitedTimeStamp(
                as_written=self.text[start:end],
                start=start_at,
                end=end_at,
                precision=when.precision,
                approximate=when.approximate,
                basis="stated_in_text",
                span=self._span(start, end),
            )
        except ValidationError:  # words longer than the case model holds
            raise _NoTimeError("time_format") from None

    # --- the value check's text (IN11 (b), §3.3) ---------------------------------------------

    def _checked_text(self, hits: Sequence[_Hit]) -> list[Evidence]:
        """The text a statement's numbers are checked against: every span the references
        resolved to (a cell with its ``Observation.unit``); for each cited cell or head, its
        parser time words, and for a cell the words printed with it (its column's head, its
        entry delay, its planned hour); for a computed reference, its printed line without
        the bracketed ids. Never the model's own words."""
        grid = self._grid
        found: list[Evidence] = []
        for hit in hits:
            if grid is None or hit.kind != "cell":
                found += [Evidence(span.quote) for span in hit.spans]
            if grid is None:
                continue
            table = grid.rendering.table
            if hit.kind in ("cell", "head"):
                for index, observation_id in enumerate(hit.observation_ids):
                    observation = grid.observations[observation_id]
                    if hit.kind == "cell":
                        unit = unit_of(observation.unit)
                        found.append(Evidence(hit.spans[index].quote, unit))
                        found += [Evidence(w) for w in table.context_words(observation_id)]
                    stamp = observation.time
                    words = stamp.span.quote if stamp.span is not None else stamp.as_written
                    if words:
                        found.append(Evidence(words))
            elif hit.kind == "computed":
                line = table.lines.get(hit.line_id)
                if line is not None:
                    found.append(Evidence(_LINE_IDS.sub(" ", line.printed)))
        return found

    def _placed(self, when: When, local: "LocalTime") -> tuple[datetime | None, datetime | None]:
        """Start and end on the case's clock; both open for a part of the day and for an
        approximate time (§4.5)."""
        if when.approximate or when.precision == "part_of_day":
            return None, None
        first, last = interval(local)
        start, end = self._on_clock(first), self._on_clock(last)
        if start is None or end is None:
            raise _NoTimeError("clock_change")
        return start, end

    def _in_evidence(
        self,
        needle: str,
        spans: Iterable[TextSpan],
        outside: Sequence[tuple[int, int]] = (),
        whole_numbers: bool = False,
    ) -> list[tuple[int, int]]:
        """Where the words stand inside the evidence by the locator's matching rule, each
        place once: the exact places if there are any, else the whitespace-relaxed ones. A
        place that overlaps a range of ``outside`` does not count. With ``whole_numbers`` a
        place whose edge digit has a digit next to it does not count either (\"1:10\" is no
        part of \"11:10\")."""
        found = list(
            dict.fromkeys(
                place
                for span in spans
                for place in occurrences(self.text, needle, span.char_start, span.char_end)
                if not any(place[0] < end and start < place[1] for start, end in outside)
                and not (whole_numbers and self._cuts_a_number(place))
            )
        )
        exact = [(s, e) for s, e in found if self.text[s:e] == needle]
        return exact or found

    def _cuts_a_number(self, place: tuple[int, int]) -> bool:
        """Whether the words at ``place`` start or end inside a run of digits.
        A single zero in front (\"04:10\" for \"4:10\") is the same time written padded."""
        start, end = place
        before = self.text[start - 1] if start > 0 else ""
        after = self.text[end] if end < len(self.text) else ""
        padded = before == "0" and not self.text[max(start - 2, 0) : start - 1].isdigit()
        return (self.text[start].isdigit() and before.isdigit() and not padded) or (
            self.text[end - 1].isdigit() and after.isdigit()
        )

    def _on_clock(self, naive: datetime) -> datetime | None:
        """``naive`` on the case's clock with its UTC offset as a fixed zone, as the grid
        parser stores times (``GridText.local``); ``None`` for a time that does not exist or
        exists twice (a clock change)."""
        first = naive.replace(tzinfo=self.zone, fold=0).utcoffset()
        second = naive.replace(tzinfo=self.zone, fold=1).utcoffset()
        if first is None or first != second:
            return None
        return naive.replace(tzinfo=timezone(first))

    def _span(self, start: int, end: int) -> TextSpan:
        return TextSpan(
            source_id=self.source_id,
            char_start=start,
            char_end=end,
            quote=self.text[start:end],
            content_sha256=self.content_sha256,
        )


# A line id in square brackets inside a computed line's words (``[s06.f3]``, ``[s06.t1.c13]``).
_LINE_IDS: Final = re.compile(r"\[[^\[\]\s]+\]")


def _merge(hits: Sequence[_Hit]) -> tuple[tuple[TextSpan, ...], tuple[Provenance, ...]]:
    """The fact's citations (§4.6): direct references' spans in the model's order, then the
    computed evidence, without duplicates; and each reference's provenance, in its order."""
    citations: list[TextSpan] = []
    index: dict[tuple[int, int], int] = {}

    def add(span: TextSpan) -> int:
        key = _bounds(span)
        if key not in index:
            citations.append(span)
            index[key] = len(citations)
        return index[key]

    numbers: dict[int, tuple[int, ...]] = {}
    for hit in sorted(hits, key=lambda h: (h.kind == "computed", h.ref)):
        numbers[hit.ref] = tuple(add(span) for span in hit.spans)
    provenance = tuple(
        Provenance(
            ref=hit.ref,
            kind=hit.kind,
            line_id=hit.line_id,
            citations=numbers[hit.ref],
            line=hit.line,
            observation_id=hit.observation_ids[0] if hit.observation_ids else None,
            corrected=hit.corrected,
            quote_ignored=hit.quote_ignored,
            observation_ids=hit.observation_ids if hit.kind == "cell" else (),
            located=hit.located,
            unlocated=hit.unlocated,
        )
        for hit in hits
    )
    return tuple(citations), provenance


def _cells_time(
    observations: Sequence[Observation], when: When | None
) -> tuple[CitedTimeStamp | None, TimeFailure | None]:
    """The parser's time of the cited cells (§4.5, grid): the one they share; else the one
    written as ``when.as_written``; without ``as_written``, none. Cells share a time when they
    give one interval, even from different spans (two orders stopped at one minute): the
    first cited cell's stamp is taken. The caller leaves out ``Odstawiono: „—”`` cells."""
    times: dict[tuple[object, ...], list[CitedTimeStamp]] = {}
    for observation in observations:
        stamp = observation.time
        times.setdefault(_instant(stamp), []).append(stamp)
    if len(times) == 1:
        return observations[0].time, None
    if when is None:
        return None, None
    needle = prepare_quote(when.as_written)
    matching = [
        stamp
        for stamps in times.values()
        for stamp in stamps[:1]
        if any(_same_words(t.as_written, needle) for t in stamps)
    ]
    match matching:
        case [stamp]:
            first = next(t for t in times[_instant(stamp)] if _same_words(t.as_written, needle))
            return first, None
        case []:
            return None, TimeFailure("time_not_in_evidence", "cells")
    return None, TimeFailure("time_several_in_evidence", "cells", count=len(matching))


def names_one_time(words: str) -> bool:
    """The words name one time the time check can test: one ``H:MM``, or no clock and one
    ``DD.MM.RRRR`` (``agrees``). Only such words can give a fact the time written in a
    cell's text (P12); words with no clock or date, or with several, leave the parser's
    time. ``7:40:15`` holds no ``H:MM`` by this rule."""
    clocks = len(_CLOCK.findall(words))
    return clocks == 1 or (clocks == 0 and len(_DATE.findall(words)) == 1)


def _checked_local(when: When, needle: str) -> "LocalTime":
    """``when.local`` read and checked against the words (§4.5): ``time_format`` when it is
    no real time of the form its precision asks for, ``time_mismatch`` when the words say
    another clock time or date."""
    local = parse_local(when)
    if local is None:
        raise _NoTimeError("time_format")
    if not agrees(needle, local):
        raise _NoTimeError("time_mismatch")
    return local


def gives_no_time(observation: Observation) -> bool:
    """An order's ``Odstawiono: „—”``: not stopped before the chart ends (B5). The case model
    requires a time on every observation, and the parser gives this cell the order time,
    which is no time of what the cell says, so a fact takes none from it (user, 2026-10-27,
    "popołudnie, 4"). A corrected „—” is a „—” too: its value is the blank mark, which may
    have invisible characters around it (``is_blank``; user, 2026-11-12, P5)."""
    return observation.parameter_id == stop_column() and is_blank(observation.value)


@cache
def stop_column() -> str:
    """The parameter id of an order's ``Odstawiono`` cell in the controlled list."""
    return dict(lexicon().order_columns)["Odstawiono"]


def _instant(stamp: CitedTimeStamp) -> tuple[object, ...]:
    return stamp.start, stamp.end, stamp.precision, stamp.approximate


def _same_words(written: str | None, needle: str) -> bool:
    """``needle`` is the whole of ``written`` by the locator's rule (whitespace runs match)."""
    return written is not None and occurrences(written, needle) == [(0, len(written))]


def _bounds(span: TextSpan) -> tuple[int, int]:
    return span.char_start, span.char_end


def _label_key(label: str | None) -> str:
    # The id table's own rule (hugin.grid.render.label_key): NFC, ends stripped.
    return "" if label is None else prepare_quote(label)


# --- The correction round's identity rule (ingest-resolve-v3) ------------------------------------


def refusal(
    first: FactResolution, corrected: FactResolution, others: frozenset[str] = frozenset()
) -> RefusalCode | None:
    """Why ``corrected`` is not the fact ``first`` it corrects, or None when it is. In
    order: another kind (``kind_changed``); a statement changed into that of another fact of
    the same answer (``copies_another_fact``; ``others``: the ``statement_key`` of every other
    fact of the first answer); a line on which a reference of the first version resolved now
    holds only failing references (``reference_broken``: the correction broke what passed);
    no reference that resolves (``resolves_nothing``); no resolving reference on a line the
    first version cited, by name or where its quote was found (``no_shared_line``). A first
    version with no resolving reference may move to another line when the statement stays
    word for word (a line fix: the statement stands in for the line). Off with
    ``IDENTITY_RULE``."""
    if not IDENTITY_RULE:
        return None
    if corrected.answer.kind != first.answer.kind:
        return "kind_changed"
    statement = statement_key(corrected.answer.statement)
    same_statement = statement == statement_key(first.answer.statement)
    if not same_statement and statement in others:
        return "copies_another_fact"
    passed, kept = _resolved_lines(first), _resolved_lines(corrected)
    failing = {clean_ref(failure.reference.line) for failure in corrected.ref_failures}
    if passed & (failing - kept):
        return "reference_broken"
    if not kept:
        return "resolves_nothing"
    cited = passed | {
        clean_ref(failure.reference.line)
        for failure in first.ref_failures
        if failure.code != "unknown_line"
    }
    line_fix = not passed and same_statement
    return None if cited & kept or line_fix else "no_shared_line"


def statement_key(statement: str) -> str:
    """A statement as the identity rule compares it: NFC, whitespace runs collapsed to one
    space, the ends stripped."""
    return " ".join(unicodedata.normalize("NFC", statement).split())


def _resolved_lines(fact: FactResolution) -> set[str]:
    """The lines a fact's resolving references cite: the line each names, and the line its
    span lies in (another one when the locator found a prose quote there)."""
    evidence = fact.answer.evidence
    named = {clean_ref(evidence[p.ref - 1].line) for p in fact.provenance}
    return named | {p.line_id for p in fact.provenance}


# --- Per-fact rules (§5.2) ---------------------------------------------------------------------


def fact_rules(answer: AnswerFact) -> tuple[FactCode, ...]:
    """The case model's fact-kind rules and V13 on ``statement``, checked per fact so that one
    bad fact costs one correction, not a whole answer."""
    codes: list[FactCode] = []
    if (answer.kind == "patient_attribute") != (answer.attribute is not None):
        codes.append("attribute_rule")
    if (answer.kind == "diagnosis") != (answer.diagnosis_role is not None):
        codes.append("diagnosis_role_rule")
    if identity_problem(answer.statement) is not None:
        codes.append("statement_identity")
    return tuple(codes)


# --- Local time and the time check (§4.5) -------------------------------------------------------

_LOCAL = re.compile(
    r"([0-9]{4})-([0-9]{2})(?:-([0-9]{2})(?:T([0-9]{2}):([0-9]{2})(?::([0-9]{2}))?)?)?",
    re.ASCII,
)
# Which parts `local` holds for each precision: (a day, a clock time, seconds). An hour is a
# clock time on the full hour; a part of the day is a day, with or without a clock time.
_FORMS: Final[Mapping[str, frozenset[tuple[bool, bool, bool]]]] = {
    "second": frozenset({(True, True, True)}),
    "minute": frozenset({(True, True, False)}),
    "hour": frozenset({(True, True, False)}),
    "part_of_day": frozenset({(True, False, False), (True, True, False)}),
    "day": frozenset({(True, False, False)}),
    "month": frozenset({(False, False, False)}),
}
# One H:MM or one DD.MM.RRRR in the words (D and M may have one digit). A clock time inside
# H:MM:SS is not one, nor a date inside a run of digits or a range of days (11/12.02.2026).
# A colon after the minutes ends the clock unless a digit follows it (``9:50: temp.``), as in
# the value reader (``hugin.ingest.values``; review 2026-11-17, P1: such a clock was skipped,
# so a wrong ``local`` passed the check).
_CLOCK = re.compile(r"(?<![0-9:])([0-9]{1,2}):([0-9]{2})(?![0-9]|:[0-9])", re.ASCII)
_DATE = re.compile(r"(?<![0-9./-])([0-9]{1,2})\.([0-9]{1,2})\.([0-9]{4})(?![0-9])", re.ASCII)


@dataclass(frozen=True, slots=True)
class LocalTime:
    """``When.local`` read: the year and month, the day (none for a month), the clock time
    (none for a day or a month), and the precision it was given with."""

    year: int
    month: int
    day: date | None
    clock: time | None
    precision: WhenPrecision


def parse_local(when: When) -> LocalTime | None:
    """``when.local`` when it is a real wall-clock date and time of the form its precision
    asks for; else None (``time_format``)."""
    match = _LOCAL.fullmatch(when.local)
    if match is None:
        return None
    year, month, day, hour, minute, second = match.groups()
    if (day is not None, hour is not None, second is not None) not in _FORMS[when.precision]:
        return None
    if when.precision == "hour" and minute != "00":
        return None
    try:
        first = date(int(year), int(month), int(day or 1))
        clock = None if hour is None else time(int(hour), int(minute), int(second or 0))
    except ValueError:
        return None
    return LocalTime(int(year), int(month), first if day else None, clock, when.precision)


def agrees(words: str, local: LocalTime) -> bool:
    """The time check (§4.5): one ``H:MM`` in the words must be ``local``'s hour and minute,
    one ``DD.MM.RRRR`` its date. Words with none, or with several, pass unchecked."""
    clocks = _CLOCK.findall(words)
    if len(clocks) == 1:
        hour, minute = (int(part) for part in clocks[0])
        if local.clock is None or (local.clock.hour, local.clock.minute) != (hour, minute):
            return False
    dates = _DATE.findall(words)
    if len(dates) == 1:
        day, month, year = (int(part) for part in dates[0])
        if local.day is None or (local.day.day, local.day.month, local.day.year) != (
            day,
            month,
            year,
        ):
            return False
    return True


def interval(local: LocalTime) -> tuple[datetime, datetime]:
    """The wall-clock interval of one unit of the precision, both ends included (schema
    §4.2: a minute runs from :00 to :59). Not for ``part_of_day``, which has no width."""
    day = local.day
    clock = local.clock
    match local.precision:
        case "second" if day is not None and clock is not None:
            first = datetime.combine(day, clock)
            return first, first
        case "minute" if day is not None and clock is not None:
            first = datetime.combine(day, clock.replace(second=0))
            return first, first + timedelta(seconds=59)
        case "hour" if day is not None and clock is not None:
            first = datetime.combine(day, time(clock.hour))
            return first, first + timedelta(minutes=59, seconds=59)
        case "day" if day is not None:
            return datetime.combine(day, time()), datetime.combine(day, time(23, 59, 59))
        case "month":
            last = calendar.monthrange(local.year, local.month)[1]
            # Wall-clock times: the case's clock is applied by the caller.
            return (
                datetime.combine(date(local.year, local.month, 1), time()),
                datetime.combine(date(local.year, local.month, last), time(23, 59, 59)),
            )
    raise ValueError(f"no interval for precision {local.precision}")


# --- The correction message (§5.3) ---------------------------------------------------------------

SHOWN_CHARS: Final = 80  # how much of a quote or a label the message repeats
CORRECTION_HEAD: Final = (
    "Części faktów z Twojej odpowiedzi nie da się zapisać tak, jak są. Poniżej każdy problem: "
    "numer faktu, numer odwołania w jego evidence i powód. Odpowiedz tylko poprawionymi "
    'faktami, każdym w całości, z jego numerem: {"facts": [{"number": 3, "fact": {...}}]}. '
    "Fakt, którego nie poprawisz, traci błędne odwołania i błędny czas; fakt bez żadnego "
    "poprawnego odwołania, z błędem w polach albo z liczbą, której nie ma w cytowanych "
    "fragmentach, nie zostanie zapisany."
)
# The reason in words, per code. {line} is the line id, {count}, {entry} and {entries}
# numbers, {labels} the labels of the line, {label} the label the model gave, {listed} the
# entries a day has, {day} a date, {value} a number of the statement and {unit} its unit. The
# three fact reasons are used as they stand, not as format strings (the V13 one holds braces).
REASONS: Final[Mapping[str, str]] = {
    "unknown_line": (
        "nie ma linii {line} w tym dokumencie; podaj id linii dokładnie tak, jak stoi w "
        "nawiasach kwadratowych"
    ),
    "not_in_line": (
        "linia {line} nie zawiera tego cytatu znak w znak; przepisz go dokładnie albo podaj "
        "quote: null (cała linia)"
    ),
    "several_in_line": (
        "cytat występuje {count} razy w linii {line}, dodaj sąsiednie słowa albo podaj "
        "quote: null (cała linia)"
    ),
    "too_long": "linia {line} jest za długa, by cytować ją całą; podaj krótki cytat z tej linii",
    "unknown_label": "linia {line} nie ma etykiety „{label}”; etykiety tej linii: {labels}",
    "entry_needed": (
        "dzień „{label}” w linii {line} ma kilka wpisów (e1 do e{entries}); podaj entry"
    ),
    "unknown_entry": "dzień „{label}” w linii {line} nie ma wpisu e{entry}; {listed}",
    "time_format": (
        "when.local nie pasuje do precision: second RRRR-MM-DDTGG:MM:SS, minute "
        "RRRR-MM-DDTGG:MM, hour RRRR-MM-DDTGG:00, part_of_day RRRR-MM-DD albo "
        "RRRR-MM-DDTGG:MM, day RRRR-MM-DD, month RRRR-MM, z prawdziwą datą"
    ),
    "clock_change": (
        "ten czas nie istnieje albo występuje dwa razy na zegarze przypadku (zmiana czasu); "
        "podaj when: null"
    ),
    "time_mismatch": "godzina albo data w when.as_written nie zgadza się z when.local",
    "time_mismatch_cell_text": (
        "godzina z when.as_written stoi w tekście cytowanej komórki bez daty, a najbliżej czasu "
        "tej komórki wypada ona {day}; podaj tę datę w when.local albo when: null; bez poprawki "
        "fakt dostanie czas, który kod odczytał dla tej komórki"
    ),
    "time_mismatch_cell_text_tie": (
        "godzina z when.as_written stoi w tekście cytowanej komórki bez daty, 12 godzin od czasu "
        "tej komórki, więc dnia nie da się ustalić; zacytuj fragment z datą albo podaj when: "
        "null; bez poprawki fakt dostanie czas, który kod odczytał dla tej komórki"
    ),
    "time_not_in_evidence": (
        "when.as_written nie występuje znak w znak w cytowanych fragmentach; zacytuj fragment "
        "z tym czasem albo podaj when: null"
    ),
    "time_not_in_evidence_grid": (
        "when.as_written nie występuje znak w znak w cytowanych fragmentach (czasu z linii "
        "okresu karty ani zleconej częstości nie da się zacytować); zacytuj fragment z tym "
        "czasem albo podaj when: null"
    ),
    "time_not_in_evidence_cells": (
        "cytowane komórki są z kilku kolumn, a żadna nie ma czasu zapisanego jak "
        "when.as_written; podaj nagłówek jednej z cytowanych kolumn albo when: null"
    ),
    "time_several_in_evidence": (
        "when.as_written występuje {count} razy w cytowanych fragmentach; dodaj sąsiednie "
        "słowa albo cytuj tylko fragment z tym czasem"
    ),
    "time_several_in_evidence_cell_text": (
        "when.as_written występuje {count} razy w tekście cytowanych komórek; przepisz z "
        "komórki także sąsiednie słowa, tak by stały tam raz; bez poprawki fakt dostanie "
        "czas, który kod odczytał dla tych komórek"
    ),
    "time_several_in_evidence_cells": (
        "cytowane komórki mają kilka różnych czasów zapisanych jak when.as_written; cytuj "
        "komórki jednej kolumny"
    ),
    "attribute_rule": (
        "attribute (age albo sex) podaj przy kind patient_attribute i tylko tam; tam jest wymagany"
    ),
    "diagnosis_role_rule": (
        "diagnosis_role podaj przy kind diagnosis i tylko tam; tam jest wymagany"
    ),
    "statement_identity": ("statement nie może zawierać ${…}, znaczników ani numerów; napisz rolę"),
    "value_not_in_evidence": (
        "liczba „{value}” ze statement nie stoi w cytowanych fragmentach; przepisz liczby tak, "
        "jak stoją w źródle, bez przeliczania (różnice czasu, sumy, jednostki), zacytuj "
        "miejsce, w którym stoją (w linii kolumny podaj label komórki), albo usuń je ze "
        "statement"
    ),
    "value_not_in_evidence_unit": (
        "liczba „{value}” stoi w cytowanych fragmentach tylko z inną jednostką niż {unit}; "
        "podaj jednostkę tak, jak stoi w źródle, bez przeliczania, albo usuń liczbę ze statement"
    ),
}


def correction_message(resolution: DocumentResolution) -> str | None:
    """The message after the answer when some facts failed, naming each problem by fact and
    reference number, the line id, the start of the quote and the reason; None when none
    failed. Quotes and labels are shown on one line each, their whitespace runs as single
    spaces, so nothing from them starts a line of the message."""
    lines = [line for fact in resolution.failing for line in _fact_lines(fact, resolution.grid)]
    return "\n".join([CORRECTION_HEAD, *lines]) if lines else None


def _fact_lines(fact: FactResolution, grid: bool) -> list[str]:
    out = []
    for failure in fact.ref_failures:
        ref = failure.reference
        line = _shown(clean_ref(ref.line))
        where = f"fakt {fact.number}, odwołanie {failure.ref} [{line}]"
        if ref.quote is not None and failure.code in ("not_in_line", "several_in_line"):
            where += f" cytat „{_shown(ref.quote)}”"
        reason = REASONS[failure.code].format(
            line=line,
            count=failure.count,
            entries=failure.entries,
            entry=ref.entry,
            label=_shown(ref.label or ""),
            labels=", ".join(f"„{_shown(label)}”" for label in failure.labels) or "brak",
            listed=_entries(failure.entries),
        )
        out.append(f"{where}: {reason}")
    if fact.time_failure is not None and fact.answer.when is not None:
        code = fact.time_failure.code
        key: str = code
        if fact.time_failure.rule == "cells" and code in (
            "time_not_in_evidence",
            "time_several_in_evidence",
        ):
            key = f"{code}_cells"
        elif fact.time_failure.rule == "cell_text" and code == "time_several_in_evidence":
            key = f"{code}_cell_text"
        elif fact.time_failure.day:  # P12's day rule
            key = f"{code}_cell_text" if fact.time_failure.expected else f"{code}_cell_text_tie"
        elif grid and code == "time_not_in_evidence":
            key = f"{code}_grid"
        expected = fact.time_failure.expected
        reason = REASONS[key].format(
            count=fact.time_failure.count,
            day="" if expected is None else f"{expected:%d.%m.%Y}",
        )
        out.append(f"fakt {fact.number}, czas „{_shown(fact.answer.when.as_written)}”: {reason}")
    out += [f"fakt {fact.number}: {REASONS[code]}" for code in fact.fact_failures]
    for missing in fact.value_failures:
        if missing.miss == "unit":
            reason = REASONS["value_not_in_evidence_unit"].format(
                value=_shown(missing.written), unit=missing.unit or ""
            )
        else:
            reason = REASONS["value_not_in_evidence"].format(value=_shown(missing.written))
        out.append(f"fakt {fact.number}: {reason}")
    return out


def _entries(count: int) -> str:
    if count <= 1:
        return "ma jeden wpis, podaj entry: null"
    return f"ma wpisy e1 do e{count}"


def _shown(words: str) -> str:
    """The start of a quote or a label, on one line."""
    return " ".join(words.split())[:SHOWN_CHARS]
