"""The clause-typing format, ``typing_format: 1`` (design note ``tech/candidates-v1.md`` §2, §3).

One YAML file beside the procedures (``testdata/procedures/clause-typing.yaml``, D208) types
each clause of the corpus for the code checks of package 1.7: an event catalogue, then one
entry per clause. These models describe the file's shape and the rules that need no other
file; ``typing_loader`` reads a file, checks it against the procedure corpus and returns what
the checks use. No code names a clause (§2.2).

**Events** (§3). An event is a fact selector or an observation selector, never both:

- ``facts``: ``kinds`` (fact kinds of the case model, listed leniently), ``statuses`` (fact
  statuses; a fact with no status counts as ``unknown``; ``not_done`` is refused, because it
  never matches) and ``stems``: groups of stems, every group required, one stem of a group
  enough. A stem matches when it starts a word of the text after ``fold`` (NFC, then lower
  case), so stems are written folded, one word each, letters and digits only. No stems: any
  fact of the kinds and statuses.
- ``observations``: a ``parameter_id`` of the grid list, then either a value band (``min``,
  ``max``, both included, on a numeric parameter), or ``stems`` matched as above against the
  cell's value (a value word in a row such as ``par.zdarzenie``), or neither (any value).

**Clauses.** Every entry has ``text_sha256`` (``typing_loader.clause_text_sha256``) and a
``kind``; the other fields depend on the kind, and a field the kind does not take is refused:

- ``interval``: ``from``, ``to``, ``within_minutes``; ``direction`` ``after`` (the default:
  after the optional ``trigger``, the first ``from``, then the first ``to``) or ``before``
  (``from`` must precede ``to`` by no more than the limit; no ``trigger``);
- ``order``: ``first``, ``then`` (no limit);
- ``presence``: ``trigger``, ``expect``, ``within_minutes``;
- ``threshold``: ``subject`` (the event whose number is compared) and ``at_least`` and/or
  ``at_most``;
- ``frequency``: ``parameter_id`` (numeric) and ``bands``, each a value band with its own
  ``within_minutes``; bands do not overlap;
- ``grid``: ``finding``, a finding name of ``grid-parser-v1``; ``within_minutes`` exactly for
  the findings that carry minutes (``entry_delay``, ``verbal_order``); optionally
  ``document_types``, the vocabulary's ids of the grid document types whose findings count
  (absent: every grid document counts);
- ``needs_reading``, ``not_checkable``: nothing else.

Every kind with a limit takes ``limit_from``: ``clause`` (the clause gives the number) or
``interpretation`` (it does not: "niezwłocznie", "natychmiast"), and then ``limit_word``, the
clause's own word, which the statement quotes. ``not_checked`` lists the conditions code does
not read; ``horizon_minutes`` (``interval``, ``order``, ``presence``, ``frequency``) bounds a
look forward and an episode, ``DEFAULT_HORIZON_MINUTES`` when absent, and is never shorter
than the limit. Minutes are whole numbers from 1 to ``MAX_MINUTES`` (14 days).

An entry names two different events where it names two (``from`` and ``to``, ``first`` and
``then``, ``trigger`` and ``expect``). Stems are written in the Polish alphabet: the Latin
letters a to z, the nine Polish letters with diacritics, and the digits 0 to 9, lower case,
so no look-alike letter of another script and no invisible character can make a stem that
never matches. ``typing_format`` is the integer 1, not ``true`` or ``1.0``. Text from the file
(labels, stems, the limit word, the conditions) stays out of a model's ``repr``.

A refusal is a pydantic error whose type is a code of ``typing_loader.RefusalCode``; the
loader turns it into ids, codes and field names. Errors never echo the input.
"""

import math
import re
import unicodedata
from collections.abc import Callable
from itertools import combinations
from typing import Annotated, Final, Literal, Self, get_args

from pydantic import AfterValidator, BeforeValidator, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

from hugin.case.model import FactKind, FactStatus
from hugin.case.values import CaseBase, Sha256, ToolLabel
from hugin.case.vocabularies import doc_type_ids, grid_parameter_ids, vocabularies
from hugin.grid.result import ComputedGap, OrderCheckKind

TYPING_FORMAT: Final = 1
TYPING_FILENAME: Final = "clause-typing.yaml"
# Note §4: "A horizon (typed, default 6 hours) bounds every look forward."
DEFAULT_HORIZON_MINUTES: Final = 360
# The longest limit or horizon a typing may write: 14 days (A1 test, 2026-12-13). A death
# review covers a stay; a longer look forward is a typing error, and an unbounded one breaks
# time arithmetic.
MAX_MINUTES: Final = 14 * 24 * 60

EVENT_ID_PATTERN: Final = r"^ev\.[a-z0-9_]{1,61}$"
# The form of every id ``load_procedures`` gives (``<code>.<section>.<clause>``). The
# authority is the corpus; the pattern only decides whether a key may be named in a refusal.
CLAUSE_ID_PATTERN: Final = r"^ST-[A-Z]{2}-[0-9]{2}\.[1-9][0-9]*\.[1-9][0-9]*$"
# The Polish alphabet in lower case and the ASCII digits (a stem such as "333", the anaesthetist's
# number): no letter of another script, no invisible character.
_STEM: Final = re.compile(r"[a-z0-9ąćęłńóśźż]{1,32}")

# The allowed sets are the case model's and the parser's own, never copies.
FACT_KINDS: Final[frozenset[str]] = frozenset(get_args(FactKind.__value__))
FACT_STATUSES: Final[frozenset[str]] = frozenset(get_args(FactStatus.__value__))
NEVER_MATCHES: Final = "not_done"
# The structured ``EntryDelay`` of the parser; ``entry_delay`` is also its report code.
ENTRY_DELAY: Final = "entry_delay"


def _gap_kinds() -> frozenset[str]:
    union = get_args(ComputedGap.__value__)[0]  # Annotated[A | B | C, discriminator]
    return frozenset(member.model_fields["kind"].default for member in get_args(union))


GRID_FINDINGS: Final[frozenset[str]] = (
    _gap_kinds() | frozenset(get_args(OrderCheckKind.__value__)) | {ENTRY_DELAY}
)
# The findings that carry minutes in the parser's result (``EntryDelay.minutes``,
# ``OrderCheck.minutes`` of a verbal order), so only they are compared with a limit.
FINDINGS_WITH_LIMIT: Final[frozenset[str]] = frozenset({ENTRY_DELAY, "verbal_order"})


def grid_document_types() -> frozenset[str]:
    """The document types the grid parser reads (one per convention of the vocabulary)."""
    return frozenset(c.doc_type for c in vocabularies().grid.conventions.values())


def numeric_parameter_ids() -> frozenset[str]:
    """Grid parameters whose value is a number (``liczba``): a value band needs one."""
    grid = vocabularies().grid
    return frozenset(
        [item.id for item in grid.parameters if item.value == "liczba"]
        + [item.id for item in grid.row_classes if item.value == "liczba"]
    )


def fold(text: str) -> str:
    """The form stems are written in and compared on: NFC, then lower case."""
    return unicodedata.normalize("NFC", text).lower()


def _refusal(code: str, field: str | None = None) -> PydanticCustomError:
    context = {"code": code} if field is None else {"code": code, "field": field}
    return PydanticCustomError(code, "refused: {code}", context)


def _one_of(allowed: Callable[[], frozenset[str]], code: str) -> Callable[[object], object]:
    def check(value: object) -> object:
        # A value of the wrong type goes on to the type's own check (``bad_value``).
        if isinstance(value, str) and value not in allowed():
            raise _refusal(code)
        return value

    return check


_known_status: Final = _one_of(lambda: FACT_STATUSES, "unknown_status")


def _status(value: object) -> object:
    if value == NEVER_MATCHES:
        raise _refusal("status_not_done")
    return _known_status(value)


def _stem(value: str) -> str:
    if not _STEM.fullmatch(value) or value != fold(value):
        raise _refusal("bad_stem")
    return value


def _grid_document(value: object) -> object:
    if isinstance(value, str) and value not in doc_type_ids():
        raise _refusal("unknown_document")
    if isinstance(value, str) and value not in grid_document_types():
        raise _refusal("not_a_grid_document")
    return value


def _format_one(value: object) -> object:
    # Literal[1] in lax mode takes true and 1.0 as 1; the format number is the integer.
    if type(value) is not int or value != TYPING_FORMAT:
        raise _refusal("unknown_format")
    return value


def _distinct(first: str, second: str, field: str) -> None:
    if first == second:
        raise _refusal("same_event", field)


def _unique[T](values: tuple[T, ...]) -> tuple[T, ...]:
    if len(set(values)) != len(values):
        raise _refusal("duplicate_item")
    return values


type EventId = Annotated[str, Field(pattern=EVENT_ID_PATTERN)]
type Minutes = Annotated[int, Field(strict=True, gt=0, le=MAX_MINUTES)]
type Bound = Annotated[float, Field(strict=True, allow_inf_nan=False)]
type Stem = Annotated[str, Field(strict=True), AfterValidator(_stem)]
type StemGroup = Annotated[tuple[Stem, ...], Field(min_length=1), AfterValidator(_unique)]
type Stems = Annotated[tuple[StemGroup, ...], AfterValidator(_unique)]
type KnownFactKind = Annotated[
    FactKind, BeforeValidator(_one_of(lambda: FACT_KINDS, "unknown_fact_kind"))
]
type KnownStatus = Annotated[FactStatus, BeforeValidator(_status)]
type ParameterId = Annotated[
    str, Field(strict=True), BeforeValidator(_one_of(grid_parameter_ids, "unknown_parameter"))
]
type Finding = Annotated[
    str, Field(strict=True), BeforeValidator(_one_of(lambda: GRID_FINDINGS, "unknown_finding"))
]
type GridDocument = Annotated[str, Field(strict=True), BeforeValidator(_grid_document)]
type LimitFrom = Literal["clause", "interpretation"]
type Conditions = Annotated[tuple[ToolLabel, ...], AfterValidator(_unique)]


def _check_band(low: float | None, high: float | None) -> None:
    if low is not None and high is not None and low > high:
        raise _refusal("bad_band")


def _check_word(limit_from: LimitFrom | None, limit_word: str | None) -> None:
    if limit_from == "interpretation" and limit_word is None:
        raise _refusal("missing_field", "limit_word")
    if limit_from != "interpretation" and limit_word is not None:
        raise _refusal("surplus_field", "limit_word")


def _check_horizon(horizon: int | None, limit: int) -> None:
    if (DEFAULT_HORIZON_MINUTES if horizon is None else horizon) < limit:
        raise _refusal("horizon_below_limit", "horizon_minutes")


# --- Events (§3) ------------------------------------------------------------------------------


class FactSelector(CaseBase):
    kinds: Annotated[tuple[KnownFactKind, ...], Field(min_length=1), AfterValidator(_unique)]
    statuses: Annotated[tuple[KnownStatus, ...], Field(min_length=1), AfterValidator(_unique)]
    stems: Stems = Field(default=(), repr=False)


class ObservationSelector(CaseBase):
    parameter_id: ParameterId
    min: Bound | None = None
    max: Bound | None = None
    stems: Stems = Field(default=(), repr=False)

    @property
    def has_band(self) -> bool:
        return self.min is not None or self.max is not None

    @model_validator(mode="after")
    def _band(self) -> Self:
        if self.has_band and self.stems:
            raise _refusal("bad_selector")
        if self.has_band and self.parameter_id not in numeric_parameter_ids():
            raise _refusal("band_not_numeric", "parameter_id")
        _check_band(self.min, self.max)
        return self


class Event(CaseBase):
    """An event of the catalogue. ``label`` is the tool's own Polish words for it: statements
    and the review table name the event by it, so it names an act, never a person."""

    label: ToolLabel = Field(repr=False)
    facts: FactSelector | None = None
    observations: ObservationSelector | None = None

    @model_validator(mode="after")
    def _one_selector(self) -> Self:
        if (self.facts is None) == (self.observations is None):
            raise _refusal("bad_selector")
        return self


# --- Clause entries (§2.1, §4) ----------------------------------------------------------------


class _Entry(CaseBase):
    text_sha256: Sha256

    def event_refs(self) -> tuple[tuple[str, str], ...]:
        """(field as written in the file, event id) of every event the entry names."""
        return ()

    def interpretation_word(self) -> str | None:
        """The clause's word a limit interprets, when ``limit_from`` is ``interpretation``."""
        return None

    def clause_limits(self) -> tuple[tuple[str, int], ...]:
        """(field, minutes) of every limit the entry says the clause gives, that is, with
        ``limit_from`` ``clause``. ``horizon_minutes`` is no limit from the clause."""
        return ()


def _from_clause(
    limit_from: LimitFrom | None, limits: tuple[tuple[str, int], ...]
) -> tuple[tuple[str, int], ...]:
    return limits if limit_from == "clause" else ()


class _Limited(_Entry):
    limit_from: LimitFrom
    limit_word: ToolLabel | None = Field(default=None, repr=False)
    not_checked: Conditions = Field(default=(), repr=False)

    def interpretation_word(self) -> str | None:
        return self.limit_word

    @model_validator(mode="after")
    def _word(self) -> Self:
        _check_word(self.limit_from, self.limit_word)
        return self


def _refs(**named: str | None) -> tuple[tuple[str, str], ...]:
    return tuple((name.rstrip("_"), event) for name, event in named.items() if event is not None)


class IntervalEntry(_Limited):
    model_config = ConfigDict(validate_by_name=True, validate_by_alias=True)

    kind: Literal["interval"]
    direction: Literal["after", "before"] = "after"
    trigger: EventId | None = None
    from_: EventId = Field(alias="from")
    to: EventId
    within_minutes: Minutes
    horizon_minutes: Minutes | None = None

    def event_refs(self) -> tuple[tuple[str, str], ...]:
        return _refs(trigger=self.trigger, from_=self.from_, to=self.to)

    def clause_limits(self) -> tuple[tuple[str, int], ...]:
        return _from_clause(self.limit_from, (("within_minutes", self.within_minutes),))

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if self.direction == "before" and self.trigger is not None:
            raise _refusal("surplus_field", "trigger")
        _distinct(self.from_, self.to, "to")
        _check_horizon(self.horizon_minutes, self.within_minutes)
        return self


class OrderEntry(_Entry):
    kind: Literal["order"]
    first: EventId
    then: EventId
    horizon_minutes: Minutes | None = None
    not_checked: Conditions = Field(default=(), repr=False)

    def event_refs(self) -> tuple[tuple[str, str], ...]:
        return _refs(first=self.first, then=self.then)

    @model_validator(mode="after")
    def _two_events(self) -> Self:
        _distinct(self.first, self.then, "then")
        return self


class PresenceEntry(_Limited):
    kind: Literal["presence"]
    trigger: EventId
    expect: EventId
    within_minutes: Minutes
    horizon_minutes: Minutes | None = None

    def event_refs(self) -> tuple[tuple[str, str], ...]:
        return _refs(trigger=self.trigger, expect=self.expect)

    def clause_limits(self) -> tuple[tuple[str, int], ...]:
        return _from_clause(self.limit_from, (("within_minutes", self.within_minutes),))

    @model_validator(mode="after")
    def _horizon(self) -> Self:
        _distinct(self.trigger, self.expect, "expect")
        _check_horizon(self.horizon_minutes, self.within_minutes)
        return self


class ThresholdEntry(_Limited):
    kind: Literal["threshold"]
    subject: EventId
    at_least: Bound | None = None
    at_most: Bound | None = None

    def event_refs(self) -> tuple[tuple[str, str], ...]:
        return _refs(subject=self.subject)

    @model_validator(mode="after")
    def _limit(self) -> Self:
        if self.at_least is None and self.at_most is None:
            raise _refusal("missing_field", "at_least/at_most")
        _check_band(self.at_least, self.at_most)
        return self


class FrequencyBand(CaseBase):
    """After a value in ``[min, max]`` (an absent bound is open), the next measurement of the
    parameter is due within ``within_minutes``."""

    min: Bound | None = None
    max: Bound | None = None
    within_minutes: Minutes

    @model_validator(mode="after")
    def _band(self) -> Self:
        _check_band(self.min, self.max)
        return self

    def overlaps(self, other: "FrequencyBand") -> bool:
        low = max(-math.inf if b.min is None else b.min for b in (self, other))
        high = min(math.inf if b.max is None else b.max for b in (self, other))
        return low <= high


class FrequencyEntry(_Limited):
    kind: Literal["frequency"]
    parameter_id: ParameterId
    bands: Annotated[tuple[FrequencyBand, ...], Field(min_length=1)]
    horizon_minutes: Minutes | None = None

    @model_validator(mode="after")
    def _bands(self) -> Self:
        if self.parameter_id not in numeric_parameter_ids():
            raise _refusal("band_not_numeric", "parameter_id")
        if any(a.overlaps(b) for a, b in combinations(self.bands, 2)):
            raise _refusal("bands_overlap", "bands")
        _check_horizon(self.horizon_minutes, max(band.within_minutes for band in self.bands))
        return self

    def clause_limits(self) -> tuple[tuple[str, int], ...]:
        return _from_clause(
            self.limit_from,
            tuple(
                (f"bands.{n}.within_minutes", b.within_minutes) for n, b in enumerate(self.bands)
            ),
        )


class GridEntry(_Entry):
    kind: Literal["grid"]
    finding: Finding
    within_minutes: Minutes | None = None
    limit_from: LimitFrom | None = None
    limit_word: ToolLabel | None = Field(default=None, repr=False)
    not_checked: Conditions = Field(default=(), repr=False)
    # Added 2026-12-13 (A3 rework), format 1 compatible: the grid documents whose findings
    # count, as the vocabulary's document types. Absent: every grid document counts.
    document_types: (
        Annotated[tuple[GridDocument, ...], Field(min_length=1), AfterValidator(_unique)] | None
    ) = None

    def interpretation_word(self) -> str | None:
        return self.limit_word

    def clause_limits(self) -> tuple[tuple[str, int], ...]:
        if self.within_minutes is None:
            return ()
        return _from_clause(self.limit_from, (("within_minutes", self.within_minutes),))

    @model_validator(mode="after")
    def _limit(self) -> Self:
        limited = self.finding in FINDINGS_WITH_LIMIT
        if limited and self.within_minutes is None:
            raise _refusal("missing_field", "within_minutes")
        if not limited and self.within_minutes is not None:
            raise _refusal("surplus_field", "within_minutes")
        if limited and self.limit_from is None:
            raise _refusal("missing_field", "limit_from")
        if not limited and self.limit_from is not None:
            raise _refusal("surplus_field", "limit_from")
        _check_word(self.limit_from, self.limit_word)
        return self


class NeedsReadingEntry(_Entry):
    kind: Literal["needs_reading"]


class NotCheckableEntry(_Entry):
    kind: Literal["not_checkable"]


type ClauseEntry = Annotated[
    IntervalEntry
    | OrderEntry
    | PresenceEntry
    | ThresholdEntry
    | FrequencyEntry
    | GridEntry
    | NeedsReadingEntry
    | NotCheckableEntry,
    Field(discriminator="kind"),
]
type ClauseKind = Literal[
    "interval",
    "order",
    "presence",
    "threshold",
    "frequency",
    "grid",
    "needs_reading",
    "not_checkable",
]
CLAUSE_KINDS: Final[frozenset[str]] = frozenset(get_args(ClauseKind.__value__))


class TypingFile(CaseBase):
    """The file as written: the format, the event catalogue, one entry per typed clause."""

    typing_format: Annotated[Literal[1], BeforeValidator(_format_one)]
    events: dict[Annotated[str, Field(pattern=EVENT_ID_PATTERN)], Event] = Field(
        default_factory=dict
    )
    clauses: dict[Annotated[str, Field(pattern=CLAUSE_ID_PATTERN)], ClauseEntry]
