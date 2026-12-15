"""The provenance contract: value types shared by the input schema and the case model.

D-E-schema.md §4. A time is a ``TimeStamp`` (the words, a normalised interval, a precision and
a basis), an author is a ``RoleRef`` (the role as written and as assigned), a quote is a
``TextSpan`` (where it sits in the source text). ``Derived`` is the provenance block every
reviewed item of the case model carries: its citations, who produced it, and its review state.

Every model is frozen and refuses unknown fields. Validation errors never echo the input
(``hide_input_in_errors``), and text taken from or written about a case stays out of a
model's ``repr``: a case is handled as sensitive, and an error message or a printed object can
end up in an application log (.ai/rules/error-handling.md).
"""

import calendar
from collections.abc import Iterator
from datetime import UTC, datetime
from itertools import pairwise
from typing import Annotated, ClassVar, Literal, Self

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from hugin.case.text import identity_problem, normalise_text
from hugin.case.vocabularies import resolve_role

# Ids of cases, sources and case-model items: short, opaque, safe in a file name and a log.
# Our choice; the design asks only for "unique" and "opaque".
ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"
type Id = Annotated[str, Field(pattern=ID_PATTERN)]
type Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

# Length limits (our choice): generous for the PoC's documents, finite at an API boundary.
SHORT_CHARS = 256  # a title, a label, words as written (a time, a signature, a cell)
LONG_CHARS = 4_000  # a statement, a question, a reason
QUOTE_CHARS = 8_000  # a quote; longer evidence is cited as several spans

# Metadata about a case, not taken from its text: a licence, an author, a model id.
type Text = Annotated[str, Field(min_length=1, max_length=SHORT_CHARS)]
# Words as written in a source (verbatim). Fields of case text add Field(repr=False) at the
# field itself: pydantic ignores it inside a type alias or on one member of a union.
type Words = Annotated[str, Field(min_length=1, max_length=SHORT_CHARS)]
type LongWords = Annotated[str, Field(min_length=1, max_length=LONG_CHARS)]


def _no_identity(value: str) -> str:
    problem = identity_problem(value)
    if problem is not None:
        raise ValueError(f"holds {problem} (V13)")
    return value


def _normalised(value: str) -> str:
    if normalise_text(value) != value:
        raise ValueError("not normalised text (NFC, \\n line endings)")
    return value


# The tool's own words (a statement, a question, a label it assigns): never a placeholder, a
# marker or a PESEL-like number (V13), which can only reach them by copying from the text.
type ToolText = Annotated[
    str, Field(min_length=1, max_length=LONG_CHARS), AfterValidator(_no_identity)
]
type ToolLabel = Annotated[
    str, Field(min_length=1, max_length=SHORT_CHARS), AfterValidator(_no_identity)
]
type _Quote = Annotated[
    str, Field(min_length=1, max_length=QUOTE_CHARS), AfterValidator(_normalised)
]
type _Context = Annotated[str, Field(min_length=1, max_length=32), AfterValidator(_normalised)]
# A person's key: a pseudonym that links entries by one person across documents. Never the
# person's name, a canary placeholder or a marker (V13), so it can be stored and logged.
type PersonKey = Annotated[str, Field(pattern=ID_PATTERN), AfterValidator(_no_identity)]


class CaseBase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


def iter_models(value: object, skip: frozenset[str] = frozenset()) -> Iterator[BaseModel]:
    """Every model in ``value``, depth first, ``value`` itself included; fields named in
    ``skip`` are not entered."""
    if isinstance(value, BaseModel):
        yield value
        for name in type(value).model_fields:
            if name not in skip:
                yield from iter_models(getattr(value, name), skip)
    elif isinstance(value, tuple | list):
        for item in value:
            yield from iter_models(item, skip)


# --- TextSpan (§4.3) -----------------------------------------------------------------------


class TextSpan(CaseBase):
    """A verbatim quote and where it sits in a source.

    Offsets are Unicode code points on the source's normalised text (NFC, ``\\n`` line
    endings, D6), half-open: ``quote`` is ``text[char_start:char_end]``. Code computes the
    offsets from the quote (D5); the citation checker (package 1.5) checks the quote against
    the text (V9). What can be checked without the text is checked here (V8): the offsets,
    a non-empty quote of the right length, and quote, prefix and suffix as normalised text.
    """

    source_id: Id
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    quote: _Quote = Field(repr=False)
    # Up to 32 code points before and after the quote: tell apart a quote that occurs more
    # than once ("bez zmian") and re-anchor a span whose offsets drifted.
    prefix: _Context | None = Field(default=None, repr=False)
    suffix: _Context | None = Field(default=None, repr=False)
    section_hint: Words | None = Field(default=None, repr=False)
    # The hash of the text the offsets were computed on, copied from the source.
    content_sha256: Sha256 | None = None

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start (V8)")
        # Follows from quote == text[char_start:char_end] (V9); catches offsets that were not
        # counted in code points.
        if len(self.quote) != self.char_end - self.char_start:
            raise ValueError("the quote's length differs from char_end - char_start (V8)")
        return self


# --- TimeStamp (§4.1) ----------------------------------------------------------------------

type Precision = Literal["second", "minute", "hour", "part_of_day", "day", "month", "unknown"]
type TimeBasis = Literal[
    "stated_in_text", "system_metadata", "derived", "operator_supplied", "unknown"
]
TEXTUAL_BASES: frozenset[str] = frozenset({"stated_in_text", "derived"})


class TimeStamp(CaseBase):
    """A time as the document gives it, and the interval it can mean.

    ``start`` and ``end`` bound the interval and both belong to it (the end is inclusive): a
    second has ``start == end``, a minute runs from :00 to :59, an hour from :00:00 to
    :59:59, a day from 00:00:00 to 23:59:59, a month from the first to the last day. When
    both bounds are given and the time is not approximate, the interval must be exactly the
    unit its precision names (on the local wall clock, so a day with a clock change is still
    one day). ``part_of_day`` ("w nocy") has no fixed width. ``None`` means nothing can be
    said ("przed trzecią" has an end and no start). ``precision`` stops a date from being read
    as midnight; ``basis`` says where the value came from, so a derived time never passes for
    a stated one. Datetimes carry a time zone and are compared on the real time line (UTC).
    """

    as_written: Words | None = Field(default=None, repr=False)
    start: AwareDatetime | None = None
    end: AwareDatetime | None = None
    precision: Precision
    approximate: bool = False
    basis: TimeBasis
    span: TextSpan | None = None

    @model_validator(mode="after")
    def _v6(self) -> Self:
        if self.start is not None and self.end is not None:
            if self.start.astimezone(UTC) > self.end.astimezone(UTC):
                raise ValueError("start is after end (V6)")
            if not self.approximate:
                _check_unit(self.start, self.end, self.precision)
        if self.precision == "unknown" and (self.start is not None or self.end is not None):
            raise ValueError("precision 'unknown' takes no start or end (V6)")
        if self.basis in TEXTUAL_BASES and self.as_written is None:
            raise ValueError(f"basis '{self.basis}' needs the words as_written (V6)")
        if self.span is not None and self.as_written != self.span.quote:
            raise ValueError("as_written must equal the quote of its span")
        return self


def _check_unit(start: datetime, end: datetime, precision: Precision) -> None:
    """Refuse an interval that is not exactly one unit of ``precision`` (inclusive end)."""
    first, last = start.replace(tzinfo=None), end.replace(tzinfo=None)
    match precision:
        case "second":
            expected = (first, first)
        case "minute":
            expected = (first.replace(second=0), first.replace(second=59))
        case "hour":
            expected = (first.replace(minute=0, second=0), first.replace(minute=59, second=59))
        case "day":
            expected = (
                first.replace(hour=0, minute=0, second=0),
                first.replace(hour=23, minute=59, second=59),
            )
        case "month":
            days = calendar.monthrange(first.year, first.month)[1]
            expected = (
                first.replace(day=1, hour=0, minute=0, second=0),
                first.replace(day=days, hour=23, minute=59, second=59),
            )
        case _:
            return
    if first.microsecond or last.microsecond or (first, last) != expected:
        raise ValueError(f"a '{precision}' interval runs over exactly one {precision} (V6)")
    # Within one second, minute or hour the clock does not change: one offset for both.
    if precision in ("second", "minute", "hour") and start.utcoffset() != end.utcoffset():
        raise ValueError(f"a '{precision}' interval has one UTC offset (V6)")


class CitedTimeStamp(TimeStamp):
    """A time in the case model. A time read from the text also says where it is written
    (§4.1: ``span`` is required for a textual basis when the time belongs to the case model).
    """

    @model_validator(mode="after")
    def _cited(self) -> Self:
        if self.basis in TEXTUAL_BASES and self.span is None:
            raise ValueError(f"a case-model time with basis '{self.basis}' needs a span")
        return self


def check_order(start: TimeStamp | None, end: TimeStamp | None, what: str) -> None:
    """Refuse a period whose start is certainly after its end.

    Imprecise times are compared by their widest reading: the earliest the start can be
    against the latest the end can be, in UTC. A missing bound is open, so nothing is refused
    on it.
    """
    if start is None or end is None or start.start is None or end.end is None:
        return
    if start.start.astimezone(UTC) > end.end.astimezone(UTC):
        raise ValueError(f"{what} starts after it ends")


# --- RoleRef (§4.2) ------------------------------------------------------------------------

type RoleBasis = Literal[
    "stated_in_text", "assigned_by_reviewer", "assigned_by_tool", "operator_supplied"
]


def _known_role(value: str) -> str:
    # An alias is a synonym in the vocabulary (Brief 3 id -> Brief 4 role); it is stored as
    # the canonical id, so one role has one id in the graph. The words stay in as_written.
    canonical = resolve_role(value)
    if canonical is None:
        raise ValueError("not a role id or alias of the vocabulary (V7)")
    return canonical


class RoleRef(CaseBase):
    """A role as written and as assigned (D-ABCFG C.3): "lek." does not say "lekarz dyżurny".

    ``role_id`` is a role of the vocabulary; an alias is accepted and stored as its canonical
    id. The vocabulary is closed and has no "other": a role it does not hold is named in
    ``role_label``, with no ``role_id``. Either one is an assignment, and an assignment says
    who made it (``role_basis``, V7). ``person_ref`` is a pseudonym, never a name.
    """

    as_written: Words | None = Field(default=None, repr=False)
    role_id: Annotated[str, Field(max_length=128), AfterValidator(_known_role)] | None = None
    role_label: ToolLabel | None = Field(default=None, repr=False)
    role_basis: RoleBasis | None = None
    person_ref: PersonKey | None = None

    @model_validator(mode="after")
    def _v7(self) -> Self:
        if (self.as_written, self.role_id, self.role_label, self.person_ref) == (None,) * 4:
            raise ValueError("a role reference names nothing")
        if self.role_id is not None and self.role_label is not None:
            raise ValueError("role_label is for a role outside the vocabulary, not beside role_id")
        if self.names_a_role and self.role_basis is None:
            raise ValueError("an assigned role needs role_basis (V7)")
        if not self.names_a_role and self.role_basis is not None:
            raise ValueError("role_basis without role_id or role_label")
        return self

    @property
    def names_a_role(self) -> bool:
        return self.role_id is not None or self.role_label is not None


# --- The provenance block of a derived item (§4.4) ------------------------------------------


class ByTool(CaseBase):
    """Produced by the tool: a model call, or deterministic code named by ``component``
    with its version (``grid-parser-v1``)."""

    kind: Literal["tool"] = "tool"
    component: Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]*-v[0-9]+$", max_length=64)] | None = (
        None
    )
    run_id: Text | None = None
    model_id: Text | None = None
    prompt_version: Text | None = None


class ByHuman(CaseBase):
    """Entered by a person. ``person`` is required (our choice): a human statement must say
    whose it is (business rule: the human's sentences are marked as the human's)."""

    kind: Literal["human"] = "human"
    person: RoleRef


type ProducedBy = Annotated[ByTool | ByHuman, Field(discriminator="kind")]
type ReviewState = Literal["proposal", "accepted", "rejected"]


class ReviewDecision(CaseBase):
    """A human act on an item's review state, kept in ``review_history`` once a later act
    replaces it: who put the item into ``state``, and when. ``proposal`` here means the
    person withdrew the decision before it."""

    state: ReviewState
    reviewed_by: RoleRef
    reviewed_at: AwareDatetime


class Derived(CaseBase):
    """The provenance block of every reviewed item of the case model (§4.4).

    ``citations``: the spans the item rests on; the item types say whether one is required.
    ``asserted_by``, ``recorded``, ``effective``: who states it in the entry, when the entry
    was written, the time it refers to. ``produced_by``: the tool or a person.

    Review (V12): an item starts as a proposal with no reviewer. Only a person moves it: to
    ``accepted`` or ``rejected``, or back to ``proposal`` by withdrawing a decision.
    ``reviewed_by`` and ``reviewed_at`` say who made the latest move and when; every earlier
    move is in ``review_history``, oldest first, so the graph store keeps the whole record.
    ``reviewed_by`` is a ``RoleRef``: it cannot hold the tool's own record (``ByTool``), but
    nothing in it proves the person is human; a ``person_ref`` for the signed-in reviewer is
    not required until logins exist (phase 3).

    The tool never reviews (D203, plan §1.7): no review act, the current one or one in
    ``review_history``, may name a reviewer whose role the tool assigned
    (``role_basis="assigned_by_tool"``), whoever produced the item. Every reviewed item type
    inherits the rule from here, so the constructor, the JSON loader and the graph store's
    reader all refuse such an item. Who positively counts as a reviewer waits for logins.
    """

    # The field that holds the item's id: a refusal names the item by it, never by its text.
    id_field: ClassVar[str | None] = None

    citations: tuple[TextSpan, ...] = ()
    asserted_by: RoleRef | None = None
    recorded: CitedTimeStamp | None = None
    effective: CitedTimeStamp | None = None
    produced_by: ProducedBy
    review_state: ReviewState = "proposal"
    reviewed_by: RoleRef | None = None
    reviewed_at: AwareDatetime | None = None
    review_history: tuple[ReviewDecision, ...] = ()

    @model_validator(mode="after")
    def _v12(self) -> Self:
        if self.review_state == "proposal" and not self.review_history:
            if self.reviewed_by is not None or self.reviewed_at is not None:
                raise ValueError("a new proposal has no reviewer and no review time")
            return self
        if self.reviewed_by is None or self.reviewed_at is None:
            raise ValueError(
                f"'{self.review_state}' needs a human reviewer and a review time (V12)"
            )
        states = [d.state for d in self.review_history] + [self.review_state]
        if states[0] == "proposal":
            raise ValueError("the first review decision cannot be a withdrawal")
        if any(a == b == "proposal" for a, b in pairwise(states)):
            raise ValueError("a withdrawal follows a decision, not another withdrawal")
        # In UTC: with one ZoneInfo object Python compares wall clocks, and a repeated hour
        # (clocks going back) would look in order. Dropping only one of the two conversions
        # is not observable (mixed zones compare in UTC), so no test can tell it apart.
        times = [d.reviewed_at.astimezone(UTC) for d in self.review_history]
        times.append(self.reviewed_at.astimezone(UTC))
        if any(later < earlier for earlier, later in pairwise(times)):
            raise ValueError("review_history is not in time order, or is later than the review")
        return self

    @model_validator(mode="after")
    def _no_reviewer_assigned_by_the_tool(self) -> Self:
        # Acts numbered as the graph store numbers its ReviewDecision nodes: the history
        # oldest first, then the current act.
        acts = (*(d.reviewed_by for d in self.review_history), self.reviewed_by)
        for number, reviewer in enumerate(acts):
            if reviewer is not None and reviewer.role_basis == "assigned_by_tool":
                raise ValueError(
                    f"{self._item_name()}, review act {number}: the tool cannot review an item;"
                    " the reviewer's role_basis is assigned_by_tool (V12)"
                )
        return self

    def _item_name(self) -> str:
        """The item's class and id (``ID_PATTERN``, never case text) for an error message."""
        item_id = getattr(self, self.id_field) if self.id_field else None
        return type(self).__name__ if item_id is None else f"{type(self).__name__} {item_id}"
