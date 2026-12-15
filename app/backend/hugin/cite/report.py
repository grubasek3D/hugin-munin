"""The citation checker's report (citation-checker-v1 §6): codes, ids and counts, never text.

A failure names the item it is about, a number, a source and the code of the check it fails.
Nothing in a report is taken from a source's text: no quote, label or statement. A reader
finds the text through the ids, and the report may go to the terminal and to an application
log (.ai/rules/error-handling.md).

What a failure's ``owner`` and ``index`` mean depends on its code:

- checks 1 to 5 (``SPAN_CODES``): the item that holds the span (a key item, a fact, an
  observation) and the span's 1-based place among that item's spans;
- ``observation_drift`` (check 6): the observation's id, no index (the observation as a whole
  differs from today's parse);
- ``computed_withheld``, ``computed_unknown``, ``computed_evidence`` (checks 7 to 9): the fact
  and the number of its computed reference in its evidence (the run record's ``ref``);
- ``provenance`` (check 10): the fact and the number of its citation that has no entry, or no
  matching entry, in the run record; no index when the record's entry for the fact names a
  citation the stored fact does not have, or names a fact that is not stored.
"""

from typing import Annotated, Final, Literal, Self

from pydantic import Field, NonNegativeInt, model_validator

from hugin.case.values import CaseBase, Id

# The codes of checks 1 to 5 (§4), in the order the checks run: each is about one span.
type SpanCode = Literal[
    "unknown_source",
    "stale_source",
    "not_at_offsets",
    "context_mismatch",
    "grid_not_a_cell",
]
SPAN_CODES: Final[tuple[SpanCode, ...]] = (
    "unknown_source",
    "stale_source",
    "not_at_offsets",
    "context_mismatch",
    "grid_not_a_cell",
)

# The codes of checks 6 to 10 (§4), which need a stored case model and its run record.
type StoredCode = Literal[
    "observation_drift",
    "computed_withheld",
    "computed_unknown",
    "computed_evidence",
    "provenance",
]
STORED_CODES: Final[tuple[StoredCode, ...]] = (
    "observation_drift",
    "computed_withheld",
    "computed_unknown",
    "computed_evidence",
    "provenance",
)
COMPUTED_CODES: Final[frozenset[StoredCode]] = frozenset(
    {"computed_withheld", "computed_unknown", "computed_evidence"}
)

type FailureCode = SpanCode | StoredCode
# A failure with one of these codes and an index names one span of the input.
_ON_A_SPAN: Final[frozenset[FailureCode]] = frozenset({*SPAN_CODES, "provenance"})

# What was checked: the answer key of a case, or a case model the tool stored.
type InputName = Literal["key", "stored"]
# "stored:" is the longest name; the counts of every input start in one column.
_NAME_WIDTH: Final = 8

# The run record's component tags (``hugin.ingest.record.Tag``): no space, so no sentence.
type Tag = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$", max_length=64)]


class SpanFailure(CaseBase):
    """One failure: what it is about, its number, its source, the code (see the module).
    ``index`` is ``None`` for a failure about an item as a whole, and ``source_id`` is
    ``None`` only for a run record's entry whose source cannot be told."""

    owner: Id
    index: int | None = Field(ge=1)
    source_id: Id | None
    code: FailureCode

    @property
    def on_a_span(self) -> bool:
        """The failure is about one span of the input, which it takes from the ok count."""
        return self.index is not None and self.code in _ON_A_SPAN

    def line(self) -> str:
        index = "-" if self.index is None else self.index
        return f"{self.owner} #{index} {self.source_id or '-'} {self.code}"


class Notice(CaseBase):
    """Not a failure (user, 2026-10-27, citation-checker-v1 question 2): a component that
    shaped the stored case has another version today than at the run. Computed ids are
    derived from content, so stored citations survive a parser fix; checks 6 to 9 show
    whether anything really moved."""

    code: Literal["version_changed"] = "version_changed"
    component: Literal["grid_parser", "grid_render"]
    at_run: Tag
    today: Tag

    def line(self) -> str:
        return f"{self.code} {self.component} {self.at_run} at the run, {self.today} today"


class InputResult(CaseBase):
    """The spans of one input, checked: how many, and every failure, one code per span.

    For a stored case model checked against its run record (``check_stored``) also: the
    observations compared with today's parse (check 6), the computed references checked
    (checks 7 to 9) and the notices. They stay ``None`` for an input without a run."""

    name: InputName
    spans: int = Field(ge=0)
    failures: tuple[SpanFailure, ...] = ()
    observations: NonNegativeInt | None = None
    computed: NonNegativeInt | None = None
    notices: tuple[Notice, ...] = ()

    @model_validator(mode="after")
    def _counts(self) -> Self:
        if self._failed_spans() > self.spans:
            raise ValueError("more failures than spans")
        if self.observations is not None and self.drifted > self.observations:
            raise ValueError("more drifted observations than observations")
        if self.computed is not None and self.computed_failed > self.computed:
            raise ValueError("more failed computed references than references")
        return self

    def _failed_spans(self) -> int:
        return sum(failure.on_a_span for failure in self.failures)

    @property
    def ok(self) -> int:
        """The spans that passed every check."""
        return self.spans - self._failed_spans()

    @property
    def drifted(self) -> int:
        return sum(failure.code == "observation_drift" for failure in self.failures)

    @property
    def computed_failed(self) -> int:
        return sum(failure.code in COMPUTED_CODES for failure in self.failures)

    @property
    def empty(self) -> bool:
        """Nothing to check: no span. Not a pass (review F3, 2026-11-17): 100% of nothing
        proves nothing, so ``check-citations`` and the closing check fail on it."""
        return self.spans == 0

    @property
    def clean(self) -> bool:
        """No failure of any code; an empty input is clean. Ingest's gate before the write
        asks only this: an empty case model holds no wrong citation to keep out."""
        return not self.failures

    @property
    def passed(self) -> bool:
        """The 100% gate (§7): spans checked, and no failure of any code. The callers check
        that every item has its citations (the key's coverage rules, the case model's V11). A
        notice does not fail it."""
        return self.clean and not self.empty

    def line(self) -> str:
        name = f"{self.name}:"
        text = f"{name:<{_NAME_WIDTH}}{self.spans} spans, {self.ok} ok ({self.percent()})"
        if self.observations is not None:
            drift = "no drift" if not self.drifted else f"{self.drifted} drifted"
            text += f"; {_plural(self.observations, 'observation')}, {drift}"
        if self.computed is not None:
            ok = self.computed - self.computed_failed
            text += f"; {_plural(self.computed, 'computed ref')}, {ok} ok"
        return text

    def percent(self) -> str:
        """The share of spans that passed, cut (not rounded) to one decimal, so that one
        failure in ten thousand never prints as 100.0%."""
        if self.spans == 0:
            return "no spans"
        permille = self.ok * 1000 // self.spans
        return f"{permille // 10}.{permille % 10}%"


class CitationReport(CaseBase):
    """The checks of one case: a result per input checked (§6)."""

    case_id: Id
    inputs: tuple[InputResult, ...] = Field(min_length=1)

    @property
    def passed(self) -> bool:
        """100% on every input checked, each with spans; the command exits 0 only then."""
        return all(result.passed for result in self.inputs)

    @property
    def empty(self) -> tuple[InputName, ...]:
        """The inputs with nothing to check (no span), by name."""
        return tuple(result.name for result in self.inputs if result.empty)

    @property
    def failures(self) -> tuple[SpanFailure, ...]:
        return tuple(failure for result in self.inputs for failure in result.failures)

    @property
    def notices(self) -> tuple[Notice, ...]:
        return tuple(notice for result in self.inputs for notice in result.notices)

    def render(self) -> str:
        """The report as printed: a header, then per input its counts and its failures; and
        the notices when a stored case was checked against its run."""
        lines = [f"check-citations {self.case_id}"]
        for result in self.inputs:
            lines.append(result.line())
            lines.extend(f"  {failure.line()}" for failure in result.failures)
        if any(result.observations is not None for result in self.inputs) or self.notices:
            notices = "; ".join(notice.line() for notice in self.notices) or "none"
            lines.append(f"notices: {notices}")
        return "\n".join(lines)


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"
