"""The grid kind: the parser's findings taken as departures (design note
``tech/candidates-v1.md`` §4, §6; package 1.7, step A3).

``check_grid`` reads the findings of ``grid-parser-v1`` (``GridResult``: ``gaps``,
``entry_delays``, ``order_checks``) of the finding the clause maps, in every grid source:

- ``missed_round``: every one is a departure. Its evidence is the observations of the nearest
  columns before and after the due window and of the empty columns inside it; its citations
  (B4 question 3 (i)) are the spec of the frequency line it was due under and the heads of
  those two columns. With no column around it at all it names no observation:
  ``no_evidence``.
- ``not_measured``: every one, resting on the „—” cells of its window, citing its spec.
- ``not_charted``: never a candidate: it names no observation (``no_evidence``).
- ``entry_delay``: a departure when its minutes exceed the clause's limit.
- ``verbal_order``: a departure when its minutes exceed the limit; with no write-up time it
  has no minutes (``no_minutes``).
- ``recorded_not_given``: a departure only without a reason (``with_reason`` otherwise).
- every other order check (``not_executed``, ``unsigned``, ``execution_without_time``,
  ``executed_outside_window``, ``executed_more_than_once``, ``verbal_unsigned``): every one,
  resting on the order's cell and the cells the check names. ``executed_outside_window`` has
  no limit in the typing: the parser's order window decides it.

A grid entry may name the document types whose findings count (``document_types``, ids of
the vocabulary's document types, such as ``doc.karta_obserwacji``); a result's document type
is the one its convention reads (the vocabulary's ``grid.conventions``). Without the field
every grid document counts, so a ``missed_round`` clause about the observation chart would
also get the fever chart's. A grid entry never names a parameter. Each item names its
document (``GridItem.source_id``), and the result counts per document the findings of the
clause's kind, the departures among them, and the findings the filter left out
(``ClauseResult.by_source``: ``findings``, ``departure``, ``filtered_out``).

A source whose gaps the parser withheld is counted (``gaps_withheld``): there "no gap" means
"not computed". So is every order-sheet part withheld (``parts_withheld``). The command (step
A5) re-parses the grid sources and refuses drift; ``named_observation_ids`` gives the ids a
result's findings name, so the caller can check them against the case model.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Final

from hugin.case.values import TextSpan
from hugin.case.vocabularies import vocabularies
from hugin.deviations.checks import (
    ClauseResult,
    Evidence,
    GridItem,
    Item,
    clause_result,
    parameter_name,
)
from hugin.deviations.events import CaseIndex
from hugin.deviations.times import Minutes, When, when_at, when_of
from hugin.deviations.typing_format import DEFAULT_HORIZON_MINUTES, ENTRY_DELAY, GridEntry
from hugin.grid.result import (
    ColumnRef,
    Convention,
    GridResult,
    MissedRound,
    NotMeasured,
    OrderCheck,
)

# The chart a finding is about, by the parser's convention (the vocabulary's document types,
# without their notes).
CHARTS: Final[Mapping[str, str]] = {
    "G1": "Karta obserwacji",
    "G1-OAiIT": "Karta intensywnej terapii",
    "G2": "Karta zleceń lekarskich",
    "G3": "Karta gorączkowa",
    "G4": "Karta przebiegu znieczulenia",
}
GAP_FINDINGS: Final = frozenset({"missed_round", "not_measured", "not_charted"})
_LIMITED: Final = frozenset({ENTRY_DELAY, "verbal_order"})


def _unique(ids: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(ids))


def named_observation_ids(result: GridResult) -> frozenset[str]:
    """Every observation id the result's findings name."""
    ids: set[str] = set()
    for gap in result.gaps:
        match gap:
            case MissedRound():
                for column in (gap.before, gap.after, *gap.empty_columns):
                    if column is not None:
                        ids.update(column.observation_ids)
            case NotMeasured():
                ids.update(gap.observation_ids)
    ids.update(delay.observation_id for delay in result.entry_delays)
    for check in result.order_checks:
        ids.update((check.order_id, *check.observation_ids))
    return frozenset(ids)


def _column(ref: ColumnRef | None) -> tuple[When | None, tuple[str, ...], tuple[TextSpan, ...]]:
    if ref is None:
        return None, (), ()
    spans = () if ref.time.span is None else (ref.time.span,)
    return when_of(ref.time), ref.observation_ids, spans


def _spec_spans(result: GridResult, spec: int) -> tuple[TextSpan, ...]:
    return tuple(s.span for s in result.specs if s.index == spec)


def _missed_round(gap: MissedRound, result: GridResult, chart: str) -> GridItem | None:
    before, before_ids, before_spans = _column(gap.before)
    after, after_ids, after_spans = _column(gap.after)
    inside = [i for column in gap.empty_columns for i in column.observation_ids]
    ids = _unique((*before_ids, *inside, *after_ids))
    if not ids:
        return None
    due = when_at(gap.due)
    citations = (*_spec_spans(result, gap.spec), *before_spans, *after_spans)
    evidence = Evidence(observation_ids=ids, citations=tuple(dict.fromkeys(citations)))
    return GridItem(
        gap.id,
        due,
        evidence,
        "missed_round",
        chart,
        source_id=result.source_id,
        due=due,
        before=before,
        after=after,
    )


def _not_measured(gap: NotMeasured, result: GridResult, chart: str) -> GridItem | None:
    if not gap.observation_ids:
        return None
    due = when_at(gap.due)
    evidence = Evidence(
        observation_ids=gap.observation_ids, citations=_spec_spans(result, gap.spec)
    )
    return GridItem(
        gap.id,
        due,
        evidence,
        "not_measured",
        chart,
        source_id=result.source_id,
        due=due,
        parameter=parameter_name(gap.parameter_id),
    )


def _gaps(entry: GridEntry, result: GridResult, chart: str, counts: Counter[str]) -> list[Item]:
    items: list[Item] = []
    if result.gaps_withheld:
        counts["gaps_withheld"] += 1
    for gap in result.gaps:
        if gap.kind != entry.finding:
            continue
        item = None
        match gap:
            case MissedRound():
                item = _missed_round(gap, result, chart)
            case NotMeasured():
                item = _not_measured(gap, result, chart)
        if item is None:
            counts["no_evidence"] += 1  # not_charted, or nothing around a missed round
        else:
            items.append(item)
    return items


def _time_of(index: CaseIndex, observation_id: str) -> When | None:
    observation = index.observations.get(observation_id)
    return None if observation is None else when_of(observation.time)


def _entry_delays(
    entry: GridEntry, result: GridResult, chart: str, index: CaseIndex, counts: Counter[str]
) -> list[Item]:
    assert entry.within_minutes is not None  # required for entry_delay (typing_format)
    items: list[Item] = []
    for delay in result.entry_delays:
        if delay.minutes <= entry.within_minutes:
            counts["within"] += 1
            continue
        column = _time_of(index, delay.observation_id)
        items.append(
            GridItem(
                delay.observation_id,
                column,
                Evidence(observation_ids=(delay.observation_id,)),
                ENTRY_DELAY,
                chart,
                source_id=result.source_id,
                column=column,
                minutes=Minutes(delay.minutes, delay.minutes),
                limit=entry.within_minutes,
            )
        )
    return items


def _order_item(
    check: OrderCheck,
    entry: GridEntry,
    result: GridResult,
    index: CaseIndex,
    counts: Counter[str],
) -> GridItem | None:
    """The item of one order check, or ``None`` (counted) when it is no departure.
    ``executed_outside_window`` has no limit in the typing: the parser's order window
    decides it, so every one is a departure."""
    minutes = None
    if check.kind == "verbal_order":
        assert entry.within_minutes is not None  # required for verbal_order (typing_format)
        if check.minutes is None:
            counts["no_minutes"] += 1
            return None
        if check.minutes <= entry.within_minutes:
            counts["within"] += 1
            return None
        minutes = Minutes(check.minutes, check.minutes)
    if check.kind == "recorded_not_given" and check.reason is not None:
        counts["with_reason"] += 1
        return None
    ids = _unique((check.order_id, *check.observation_ids))
    column = _time_of(index, check.observation_ids[0] if check.observation_ids else check.order_id)
    due = None if check.due is None else when_at(check.due)
    return GridItem(
        check.id,
        due or column,
        Evidence(observation_ids=ids),
        check.kind,
        CHARTS[result.convention or "G2"],
        source_id=result.source_id,
        due=due,
        column=column,
        minutes=minutes,
        limit=entry.within_minutes if check.kind in _LIMITED else None,
    )


def _order_kind(
    entry: GridEntry, result: GridResult, index: CaseIndex, counts: Counter[str]
) -> list[Item]:
    items: list[Item] = []
    for check in result.order_checks:
        if check.kind != entry.finding:
            continue
        item = _order_item(check, entry, result, index, counts)
        if item is not None:
            items.append(item)
    return items


def check_grid(
    clause_id: str, entry: GridEntry, results: Sequence[GridResult], index: CaseIndex
) -> ClauseResult:
    """The clause's finding in every grid source (see the module's docstring). A grid entry
    names no document, so the findings of every grid document reach the clause; each item
    names its source, and ``by_source`` counts the findings and departures per document."""
    counts: Counter[str] = Counter()
    items: list[Item] = []
    by_source: dict[str, dict[str, int]] = {}
    for result in results:
        if result.convention is None:
            continue
        chart = CHARTS[result.convention]
        if not _counts_for(entry, result.convention):
            findings = findings_of(result, entry.finding)
            if findings:
                by_source[result.source_id] = {"findings": findings, "filtered_out": findings}
                counts["filtered_out"] += findings
            continue
        if entry.finding in GAP_FINDINGS:
            found = _gaps(entry, result, chart, counts)
        elif entry.finding == ENTRY_DELAY:
            found = _entry_delays(entry, result, chart, index, counts)
        else:
            counts["parts_withheld"] += len(result.withheld)
            found = _order_kind(entry, result, index, counts)
        findings = findings_of(result, entry.finding)
        if findings:
            by_source[result.source_id] = {"findings": findings, "departure": len(found)}
        items += found
    return clause_result(clause_id, "grid", DEFAULT_HORIZON_MINUTES, items, counts, by_source)


def document_type(convention: Convention) -> str:
    """The document type a grid convention reads (the vocabulary's ``grid.conventions``)."""
    return vocabularies().grid.conventions[convention].doc_type


def _counts_for(entry: GridEntry, convention: Convention) -> bool:
    return entry.document_types is None or document_type(convention) in entry.document_types


def findings_of(result: GridResult, finding: str) -> int:
    """How many findings named ``finding`` a grid result holds."""
    if finding in GAP_FINDINGS:
        return sum(gap.kind == finding for gap in result.gaps)
    if finding == ENTRY_DELAY:
        return len(result.entry_delays)
    return sum(check.kind == finding for check in result.order_checks)
