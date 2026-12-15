"""The review table of a clause typing (design note ``tech/candidates-v1.md`` §2.3; D208: the
user reviews all 125 clauses).

``render_review_table`` returns Markdown: a header with the typing file's hash and the counts,
one row per clause of the corpus in corpus order (id, text, kind with a grid entry's document
types, events with labels, the stems or band of each of those events, limit, ``limit_from``,
``not_checked``, and an empty column for the reviewer's note; an untyped clause shows its
reason), then the event catalogue with each selector. The same typing and corpus give the same
bytes. Every cell is escaped: ``&``, ``<`` and ``>`` as HTML entities, and the characters that
make Markdown (backslash, backtick, ``*``, ``[``, ``]``, ``|``, ``~``, and ``_`` where it is
not inside a word) with a backslash, so clause text renders as written and never as markup.

The table quotes procedure text (synthetic test data, handled as if sensitive). It is only
returned: the caller writes it where it chooses, and nothing here logs.
"""

import re
from collections import Counter
from collections.abc import Mapping, Sequence

from hugin.case.vocabularies import vocabularies
from hugin.deviations.typing_format import (
    DEFAULT_HORIZON_MINUTES,
    TYPING_FORMAT,
    ClauseEntry,
    Event,
    FactSelector,
    FrequencyBand,
    FrequencyEntry,
    GridEntry,
    IntervalEntry,
    ObservationSelector,
    PresenceEntry,
    ThresholdEntry,
)
from hugin.deviations.typing_loader import ClauseTyping, clause_text_sha256
from hugin.retrieval.procedures import Procedure

_CLAUSE_HEAD = (
    "Clause",
    "Text",
    "Kind",
    "Events",
    "Stems",
    "Limit",
    "limit_from",
    "not_checked",
    "Reviewer's note",
)
_EVENT_HEAD = ("Event", "Label", "Selector")


def render_review_table(typing: ClauseTyping, procedures: Sequence[Procedure]) -> str:
    """The table for ``typing``, which must have been checked against these ``procedures``:
    the same clauses in the same order, and each typed clause's text unchanged since."""
    clauses = [clause for procedure in procedures for clause in procedure.clauses]
    if tuple(clause.id for clause in clauses) != typing.clause_ids:
        raise ValueError("the typing was checked against another corpus")
    reasons = Counter(typing.untyped.values())
    lines = [
        "# Clause typing: review table",
        "",
        f"Typing file sha256 `{typing.typing_sha256}`, format {TYPING_FORMAT}."
        f" Clauses: {len(clauses)}; typed {len(typing.entries)};"
        f" untyped {len(typing.untyped)} (no entry {reasons['no_entry']},"
        f" stale hash {reasons['stale_hash']}). A horizon not shown is the default,"
        f" {DEFAULT_HORIZON_MINUTES} min. Markdown and HTML in the cells are escaped.",
        "",
        *_table_head(_CLAUSE_HEAD),
    ]
    for clause in clauses:
        entry = typing.entries.get(clause.id)
        if entry is None:
            reason = typing.untyped[clause.id]
            untyped = [clause.id, clause.text, f"untyped: {reason}"]
            lines.append(_row(untyped + [""] * (len(_CLAUSE_HEAD) - len(untyped))))
            continue
        if clause_text_sha256(clause) != entry.text_sha256:
            raise ValueError(f"{clause.id}: the clause text changed after the typing was checked")
        lines.append(
            _row(
                [
                    clause.id,
                    clause.text,
                    _kind(entry),
                    _events(entry, typing.events),
                    _clause_stems(entry, typing.events),
                    _limit(entry),
                    _limit_from(entry),
                    "; ".join(getattr(entry, "not_checked", ())),
                    "",
                ]
            )
        )
    lines += ["", "## Events", "", *_table_head(_EVENT_HEAD)]
    for event_id in sorted(typing.events):
        event = typing.events[event_id]
        lines.append(_row([event_id, event.label, _selector(event)]))
    return "\n".join(lines) + "\n"


def _kind(entry: ClauseEntry) -> str:
    match entry:
        case IntervalEntry(direction="before"):
            return "interval, before"
        case GridEntry(document_types=tuple(types)):
            return f"grid: {entry.finding}; documents: {', '.join(types)}"
        case GridEntry():
            return f"grid: {entry.finding}"
        case _:
            return entry.kind


def _events(entry: ClauseEntry, events: Mapping[str, Event]) -> str:
    named = [
        f"{field}: {event_id} ({events[event_id].label})" for field, event_id in entry.event_refs()
    ]
    if isinstance(entry, FrequencyEntry):
        named.append(f"parameter: {_parameter(entry.parameter_id)}")
    return "; ".join(named)


def _clause_stems(entry: ClauseEntry, events: Mapping[str, Event]) -> str:
    """What each event the clause names selects by: its stems, its band, or nothing."""
    shown = []
    for field, event_id in entry.event_refs():
        event = events[event_id]
        match event:
            case Event(facts=FactSelector(stems=stems)) if stems:
                shown.append(f"{field}: {_stems(stems)}")
            case Event(observations=ObservationSelector() as obs) if obs.has_band:
                shown.append(f"{field}: value {_band(obs)}")
            case Event(observations=ObservationSelector(stems=stems)) if stems:
                shown.append(f"{field}: value {_stems(stems)}")
            case _:
                shown.append(f"{field}: no stems")
    return "; ".join(shown)


def _limit(entry: ClauseEntry) -> str:
    match entry:
        case IntervalEntry() | PresenceEntry():
            parts = [f"{entry.within_minutes} min"]
        case FrequencyEntry():
            parts = [f"{_band(band)}: {band.within_minutes} min" for band in entry.bands]
        case ThresholdEntry():
            parts = [
                f"{word} {_number(value)}"
                for word, value in (("at least", entry.at_least), ("at most", entry.at_most))
                if value is not None
            ]
        case GridEntry(within_minutes=int(minutes)):
            parts = [f"{minutes} min"]
        case _:
            parts = []
    horizon = getattr(entry, "horizon_minutes", None)
    if horizon is not None:
        parts.append(f"horizon {horizon} min")
    return "; ".join(parts)


def _limit_from(entry: ClauseEntry) -> str:
    limit_from = getattr(entry, "limit_from", None)
    if limit_from is None:
        return ""
    word = entry.interpretation_word()
    return limit_from if word is None else f"{limit_from}: {word}"


def _selector(event: Event) -> str:
    match event:
        case Event(facts=FactSelector() as facts):
            parts = [
                f"facts: kinds {', '.join(facts.kinds)}",
                f"statuses {', '.join(facts.statuses)}",
            ]
            if facts.stems:
                parts.append(f"stems {_stems(facts.stems)}")
        case Event(observations=ObservationSelector() as obs):
            parts = [f"observations: {_parameter(obs.parameter_id)}"]
            if obs.has_band:
                parts.append(f"value {_band(obs)}")
            elif obs.stems:
                parts.append(f"value stems {_stems(obs.stems)}")
            else:
                parts.append("any value")
        case _:  # the model refuses an event with neither selector
            parts = []
    return "; ".join(parts)


def _stems(groups: tuple[tuple[str, ...], ...]) -> str:
    """Every group required, one stem of a group enough: ``[a | b] + [c]``."""
    return " + ".join(f"[{' | '.join(group)}]" for group in groups)


def _band(band: FrequencyBand | ObservationSelector) -> str:
    match band.min, band.max:
        case None, None:
            return "any value"
        case low, None:
            return f">= {_number(low)}"
        case None, high:
            return f"<= {_number(high)}"
        case low, high:
            return f"{_number(low)} to {_number(high)}"


def _number(value: float | None) -> str:
    if value is None:
        return ""
    return str(int(value)) if value.is_integer() else repr(value)


def _parameter(parameter_id: str) -> str:
    """The id and the grid list's Polish name: ``par.news2 — NEWS2 (suma punktów)``."""
    grid = vocabularies().grid
    names = {item.id: item.name_pl for item in grid.parameters}
    names |= {item.id: item.name_pl for item in grid.row_classes}
    name = names.get(parameter_id)
    return parameter_id if name is None else f"{parameter_id} — {name}"


def _table_head(head: Sequence[str]) -> list[str]:
    return [_row(head), "|" + "---|" * len(head)]


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(_cell(cell) for cell in cells) + " |"


_HTML = str.maketrans({"&": "&amp;", "<": "&lt;", ">": "&gt;"})
_MARKDOWN = re.compile(r"[\\`*\[\]|~]|(?<![^\W_])_|_(?![^\W_])")


def _cell(text: str) -> str:
    """One cell: HTML entities first, then a backslash before each Markdown character (an
    underscore inside a word, as in ``stale_hash``, is no markup and stays as it is)."""
    escaped = _MARKDOWN.sub(lambda found: "\\" + found.group(), text.translate(_HTML))
    return escaped.replace("\n", " ")
