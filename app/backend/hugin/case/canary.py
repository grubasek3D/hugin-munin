"""Canary markers in a loaded case (.ai/rules/data-handling.md, style sheet 1.7).

A case on disk writes every identity value as a placeholder ``${name}``. Its
``content_sha256`` and every offset in its key are computed on that text, with the
placeholders in it. The egress test replaces each placeholder with a marker made for the run
(``HM-CANARY-<uuid4>``) through ``substitute_markers``, an explicit step that gives a new case
with new hashes. Offsets in the key and in a case model computed on the placeholder text do
not hold on the marked text: a case model built from a marked case computes its own (D5).
Spans inside the case's own fields (the span of a ``written_at``) are moved with the text.
"""

import bisect
import uuid
from collections.abc import Callable, Mapping

from hugin.case.manifest import CaseInput
from hugin.case.text import MARKER_PREFIX, PLACEHOLDER, placeholders_in, sha256_text


def fresh_markers(case: CaseInput) -> dict[str, str]:
    """A new marker for every placeholder the case declares."""
    return {name: f"{MARKER_PREFIX}{uuid.uuid4()}" for name in case.canary_placeholders}


def substitute_markers(case: CaseInput, markers: Mapping[str, str]) -> CaseInput:
    """The case with each ``${name}`` replaced by ``markers[name]`` and every hash recomputed.

    ``markers`` names exactly the case's ``canary_placeholders``, with one distinct marker per
    name that starts with ``HM-CANARY-``, so the egress test can tell which field leaked. A
    span in the case's own fields is moved to its new offsets; a placeholder inside a span's
    quote, prefix or suffix cannot be moved and is refused.
    """
    if set(markers) != set(case.canary_placeholders):
        raise ValueError("markers must name exactly the case's canary_placeholders")
    if not all(marker.startswith(MARKER_PREFIX) for marker in markers.values()):
        raise ValueError(f"every marker starts with {MARKER_PREFIX}")
    if len(set(markers.values())) != len(markers):
        raise ValueError("two placeholders share one marker")

    texts: dict[str, str] = {}
    moves: dict[str, Callable[[int], int]] = {}
    for source in case.sources:
        text = case.content_of(source.source_id)
        if not placeholders_in(text) <= set(markers):
            raise ValueError(f"{source.source_id}: a placeholder with no marker")
        texts[source.source_id] = PLACEHOLDER.sub(lambda match: markers[match.group(1)], text)
        moves[source.source_id] = _offset_map(text, markers)

    data = case.model_dump()
    for source in data["sources"]:
        source["content"] = texts[source["source_id"]]
        source["content_sha256"] = sha256_text(source["content"])
    _move_spans(data["sources"], moves, {s: sha256_text(t) for s, t in texts.items()})
    return CaseInput.model_validate(data)


def _offset_map(text: str, markers: Mapping[str, str]) -> Callable[[int], int]:
    """New offset of an old offset that does not fall inside a placeholder."""
    starts, ends, shifts = [], [], []
    shift = 0
    for match in PLACEHOLDER.finditer(text):
        shift += len(markers[match.group(1)]) - len(match.group())
        starts.append(match.start())
        ends.append(match.end())
        shifts.append(shift)

    def move(offset: int) -> int:
        index = bisect.bisect_right(ends, offset)
        if index < len(starts) and starts[index] < offset:
            raise ValueError("a span's edge falls inside a placeholder")
        return offset + (shifts[index - 1] if index else 0)

    return move


def _move_spans(
    value: object, moves: Mapping[str, Callable[[int], int]], hashes: Mapping[str, str]
) -> None:
    """Move every dumped TextSpan (a dict with ``char_start``) inside ``value``, in place."""
    if isinstance(value, dict):
        if "char_start" in value:
            move = moves[value["source_id"]]
            # The quote's context moves with it, so placeholders in it are caught too.
            start = value["char_start"] - len(value["prefix"] or "")
            end = value["char_end"] + len(value["suffix"] or "")
            if move(end) - move(start) != end - start:
                raise ValueError("a placeholder inside a span's quote, prefix or suffix")
            value["char_start"] = move(value["char_start"])
            value["char_end"] = move(value["char_end"])
            if value["content_sha256"] is not None:
                value["content_sha256"] = hashes[value["source_id"]]
        for item in value.values():
            _move_spans(item, moves, hashes)
    elif isinstance(value, list | tuple):
        for item in value:
            _move_spans(item, moves, hashes)
