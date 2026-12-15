"""Ingest step 6: the context budget, token counting and splitting (design note
``tech/ingest-v1.md`` §6; §16 decision 7).

**The window** is the active model's ``context_window``. A call needs its prompt plus its
``max_tokens`` within it; a document call asks for ``DOCUMENT_MAX_TOKENS`` (8 192) by default.

**Counting.** Tokens are counted before a call with ``ModelProvider.count_tokens`` (the model
server's ``/tokenize``, a model call in the call log like any other), on the text that is
sent: the **rendering** of a document, never its source, since a small grid can render to
megabytes (review R2). A model that cannot count gives no count, and the figure is the
provider's ``fallback_token_count`` (1.4 code points per token), marked as an estimate. Every
count is kept for the run, so the fixed parts of the prompt (the system message with the
answer schema, the task) are counted once per run, and a part that is planned and then sent
is counted once. A margin of ``MESSAGE_MARGIN`` tokens per message covers the chat template,
and ``SCHEMA_WORDS`` the words the provider puts around the schema, which are the adapter's
and are not counted here. The budget keeps the call id of every count it makes, failed ones
included (``Budget.call_ids``), so the run's record can name each ``tokenize`` call (user
decision P10).

**Splitting** (§6) when a document does not fit: a prose source at blank lines into
consecutive parts that fit, else at line ends; a grid at whole tables, with its text and key
lines where they stand and its computed lines last, together in the last part when they fit
one. Each part carries the header and the tool line ``część k z n, linie a-b`` (an en dash
between the numbers; ``hugin.ingest.prompts``). Line ids stay the source's. A single line or
table that does not fit is refused (``TooLargeError``), never cut; computed lines too many for
one part go on in the parts after it, at line ends.

The plan is found with counts, not guesses: a piece over the budget is cut by an estimate
from its own count (code points per token), and every new piece is counted again with its
final part line, until all fit. A text longer than ``COUNT_GUARD`` code points per token of
the budget is not sent to be counted: it cannot fit, and its count would put megabytes of
token ids into the call log.

**A grid table read in groups of whole lines** (``ingest-split-v2``; option (a) of the live
run of 2026-11-17, built for the owner's decision). The window is not the only limit: a table
can fit the prompt and still ask for an answer longer than ``max_tokens`` (case 1's order
sheet s05). So the plan starts from ``first_pieces``: a grid table whose answer is expected
over ``TABLE_CUT_SHARE`` of ``max_tokens`` is cut between its rendered lines (in G2 one line
per order, in the other conventions one per column) into the fewest groups, balanced by code
points, each expected at or under ``TABLE_PART_SHARE``; the document's blocks are then packed
in order into pieces whose tables are expected at or under that share, text, key and computed
lines going with the piece before them. The expected answer is ``ANSWER_PER_TABLE_TOKEN`` per
token of the table's lines, its tokens estimated from their code points as the fallback count
estimates them (``FALLBACK_CHARS_PER_TOKEN``), never from the tokenizer: the cut depends on the
rendering and ``max_tokens`` only, so it is the same on every run and every model. Every
rendered line of a table prints its column head with each cell (``grid-render-v1``), so a
group needs no head of its own, and its line ids are the source's: every reference resolves
as it would in the whole document. A document without such a table starts from itself and
is planned exactly as before. After a truncation, ``halve(..., tables=True)`` may also cut a
lone table between its lines.

**After a call,** the server's ``prompt_tokens`` is compared with the count: a difference over
``HONESTY_TOKENS`` (100) tokens and over ``HONESTY_SHARE`` (2%) of the count is a context-length
honesty finding, recorded and logged by the caller.

Counts are kept in memory only, keyed by the counted text; nothing here logs or raises with
case text.
"""

import bisect
import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Final, Literal

from pydantic import BaseModel

from hugin.ingest.answer import DocumentFacts
from hugin.ingest.prompts import SYSTEM_PROMPT, DocLine, DocumentText, Piece, task
from hugin.provider import FALLBACK_CHARS_PER_TOKEN, LLMError, ModelProvider, fallback_token_count

DOCUMENT_MAX_TOKENS: Final = 8192
MESSAGE_MARGIN: Final = 64
SCHEMA_WORDS: Final = 64
HONESTY_SHARE: Final = Fraction(2, 100)
HONESTY_TOKENS: Final = 100
# Code points per token above every ratio measured on case 1 (prose 2.58, raw grids 4.12, the
# grid rendering about 1.55): a longer text cannot fit, so it is cut without a count.
COUNT_GUARD: Final = 8

# How the document is cut into parts; a record without it was cut by ``ingest-split-v1``
# (whole tables only).
SPLIT_VERSION: Final = "ingest-split-v2"
# The answer expected per token of a table's lines, the tokens estimated at
# FALLBACK_CHARS_PER_TOKEN. Measured on s05 (live, 2026-11-17): its table, 7 767 code points
# (5 548 tokens estimated, about 4 900 by the live counts), got answers of 7 071 tokens (with
# the six text lines above it, which alone took 342) and over 8 192, cut, three times (once
# alone). Per estimated token 1.2 to over 1.48; 2 leaves room over every sample.
ANSWER_PER_TABLE_TOKEN: Final = 2
# A table is cut only when its expected answer is near the cap: below it the reading that works
# today stays (no table of the time grids of the test cases comes near it). Cut, each group
# is expected at or under half the cap: one more part costs a short call, a truncation up to
# nine minutes and maybe the document.
TABLE_CUT_SHARE: Final = Fraction(3, 4)
TABLE_PART_SHARE: Final = Fraction(1, 2)
# Counts of groups ``table_groups`` tries before it cuts greedily.
MAX_COUNT_TRIES: Final = 64


@dataclass(frozen=True, slots=True)
class Count:
    """A token count, and whether it is an estimate (no tokenizer)."""

    tokens: int
    estimated: bool = False

    def __add__(self, other: "Count") -> "Count":
        return Count(self.tokens + other.tokens, self.estimated or other.estimated)


class TooLargeError(Exception):
    """A single line or table of a document does not fit the budget (§6: ``too_large``). It
    names the source, what does not fit and its source lines, never their text."""

    def __init__(
        self, source_id: str, what: Literal["line", "table"], first: int, last: int
    ) -> None:
        super().__init__(f"{source_id}: a {what} (source lines {first}-{last}) over the budget")
        self.source_id = source_id
        self.what = what
        self.first = first
        self.last = last


def within_honesty(counted: int, used: int) -> bool:
    """The server's prompt tokens agree with the count (§6)."""
    return abs(used - counted) <= max(HONESTY_TOKENS, math.ceil(HONESTY_SHARE * counted))


class Budget:
    """The context budget of one run on one model. Build one per run and use it for every
    document, one document at a time (calls run one at a time, ingest-v1 §9): it keeps its
    counts, and the ids of the count calls in the order they were made."""

    def __init__(self, provider: ModelProvider, *, max_tokens: int = DOCUMENT_MAX_TOKENS) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        self.provider = provider
        self.window = provider.context_window
        self.max_tokens = max_tokens
        self._counts: dict[str, Count] = {}
        self._calls: list[str] = []

    @property
    def call_ids(self) -> tuple[str, ...]:
        """Every count call this budget made (operation ``tokenize``), in order, failed ones
        included. A text is counted once, so a count kept from an earlier document is not
        made, nor listed, again; an estimate makes no call."""
        return tuple(self._calls)

    # --- counting ------------------------------------------------------------------------------

    async def count(self, text: str) -> Count:
        """The tokens of ``text`` in the model's tokenizer, or the estimate; counted once."""
        known = self._counts.get(text)
        if known is not None:
            return known
        try:
            counted = await self.provider.count_tokens(text)
        except LLMError as exc:
            self._calls.extend(exc.call_ids)
            raise
        if counted is None:
            found = Count(fallback_token_count(text), True)
        else:
            self._calls.append(counted.call_id)
            found = Count(counted.tokens)
        self._counts[text] = found
        return found

    async def system(self, schema: type[BaseModel] = DocumentFacts) -> Count:
        """The system message as the provider sends it with ``schema``, but for the adapter's
        own words around the schema (``SCHEMA_WORDS``)."""
        return await self.count(system_text(schema))

    async def fixed(self, *, grid: bool, schema: type[BaseModel] = DocumentFacts) -> Count:
        """The fixed parts of a document call: the system message with the schema, the task."""
        return await self.system(schema) + await self.count(task(grid))

    def room(self, fixed: Count, *, messages: int = 2, max_tokens: int | None = None) -> int:
        """Tokens left for the document block in a call of ``messages`` messages whose fixed
        parts count ``fixed`` and whose answer may take ``max_tokens``."""
        answer = self.max_tokens if max_tokens is None else max_tokens
        return self.window - answer - fixed.tokens - SCHEMA_WORDS - MESSAGE_MARGIN * messages

    # --- the plan ------------------------------------------------------------------------------

    async def plan(self, text: DocumentText, room: int) -> tuple[Piece, ...]:
        """The parts of a document, each counted with its final part line and within
        ``room``; the whole document when it fits and holds no table cut by ``first_pieces``.
        ``TooLargeError`` for a line or a table (or a group of one) that does not fit alone."""
        pieces = first_pieces(text, self.max_tokens)
        # Each round that cuts adds a piece, and no piece is smaller than one line.
        for _ in range(len(text.lines) + 2):
            total = len(pieces)
            out: list[Piece] = []
            for index, piece in enumerate(pieces, start=1):
                found = await self.overflow(text, piece, index, total, room)
                if found is None:
                    out.append(piece)
                    continue
                out += split(text, piece, room, found)
            if len(out) == total:
                return tuple(out)
            pieces = out
        raise AssertionError("the plan does not converge")  # pragma: no cover

    async def overflow(
        self, text: DocumentText, piece: Piece, index: int, total: int, room: int
    ) -> Fraction | None:
        """None when part ``index`` of ``total`` fits ``room``; else the code points per token
        to cut it by (its own, or the fallback's for a text too long to count)."""
        body = text.part(piece, index, total)
        if len(body) > room * COUNT_GUARD:
            return FALLBACK_CHARS_PER_TOKEN
        found = await self.count(body)
        if found.tokens <= room:
            return None
        return Fraction(len(body), max(found.tokens, 1))


def system_text(schema: type[BaseModel]) -> str:
    """The system message with the answer schema, as counted (``SCHEMA_WORDS`` aside)."""
    return f"{SYSTEM_PROMPT}\n\n{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"


# --- Cutting a piece ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Block:
    """Lines that stay together if they can: a paragraph, a run of grid text and key lines,
    the computed lines (each ``splittable`` at line ends), or a table (never)."""

    start: int
    end: int
    splittable: bool


def split(text: DocumentText, piece: Piece, room: int, ratio: Fraction) -> list[Piece]:
    """Cut a piece that does not fit into consecutive pieces that should, at block ends
    first, else at line ends, by the estimate ``ratio`` (code points per token); in two
    halves when the estimate puts it all in one. ``TooLargeError`` for a single line or
    table."""
    frame = len(text.part(Piece(piece.start, piece.start), 99, 99)) + 8
    cap = (room * ratio) - frame  # code points a piece may take
    units: list[Piece] = []
    for block in blocks(text, piece):
        if block.splittable and _chars(text, block.start, block.end) > cap:
            units += [Piece(i, i + 1) for i in range(block.start, block.end)]
        else:
            units.append(Piece(block.start, block.end))
    pieces: list[Piece] = []
    for unit in units:
        if pieces and _chars(text, pieces[-1].start, unit.end) <= cap:
            pieces[-1] = Piece(pieces[-1].start, unit.end)
        else:
            pieces.append(unit)
    if len(pieces) > 1:
        return pieces
    halves = halve(text, piece)
    if halves is None:
        raise _too_large(text, piece)
    return list(halves)


def halve(text: DocumentText, piece: Piece, *, tables: bool = False) -> tuple[Piece, Piece] | None:
    """A piece in two consecutive halves of about equal size: between blocks if it has
    several, else between the lines of its one splittable block, or with ``tables`` of its one
    table (``ingest-split-v2``: after a truncation); None for a single line, or a single table
    without ``tables`` (§6: a truncated part is run again in two halves)."""
    found = blocks(text, piece)
    if len(found) > 1:
        cuts = [block.start for block in found[1:]]
    elif found and (found[0].splittable or (tables and _is_table(text, found[0]))):
        cuts = list(range(found[0].start + 1, found[0].end))
    else:
        return None
    if not cuts:  # a table of one line
        return None
    start, end = found[0].start, found[-1].end
    cut = min(
        cuts,
        key=lambda at: abs(_chars(text, start, at) - _chars(text, at, end)),
    )
    return _trimmed(text, Piece(start, cut)), _trimmed(text, Piece(cut, end))


def blocks(text: DocumentText, piece: Piece) -> list[_Block]:
    """The blocks of a piece, in order; blank lines stand between them and belong to none."""
    lines = text.lines
    out: list[_Block] = []
    at = piece.start
    while at < piece.end:
        line = lines[at]
        if line.kind == "blank":
            at += 1
            continue
        end = at + 1
        while end < piece.end and _together(line, lines[end]):
            end += 1
        out.append(_Block(at, end, line.kind != "table" and end - at > 1))
        at = end
    return out


def _together(first: DocLine, line: DocLine) -> bool:
    """``line`` belongs to the block that ``first`` starts."""
    match first.kind:
        case "table":
            return line.kind == "table" and line.table == first.table
        case "computed":
            return line.kind == "computed"
    return line.kind in ("text", "key")


def _chars(text: DocumentText, start: int, end: int) -> int:
    """Code points of lines ``[start, end)`` as rendered, each with its line break."""
    return sum(len(line.text) + 1 for line in text.lines[start:end])


def _trimmed(text: DocumentText, piece: Piece) -> Piece:
    start, end = piece.start, piece.end
    while start < end and text.lines[start].kind == "blank":
        start += 1
    while end > start and text.lines[end - 1].kind == "blank":
        end -= 1
    return Piece(start, end)


def _too_large(text: DocumentText, piece: Piece) -> TooLargeError:
    rows: Sequence[DocLine] = text.lines_of(piece)
    what: Literal["line", "table"] = "table" if any(r.kind == "table" for r in rows) else "line"
    first, last = text.source_lines(piece)
    return TooLargeError(text.source_id, what, first, last)


# --- A grid table in groups of whole lines (ingest-split-v2) -----------------------------------


def _answer_of(chars: int) -> int:
    """The answer tokens expected for ``chars`` code points of table lines."""
    return math.ceil(chars / FALLBACK_CHARS_PER_TOKEN * ANSWER_PER_TABLE_TOKEN)


def expected_answer(text: DocumentText, piece: Piece) -> int:
    """The answer tokens expected for the table lines of a piece (the module's
    ``ANSWER_PER_TABLE_TOKEN``); its other lines count none."""
    chars = sum(len(line.text) + 1 for line in text.lines_of(piece) if line.kind == "table")
    return _answer_of(chars)


def first_pieces(text: DocumentText, max_tokens: int) -> list[Piece]:
    """The pieces a plan starts from: the whole document, unless it is a grid with a table
    expected over ``TABLE_CUT_SHARE`` of ``max_tokens``. Then each such table is cut into
    groups of whole lines (``table_groups``), and the blocks, those groups in place of their
    tables, are packed in order: a group or a table starts a new piece when the piece before
    holds table lines and would, with it, be expected over ``TABLE_PART_SHARE``; any other
    block joins the piece before it. Deterministic: no count is made."""
    found = blocks(text, text.full)
    cut = [
        block
        for block in found
        if _is_table(text, block)
        and expected_answer(text, Piece(block.start, block.end)) > max_tokens * TABLE_CUT_SHARE
    ]
    if not text.grid or not cut:
        return [text.full]
    target = max_tokens * TABLE_PART_SHARE
    units: list[Piece] = []
    for block in found:
        whole = Piece(block.start, block.end)
        units += table_groups(text, whole, target) if block in cut else [whole]
    pieces: list[Piece] = []
    load = 0
    for unit in units:
        weight = expected_answer(text, unit)
        if pieces and (weight == 0 or load == 0 or load + weight <= target):
            pieces[-1] = Piece(pieces[-1].start, unit.end)
            load += weight
        else:
            pieces.append(unit)
            load = weight
    # One piece is the whole document, leading blank lines and all, not "part 1 of 1".
    return pieces if len(pieces) > 1 else [text.full]


def table_groups(text: DocumentText, table: Piece, target: Fraction) -> list[Piece]:
    """The lines of one table in the fewest consecutive groups, balanced by code points, whose
    expected answers are each at most ``target``; a line expected over it stands alone.

    The search tries at most ``MAX_COUNT_TRIES`` counts, from the least that could do. A table
    that needs more (none of the test cases) is cut greedily, each group as long as ``target``
    allows, so the work stays near-linear in the lines."""
    size = table.end - table.start
    ends = list(itertools.accumulate(len(line.text) + 1 for line in text.lines_of(table)))
    least = max(1, math.ceil(expected_answer(text, table) / target))
    stop = min(least + MAX_COUNT_TRIES, size)
    for count in range(least, stop):
        bounds = [0, *_balanced(ends, count), size]
        if all(
            b - a == 1 or _answer_of(ends[b - 1] - (ends[a - 1] if a else 0)) <= target
            for a, b in itertools.pairwise(bounds)
        ):
            return [Piece(table.start + a, table.start + b) for a, b in itertools.pairwise(bounds)]
    if stop >= size:  # every count tried: one line per group
        return [Piece(at, at + 1) for at in range(table.start, table.end)]
    groups: list[Piece] = []
    first = 0
    while first < size:
        base = ends[first - 1] if first else 0
        last = bisect.bisect_right(
            ends, target, first, key=lambda end: Fraction(_answer_of(end - base))
        )
        last = max(last, first + 1)
        groups.append(Piece(table.start + first, table.start + last))
        first = last
    return groups


def _balanced(ends: Sequence[int], count: int) -> list[int]:
    """``count - 1`` cuts between lines whose running totals of code points are ``ends`` (1 to
    ``len(ends) - 1``, increasing), each at the line end nearest its share of the total, the
    earlier one on a tie; every group keeps at least one line. Needs ``count <= len(ends)``.
    One bisection per cut."""
    cuts: list[int] = []
    for k in range(1, count):
        goal = Fraction(ends[-1] * k, count)
        low = cuts[-1] + 1 if cuts else 1
        high = len(ends) - (count - k)
        above = bisect.bisect_left(ends, goal)  # ends[above] is the first end at or over goal
        nearest = (min(max(at, low), high) for at in (above, above + 1))
        cuts.append(min(nearest, key=lambda at: (abs(ends[at - 1] - goal), at)))
    return cuts


def _is_table(text: DocumentText, block: _Block) -> bool:
    return text.lines[block.start].kind == "table"
