"""``ingest-split-v2``: a grid table read in groups of whole lines (``hugin/ingest/budget.py``:
``first_pieces``, ``table_groups``, ``halve(..., tables=True)``; option (a) of
``.ai/logs/poc/night-2026-11-17/live-phase1-closing.md``, built for the owner's decision and
described in ``build-grid-split.md`` there).

No model is called. The provider is the real adapter (its validate-or-retry, its call log)
on the fake model server of ``tests/test_ingest_budget.py``; its answers are written from the
block each call sends, so a fact cites what its part shows, as a model would. The invariant
tested hardest: a reference made from a part resolves to the very spans, cells and lines it
resolves to in the whole document, and the stored case passes the citation checker.
"""

import itertools
import json
import math
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from hugin.case import ByTool, CaseInput, load_case
from hugin.cite import check_stored
from hugin.core.config import REPO_ROOT
from hugin.grid import GridResult, parse_case, render_grid
from hugin.grid.render import GridRendering, IdTable
from hugin.ingest import budget as budget_module
from hugin.ingest.budget import (
    ANSWER_PER_TABLE_TOKEN,
    DOCUMENT_MAX_TOKENS,
    SPLIT_VERSION,
    TABLE_CUT_SHARE,
    TABLE_PART_SHARE,
    Budget,
    TooLargeError,
    blocks,
    expected_answer,
    first_pieces,
    halve,
    table_groups,
)
from hugin.ingest.document import Document, DocumentOutcome, read_document
from hugin.ingest.prompts import DocLine, DocumentText, Piece
from hugin.ingest.record import Versions, read_record
from hugin.ingest.run import RunResult, ingest
from hugin.provider import FALLBACK_CHARS_PER_TOKEN
from tests.test_ingest_budget import FakeModel, Truncated, check_parts, make_provider, plan_of
from tests.test_ingest_run import MemoryStore

pytestmark = pytest.mark.unit

TOOL = ByTool(component="ingest-v1", run_id="r1", model_id="m1", prompt_version="ingest-prompt-v1")
CASE_DIRS = {
    **{p.name: p for p in sorted((REPO_ROOT / "testdata" / "cases").iterdir())},
    **{p.name: p for p in sorted((Path(__file__).parent / "fixtures" / "cases").iterdir())},
}
# Cut at the default cap: the three order sheets whose table is expected over 3/4 of it.
CUT_AT_THE_CAP = {("case-01", "s05"), ("case-02", "s03"), ("case-06", "s03")}
LINE_ID = re.compile(r"\[([^\[\]\s]+)\]")
# A number standing on its own (not part of a date, a clock time, an id or a placeholder).
NUMBER = re.compile(r"(?<![\w.,:/-])\d+(?:,\d+)?(?![\w.,:/-])")
BIG_WINDOW = 65536


@dataclass(frozen=True)
class Grid:
    case: str
    source_id: str
    result: GridResult
    rendering: GridRendering
    document: Document

    @property
    def text(self) -> DocumentText:
        return self.document.text


@pytest.fixture(scope="module")
def cases() -> dict[str, CaseInput]:
    return {
        name: load_case(path)
        for name, path in CASE_DIRS.items()
        if (path / "manifest.yaml").exists()
    }


@pytest.fixture(scope="module")
def grids(cases) -> dict[tuple[str, str], Grid]:
    out = {}
    for name, case in cases.items():
        sources = {s.source_id: s for s in case.sources}
        for result in parse_case(case):
            source = sources[result.source_id]
            rendering = render_grid(source, result, case.timezone)
            document = Document.grid(source, result, rendering, case.timezone)
            out[name, result.source_id] = Grid(name, result.source_id, result, rendering, document)
    return out


def table_blocks(text: DocumentText) -> list[Piece]:
    return [
        Piece(b.start, b.end)
        for b in blocks(text, text.full)
        if text.lines[b.start].kind == "table"
    ]


def cap_cutting(text: DocumentText) -> int:
    """The largest cap at which the document's largest table is cut."""
    largest = max(expected_answer(text, table) for table in table_blocks(text))
    return math.ceil(largest / TABLE_CUT_SHARE) - 1


def fenced_rows(block: str) -> list[str]:
    rows = block.split("\n")
    return rows[rows.index("<<<") + 1 : rows.index(">>>")]


def nonblank(text: DocumentText, pieces: Sequence[Piece]) -> list[int]:
    return [i for p in pieces for i in range(p.start, p.end) if text.lines[i].kind != "blank"]


def line_id(line: DocLine) -> str:
    found = LINE_ID.match(line.text)
    assert found is not None
    return found.group(1)


async def plan(
    text: DocumentText, *, per_token: int | Fraction = 2, **budget: Any
) -> tuple[Piece, ...]:
    provider = make_provider(FakeModel(per_token=per_token), window=BIG_WINDOW)  # type: ignore[arg-type]
    try:
        found = Budget(provider, **budget)
        return await found.plan(text, found.room(await found.fixed(grid=text.grid)))
    finally:
        await provider.aclose()


# --- Which documents start in parts ---------------------------------------------------------------


def test_only_the_three_large_order_sheets_start_in_parts(cases, grids):
    """At the default cap every prose source and every grid of the test cases starts whole,
    except the three order sheets whose table is expected over three quarters of the cap."""
    for case in cases.values():
        for source in case.sources:
            if source.rendering != "grid_wide_v1":
                text = DocumentText.prose(source)
                assert first_pieces(text, DOCUMENT_MAX_TOKENS) == [text.full]
    cut = set()
    for key, grid in grids.items():
        pieces = first_pieces(grid.text, DOCUMENT_MAX_TOKENS)
        largest = max(expected_answer(grid.text, t) for t in table_blocks(grid.text))
        if pieces == [grid.text.full]:
            assert largest <= DOCUMENT_MAX_TOKENS * TABLE_CUT_SHARE, key
        else:
            assert largest > DOCUMENT_MAX_TOKENS * TABLE_CUT_SHARE, key
            cut.add(key)
    assert cut == CUT_AT_THE_CAP
    # Every time-grid table of the test cases stays a sixth under the trigger (the nearest:
    # case-03 s11, at 0.83 of it).
    trigger = DOCUMENT_MAX_TOKENS * TABLE_CUT_SHARE
    for grid in grids.values():
        if grid.result.convention != "G2":
            for table in table_blocks(grid.text):
                assert expected_answer(grid.text, table) < Fraction(5, 6) * trigger


async def test_a_document_that_starts_whole_is_planned_as_before(cases, grids, monkeypatch):
    """The plan of every other document of the test cases is the plan of the code before
    ingest-split-v2 (which started from the whole document), with the same counts, so the same
    blocks byte for byte, at a room where it fits and at rooms that split it or refuse a line
    or a table."""
    texts = [
        DocumentText.prose(s)
        for case in cases.values()
        for s in case.sources
        if s.rendering != "grid_wide_v1"
    ]
    texts += [g.text for key, g in grids.items() if key not in CUT_AT_THE_CAP]
    assert len(texts) >= 90  # 91 when written: 72 prose sources and 19 grids

    async def both(text: DocumentText, room: int) -> list[Any]:
        found = []
        for start in (first_pieces, lambda text, _max_tokens: [text.full]):
            model = FakeModel()
            provider = make_provider(model)
            with monkeypatch.context() as patch:
                patch.setattr(budget_module, "first_pieces", start)
                try:
                    result: Any = await Budget(provider).plan(text, room)
                except TooLargeError as exc:
                    result = (exc.what, exc.first, exc.last)
            await provider.aclose()
            found.append((result, model.counted))
        return found

    for text in texts:
        whole = FakeModel().tokens(text.whole())
        for room in (whole + 10, whole * 2 // 3, whole // 2):
            new, old = await both(text, room)
            assert new == old, (text.source_id, room)


# --- s05, the order sheet of the live run ---------------------------------------------------------


async def test_s05_is_planned_in_three_parts_whatever_the_tokenizer(grids):
    grid = grids["case-01", "s05"]
    text = grid.text
    expected = first_pieces(text, DOCUMENT_MAX_TOKENS)
    for per_token in (1, 2, 3, Fraction(8, 5)):
        assert await plan(text, per_token=per_token) == tuple(expected)
    assert first_pieces(text, DOCUMENT_MAX_TOKENS) == expected  # deterministic
    assert [(p.start, p.end) for p in expected] == [(0, 14), (14, 21), (21, 37)]
    assert [text.source_lines(p) for p in expected] == [(1, 16), (17, 23), (24, 34)]
    # The table: rows 1-8, 9-15, 16-24; the text lines above it in the first part, the two
    # below it and the computed lines in the last.
    ids = [[line_id(line) for line in text.lines_of(p) if line.kind == "table"] for p in expected]
    assert [(i[0], i[-1], len(i)) for i in ids] == [
        ("s05.t1.r1", "s05.t1.r8", 8),
        ("s05.t1.r9", "s05.t1.r15", 7),
        ("s05.t1.r16", "s05.t1.r24", 9),
    ]
    kinds = [{line.kind for line in text.lines_of(p)} for p in expected]
    assert kinds == [{"text", "key", "table"}, {"table"}, {"table", "text", "blank", "computed"}]
    # The numbers of the log: the table expected at 11 096 tokens, each part at or under 4 096.
    assert expected_answer(text, text.full) == 11096
    assert [expected_answer(text, p) for p in expected] == [3836, 3486, 3775]
    assert all(e <= DOCUMENT_MAX_TOKENS * TABLE_PART_SHARE for e in [3836, 3486, 3775])


async def test_every_line_of_s05_is_in_exactly_one_part_in_order(grids):
    text = grids["case-01", "s05"].text
    pieces = await plan(text)
    assert nonblank(text, pieces) == [
        i for i, line in enumerate(text.lines) if line.kind != "blank"
    ]
    for earlier, later in itertools.pairwise(pieces):
        assert earlier.end <= later.start
    rows = [r for i, p in enumerate(pieces, 1) for r in fenced_rows(text.part(p, i, len(pieces)))]
    assert [r for r in rows if r] == [line.text for line in text.lines if line.text]


def check_heads(grid: Grid, block: str) -> int:
    """Every table line of a part's block prints, on that line, the head of each of its cells:
    the slot's label (a G2 column name or day head, a time grid's row label) and the words the
    value check reads with the cell (the column's time, a G2 planned hour, an entry delay).
    Returns the cells checked."""
    table = grid.rendering.table
    checked = 0
    for row in fenced_rows(block):
        found = LINE_ID.match(row)
        if found is None or table.lines[found.group(1)].kind not in ("order", "column"):
            continue
        line = table.lines[found.group(1)]
        for label, slot in line.slots.items():
            assert f" {label}" in row, (found.group(1), label)
            for oid in slot.entries.values():
                for word in table.context_words(oid):
                    assert word in row, (found.group(1), oid)
                checked += 1
    return checked


async def test_every_part_of_s05_carries_the_head_of_every_cell(grids):
    grid = grids["case-01", "s05"]
    pieces = await plan(grid.text)
    blocks_ = [grid.text.part(p, i, len(pieces)) for i, p in enumerate(pieces, 1)]
    assert sum(check_heads(grid, b) for b in blocks_) == len(grid.result.observations) == 224
    for index, block in enumerate(blocks_, 1):
        assert block.split("\n")[0] == grid.text.header
        assert block.split("\n")[1].startswith(f"część {index} z 3, linie ")


async def test_each_part_of_s05_fits_the_room_and_its_answer_the_share(grids):
    text = grids["case-01", "s05"].text
    model = FakeModel()
    provider = make_provider(model)
    found = Budget(provider)
    room = found.room(await found.fixed(grid=True))
    pieces = await found.plan(text, room)
    await provider.aclose()
    for index, piece in enumerate(pieces, 1):
        assert model.tokens(text.part(piece, index, len(pieces))) <= room
        assert expected_answer(text, piece) <= DOCUMENT_MAX_TOKENS * TABLE_PART_SHARE


# --- Every convention -----------------------------------------------------------------------------


async def test_tables_of_every_convention_are_cut_between_whole_lines(grids):
    """Each grid at a cap just under its largest table's trigger: the table is cut into the
    fewest groups the share allows, balanced within one line, every line once, every head
    with its cells, and the plan equals ``first_pieces``."""
    conventions = set()
    for key, grid in grids.items():
        text = grid.text
        cap = cap_cutting(text)
        target = cap * TABLE_PART_SHARE
        largest = max(table_blocks(text), key=lambda t: expected_answer(text, t))
        if largest.end - largest.start < 2:
            continue
        groups = table_groups(text, largest, target)
        assert len(groups) >= 2, key
        assert len(groups) >= math.ceil(expected_answer(text, largest) / target)
        assert groups[0].start == largest.start
        assert groups[-1].end == largest.end
        assert all(a.end == b.start for a, b in itertools.pairwise(groups))
        sizes = [sum(len(line.text) + 1 for line in text.lines_of(g)) for g in groups]
        widest = max(len(line.text) + 1 for line in text.lines_of(largest))
        assert max(sizes) - min(sizes) <= 2 * widest, key
        for group in groups:
            assert group.end - group.start == 1 or expected_answer(text, group) <= target
        pieces = await plan(text, max_tokens=cap)
        assert list(pieces) == first_pieces(text, cap), key
        assert len(pieces) >= 2
        assert nonblank(text, pieces) == [
            i for i, line in enumerate(text.lines) if line.kind != "blank"
        ]
        checked = sum(
            check_heads(grid, text.part(p, i, len(pieces))) for i, p in enumerate(pieces, 1)
        )
        assert checked == len(grid.result.observations), key
        conventions.add(grid.result.convention)
    assert conventions == {"G1", "G1-OAiIT", "G2", "G3", "G4"}


async def test_two_tables_are_not_packed_into_one_part_over_the_share(grids):
    """s06, s15 and case 2's s04 have two tables each: once one is cut, a part over the share
    holds lines of one table only (an uncut table under the trigger, or a line)."""
    for key in (("case-01", "s06"), ("case-01", "s15"), ("case-02", "s04")):
        text = grids[key].text
        cap = cap_cutting(text)
        pieces = first_pieces(text, cap)
        assert len(pieces) >= 2
        for piece in pieces:
            tables = {line.table for line in text.lines_of(piece) if line.kind == "table"}
            assert len(tables) <= 1 or expected_answer(text, piece) <= cap * TABLE_PART_SHARE, key


def synthetic(*sizes: int) -> DocumentText:
    """A grid of one text line and one table whose lines have the given sizes (code points
    with the line break)."""
    rows = [DocLine("[x.L1] Karta", "text", 1, 1)]
    for n, size in enumerate(sizes, 1):
        line = (f"[x.t1.r{n}] " + "x" * size)[: size - 1]
        rows.append(DocLine(line, "table", 2 + n, 2 + n, 1))
    return DocumentText(
        "x", "grid-render-v1", "ŹRÓDŁO x | d | record | grid-render-v1", (), tuple(rows)
    )


def answer_of(chars: int) -> int:
    return math.ceil(chars / FALLBACK_CHARS_PER_TOKEN * ANSWER_PER_TABLE_TOKEN)


def test_groups_are_the_fewest_balanced_ones_and_a_heavy_line_stands_alone():
    text = synthetic(*[100] * 12)
    table = Piece(1, 13)
    # Twelve equal lines expected at 1715: in three groups of four at a target of 600.
    assert expected_answer(text, table) == answer_of(1200) == 1715
    assert table_groups(text, table, Fraction(600)) == [Piece(1, 5), Piece(5, 9), Piece(9, 13)]
    # One line expected over the target stands alone; the others group around it.
    heavy = synthetic(100, 100, 100, 900, 100, 100, 100)
    groups = table_groups(heavy, Piece(1, 8), Fraction(600))
    assert Piece(4, 5) in groups
    assert all(g.end - g.start == 1 or expected_answer(heavy, g) <= 600 for g in groups)
    # A tie between two line ends takes the earlier one, every time.
    tie = synthetic(10, 20, 10)
    for _ in range(3):
        assert table_groups(tie, Piece(1, 4), Fraction(answer_of(30))) == [Piece(1, 2), Piece(2, 4)]
    # Lines that each are over the target: one group per line.
    assert table_groups(synthetic(400, 400), Piece(1, 3), Fraction(10)) == [
        Piece(1, 2),
        Piece(2, 3),
    ]
    # A table under the target is one group.
    assert table_groups(text, table, Fraction(10_000)) == [table]


def test_blocks_are_packed_in_order_by_the_answer_of_their_tables():
    """At a cap of 1 400 (trigger 1 050, share 700): table 1, six lines of 200 code points
    (1 715 expected), is cut in three groups of two (572 each); table 2, three such lines
    (858, under the trigger), stays whole and stands alone; text and computed lines go with
    the piece before them, the first text line with the first group."""

    def table(number: int, rows: int, first: int) -> list[DocLine]:
        return [
            DocLine((f"[x.t{number}.r{n}] " + "x" * 200)[:199], "table", first, first, number)
            for n in range(1, rows + 1)
        ]

    rows = (
        DocLine("[x.L1] Karta", "text", 1, 1),
        *table(1, 6, 3),
        DocLine("[x.L10] Uwagi", "text", 10, 10),
        *table(2, 3, 12),
        DocLine("", "blank"),
        DocLine("[x.li.temp] odstęp", "computed", 3, 12),
    )
    text = DocumentText("x", "grid-render-v1", "ŹRÓDŁO x | d | record | grid-render-v1", (), rows)
    assert [expected_answer(text, Piece(1, 7)), expected_answer(text, Piece(8, 11))] == [1715, 858]
    pieces = first_pieces(text, 1400)
    assert pieces == [Piece(0, 3), Piece(3, 5), Piece(5, 8), Piece(8, 13)]
    assert [expected_answer(text, p) for p in pieces] == [572, 572, 572, 858]


def test_a_prose_document_never_starts_in_parts():
    rows = tuple(DocLine(f"[p.L{n}] " + "y" * 4000, "text", n, n) for n in range(1, 6))
    text = DocumentText("p", "text-lines-v1", "ŹRÓDŁO p | d | record | text-lines-v1", (), rows)
    assert expected_answer(text, text.full) == 0
    assert first_pieces(text, 16) == [text.full]


# --- Halving after a truncation ------------------------------------------------------------------


def test_a_lone_table_is_halved_between_its_lines_only_after_a_truncation(grids):
    text = grids["case-01", "s05"].text
    table = table_blocks(text)[0]
    assert halve(text, table) is None  # the window's split never cuts a table (§6)
    halves = halve(text, table, tables=True)
    assert halves is not None
    left, right = halves
    assert (left.start, right.end, left.end) == (table.start, table.end, right.start)
    sizes = [sum(len(line.text) + 1 for line in text.lines_of(p)) for p in (left, right)]
    assert abs(sizes[0] - sizes[1]) <= max(len(line.text) + 1 for line in text.lines_of(table))
    one = Piece(table.start, table.start + 1)
    assert halve(text, one, tables=True) is None
    # A piece of several blocks halves between blocks, the same with or without tables.
    assert halve(text, text.full, tables=True) == halve(text, text.full)


async def test_a_truncated_table_group_is_read_again_in_two_halves(grids):
    grid = grids["case-01", "s05"]
    empty = {"facts": []}
    model = FakeModel(empty, Truncated(), empty, empty, empty)
    provider = make_provider(model)
    outcome = await read_document(grid.document, Budget(provider))
    await provider.aclose()
    assert outcome.ok, outcome.failure
    assert outcome.truncations == 1
    assert [(p.index, p.total, p.halvings) for p in outcome.parts] == [
        (1, 3, 0),
        (2, 4, 1),
        (3, 4, 1),
        (4, 4, 0),
    ]
    assert [(p.first_line, p.last_line) for p in outcome.parts] == [
        (1, 16),
        (17, 20),
        (21, 23),
        (24, 34),
    ]


# --- Citations from parts resolve as in the whole document ----------------------------------------


def a_number(table: IdTable, oids: Iterator[str]) -> str | None:
    for oid in oids:
        found = NUMBER.search(table.printed.get(oid, ""))
        if found:
            return found.group()
    return None


def facts_of_block(table: IdTable, block: str, *, quotes: bool) -> list[dict[str, Any]]:
    """What a model that cites everything it reads writes for a block: one fact per line of
    the block, a table line by every cell (``quotes``: a time grid's cells by located quotes
    where a value stands once in its line), the other lines whole; a statement with a number
    of a cited cell, when one stands on its own, for the value check."""
    facts = []
    for row in fenced_rows(block):
        found = LINE_ID.match(row)
        if found is None:
            continue
        line_id = found.group(1)
        line = table.lines[line_id]
        refs: list[dict[str, Any]]
        cited: list[str] = []
        if line.kind == "column" and quotes:
            refs = []
            for segment in line.segments:
                value = line.printed[segment.start : segment.end].strip()
                if segment.observation_id and value and line.printed.count(value) == 1:
                    refs.append({"line": line_id, "quote": value})
                    cited.append(segment.observation_id)
            if not refs:
                continue
        elif line.kind in ("column", "order"):
            refs = []
            for label, slot in line.slots.items():
                for n, oid in slot.entries.items():
                    refs.append(
                        {"line": line_id, "label": label, "entry": n if slot.several else None}
                    )
                    cited.append(oid)
        elif line.kind == "text" and not line.spans:
            continue  # a line longer than a quote is cited by a quote only
        else:
            refs = [{"line": line_id}]
        number = a_number(table, iter(cited))
        statement = f"Wpis w karcie, liczba {number}." if number else f"Wpis w karcie: {line.kind}."
        facts.append({"kind": "other", "statement": statement, "evidence": refs[:40]})
    return facts


def citing_model(
    tables: dict[str, IdTable], *, quotes: bool = False, verbose: bool = False
) -> Callable[[dict[str, Any]], Any]:
    """The fake model's answer to any request: a document call cites everything its block
    shows (``facts_of_block``) of the sources in ``tables`` and nothing of others; a correction
    or merge call changes nothing. ``verbose``: it writes, as the live model did on s05, two
    facts of about 200 tokens per order line it reads, and is cut at ``max_tokens``."""

    def answer(body: dict[str, Any]) -> Any:
        schema = body["response_format"]["json_schema"]["name"]
        if schema == "SameEventGroups":
            return {"groups": []}
        if schema == "CorrectedFacts":
            return {"facts": []}
        block = body["messages"][1]["content"]
        source_id = block.split(" ", 2)[1]
        table = tables.get(source_id)
        if table is None:
            return {"facts": []}
        if verbose:
            orders = sum(
                1
                for row in fenced_rows(block)
                if (m := LINE_ID.match(row)) and table.lines[m.group(1)].kind == "order"
            )
            if orders * 2 * 200 > body["max_tokens"]:
                return Truncated()
        return {"facts": facts_of_block(table, block, quotes=quotes)}

    return answer


async def read_whole_and_in_parts(
    grid: Grid, cap: int, *, quotes: bool = False
) -> tuple[DocumentOutcome, DocumentOutcome]:
    """The document read whole (a cap at which nothing is cut) and in parts (``cap``)."""
    outcomes = []
    for max_tokens in (4 * DOCUMENT_MAX_TOKENS, cap):
        model = FakeModel(
            *[citing_model({grid.source_id: grid.rendering.table}, quotes=quotes)] * 40
        )
        provider = make_provider(model, window=4 * BIG_WINDOW)
        outcomes.append(await read_document(grid.document, Budget(provider, max_tokens=max_tokens)))
        await provider.aclose()
    return outcomes[0], outcomes[1]


def same_citations(whole: DocumentOutcome, parts: DocumentOutcome) -> None:
    assert whole.ok
    assert parts.ok
    assert len(whole.parts) == 1 < len(parts.parts)
    assert parts.facts(TOOL) == whole.facts(TOOL)
    assert [r.provenance for _, r in parts.kept] == [r.provenance for _, r in whole.kept]
    assert [r.values for _, r in parts.kept] == [r.values for _, r in whole.kept]
    assert parts.tally() == whole.tally()


async def test_s05_cell_references_from_parts_resolve_as_in_the_whole_document(grids):
    grid = grids["case-01", "s05"]
    whole, parts = await read_whole_and_in_parts(grid, DOCUMENT_MAX_TOKENS)
    same_citations(whole, parts)
    assert len(parts.parts) == 3
    tally = parts.tally()
    # Five text lines and the period above the table, 24 orders, two text lines, 4 computed.
    assert tally.facts == tally.kept == 36
    cited = {oid for _, r in parts.kept for p in r.provenance for oid in p.observation_ids}
    assert cited == {o.observation_id for o in grid.result.observations}
    assert tally.values_checked > 0
    assert tally.facts_dropped == {}


@pytest.mark.parametrize("quotes", [False, True])
async def test_references_of_every_convention_from_parts_resolve_as_in_the_whole(grids, quotes):
    """By label (every cell) and, for the time grids, by located quotes (IN11 (a))."""
    located = 0
    for key, grid in grids.items():
        cap = cap_cutting(grid.text)
        if len(first_pieces(grid.text, cap)) < 2:
            continue
        whole, parts = await read_whole_and_in_parts(grid, cap, quotes=quotes)
        same_citations(whole, parts)
        located += parts.tally().quotes_located
        assert parts.tally().facts_dropped == {}, key
    assert (located > 300) if quotes else (located == 0)


# --- Case 1 through ingest ------------------------------------------------------------------------


async def run_case_1(
    tmp_path: Path, grids: dict[tuple[str, str], Grid], cases: dict[str, CaseInput]
) -> tuple[RunResult, MemoryStore]:
    s05 = grids["case-01", "s05"]
    model = FakeModel(*[citing_model({"s05": s05.rendering.table}, verbose=True)] * 80)
    store = MemoryStore()
    provider = make_provider(model)
    result = await ingest(cases["case-01"], provider, store, runs_dir=tmp_path / "ingest")
    await provider.aclose()
    return result, store


async def test_case_1_goes_through_ingest_on_a_model_that_cannot_answer_s05_at_once(
    tmp_path, grids, cases
):
    """The fake writes for s05 at the live model's rate (two facts of 200 tokens per order
    line: 9 600 tokens for the whole table, over the cap). The run reads s05 in three parts
    without a truncation, stores the case, and the citation checker passes it at 100%, on the
    run's own check and again on the stored model."""
    result, store = await run_case_1(tmp_path, grids, cases)
    assert result.stored, result.detail
    record = read_record(result.path)
    assert record.versions.split == SPLIT_VERSION == "ingest-split-v2"
    s05 = next(s for s in record.sources if s.source_id == "s05")
    assert s05.status == "read"
    assert s05.truncations == 0
    assert [(p.index, p.total, p.first_line, p.last_line) for p in s05.parts] == [
        (1, 3, 1, 16),
        (2, 3, 17, 23),
        (3, 3, 24, 34),
    ]
    assert all(p.call.max_tokens == DOCUMENT_MAX_TOKENS for p in s05.parts)
    assert s05.facts_kept == s05.facts > 24
    assert sum(s.status == "read" for s in record.sources) == 26
    assert record.citations is not None
    assert record.citations.passed
    stored = store.read("case-01")
    again = check_stored(cases["case-01"], stored, record)
    assert again.passed, again.line()
    s05_facts = [f for f in stored.facts if f.fact_id.startswith("f.s05.")]
    cited = {c.char_start for f in s05_facts for c in f.citations}
    cells = {o.cell.char_start for o in grids["case-01", "s05"].result.observations}
    assert cells <= cited


async def test_without_the_cut_case_1_fails_at_s05_as_the_live_run_did(
    tmp_path, grids, cases, monkeypatch
):
    """The same fake with the table never cut (ingest-split-v1's start): s05 is halved twice
    and its table, alone in part 2, is cut at the cap, so the run stops there and stores
    nothing, as on 2026-11-17."""
    monkeypatch.setattr(budget_module, "TABLE_CUT_SHARE", Fraction(1000))
    result, store = await run_case_1(tmp_path, grids, cases)
    assert not result.stored
    record = read_record(result.path)
    assert record.failures == ("document_failed",)
    s05 = next(s for s in record.sources if s.source_id == "s05")
    assert s05.failure is not None
    assert (s05.failure.code, s05.failure.stage, s05.failure.part) == ("truncated", "document", 2)
    assert s05.truncations == 3
    assert store.cases == {}


def test_old_records_read_the_first_split_version():
    current = Versions.current()
    assert current.split == SPLIT_VERSION
    old = json.loads(current.model_dump_json())
    del old["split"]
    assert Versions.model_validate(old).split == "ingest-split-v1"


# --- A large table, a one-line table, a table over the window -----------------------------------


def check_groups(text: DocumentText, table: Piece, target: Fraction, groups: list[Piece]) -> None:
    """Consecutive groups that cover the table, each of one line or expected within target."""
    assert groups[0].start == table.start
    assert groups[-1].end == table.end
    assert all(a.end == b.start for a, b in itertools.pairwise(groups))
    assert all(g.end > g.start for g in groups)
    assert all(g.end - g.start == 1 or expected_answer(text, g) <= target for g in groups)


@pytest.mark.parametrize("heavy_every", [0, 10])
def test_the_search_for_groups_of_a_large_table_is_bounded(heavy_every, monkeypatch):
    """Tester finding D1: the search for the count of groups was superlinear (20 000 short
    lines took 40 s). It now makes at most ``MAX_COUNT_TRIES`` balanced cuts, each by bisection,
    and then cuts greedily. Counted, not timed: the calls of ``_balanced`` and the evaluations
    of an expected answer stay within a bound linear in the lines, and the groups are right."""
    rows = 20_000 if not heavy_every else 1_600
    sizes = [3000 if heavy_every and n % heavy_every == 9 else 21 for n in range(rows)]
    text = synthetic(*sizes)
    table = Piece(1, rows + 1)
    target = Fraction(DOCUMENT_MAX_TOKENS * TABLE_PART_SHARE)
    balanced_calls = 0
    answers = 0
    balanced, answer_of_chars = budget_module._balanced, budget_module._answer_of

    def counting_balanced(ends: Sequence[int], count: int) -> list[int]:
        nonlocal balanced_calls
        balanced_calls += 1
        return balanced(ends, count)

    def counting_answer(chars: int) -> int:
        nonlocal answers
        answers += 1
        return answer_of_chars(chars)

    monkeypatch.setattr(budget_module, "_balanced", counting_balanced)
    monkeypatch.setattr(budget_module, "_answer_of", counting_answer)
    groups = table_groups(text, table, target)
    assert balanced_calls <= budget_module.MAX_COUNT_TRIES
    assert answers <= (budget_module.MAX_COUNT_TRIES + 2) * rows
    check_groups(text, table, target, groups)
    if heavy_every:
        heavy = [Piece(1 + n, 2 + n) for n in range(rows) if sizes[n] == 3000]
        assert all(h in groups for h in heavy[:5])  # a heavy line stands alone


def test_a_document_of_one_table_line_over_the_trigger_stays_whole():
    """Tester finding D2: with a blank line before the one table line, the single piece packed
    from the blocks was lines 2-2, a "part 1 of 1". One piece is the whole document."""
    rows = (
        DocLine("", "blank"),
        DocLine("[x.t1.r1] " + "x" * 60_000, "table", 3, 3, 1),
    )
    text = DocumentText("x", "grid-render-v1", "ŹRÓDŁO x | d | record | grid-render-v1", (), rows)
    assert expected_answer(text, Piece(1, 2)) > DOCUMENT_MAX_TOKENS * TABLE_CUT_SHARE
    assert first_pieces(text, DOCUMENT_MAX_TOKENS) == [text.full]


async def test_a_table_over_the_trigger_and_the_window_is_cut_in_groups_before_it_is_refused(
    grids,
):
    """What happens to a table that is over the trigger AND the window (ingest-split-v2): it is
    cut into groups of whole lines first, so it is reported ``too_large`` only when a group of
    one line does not fit. (1) s05 at the default cap in a room under the whole table but over
    its largest line: planned in parts that fit, no ``TooLargeError``. (2) A room under its
    largest line: ``TooLargeError`` for a table, naming source lines of that line alone."""
    text = grids["case-01", "s05"].text
    model = FakeModel()
    rows = [i for i, line in enumerate(text.lines) if line.kind == "table"]
    whole = model.tokens("x" * sum(len(text.lines[i].text) + 1 for i in rows))
    widest = max(model.tokens(text.lines[i].text + "\n") for i in rows)
    room = whole * 2 // 3
    assert widest + 80 < room < whole
    plan = await plan_of(text, model, room)
    assert len(plan) >= 2
    check_parts(text, plan, model, room)
    with pytest.raises(TooLargeError) as raised:
        await plan_of(text, FakeModel(), room=widest // 2)
    assert raised.value.what == "table"
    assert raised.value.source_id == "s05"
