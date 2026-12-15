"""Package 1.5, step C1: span checks 1 to 5 of the citation checker, ``check_spans`` and the
report (citation-checker-v1 §4, §6, §9).

The key of case 1 passes at 100%; one planted error per code is reported with that code and
nothing else; the comparison is exact (no folding of whitespace, case, quotation marks,
dashes, diacritics or Unicode form, offsets in code points on the ``\\n`` text); a run on the
marker-substituted case passes on its own offsets; and the report holds no text of the case.

This test reads ``key/key.yaml``: V14 binds the loader, not the tests.
"""

import re
import unicodedata
from collections.abc import Callable
from itertools import pairwise

import pytest
import yaml

from hugin.case import CaseInput, SourceStamp, TextSpan, load_case, source_stamps
from hugin.case.canary import fresh_markers, substitute_markers
from hugin.case.text import MARKER_PREFIX
from hugin.cite import (
    SPAN_CODES,
    CitationReport,
    InputResult,
    OwnedSpan,
    SpanFailure,
    check_spans,
    grid_shape,
)
from hugin.core.config import REPO_ROOT
from hugin.grid import GRID_RENDERING, GridResult, parse_case
from hugin.grid.cells import find_tables, split_cells, split_lines

pytestmark = pytest.mark.unit

CASE = REPO_ROOT / "testdata" / "cases" / "case-01"
# The parts of the key whose items cite the sources.
CITING = ("facts", "deviations", "defects", "time_disagreements", "traps")
PROSE = "s04"  # a printout of the case's course notes
G1 = "s06"  # the observation chart: two specs, a period, text lines
G2 = "s05"  # the order sheet: day cells with several entries
OWNER = "planted"


@pytest.fixture(scope="module")
def case() -> CaseInput:
    return load_case(CASE)


@pytest.fixture(scope="module")
def key() -> dict:
    return yaml.safe_load((CASE / "key" / "key.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def key_spans(key) -> list[OwnedSpan]:
    return [
        OwnedSpan(owner=item["id"], index=n, span=TextSpan.model_validate(c), role="key_citation")
        for part in CITING
        for item in key[part]
        for n, c in enumerate(item["citations"], 1)
    ]


@pytest.fixture(scope="module")
def parsed(case) -> dict[str, GridResult]:
    return {result.source_id: result for result in parse_case(case)}


def at(case: CaseInput, source_id: str, start: int, end: int, **extra) -> TextSpan:
    """A valid span of the case's text."""
    quote = case.content_of(source_id)[start:end]
    return TextSpan(source_id=source_id, char_start=start, char_end=end, quote=quote, **extra)


def owned(span: TextSpan, role="citation", owner=OWNER, index=1) -> OwnedSpan:
    return OwnedSpan(owner=owner, index=index, span=span, role=role)


def found(case: CaseInput, source_id: str, pattern: str) -> TextSpan:
    """The span of the first match of ``pattern`` in a source."""
    match = re.search(pattern, case.content_of(source_id))
    assert match is not None, pattern
    return at(case, source_id, match.start(), match.end())


def failures(case: CaseInput, *spans: OwnedSpan, **options) -> list[tuple[str, int, str, str]]:
    result = check_spans(case, spans, **options)
    assert result.spans == len(spans)
    return [(f.owner, f.index, f.source_id, f.code) for f in result.failures]


def codes(case: CaseInput, *spans: OwnedSpan, **options) -> list[str]:
    return [code for *_, code in failures(case, *spans, **options)]


def table_cells(case: CaseInput, source_id: str) -> list[list[list]]:
    """The cells of each table of a grid source, by row, as the grammar cuts them."""
    return [
        [split_cells(row) for row in (table.header, *table.rows)]
        for table in find_tables(split_lines(case.content_of(source_id)))
    ]


# --- Case 1's key -------------------------------------------------------------------------------


def test_case_01_key_passes_at_100_percent(case, key, key_spans):
    result = check_spans(case, key_spans)
    assert result.failures == ()
    assert result.passed
    assert result.spans == sum(len(item["citations"]) for p in CITING for item in key[p])
    assert result.percent() == "100.0%"


def test_case_01_key_cites_inside_a_cell_only_where_the_key_may(case, key_spans):
    """As an ingest citation, exactly the key's five ``sub`` citations would fail check 5
    (citation-checker-v1 §5: in ``uwagi`` and ``Zlecono`` cells)."""
    as_ingest = [o.model_copy(update={"role": "citation"}) for o in key_spans]
    failed = failures(case, *as_ingest)
    assert {code for *_, code in failed} == {"grid_not_a_cell"}
    assert len(failed) == 5
    assert {source for _, _, source, _ in failed} <= {"s05", "s17"}


# --- One planted error per code, and nothing else ---------------------------------------------


def _replace(spans: list[OwnedSpan], at_index: int, span: TextSpan, role=None) -> list[OwnedSpan]:
    changed = list(spans)
    old = changed[at_index]
    changed[at_index] = old.model_copy(update={"span": span, "role": role or old.role})
    return changed


def _target(case: CaseInput, spans: list[OwnedSpan], source_id: str, used=frozenset()) -> int:
    """The first span of ``source_id`` not in ``used`` with a quote of two code points or
    more; on a grid source, one that is a whole table cell."""
    source = next(s for s in case.sources if s.source_id == source_id)
    cells = (
        set(grid_shape(source, case.timezone).cells) if source.rendering == GRID_RENDERING else None
    )
    return next(
        n
        for n, o in enumerate(spans)
        if o.span.source_id == source_id
        and len(o.span.quote) > 1
        and n not in used
        and (cells is None or (o.span.char_start, o.span.char_end) in cells)
    )


def _shifted(c: CaseInput, s: TextSpan) -> TextSpan:
    return at(c, s.source_id, s.char_start + 1, s.char_end + 1).model_copy(
        update={"quote": s.quote}
    )


def _one_char_changed(c: CaseInput, s: TextSpan) -> TextSpan:
    first = "x" if s.quote[0] != "x" else "y"
    return s.model_copy(update={"quote": first + s.quote[1:]})


def _one_longer(c: CaseInput, s: TextSpan) -> TextSpan:
    # TextSpan refuses it (V8); a stored case edited by hand could still hold it.
    return TextSpan.model_construct(**(s.model_dump() | {"char_end": s.char_end + 1}))


def _past_the_end(c: CaseInput, s: TextSpan) -> TextSpan:
    end = len(c.content_of(s.source_id)) + len(s.quote)
    return s.model_copy(update={"char_start": end - len(s.quote), "char_end": end})


def _wrong_source(c: CaseInput, s: TextSpan) -> TextSpan:
    other = next(x.source_id for x in c.sources if x.source_id != s.source_id)
    return s.model_copy(update={"source_id": other})


def _unknown_source(c: CaseInput, s: TextSpan) -> TextSpan:
    return s.model_copy(update={"source_id": "s99"})


def _stale_hash(c: CaseInput, s: TextSpan) -> TextSpan:
    return s.model_copy(update={"content_sha256": "0" * 64})


def _wrong_prefix(c: CaseInput, s: TextSpan) -> TextSpan:
    before = c.content_of(s.source_id)[s.char_start - 3 : s.char_start]
    return s.model_copy(update={"prefix": "#" + before[1:]})


def _wrong_suffix(c: CaseInput, s: TextSpan) -> TextSpan:
    after = c.content_of(s.source_id)[s.char_end : s.char_end + 3]
    return s.model_copy(update={"suffix": after[:-1] + "#"})


def _inside_a_cell(c: CaseInput, s: TextSpan) -> TextSpan:
    return at(c, s.source_id, s.char_start, s.char_end - 1)


PLANTED: dict[str, tuple[Callable[[CaseInput, TextSpan], TextSpan], str, str, str | None]] = {
    # name: (change, source of the span changed, expected code, role it is checked in)
    "offsets shifted by one": (_shifted, PROSE, "not_at_offsets", None),
    "one character changed": (_one_char_changed, PROSE, "not_at_offsets", None),
    "a span one longer than its quote": (_one_longer, PROSE, "not_at_offsets", None),
    "offsets past the end of the text": (_past_the_end, PROSE, "not_at_offsets", None),
    "the wrong source": (_wrong_source, PROSE, "not_at_offsets", None),
    "a source the case does not have": (_unknown_source, PROSE, "unknown_source", None),
    "a stale hash on the span": (_stale_hash, PROSE, "stale_source", None),
    "a prefix that is not the text before": (_wrong_prefix, PROSE, "context_mismatch", None),
    "a suffix that is not the text after": (_wrong_suffix, PROSE, "context_mismatch", None),
    "an ingest citation inside a grid cell": (_inside_a_cell, G1, "grid_not_a_cell", "citation"),
}


@pytest.mark.parametrize("planted", PLANTED)
def test_a_planted_error_is_reported_with_its_code_and_nothing_else(case, key_spans, planted):
    change, source_id, code, role = PLANTED[planted]
    n = _target(case, key_spans, source_id)
    original = key_spans[n]
    spans = _replace(key_spans, n, change(case, original.span), role)
    result = check_spans(case, spans)
    assert result.failures == (
        SpanFailure(
            owner=original.owner,
            index=original.index,
            source_id=spans[n].span.source_id,
            code=code,
        ),
    )


def test_every_span_code_has_a_planted_error():
    assert {code for _, _, code, _ in PLANTED.values()} == set(SPAN_CODES)


# --- Check 2: the stamps of a case model --------------------------------------------------------


def _stamps(case: CaseInput, source_id: str, **change) -> tuple[SourceStamp, ...]:
    return tuple(
        s.model_copy(update=change) if s.source_id == source_id else s for s in source_stamps(case)
    )


@pytest.mark.parametrize(
    "stamps",
    [
        pytest.param(lambda c: _stamps(c, PROSE, content_sha256="0" * 64), id="another hash"),
        pytest.param(lambda c: _stamps(c, PROSE, text_normalisation="nfc-lf-v0"), id="another tag"),
        pytest.param(
            lambda c: tuple(s for s in source_stamps(c) if s.source_id != PROSE), id="no stamp"
        ),
    ],
)
def test_a_stale_stamp_fails_every_span_of_its_source_only(case, key_spans, stamps):
    result = check_spans(case, key_spans, stamps=stamps(case))
    on_prose = [o for o in key_spans if o.span.source_id == PROSE]
    assert on_prose
    assert {(f.owner, f.index) for f in result.failures} == {(o.owner, o.index) for o in on_prose}
    assert {(f.source_id, f.code) for f in result.failures} == {(PROSE, "stale_source")}


def test_current_stamps_pass(case, key_spans):
    assert check_spans(case, key_spans, stamps=source_stamps(case)).passed


# --- The order of the checks: the first code that applies -------------------------------------


def test_the_first_failing_check_names_the_code(case):
    good = found(case, PROSE, r"\w{4,} \w{4,}")
    inside = at(case, G1, *_a_data_cell(case))
    inside = at(case, G1, inside.char_start, inside.char_end - 1)
    moved = _shifted(case, good)
    assert codes(case, owned(moved.model_copy(update={"source_id": "s99"}))) == ["unknown_source"]
    assert codes(case, owned(moved.model_copy(update={"content_sha256": "0" * 64}))) == [
        "stale_source"
    ]
    assert codes(case, owned(moved.model_copy(update={"prefix": "#"}))) == ["not_at_offsets"]
    assert codes(case, owned(inside.model_copy(update={"prefix": "#"}))) == ["context_mismatch"]
    assert codes(case, owned(inside)) == ["grid_not_a_cell"]
    assert codes(case, owned(good)) == []


def test_two_spans_with_one_owner_and_index_are_refused(case):
    span = owned(found(case, PROSE, r"\w+"))
    with pytest.raises(ValueError, match="owner and index"):
        check_spans(case, [span, span])


# --- Checks 3 and 4: exact, on the loader's text --------------------------------------------------


def _swap_case(quote: str) -> str:
    return quote[0].swapcase() + quote[1:]


EXACT: dict[str, tuple[str, str, Callable[[str], str]]] = {
    # name: (source, pattern of a quote, the quote as a looser match would accept it)
    "a whitespace run": (PROSE, r"\w{3,} \w{3,}", lambda q: q.replace(" ", "  ", 1)),
    "a space at the end": (PROSE, r"\w{3,}(?=,)", lambda q: q + " "),
    "letter case": (PROSE, r"[A-ZĄĆĘŁŃÓŚŹŻ]\w{3,}", _swap_case),
    "quotation marks": ("s24", r"„[^”\n]+”", lambda q: q.replace("„", '"').replace("”", '"')),
    "an em dash for a hyphen": (PROSE, r"\w+ — \w+", lambda q: q.replace("—", "-")),
    "an em dash for an en dash": (PROSE, r"\w+ — \w+", lambda q: q.replace("—", "\u2013")),
    "a letter without its diacritic": (PROSE, r"\w*ł\w*", lambda q: q.replace("ł", "l")),
    "decomposed Unicode (NFD)": (PROSE, r"\w*ó\w*", lambda q: unicodedata.normalize("NFD", q)),
}


@pytest.mark.parametrize("variant", EXACT)
def test_the_comparison_folds_nothing(case, variant):
    source_id, pattern, loosen = EXACT[variant]
    exact = found(case, source_id, pattern)
    loose = loosen(exact.quote)
    assert loose != exact.quote
    # TextSpan refuses a quote that is not NFC; a stored case edited by hand could hold one.
    span = TextSpan.model_construct(
        **(exact.model_dump() | {"quote": loose, "char_end": exact.char_start + len(loose)})
    )
    assert codes(case, owned(exact)) == []
    assert codes(case, owned(span)) == ["not_at_offsets"]


def test_offsets_are_code_points_on_the_text_with_line_feeds(case):
    text = case.content_of(PROSE)
    match = next(
        m
        for m in re.finditer(r"(?<=\n)\w*[ąęłóśżźćń]\w* \w+", text)
        if text[: m.start()].count("\n") > 2 and not text[: m.start()].isascii()
    )
    exact = at(case, PROSE, match.start(), match.end())
    in_bytes = len(text[: exact.char_start].encode("utf-8"))
    with_crlf = len(text[: exact.char_start].replace("\n", "\r\n"))
    assert codes(case, owned(exact)) == []
    for start in (in_bytes, with_crlf):
        span = exact.model_copy(update={"char_start": start, "char_end": start + len(exact.quote)})
        assert codes(case, owned(span)) == ["not_at_offsets"]


def test_a_prefix_and_suffix_that_stand_pass(case):
    span = found(case, PROSE, r"(?<=\w{8} )\w{4,}(?= \w{8})")
    text = case.content_of(PROSE)
    full = span.model_copy(
        update={
            "prefix": text[span.char_start - 8 : span.char_start],
            "suffix": text[span.char_end : span.char_end + 8],
        }
    )
    assert codes(case, owned(full)) == []


def test_a_prefix_longer_than_the_text_before_fails(case):
    text = case.content_of(PROSE)
    first = at(case, PROSE, 0, 4, prefix="x")
    assert text[:4] == first.quote
    assert codes(case, owned(first)) == ["context_mismatch"]
    end = len(text)
    last = at(case, PROSE, end - 4, end, suffix="x")
    assert codes(case, owned(last)) == ["context_mismatch"]


# --- Check 5: what a span on a grid source may be ------------------------------------------------


def _a_data_cell(case: CaseInput) -> tuple[int, int]:
    """A data cell of the chart of more than one code point."""
    cell = next(
        c
        for table in table_cells(case, G1)
        for row in table[1:]
        for c in row[1:]
        if len(c.text) > 1
    )
    return cell.start, cell.end


def test_check_5_accepts_each_kind_of_span_the_note_names(case, parsed):
    chart, orders = table_cells(case, G1)[0], parsed[G2]
    head, label, cell = chart[0][1], chart[1][0], chart[1][1]
    entries = [o.cell for o in orders.observations if ".e2" in o.observation_id]
    assert entries
    segment = parsed[G1].text_segments[0]
    first_line = case.content_of(G1)[segment.char_start : segment.char_end].split("\n")[0]
    spans = {
        "a column head": at(case, G1, head.start, head.end),
        "a row label": at(case, G1, label.start, label.end),
        "a data cell": at(case, G1, cell.start, cell.end),
        "a G2 entry": entries[0],
        "the period line": parsed[G1].period.span,
        "a frequency spec": parsed[G1].specs[1].span,
        "a whole text line": at(case, G1, segment.char_start, segment.char_start + len(first_line)),
        "within a text line": at(case, G1, segment.char_start + 1, segment.char_start + 5),
    }
    for name, span in spans.items():
        for role in ("citation", "key_citation", "time", "internal"):
            assert codes(case, owned(span, role)) == [], (name, role)


def test_check_5_refuses_spans_that_are_no_cell(case, parsed):
    chart = table_cells(case, G1)[0]
    text = case.content_of(G1)
    first, second = chart[1][1], chart[1][2]
    segment = next(s for s in parsed[G1].text_segments if "\n" in s.quote)
    line_end = segment.char_start + segment.quote.index("\n")
    period = parsed[G1].period.span
    spec_line = text.rfind("\n", 0, parsed[G1].specs[0].span.char_start) + 1
    spans = {
        "two cells": at(case, G1, first.start, second.end),
        "a cell and the space after it": at(case, G1, first.start, first.end + 1),
        "a cell and its separator": at(case, G1, first.start - 2, first.end),
        "two text lines": at(case, G1, segment.char_start, line_end + 2),
        "part of the period line": at(case, G1, period.char_start, period.char_end - 1),
        "the frequency line of two specs": at(
            case, G1, spec_line, parsed[G1].specs[-1].span.char_end
        ),
    }
    for name, span in spans.items():
        for role in ("citation", "key_citation", "time"):
            assert codes(case, owned(span, role)) == ["grid_not_a_cell"], (name, role)
        assert codes(case, owned(span, "internal")) == [], name


def test_only_a_key_citation_or_a_time_may_lie_inside_a_cell(case, parsed):
    start, end = _a_data_cell(case)
    inside = at(case, G1, start + 1, end)
    entry_time = next(
        o.time.span
        for o in parsed[G2].observations
        if o.time.span is not None and o.time.span.char_start > o.cell.char_start
    )
    for span in (inside, entry_time):
        assert codes(case, owned(span, "citation")) == ["grid_not_a_cell"]
        for role in ("key_citation", "time", "internal"):
            assert codes(case, owned(span, role)) == [], role


def test_a_correction_bracket_is_internal_to_its_observation(case, parsed):
    """A correction's span lies inside its cell: check 6 covers it, so check 5 lets it be."""
    corrections = [c.span for r in parsed.values() for o in r.observations for c in o.corrections]
    assert corrections
    for span in corrections:
        assert codes(case, owned(span, "internal")) == []
        assert codes(case, owned(span, "citation")) == ["grid_not_a_cell"]


def test_check_5_is_only_for_grid_sources(case):
    two_lines = found(case, PROSE, r"\w+\n\w+")
    assert codes(case, owned(two_lines, "citation")) == []


def test_every_cell_of_the_grids_is_in_the_shape_once(case, parsed):
    for source in case.sources:
        if source.rendering != GRID_RENDERING:
            continue
        shape = grid_shape(source, case.timezone)
        assert list(shape.cells) == sorted(set(shape.cells))
        assert all(a[1] <= b[0] for a, b in pairwise(shape.cells))
        observed = {
            (o.cell.char_start, o.cell.char_end) for o in parsed[source.source_id].observations
        }
        assert observed <= shape.exact


# --- The marked case (egress run) ---------------------------------------------------------------


def test_a_marked_case_passes_on_its_own_offsets(case, key_spans):
    markers = fresh_markers(case)
    marked = substitute_markers(case, markers)
    spans = []
    for result in parse_case(marked):
        for o in result.observations:
            spans.append(owned(o.cell, "citation", o.observation_id, 1))
            if o.time.span is not None:
                spans.append(owned(o.time.span, "time", o.observation_id, 2))
    for source in marked.sources:
        if source.rendering == GRID_RENDERING:
            continue
        for n, m in enumerate(re.finditer(f"{MARKER_PREFIX}[0-9a-f-]{{36}}", source.content)):
            span = at(marked, source.source_id, m.start(), m.end())
            spans.append(owned(span, "citation", f"{source.source_id}.m", n + 1))
    assert sum(MARKER_PREFIX in o.span.quote for o in spans) > 20
    result = check_spans(marked, spans, stamps=source_stamps(marked), name="stored")
    assert result.passed, result.failures[:5]
    report = CitationReport(case_id=marked.case_id, inputs=(result,)).render()
    assert MARKER_PREFIX not in report
    assert not any(marker in report for marker in markers.values())
    # The key's offsets were computed on the placeholder text (D5): they do not hold here,
    # and a case model stamped on that text is stale here.
    assert not check_spans(marked, key_spans).passed
    stale = check_spans(marked, key_spans, stamps=source_stamps(case))
    assert {f.code for f in stale.failures} == {"stale_source"}
    assert len(stale.failures) == len(key_spans)


# --- The report -----------------------------------------------------------------------------------


def _planted_report(case, key_spans) -> tuple[CitationReport, list[OwnedSpan]]:
    """The key with every planted error of PLANTED, each in another span."""
    spans, used = list(key_spans), set()
    for change, source_id, _, role in PLANTED.values():
        n = _target(case, spans, source_id, used)
        used.add(n)
        spans = _replace(spans, n, change(case, spans[n].span), role)
    result = check_spans(case, spans)
    return CitationReport(case_id=case.case_id, inputs=(result,)), spans


def test_the_report_names_ids_codes_and_counts_only(case, key_spans):
    report, spans = _planted_report(case, key_spans)
    assert not report.passed
    assert {f.code for f in report.failures} == set(SPAN_CODES)
    text = report.render()
    lines = text.split("\n")
    result = report.inputs[0]
    assert lines[0] == "check-citations case-01"
    assert lines[1] == f"key:    {result.spans} spans, {result.ok} ok ({result.percent()})"
    assert lines[2:] == [f"  {f.owner} #{f.index} {f.source_id} {f.code}" for f in result.failures]
    allowed = {
        "check-citations",
        case.case_id,
        "key:",
        "spans,",
        "ok",
        *(o.owner for o in spans),
        *(f"#{o.index}" for o in spans),
        *(s.source_id for s in case.sources),
        "s99",
        *SPAN_CODES,
    }
    for token in text.split():
        assert token in allowed or re.fullmatch(r"\(?\d+(\.\d%\))?", token), token
    quotes = {o.span.quote for o in spans}
    assert not [q for q in quotes if len(q) > 2 and re.search(r"[^\W\d_]", q) and q in text]


def test_the_share_is_cut_not_rounded():
    one = SpanFailure(owner="f.001", index=1, source_id="s01", code="not_at_offsets")
    assert InputResult(name="key", spans=10_000, failures=(one,)).percent() == "99.9%"
    assert InputResult(name="key", spans=3).percent() == "100.0%"
    assert InputResult(name="stored", spans=0).percent() == "no spans"
    assert InputResult(name="stored", spans=0).line() == "stored: 0 spans, 0 ok (no spans)"
    with pytest.raises(ValueError, match="more failures than spans"):
        InputResult(name="key", spans=0, failures=(one,))


def test_an_input_with_no_span_is_clean_but_no_pass():
    """Review F3 (2026-11-17): 100% of nothing proves nothing."""
    empty = InputResult(name="stored", spans=0)
    assert (empty.empty, empty.clean, empty.passed) == (True, True, False)
    assert empty.line() == "stored: 0 spans, 0 ok (no spans)"
    report = CitationReport(case_id="case-01", inputs=(InputResult(name="key", spans=4), empty))
    assert (report.passed, report.empty, report.failures) == (False, ("stored",), ())
    assert not CitationReport(case_id="case-01", inputs=(empty,)).passed


def test_the_report_passes_only_at_100_percent_on_every_input():
    one = SpanFailure(owner="f.001", index=1, source_id="s01", code="not_at_offsets")
    clean = InputResult(name="key", spans=4)
    dirty = InputResult(name="stored", spans=4, failures=(one,))
    assert CitationReport(case_id="case-01", inputs=(clean,)).passed
    report = CitationReport(case_id="case-01", inputs=(clean, dirty))
    assert not report.passed
    assert report.failures == (one,)
    assert report.render().split("\n")[1:] == [
        "key:    4 spans, 4 ok (100.0%)",
        "stored: 4 spans, 3 ok (75.0%)",
        "  f.001 #1 s01 not_at_offsets",
    ]
