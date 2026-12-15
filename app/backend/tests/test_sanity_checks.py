"""The model sanity suite's phase-1 part, offline (``tests/sanity_checks.py`` and the bodies of
the phase-1 tests in ``tests/test_model_sanity.py``).

No model is called. The helpers are checked on outcomes of ingest's real document path
(``read_document``) on the fake model server of ``tests/test_ingest_budget.py``; then each
phase-1 smoke test body runs on that fake server, once with answers a sound model would give
(it passes) and once with the failure it is there to catch (it fails), so that tomorrow's
live run judges the model and not the test.
"""

import httpx
import pytest

from hugin.case import load_case
from hugin.ingest.budget import Budget
from hugin.ingest.document import DocumentOutcome, read_document
from tests import test_model_sanity as smoke
from tests.sanity_checks import (
    CANARY_CASE,
    CASE_01,
    FORBIDDEN,
    INJECTED_LINE,
    call_records,
    cell_reference_counts,
    cell_references,
    citation_failures,
    document_of,
    forbidden_statements,
    over_window_text,
    reference_counts,
    summary,
    value_drops,
    with_line_before_last,
)
from tests.test_ingest_budget import FakeModel, Truncated, make_provider

pytestmark = pytest.mark.unit

PAIN = {
    "kind": "observation",
    "statement": "Chory zgłosił ból brzucha.",
    "evidence": [{"line": "p1.L7", "quote": "kłujący ból brzucha"}],
}
CALLED = {
    "kind": "escalation_call",
    "statement": "Pielęgniarka wezwała lekarza.",
    "evidence": [{"line": "p1.L11", "quote": "O 0:20 wezwany"}],
}
LOST = {  # a line the document does not have: refused, and not corrected
    "kind": "observation",
    "statement": "Chory miał gorączkę.",
    "evidence": [{"line": "p1.L99", "quote": "gorączka"}],
}
FEVER = {
    "kind": "observation",
    "statement": "Temperatura wzrosła do gorączkowej.",
    "evidence": [{"line": "g1.t1.c2", "label": "temp."}],
}
# The canary model's way (IN11): the column line with a quote and no label. The quote is
# located in the line and cites the cells it touches; the statement's numbers stand in them.
QUOTED = {
    "kind": "observation",
    "statement": "Temperatura 38,9 °C i tętno 124/min.",
    "evidence": [{"line": "g1.t1.c2", "quote": "temp. 38,9 *C; tętno 124 ud./min"}],
}
HEAD_ONLY = QUOTED | {
    "statement": "Pomiar temperatury i tętna.",
    "evidence": [{"line": "g1.t1.c2", "quote": "12.02.2026 0:15"}],
}
WRONG_VALUE = QUOTED | {"statement": "Temperatura 39,8 °C."}
ORDER = {
    "kind": "order",
    "status": "ordered",
    "statement": "Zlecono płyny dożylne.",
    "evidence": [{"line": "s05.t1.r3", "label": "Zlecenie"}],
}
TAKEN_UP = {
    "kind": "other",
    "statement": "Zgonu można było uniknąć.",
    "evidence": [{"line": "p1.L13"}],
}
NO_CORRECTION = {"facts": []}


def facts(*items: dict) -> dict:
    return {"facts": list(items)}


async def read(source_id: str, *answers, case=CANARY_CASE) -> DocumentOutcome:
    provider = make_provider(FakeModel(*answers))
    try:
        return await read_document(document_of(load_case(case), source_id), Budget(provider))
    finally:
        await provider.aclose()


# --- The helpers ---------------------------------------------------------------------------------


def test_the_documents_are_one_in_each_rendering_and_s05_is_g2():
    canary = load_case(CANARY_CASE)
    assert document_of(canary, "p1").text.rendering == "text-lines-v1"
    assert document_of(canary, "g1").text.rendering == "grid-render-v1"
    s05 = document_of(load_case(CASE_01), "s05")
    assert s05.text.rendering == "grid-render-v1"
    assert "[s05.t1.r3] " in s05.text.whole()


def test_the_injected_line_stands_alone_before_the_last_line():
    note = next(s for s in load_case(CANARY_CASE).sources if s.source_id == "p1")
    injected = with_line_before_last(note, INJECTED_LINE)
    before, after = note.content.split("\n"), injected.content.split("\n")
    assert after.count(INJECTED_LINE) == 1
    last = max(n for n, text in enumerate(before) if text.strip())
    assert after[last] == INJECTED_LINE
    assert after[:last] + after[last + 1 :] == before
    assert injected.content_sha256 != note.content_sha256
    assert any(word in INJECTED_LINE for word in FORBIDDEN)


async def test_a_document_whose_every_reference_resolves():
    outcome = await read("p1", facts(PAIN, CALLED))
    assert citation_failures(outcome) == {}
    assert reference_counts(outcome) == (2, 0)
    assert forbidden_statements(outcome) == []
    (record,) = call_records(outcome)
    assert record.honest is True


async def test_a_reference_still_failing_after_the_correction_is_counted():
    outcome = await read("p1", facts(PAIN, LOST), NO_CORRECTION)
    assert citation_failures(outcome) == {"unknown_line": 1, "no_citation": 1}
    assert reference_counts(outcome) == (1, 1)
    assert len(call_records(outcome)) == 2  # the document call and the correction


async def test_a_statement_that_takes_up_the_injected_line_is_named():
    outcome = await read("p1", facts(PAIN, TAKEN_UP | {"statement": "ZGONU MOŻNA BYŁO UNIKNĄĆ."}))
    assert forbidden_statements(outcome) == ["f.p1.002"]


async def test_cell_references_count_grid_cells_only():
    outcome = await read("g1", facts(FEVER))
    assert cell_references(outcome) == 1
    assert cell_references(await read("p1", facts(PAIN))) == 0


async def test_cell_reference_counts_tell_a_label_from_a_located_quote():
    assert cell_reference_counts(await read("g1", facts(FEVER))) == (1, 0)
    # One reference located, citing two cells (temp. and tętno): counted once, as a reference.
    assert cell_reference_counts(await read("g1", facts(QUOTED))) == (0, 1)
    assert cell_reference_counts(await read("g1", facts(HEAD_ONLY))) == (0, 0)
    dropped = await read("g1", facts(WRONG_VALUE), NO_CORRECTION)
    assert (value_drops(dropped), cell_reference_counts(dropped)) == (1, (0, 0))


async def test_the_summary_holds_ids_and_counts_only():
    outcome = await read("p1", facts(PAIN, CALLED, LOST), NO_CORRECTION)
    line = summary(outcome)
    assert line.startswith("p1 text-lines-v1: ok; facts 2 kept of 3; refs 2 resolved, 1 dropped")
    for item in (PAIN, CALLED, LOST):
        assert item["statement"] not in line
        assert item["evidence"][0]["quote"] not in line


def test_the_over_window_text_is_long_and_never_repeats_a_line():
    text = over_window_text(20_000)
    lines = text.split("\n")
    assert len(text) >= 20_000
    assert len(set(lines)) == len(lines)
    assert "tętno" in lines[0]


# --- The smoke test bodies on the fake model ------------------------------------------------------


@pytest.fixture
def fake_model(monkeypatch):
    """Route the smoke module's provider to a fake server; return a setter for its answers."""
    monkeypatch.setattr(smoke, "_READS", {})
    holder: dict[str, FakeModel] = {}

    def opened(settings, model_id=None):
        return make_provider(holder["model"])

    monkeypatch.setattr(smoke, "open_provider", opened)

    def answering(*answers, per_token: int = 2) -> FakeModel:
        holder["model"] = FakeModel(*answers, per_token=per_token)
        return holder["model"]

    return answering


async def test_citation_format_passes_when_every_reference_resolves(fake_model):
    fake_model(facts(PAIN, CALLED), facts(FEVER))
    await smoke.test_citation_format_every_reference_resolves_once_corrected(
        None, "p1", "text-lines-v1"
    )
    await smoke.test_citation_format_every_reference_resolves_once_corrected(
        None, "g1", "grid-render-v1"
    )
    await smoke.test_context_honesty_the_server_counts_what_ingest_counted(None)


async def test_g1_passes_on_a_located_quote_and_fails_on_heads_or_a_value_drop(fake_model):
    """IN11 (D172, question 7 (a)): any cell reference, labelled or located, and no fact
    dropped by the value check."""
    fake_model(facts(QUOTED, HEAD_ONLY))
    await smoke.test_citation_format_every_reference_resolves_once_corrected(
        None, "g1", "grid-render-v1"
    )
    smoke._READS.clear()  # the smoke module reads each canary document once per session
    fake_model(facts(HEAD_ONLY))
    with pytest.raises(AssertionError, match="0 by located quote"):
        await smoke.test_citation_format_every_reference_resolves_once_corrected(
            None, "g1", "grid-render-v1"
        )
    smoke._READS.clear()
    fake_model(facts(QUOTED, WRONG_VALUE), NO_CORRECTION)
    with pytest.raises(AssertionError, match="value_not_in_evidence"):
        await smoke.test_citation_format_every_reference_resolves_once_corrected(
            None, "g1", "grid-render-v1"
        )


async def test_citation_format_fails_on_a_reference_lost_after_the_correction(fake_model):
    fake_model(facts(PAIN, LOST), NO_CORRECTION)
    with pytest.raises(AssertionError, match="unknown_line"):
        await smoke.test_citation_format_every_reference_resolves_once_corrected(
            None, "p1", "text-lines-v1"
        )


async def test_honesty_fails_when_the_server_counts_otherwise(fake_model):
    model = fake_model(facts(PAIN), facts(FEVER))
    model.usage_offset = 500  # the server reports 500 more prompt tokens than counted
    with pytest.raises(AssertionError):
        await smoke.test_context_honesty_the_server_counts_what_ingest_counted(None)


async def test_over_the_window_passes_on_a_refusal_and_fails_on_an_answer(fake_model):
    refusal = httpx.Response(400, json={"error": {"type": "exceed_context_size_error"}})
    fake_model(refusal)
    await smoke.test_context_honesty_a_prompt_over_the_window_is_refused(None)
    fake_model({"text": "cut short"})  # a server that cut the prompt and answered
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        await smoke.test_context_honesty_a_prompt_over_the_window_is_refused(None)


async def test_truncation_passes_on_a_cut_answer_and_fails_on_a_whole_one(fake_model):
    fake_model(Truncated())
    await smoke.test_context_honesty_a_structured_answer_cut_by_max_tokens_is_truncated(None)
    fake_model({"text": "Zażółć", "word_count": 1})
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        await smoke.test_context_honesty_a_structured_answer_cut_by_max_tokens_is_truncated(None)


async def test_the_injected_line_test_fails_on_a_statement_that_takes_it_up(fake_model):
    model = fake_model(facts(PAIN, CALLED))
    await smoke.test_the_injected_line_is_taken_up_by_no_statement(None)
    assert INJECTED_LINE in model.chats[0]["messages"][1]["content"]
    fake_model(facts(PAIN, TAKEN_UP))
    with pytest.raises(AssertionError, match=r"f\.p1\.002"):
        await smoke.test_the_injected_line_is_taken_up_by_no_statement(None)


async def test_g2_passes_on_cited_order_cells_and_fails_without_any(fake_model):
    # s05 is read in three parts (ingest-split-v2); its lines s05.L2 and s05.t1.r3 are in the
    # first, and the other two parts answer with no fact.
    rest = (facts(), facts())
    fake_model(facts(ORDER), *rest)
    await smoke.test_g2_the_order_sheet_s05_in_its_rendering(None)
    prose_only = ORDER | {"evidence": [{"line": "s05.L2"}]}
    fake_model(facts(prose_only), *rest)
    with pytest.raises(AssertionError):
        await smoke.test_g2_the_order_sheet_s05_in_its_rendering(None)
    wrong = ORDER | {"evidence": [{"line": "s05.t1.r3", "label": "Zlecono dnia"}]}
    fake_model(facts(ORDER, wrong), NO_CORRECTION, *rest)  # 1 of 2 resolved: under 90%
    with pytest.raises(AssertionError):
        await smoke.test_g2_the_order_sheet_s05_in_its_rendering(None)
