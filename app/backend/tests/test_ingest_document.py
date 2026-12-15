"""Ingest step 6: one document through the model (``hugin/ingest/document.py``; design note
``tech/ingest-v1.md`` §5, §6, §10).

No model is called. The provider is the real adapter (its validate-or-retry, its call log)
on the fake model server of ``tests/test_ingest_budget.py``: a fake tokenizer and scripted
answers, written as the model would write them.
"""

import json
import logging
from typing import Any

import httpx
import pytest

from hugin.case import ByTool, load_case
from hugin.case.model import Fact
from hugin.core.config import REPO_ROOT
from hugin.core.egress import EgressBlocked
from hugin.grid import parse_case, render_grid
from hugin.ingest.answer import CORRECTION_HEAD, DocumentFacts, Tally
from hugin.ingest.budget import MESSAGE_MARGIN, SCHEMA_WORDS, Budget, system_text
from hugin.ingest.document import (
    CORRECTION_MIN_TOKENS,
    MAX_HALVINGS,
    SCHEMA_RETRIES,
    TEMPERATURE,
    Document,
    DocumentOutcome,
    read_document,
    sum_tallies,
)
from hugin.ingest.prompts import SYSTEM_PROMPT, TASK_GRID, TASK_PROSE
from hugin.provider import ChatRequest, ChatResponse, LLMError, TokenCount
from tests.test_ingest_budget import (
    FakeModel,
    RecordingCallLog,
    Truncated,
    make_provider,
    paragraphs,
    prose_source,
)

pytestmark = pytest.mark.unit

TZ = "Europe/Warsaw"
TOOL = ByTool(component="ingest-v1", run_id="r1", model_id="m1", prompt_version="ingest-prompt-v1")
PROSE = (
    "Wpis lekarski 11.02.2026 22:20\n"
    "Pacjent zgłasza ból brzucha, tętno 112/min.\n"
    "Zlecono morfinę 5 mg s.c.\n"
    "\n"
    "Wezwany do pacjenta o godz. 0:20, lek. ${lekarz_1}.\n"
)


def ref(line: str, **fields: Any) -> dict[str, Any]:
    return {"line": line, **fields}


def fact(*evidence: dict[str, Any], kind: str = "other", statement: str = "Fakt.", **fields: Any):
    return {"kind": kind, "statement": statement, "evidence": list(evidence), **fields}


PAIN = fact(
    ref("p1.L1"),
    ref("p1.L2", quote="ból brzucha"),
    kind="observation",
    statement="Pacjent zgłosił ból brzucha.",
    when={
        "as_written": "11.02.2026 22:20",
        "local": "2026-02-11T22:20",
        "precision": "minute",
        "approximate": False,
    },
)
ORDER = fact(
    ref("p1.L3", quote="morfinę 5 mg"), kind="order", status="ordered", statement="Zlecono morfinę."
)
ORDER_TYPO = fact(
    ref("p1.L3", quote="morfine 5 mg"), kind="order", status="ordered", statement="Zlecono morfinę."
)
CALL = fact(
    ref("p1.L5", quote="Wezwany do pacjenta o godz. 0:20"),
    kind="escalation_call",
    statement="Wezwano lekarza.",
)


def answer(*facts: dict[str, Any]) -> dict[str, Any]:
    return {"facts": list(facts)}


async def read(
    document: Document,
    model: FakeModel,
    *,
    window: int = 32768,
    max_tokens: int = 8192,
    modes: tuple[str, ...] = ("chat", "json_schema", "tokenize"),
    calllog: RecordingCallLog | None = None,
) -> DocumentOutcome:
    provider = make_provider(model, window=window, modes=modes, calllog=calllog)
    try:
        return await read_document(document, Budget(provider, max_tokens=max_tokens))
    finally:
        await provider.aclose()


def prose_document(text: str = PROSE, source_id: str = "p1") -> Document:
    return Document.prose(prose_source(text, source_id), TZ)


def statements(facts: tuple[Fact, ...]) -> list[str]:
    return [f.statement for f in facts]


# --- One call, all facts resolve ------------------------------------------------------------------


async def test_a_document_whose_facts_all_resolve_takes_one_call():
    model = FakeModel(answer(PAIN, ORDER, CALL))
    calllog = RecordingCallLog()
    outcome = await read(prose_document(), model, calllog=calllog)

    assert outcome.ok
    assert outcome.source_id == "p1"
    assert outcome.rendering == "text-lines-v1"
    [part] = outcome.parts
    assert (part.index, part.total, part.first_line, part.last_line, part.halvings) == (
        1,
        1,
        1,
        5,
        0,
    )
    assert part.correction is None
    assert part.correction_skipped is None
    facts = outcome.facts(TOOL)
    assert [f.fact_id for f in facts] == ["f.p1.001", "f.p1.002", "f.p1.003"]
    assert statements(facts) == [
        "Pacjent zgłosił ból brzucha.",
        "Zlecono morfinę.",
        "Wezwano lekarza.",
    ]
    assert facts[0].effective is not None
    assert facts[0].effective.as_written == "11.02.2026 22:20"
    assert [c.quote for c in facts[0].citations] == [
        "Wpis lekarski 11.02.2026 22:20",
        "ból brzucha",
    ]
    assert all(f.produced_by == TOOL for f in facts)
    assert outcome.tally().kept == 3

    # The request: the system prompt with the schema, the document then the task, the
    # call settings; the counts and the chat call in the call log, in order.
    [body] = model.chats
    system, user = body["messages"]
    assert system["role"] == "system"
    assert system["content"].startswith(SYSTEM_PROMPT + "\n\n")
    assert json.dumps(DocumentFacts.model_json_schema(), ensure_ascii=False) in system["content"]
    assert user["content"] == prose_document().text.whole() + "\n\n" + TASK_PROSE
    assert body["max_tokens"] == 8192
    assert body["temperature"] == TEMPERATURE
    assert body["response_format"]["json_schema"]["name"] == "DocumentFacts"
    operations = [call.request.operation for call in calllog.calls]
    assert operations == ["tokenize", "tokenize", "tokenize", "chat"]
    # Every call in the outcome, in the call log's order: the counts, then the chat call.
    assert outcome.call_ids == tuple(call.call_id for call in calllog.calls)
    assert part.call.call_ids == outcome.call_ids[-1:]

    # Tokens: the part's text counted, the server's usage within the margin.
    assert part.tokens.tokens == model.tokens(prose_document().text.whole())
    assert not part.tokens.estimated
    assert part.call.prompt_tokens is not None
    assert part.call.honest is True
    assert part.call.max_tokens == 8192


async def test_a_grid_document_resolves_cells_and_computed_lines():
    case = load_case(REPO_ROOT / "testdata" / "cases" / "case-01")
    sources = {s.source_id: s for s in case.sources}
    result = next(r for r in parse_case(case) if r.source_id == "s07")
    rendering = render_grid(sources["s07"], result, case.timezone)
    document = Document.grid(sources["s07"], result, rendering, case.timezone)
    model = FakeModel(
        answer(
            fact(
                ref("s07.t1.c6", label="temp."),
                ref("s07.t1.c6", label="tętno"),
                kind="deterioration_sign",
                statement="Wieczorem temperatura 38,2 i tętno 112.",
            ),
            fact(
                ref("s07.li.temp"), kind="other", statement="Najdłuższy odstęp pomiaru temperatury."
            ),
        )
    )
    outcome = await read(document, model)
    assert outcome.ok
    assert outcome.rendering == "grid-render-v1"
    first, second = outcome.facts(TOOL)
    assert [c.quote for c in first.citations] == ["38,2", "112"]
    assert first.effective is not None
    assert first.effective.as_written == "11.02.2026 wieczór"
    assert len(second.citations) == 2  # the two column heads of the interval
    [body] = model.chats
    assert body["messages"][1]["content"] == rendering.text + "\n\n" + TASK_GRID
    assert outcome.parts[0].correction is None


async def test_every_source_of_case_1_but_the_order_sheet_is_read_in_one_part():
    """§6: case 1 needs no split for the window, even with a tokenizer of one token per code
    point (every measured ratio is above 1.5). Every source but s05 goes through the call as
    its whole block, byte for byte; s05's order table is expected to answer near the cap and
    is read in three groups of whole lines (ingest-split-v2), whatever the tokenizer."""
    case = load_case(REPO_ROOT / "testdata" / "cases" / "case-01")
    sources = {s.source_id: s for s in case.sources}
    documents = {
        sid: Document.prose(s, case.timezone)
        for sid, s in sources.items()
        if s.rendering != "grid_wide_v1"
    }
    for result in parse_case(case):
        source = sources[result.source_id]
        rendering = render_grid(source, result, case.timezone)
        documents[result.source_id] = Document.grid(source, result, rendering, case.timezone)
    assert len(documents) == len(sources) == 26
    model = FakeModel(*[answer()] * (26 + 2), per_token=1)
    provider = make_provider(model)
    budget = Budget(provider)
    outcomes = [await read_document(d, budget) for d in documents.values()]
    await provider.aclose()
    bodies = iter(model.chats)
    for document, outcome in zip(documents.values(), outcomes, strict=True):
        assert outcome.ok, document.source_id
        task = TASK_GRID if document.text.grid else TASK_PROSE
        if document.source_id == "s05":
            assert [(p.index, p.total) for p in outcome.parts] == [(1, 3), (2, 3), (3, 3)]
            assert [(p.first_line, p.last_line) for p in outcome.parts] == [
                (1, 16),
                (17, 23),
                (24, 34),
            ]
            for _ in outcome.parts:
                assert next(bodies)["messages"][1]["content"].endswith(task)
            continue
        assert [(p.index, p.total) for p in outcome.parts] == [(1, 1)]
        body = next(bodies)
        assert body["messages"][1]["content"] == f"{document.text.whole()}\n\n{task}"
    # The fixed parts once per run (the system message, two tasks), then one count each part.
    assert len(model.counted) == 3 + 25 + 3


# --- validate-or-retry and the correction call (§5.2, §5.3) ---------------------------------------


async def test_a_schema_invalid_answer_is_retried_by_the_provider():
    model = FakeModel('{"facts": [{"kind": "nonsense"}]}', answer(ORDER))
    outcome = await read(prose_document(), model)
    assert outcome.ok
    [part] = outcome.parts
    assert len(part.call.call_ids) == 2
    assert outcome.call_ids[-2:] == part.call.call_ids
    assert part.call.honest is None  # usage over two attempts is not compared
    assert len(model.chats) == 2
    assert "does not validate" in model.chats[1]["messages"][-1]["content"]
    assert statements(outcome.facts(TOOL)) == ["Zlecono morfinę."]


async def test_no_schema_valid_answer_fails_the_document():
    bad = '{"facts": 3}'
    model = FakeModel(bad, bad, bad)
    outcome = await read(prose_document(), model)
    assert not outcome.ok
    assert outcome.failure is not None
    assert (outcome.failure.code, outcome.failure.stage, outcome.failure.part) == (
        "invalid_output",
        "document",
        1,
    )
    assert len(model.chats) == SCHEMA_RETRIES + 1
    assert outcome.failure.call_id == outcome.call_ids[-1]
    assert outcome.parts == ()
    assert outcome.kept == ()
    assert outcome.facts(TOOL) == ()


async def test_a_failing_reference_gets_one_correction_call():
    corrected = {"facts": [{"number": 2, "fact": ORDER}]}
    model = FakeModel(answer(PAIN, ORDER_TYPO, CALL), corrected)
    calllog = RecordingCallLog()
    outcome = await read(prose_document(), model, calllog=calllog)
    assert outcome.ok
    [part] = outcome.parts
    assert part.correction is not None
    assert part.correction_skipped is None
    assert outcome.call_ids == tuple(call.call_id for call in calllog.calls)
    chats = [call.call_id for call in calllog.calls if call.request.operation == "chat"]
    assert chats == [*part.call.call_ids, *part.correction.call_ids]
    assert statements(outcome.facts(TOOL)) == [
        "Pacjent zgłosił ból brzucha.",
        "Zlecono morfinę.",
        "Wezwano lekarza.",
    ]
    assert outcome.facts(TOOL)[1].citations[0].quote == "morfinę 5 mg"
    assert part.resolution.corrected == frozenset({2})

    first, second = model.chats
    messages = second["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1] == first["messages"][1]
    assert json.loads(messages[2]["content"]) == answer(PAIN, ORDER_TYPO, CALL)
    message = messages[3]["content"]
    assert message.startswith(CORRECTION_HEAD)
    assert "fakt 2, odwołanie 1 [p1.L3] cytat „morfine 5 mg”" in message
    assert "fakt 1" not in message
    assert "fakt 3" not in message
    assert second["response_format"]["json_schema"]["name"] == "CorrectedFacts"
    assert second["max_tokens"] == 8192
    assert part.correction.honest is True


async def test_what_the_correction_leaves_failing_is_dropped_and_counted():
    no_line = fact(ref("p1.L99"), kind="other", statement="Bez źródła.")
    two_refs = fact(ref("p1.L2", quote="ból brzucha"), ref("p1.L3", quote="nic takiego"))
    model = FakeModel(answer(no_line, two_refs, ORDER), {"facts": []})
    outcome = await read(prose_document(), model)
    assert outcome.ok
    facts = outcome.facts(TOOL)
    assert statements(facts) == ["Fakt.", "Zlecono morfinę."]
    assert [c.quote for c in facts[0].citations] == ["ból brzucha"]
    assert [f.fact_id for f in facts] == ["f.p1.001", "f.p1.002"]
    tally = outcome.tally()
    assert (tally.facts, tally.kept) == (3, 2)
    assert tally.facts_dropped == {"no_citation": 1}
    assert tally.references_dropped == {"not_in_line": 1, "unknown_line": 1}


async def test_a_failed_correction_call_keeps_the_first_answer():
    bad = '{"facts": "x"}'
    model = FakeModel(answer(PAIN, ORDER_TYPO), bad, bad, bad)
    calllog = RecordingCallLog()
    outcome = await read(prose_document(), model, calllog=calllog)
    assert outcome.ok
    [part] = outcome.parts
    assert part.correction is None
    assert part.correction_skipped == "invalid_output"
    assert statements(outcome.facts(TOOL)) == ["Pacjent zgłosił ból brzucha."]
    assert outcome.tally().facts_dropped == {"no_citation": 1}
    # The document call and all three attempts of the failed correction, with the counts.
    assert outcome.call_ids == tuple(call.call_id for call in calllog.calls)
    chats = [call for call in calllog.calls if call.request.operation == "chat"]
    assert [call.outcome.status for call in chats] == ["ok", *["schema_invalid"] * 3]


def window_for(model: FakeModel, document: Document, max_tokens: int, room: int = 0) -> int:
    """The smallest window in which the document call fits whole, plus ``room``."""
    fixed = model.tokens(system_text(DocumentFacts)) + model.tokens(TASK_PROSE)
    block = model.tokens(document.text.whole())
    return fixed + block + SCHEMA_WORDS + 2 * MESSAGE_MARGIN + max_tokens + room


async def test_a_correction_without_room_in_the_window_is_skipped():
    document = prose_document()
    model = FakeModel(answer(PAIN, ORDER_TYPO))
    # The document call just fits; the correction's prompt adds the answer and the message,
    # and less than CORRECTION_MIN_TOKENS stay for its answer.
    window = window_for(model, document, max_tokens=1500)
    outcome = await read(document, model, window=window, max_tokens=1500)
    assert outcome.ok
    [part] = outcome.parts
    assert part.correction_skipped == "no_room"
    assert len(model.chats) == 1
    assert CORRECTION_MIN_TOKENS == 1024
    assert outcome.tally().facts_dropped == {"no_citation": 1}


async def test_the_correction_answers_with_what_is_left_of_the_window():
    document = prose_document()
    model = FakeModel(answer(PAIN, ORDER_TYPO), {"facts": [{"number": 2, "fact": ORDER}]})
    window = window_for(model, document, max_tokens=4000)
    outcome = await read(document, model, window=window, max_tokens=4000)
    assert outcome.ok
    [part] = outcome.parts
    assert part.correction is not None
    assert CORRECTION_MIN_TOKENS <= part.correction.max_tokens < 4000
    assert model.chats[1]["max_tokens"] == part.correction.max_tokens
    # The whole window is used and no more: the correction's prompt as counted, its margins
    # and its answer.
    assert (
        part.correction.counted + part.correction.max_tokens + SCHEMA_WORDS + 4 * (MESSAGE_MARGIN)
        == window
    )


# --- Budget, splitting and truncation (§6) -------------------------------------------------------


async def test_a_split_document_reads_each_part_and_numbers_the_facts_in_order():
    text = paragraphs(6, 4, width=40)
    document = prose_document(text)

    def first_line_of_part(body: dict[str, Any]) -> dict[str, Any]:
        user = body["messages"][1]["content"]
        line = next(row for row in user.split("\n") if row.startswith("[p1.L"))
        number = line[1 : line.index("]")]
        return answer(fact(ref(number), statement=f"Fakt z {number}."))

    model = FakeModel(*[first_line_of_part] * 6)
    half = model.tokens(document.text.whole()) // 2
    window = window_for(model, document, max_tokens=1200) - half
    outcome = await read(document, model, window=window, max_tokens=1200)
    assert outcome.ok
    assert len(outcome.parts) >= 2
    totals = {part.total for part in outcome.parts}
    assert totals == {len(outcome.parts)}
    assert [p.index for p in outcome.parts] == list(range(1, len(outcome.parts) + 1))
    for part, body in zip(outcome.parts, model.chats, strict=True):
        user = body["messages"][1]["content"]
        assert user.split("\n")[1] == (
            f"część {part.index} z {part.total}, linie {part.first_line}\N{EN DASH}{part.last_line}"
        )
        assert user.endswith(TASK_PROSE)
        assert part.call.honest is True
    facts = outcome.facts(TOOL)
    assert [f.fact_id for f in facts] == [f"f.p1.{n:03d}" for n in range(1, len(facts) + 1)]
    starts = [p.first_line for p in outcome.parts]
    assert statements(facts) == [f"Fakt z p1.L{n}." for n in starts]


async def test_a_truncated_part_is_read_again_in_two_halves():
    document = prose_document(paragraphs(4, 3))
    model = FakeModel(Truncated(), answer(fact(ref("p1.L1"))), answer(fact(ref("p1.L9"))))
    outcome = await read(document, model)
    assert outcome.ok
    assert outcome.truncations == 1
    assert [(p.index, p.total, p.halvings) for p in outcome.parts] == [(1, 2, 1), (2, 2, 1)]
    assert len(model.chats) == 3
    assert len(outcome.call_ids) == len(model.counted) + len(model.chats)
    assert outcome.parts[0].first_line == 1
    assert outcome.parts[1].first_line == 9
    assert model.chats[1]["messages"][1]["content"].split("\n")[1].startswith("część 1 z 2")
    assert [f.fact_id for f in outcome.facts(TOOL)] == ["f.p1.001", "f.p1.002"]


async def test_a_part_is_halved_at_most_twice():
    document = prose_document(paragraphs(4, 3))
    ok = answer(fact(ref("p1.L1")))
    model = FakeModel(Truncated(), Truncated(), ok, ok, ok, ok)
    outcome = await read(document, model)
    assert outcome.ok
    assert [p.halvings for p in outcome.parts] == [2, 2, 1]
    assert outcome.truncations == 2

    model = FakeModel(Truncated(), Truncated(), Truncated())
    outcome = await read(document, model)
    assert not outcome.ok
    assert outcome.failure is not None
    assert (outcome.failure.code, outcome.failure.part) == ("truncated", 1)
    assert outcome.truncations == 3
    assert MAX_HALVINGS == 2


async def test_a_truncated_single_line_fails_the_document():
    model = FakeModel(Truncated())
    outcome = await read(prose_document("Jedna linia.\n"), model)
    assert outcome.failure is not None
    assert outcome.failure.code == "truncated"
    assert len(model.chats) == 1
    assert len(outcome.call_ids) == len(model.counted) + 1


async def test_a_line_over_the_budget_fails_the_document_before_any_call():
    model = FakeModel()
    outcome = await read(
        prose_document("krótka\n\n" + "z" * 4000 + "\n"), model, window=6000, max_tokens=1000
    )
    assert outcome.failure is not None
    assert (outcome.failure.code, outcome.failure.stage, outcome.failure.what) == (
        "too_large",
        "plan",
        "line",
    )
    assert (outcome.failure.first_line, outcome.failure.last_line) == (3, 3)
    assert model.chats == []
    # The counts that found the line too large are its only calls.
    assert len(outcome.call_ids) == len(model.counted) > 0


async def test_without_a_tokenizer_the_counts_are_estimates_and_not_compared():
    model = FakeModel(answer(ORDER))
    calllog = RecordingCallLog()
    outcome = await read(prose_document(), model, modes=("chat", "json_schema"), calllog=calllog)
    assert outcome.ok
    [part] = outcome.parts
    assert part.tokens.estimated
    assert part.call.estimated
    assert part.call.honest is None
    assert [c.request.operation for c in calllog.calls] == ["chat"]


async def test_a_usage_beyond_the_margin_is_recorded_and_logged(caplog):
    model = FakeModel(answer(ORDER), usage_offset=-500)
    with caplog.at_level(logging.WARNING, logger="hugin.ingest.document"):
        outcome = await read(prose_document(), model)
    assert outcome.parts[0].call.honest is False
    [record] = [r for r in caplog.records if "prompt tokens" in r.getMessage()]
    assert "p1" in record.getMessage()


# --- Failures that stop the document or the run ------------------------------------------------


class _FailingProvider:
    """A provider that fails the way the contract says it may. ``counts``: the ids of the
    counts it gave."""

    def __init__(self, error: BaseException, *, count: bool = True) -> None:
        self.error = error
        self.count = count
        self.model_id = "fake"
        self.config_version = "c" * 64
        self.context_window = 32768
        self.counts: list[str] = []

    async def complete(self, request: ChatRequest) -> ChatResponse:
        raise self.error

    async def count_tokens(self, text: str) -> TokenCount | None:
        if not self.count:
            raise self.error
        self.counts.append(f"n{len(self.counts) + 1}")
        return TokenCount(tokens=len(text), call_id=self.counts[-1])

    async def aclose(self) -> None:
        return None


async def test_a_count_that_fails_fails_the_document():
    error = LLMError("unreachable", "ConnectError", call_ids=("c1",))
    provider = _FailingProvider(error, count=False)
    outcome = await read_document(prose_document(), Budget(provider))
    assert outcome.failure is not None
    assert (outcome.failure.code, outcome.failure.stage, outcome.failure.call_id) == (
        "unreachable",
        "count",
        "c1",
    )
    assert outcome.call_ids == ("c1",)


async def test_a_transport_error_on_the_document_call_fails_the_document():
    provider = _FailingProvider(LLMError("timeout", "ReadTimeout", call_ids=("c2",)))
    outcome = await read_document(prose_document(), Budget(provider))
    assert outcome.failure is not None
    assert (outcome.failure.code, outcome.failure.stage) == ("timeout", "document")
    assert provider.counts
    assert outcome.call_ids == (*provider.counts, "c2")


async def test_an_egress_refusal_is_not_caught():
    provider = _FailingProvider(EgressBlocked("provider.address", "10.0.0.1:80"))
    with pytest.raises(EgressBlocked):
        await read_document(prose_document(), Budget(provider))


# --- Call ids: every call of a document, in order (user decision P10) ----------------------------


def logged_ids(calllog: RecordingCallLog) -> tuple[str, ...]:
    return tuple(call.call_id for call in calllog.calls)


async def test_documents_of_one_run_share_no_call_and_miss_none():
    """The fixed parts are counted for the first document only; each call is named by exactly
    one outcome, and together they name the whole call log, in its order."""
    calllog = RecordingCallLog()
    model = FakeModel(answer(ORDER), answer())
    provider = make_provider(model, calllog=calllog)
    budget = Budget(provider)
    first = await read_document(prose_document(), budget)
    second = await read_document(prose_document(PROSE.replace("112", "120"), "p2"), budget)
    await provider.aclose()
    assert first.ok
    assert second.ok
    assert (*first.call_ids, *second.call_ids) == logged_ids(calllog)
    operations = {call.call_id: call.request.operation for call in calllog.calls}
    assert [operations[c] for c in first.call_ids] == ["tokenize"] * 3 + ["chat"]
    assert [operations[c] for c in second.call_ids] == ["tokenize", "chat"]
    assert budget.call_ids == tuple(c for c in logged_ids(calllog) if operations[c] == "tokenize")


async def test_a_document_failed_by_invalid_output_names_every_attempt():
    bad = '{"facts": 3}'
    calllog = RecordingCallLog()
    outcome = await read(prose_document(), FakeModel(bad, bad, bad), calllog=calllog)
    assert outcome.failure is not None
    assert outcome.failure.code == "invalid_output"
    assert outcome.call_ids == logged_ids(calllog)
    attempts = [call for call in calllog.calls if call.request.operation == "chat"]
    assert len(attempts) == SCHEMA_RETRIES + 1
    assert outcome.call_ids[-len(attempts) :] == tuple(call.call_id for call in attempts)
    assert outcome.failure.call_id == attempts[-1].call_id


async def test_a_truncation_after_a_schema_retry_keeps_both_attempts():
    document = prose_document(paragraphs(4, 3))
    model = FakeModel(
        '{"facts": [{"kind": "nonsense"}]}',
        Truncated(),
        answer(fact(ref("p1.L1"))),
        answer(fact(ref("p1.L9"))),
    )
    calllog = RecordingCallLog()
    outcome = await read(document, model, calllog=calllog)
    assert outcome.ok
    assert outcome.truncations == 1
    assert outcome.call_ids == logged_ids(calllog)
    chats = [call for call in calllog.calls if call.request.operation == "chat"]
    assert [call.outcome.status for call in chats] == ["schema_invalid", "truncated", "ok", "ok"]


async def test_a_failed_count_on_the_adapter_is_named_by_the_outcome():
    model = FakeModel()

    def server(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize" and "Wpis lekarski" in request.content.decode():
            return httpx.Response(500, json={"error": {"type": "server_error"}})
        return model(request)

    calllog = RecordingCallLog()
    provider = make_provider(server, calllog=calllog)  # type: ignore[arg-type]
    outcome = await read_document(prose_document(), Budget(provider))
    await provider.aclose()
    assert outcome.failure is not None
    assert (outcome.failure.code, outcome.failure.stage) == ("http_status", "count")
    assert outcome.call_ids == logged_ids(calllog)
    assert outcome.failure.call_id == outcome.call_ids[-1]
    assert calllog.calls[-1].outcome.status == "http_status"


def failing_nth_count(model: FakeModel, nth: int):
    """A model server whose ``nth`` /tokenize call (from 1) answers HTTP 500."""
    seen = 0

    def server(request: httpx.Request) -> httpx.Response:
        nonlocal seen
        if request.url.path.endswith("/tokenize"):
            seen += 1
            if seen == nth:
                return httpx.Response(500, json={"error": {"type": "server_error"}})
        return model(request)

    return server


async def test_a_count_that_fails_during_the_correction_is_in_the_outcome_in_order():
    # The first answer needs a correction; the count made for it fails (HTTP 500). The first
    # answer stands, and the failed count is a call of the document like the others.
    model = FakeModel(answer(PAIN, ORDER_TYPO, CALL))
    calllog = RecordingCallLog()
    provider = make_provider(failing_nth_count(model, 4), calllog=calllog)  # type: ignore[arg-type]
    outcome = await read_document(prose_document(), Budget(provider))
    await provider.aclose()
    assert outcome.ok
    [part] = outcome.parts
    assert part.correction is None
    assert part.correction_skipped == "http_status"
    operations = [call.request.operation for call in calllog.calls]
    assert operations.count("chat") == 1
    assert operations[-1] == "tokenize"
    assert outcome.call_ids == logged_ids(calllog)
    assert calllog.calls[-1].outcome.status == "http_status"


async def test_a_count_that_fails_on_a_later_part_keeps_the_earlier_calls_in_order():
    text = paragraphs(6, 4, width=40)
    document = prose_document(text)
    model = FakeModel(*[answer(fact(ref("p1.L1")))] * 6)
    half = model.tokens(document.text.whole()) // 2
    window = window_for(model, document, max_tokens=1200) - half
    # Count the calls of a clean run first, then fail the last count of the same run.
    clean = RecordingCallLog()
    await read(
        document,
        FakeModel(*[answer(fact(ref("p1.L1")))] * 6),
        window=window,
        max_tokens=1200,
        calllog=clean,
    )
    counts = [c for c in clean.calls if c.request.operation == "tokenize"]
    chats_before_last_count = 0
    for call in clean.calls:
        if call is counts[-1]:
            break
        chats_before_last_count += call.request.operation == "chat"
    assert chats_before_last_count >= 1, "the run must count after a chat call"
    calllog = RecordingCallLog()
    provider = make_provider(failing_nth_count(model, len(counts)), window=window, calllog=calllog)  # type: ignore[arg-type]
    outcome = await read_document(prose_document(text), Budget(provider, max_tokens=1200))
    await provider.aclose()
    assert outcome.failure is not None
    assert (outcome.failure.code, outcome.failure.stage) == ("http_status", "count")
    assert outcome.call_ids == logged_ids(calllog)
    assert outcome.failure.call_id == outcome.call_ids[-1]


# --- Data handling (§10) ------------------------------------------------------------------------


async def test_no_case_text_in_the_log_or_in_the_outcomes_repr(caplog):
    words = ["Pacjent", "brzucha", "morfin", "Wezwany", "lekarz_1", "zgłosił", "${"]
    model = FakeModel(answer(PAIN, ORDER_TYPO), Truncated(), usage_offset=-500)
    with caplog.at_level(logging.DEBUG):
        outcome = await read(prose_document(), model)
    logged = "\n".join(r.getMessage() for r in caplog.records)
    shown = repr(outcome)
    assert outcome.parts[0].correction_skipped == "truncated"
    for word in words:
        assert word not in logged, word
        assert word not in shown, word


def test_tallies_add_up():
    one = Tally(2, 1, {"no_citation": 1}, {"not_in_line": 2}, {}, 1, 0, 0)
    two = Tally(3, 3, {}, {"not_in_line": 1, "unknown_line": 1}, {"time_mismatch": 1}, 0, 2, 1)
    three = Tally(1, 1, {}, {}, {}, 0, 0, 0, times_replaced={"time_mismatch": 2})
    assert sum_tallies([one, two]) == Tally(
        5,
        4,
        {"no_citation": 1},
        {"not_in_line": 3, "unknown_line": 1},
        {"time_mismatch": 1},
        1,
        2,
        1,
    )
    # A time a cell's text gave that failed while the fact kept the parser's time (P12).
    assert sum_tallies([one, three, three]).times_replaced == {"time_mismatch": 4}
    assert sum_tallies([one, three]).times_dropped == {}
    assert sum_tallies([]) == Tally(0, 0, {}, {}, {}, 0, 0, 0)
