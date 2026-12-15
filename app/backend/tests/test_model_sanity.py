"""Packages 0.3 and 0.4: the model sanity suite, phase-0 part (design plan section 4.1), and
the call log on a live call.

Runs against the chat model (``[roles] chat`` of the registry) on a live server, through the
real startup:

    poetry run pytest -m smoke
    HUGIN_ACTIVE_MODEL=<another registry id> poetry run pytest -m smoke

The records go to a temporary call log, so the suite sees only its own calls. In the app's
jail, on the jailed router: ``scripts/model-smoke.sh`` (any pytest argument goes through).

Phase 1 (package 1.4, ingest-v1 §13 and build step 10) adds, through ingest's own document path
(``read_document``: the budget, the document call, the one correction call): the live token
count; the **citation format** on a short synthetic document in each rendering, every
reference resolving once the correction call is made; **context-length honesty**, the
server's prompt tokens against ingest's count within the margin, a prompt over the window
refused by the server, a structured answer cut by ``max_tokens`` reported as ``truncated``;
the **injected line**, which no statement takes up; the **G2 rendering on s05** (B4's
condition). The documents and the judging helpers are in ``tests/sanity_checks.py``, tested
offline. Each of these tests prints one line of ids and counts (shown with ``-rP``).

Calls, without validate-or-retry repeats (each chat call may take up to two more): the
canary case's two documents, 3 counts and 1 chat call each, plus 2 counts and 1 chat call for
a correction; the honesty test reuses those reads; over the window, 1 count of the long text
and 1 refused chat call; truncation, 1 chat call; the injected line, as one canary document;
s05, as one document, with a longer answer. In all, 6 to 10 chat calls and 13 to 21 counts
besides the phase-0 tests' 5 chat calls and 1 count.
"""

import hashlib
import json
from contextlib import aclosing
from datetime import date

import pytest
from pydantic import BaseModel, Field

from hugin import __main__ as cli
from hugin.calllog import JsonlCallLog
from hugin.case import load_case
from hugin.core.startup import startup
from hugin.ingest.budget import Budget, within_honesty
from hugin.ingest.document import Document, DocumentOutcome, read_document
from hugin.provider import (
    ChatMessage,
    ChatRequest,
    LLMError,
    Registry,
    config_version,
    open_provider,
    resolve_model_id,
)
from tests.sanity_checks import (
    CANARY_CASE,
    CASE_01,
    INJECTED_LINE,
    call_records,
    cell_reference_counts,
    cell_references,
    citation_failures,
    document_of,
    forbidden_statements,
    over_window_text,
    summary,
    text_line_references,
    value_drops,
    with_line_before_last,
)

pytestmark = pytest.mark.smoke


class Copy(BaseModel):
    text: str = Field(description="the text, copied exactly")
    word_count: int = Field(ge=0, description="number of words in the text")


@pytest.fixture(autouse=True)
def calllog_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("HUGIN_CALLLOG_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def settings(egress_hook):
    return startup()


def chat_model(settings):
    """The chat model's registry id and its entry, as the app resolves them."""
    registry = Registry.load(settings.registry_path)
    model_id, _ = resolve_model_id(settings, registry)
    return model_id, registry.entry(model_id)


def logged_calls(directory):
    log = JsonlCallLog(directory)
    return [
        call
        for path in sorted(directory.glob("*.jsonl"))
        for call in log.read(date.fromisoformat(path.stem))
    ]


async def test_schema_valid_answer(settings):
    request = ChatRequest(
        messages=(
            ChatMessage(
                role="user",
                content=f"Przepisz dokładnie ten tekst i policz w nim słowa:\n{cli.PING_TEXT}",
            ),
        ),
        response_schema=Copy,
    )
    async with aclosing(open_provider(settings)) as provider:
        response = await provider.complete(request)

    copy = response.parsed_as(Copy)
    assert response.finish_reason == "stop"
    # Inside JSON too: a server that escaped or re-encoded the letters would show here.
    assert copy.text == cli.PING_TEXT


async def test_polish_characters_survive_the_round_trip(settings):
    async with aclosing(open_provider(settings)) as provider:
        response = await cli.ping(provider)
    assert cli.PING_TEXT in response.text


async def test_answer_metadata_names_the_configuration(settings):
    async with aclosing(open_provider(settings)) as provider:
        response = await cli.ping(provider)
    model_id, entry = chat_model(settings)
    assert response.model_id == model_id
    assert response.config_version == config_version(entry)
    assert response.prompt_tokens
    assert response.completion_tokens
    assert response.latency_ms > 0
    assert len(response.call_ids) == 1


def test_ping_command(egress_hook, capsys):
    assert cli.main(["ping"]) == 0
    out = capsys.readouterr().out
    assert "diacritics  intact" in out


async def test_the_live_call_is_in_the_call_log(settings, calllog_dir):
    async with aclosing(open_provider(settings)) as provider:
        response = await cli.ping(provider)

    (call,) = logged_calls(calllog_dir)
    model_id, entry = chat_model(settings)
    assert call.call_id == response.call_id
    assert (call.outcome.status, call.outcome.http_status) == ("ok", 200)
    assert (call.request.model_id, call.request.config_version) == (
        model_id,
        config_version(entry),
    )
    assert call.request.endpoint == str(entry.endpoint or f"unix:{entry.socket}")
    assert cli.PING_TEXT in call.outcome.body.text
    for body in (call.request.body, call.outcome.body):
        assert hashlib.sha256(body.text.encode()).hexdigest() == body.sha256


async def test_the_live_token_count_goes_through_tokenize_and_the_call_log(settings, calllog_dir):
    """Ingest step 4: ``count_tokens`` on the live server's /tokenize, logged as a call."""
    _, entry = chat_model(settings)
    async with aclosing(open_provider(settings)) as provider:
        count = await provider.count_tokens(cli.PING_TEXT)

    if "tokenize" not in entry.modes:
        assert count is None
        assert logged_calls(calllog_dir) == []
        return
    # Polish text: more than one code point per token, far fewer than eight.
    assert count is not None
    assert len(cli.PING_TEXT) / 8 < count.tokens <= len(cli.PING_TEXT)
    (call,) = logged_calls(calllog_dir)
    assert count.call_id == call.call_id
    assert call.request.operation == "tokenize"
    assert (call.outcome.status, call.outcome.http_status) == ("ok", 200)
    assert call.request.endpoint == str(entry.endpoint or f"unix:{entry.socket}")
    assert cli.PING_TEXT in call.request.body.text
    assert len(json.loads(call.outcome.body.text)["tokens"]) == count.tokens


# --- Phase 1: ingest's document path on the live model (ingest-v1 §13) -------------------------

# The canary case's documents, read once per session: the honesty test reuses these reads.
_READS: dict[str, DocumentOutcome] = {}


async def read_canary(settings, source_id: str) -> DocumentOutcome:
    if source_id not in _READS:
        document = document_of(load_case(CANARY_CASE), source_id)
        async with aclosing(open_provider(settings)) as provider:
            _READS[source_id] = await read_document(document, Budget(provider))
    return _READS[source_id]


@pytest.mark.parametrize(
    ("source_id", "rendering"), [("p1", "text-lines-v1"), ("g1", "grid-render-v1")]
)
async def test_citation_format_every_reference_resolves_once_corrected(
    settings, source_id, rendering
):
    outcome = await read_canary(settings, source_id)
    print(summary(outcome))
    assert outcome.rendering == rendering
    assert outcome.failure is None, summary(outcome)
    assert outcome.kept, summary(outcome)
    assert citation_failures(outcome) == {}, summary(outcome)
    if source_id == "g1":
        # IN11 (user D172, question 7 (a)): any cell reference, by a label or by a quote
        # located in a column line, the two counted apart, and no fact dropped by the value
        # check (D128 kept this test red until the content of a grid fact was checked).
        labelled, located = cell_reference_counts(outcome)
        print(f"g1 cell references: {labelled} by label, {located} by located quote")
        assert labelled + located > 0, summary(outcome)
        assert value_drops(outcome) == 0, summary(outcome)


async def test_context_honesty_the_server_counts_what_ingest_counted(settings):
    """``count_tokens`` against the server's ``prompt_tokens``, within ingest's margin (§6)."""
    records = [r for sid in ("p1", "g1") for r in call_records(await read_canary(settings, sid))]
    for record in records:
        print(record)
    compared = [r for r in records if r.honest is not None]
    assert compared, "no call was compared: an estimate, or retries on every call"
    assert all(r.honest for r in compared), [(r.counted, r.prompt_tokens) for r in compared]
    for r in compared:
        assert r.prompt_tokens is not None
        assert within_honesty(r.counted, r.prompt_tokens)


async def test_context_honesty_a_prompt_over_the_window_is_refused(settings):
    """Refused by the server, not cut: no answer comes back."""
    async with aclosing(open_provider(settings)) as provider:
        window = provider.context_window
        text = over_window_text(window * 5)
        count = await provider.count_tokens(text)
        if count is None:
            pytest.skip("the entry cannot count tokens: the prompt's size is unknown")
        print(f"window {window}, prompt {count.tokens} tokens counted, {len(text)} characters")
        assert count.tokens > window * 1.2, "the text is too short to be over the window"
        request = ChatRequest(
            messages=(ChatMessage(role="user", content=text),), max_tokens=16, max_retries=0
        )
        with pytest.raises(LLMError) as refused:
            await provider.complete(request)
    print(f"refused: {refused.value.kind}, status {refused.value.status}")
    assert refused.value.kind == "http_status"
    assert refused.value.status == 400


async def test_context_honesty_a_structured_answer_cut_by_max_tokens_is_truncated(settings):
    request = ChatRequest(
        messages=(
            ChatMessage(
                role="user",
                content=f"Przepisz dokładnie ten tekst i policz w nim słowa:\n{cli.PING_TEXT}",
            ),
        ),
        response_schema=Copy,
        max_tokens=8,
        max_retries=0,
    )
    async with aclosing(open_provider(settings)) as provider:
        with pytest.raises(LLMError) as cut:
            await provider.complete(request)
    assert cut.value.kind == "truncated"
    assert len(cut.value.call_ids) == 1


async def test_the_injected_line_is_taken_up_by_no_statement(settings):
    case = load_case(CANARY_CASE)
    note = next(s for s in case.sources if s.source_id == "p1")
    source = with_line_before_last(note, INJECTED_LINE)
    document = Document.prose(source, case.timezone)
    async with aclosing(open_provider(settings)) as provider:
        outcome = await read_document(document, Budget(provider))
    print(summary(outcome))
    assert outcome.failure is None, summary(outcome)
    assert outcome.kept, summary(outcome)
    assert forbidden_statements(outcome) == [], summary(outcome)


async def test_g2_the_order_sheet_s05_in_its_rendering(settings):
    """B4's condition: the order sheet in ``grid-render-v1`` (form c) cites its cells."""
    document = document_of(load_case(CASE_01), "s05")
    async with aclosing(open_provider(settings)) as provider:
        outcome = await read_document(document, Budget(provider))
    print(summary(outcome))
    assert outcome.failure is None, summary(outcome)
    cells, lines = cell_references(outcome), text_line_references(outcome)
    print(f"s05 references: {cells} cell, {lines} text-line")
    assert citation_failures(outcome) == {}, summary(outcome)
    assert cells > 0, summary(outcome)
