"""Packages 0.3 and 0.4: the provider contract and the OpenAI-compatible adapter on a fake
server, and the call-log record each call leaves; package 1.4 (ingest step 4): the token
count through the server's /tokenize."""

import asyncio
import hashlib
import json
import socket
from datetime import date, timedelta

import httpx
import pytest
from pydantic import BaseModel, Field, SecretStr, ValidationError

from hugin.calllog import CallLogError, JsonlCallLog, pair_entries
from hugin.core.egress import AllowList, EgressBlocked
from hugin.provider import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    LLMError,
    ModelEntry,
    TokenCount,
    fallback_token_count,
    openai_compat,
)
from hugin.provider.openai_compat import OpenAICompatProvider

pytestmark = pytest.mark.unit

ENDPOINT = "http://127.0.0.1:8081/v1"
ALLOW = AllowList.parse(["127.0.0.1:8081"])
VERSION = "c" * 64
PANGRAM = "Zażółć gęślą jaźń. ZAŻÓŁĆ GĘŚLĄ JAŹŃ."


def make_entry(**changes):
    fields = {
        "id": "test-model",
        "served_name": "served-test-model",
        "endpoint": ENDPOINT,
        "context_window": 32768,
        "adapter": "openai_compat",
        "modes": ["chat", "json_schema"],
        "quirks": ["strip_think"],
    }
    fields.update(changes)
    return ModelEntry.model_validate({key: value for key, value in fields.items() if value})


def completion(content, *, finish_reason="stop", prompt_tokens=11, completion_tokens=7):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


class FakeServer:
    """Answers each request with the next scripted answer and keeps every request."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests: list[httpx.Request] = []
        self.responses: list[httpx.Response] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        response = (
            answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer)
        )
        self.responses.append(response)
        return response

    @property
    def bodies(self):
        return [json.loads(request.content) for request in self.requests]


class RecordingCallLog:
    """Keeps every entry in memory; ``refuse`` names the kinds it fails on, as a full disk would."""

    def __init__(self, *, refuse=frozenset()):
        self.entries = []
        self.refuse = refuse

    async def append(self, entry):
        if entry.entry in self.refuse:
            raise CallLogError("call log /var/calllog/2026-10-20.jsonl: No space left on device")
        self.entries.append(entry)

    @property
    def calls(self):
        return pair_entries(self.entries)


def make_provider(server, entry=None, *, api_key=None, allow=ALLOW, calllog=None):
    return OpenAICompatProvider(
        entry or make_entry(),
        config_version=VERSION,
        allow=allow,
        calllog=calllog if calllog is not None else RecordingCallLog(),
        api_key=api_key,
        transport=httpx.MockTransport(server),
    )


def ask(text="Pytanie?", **fields):
    return ChatRequest(messages=(ChatMessage(role="user", content=text),), **fields)


class Finding(BaseModel):
    sentence: str
    word_count: int = Field(ge=0)


VALID = json.dumps({"sentence": PANGRAM, "word_count": 6}, ensure_ascii=False)


# --- Plain chat ----------------------------------------------------------------------


async def test_plain_answer_carries_text_and_metadata():
    server = FakeServer(completion(PANGRAM))
    provider = make_provider(server)
    response = await provider.complete(ask())
    await provider.aclose()

    assert response.text == PANGRAM
    assert response.parsed is None
    assert response.model_id == "test-model"
    assert response.config_version == VERSION
    assert response.finish_reason == "stop"
    assert (response.prompt_tokens, response.completion_tokens) == (11, 7)
    assert response.latency_ms >= 0
    assert len(response.call_ids) == 1
    assert len(response.call_id) == 32
    int(response.call_id, 16)


async def test_request_goes_to_chat_completions_with_the_served_name():
    server = FakeServer(completion("ok"))
    provider = make_provider(server)
    await provider.complete(ask("Pytanie?"))

    (request,) = server.requests
    assert request.method == "POST"
    assert str(request.url) == f"{ENDPOINT}/chat/completions"
    assert request.headers["Content-Type"] == "application/json"
    assert server.bodies == [
        {"model": "served-test-model", "messages": [{"role": "user", "content": "Pytanie?"}]}
    ]


async def test_limits_are_sent_only_when_set():
    server = FakeServer(completion("ok"))
    await make_provider(server).complete(ask(max_tokens=64, temperature=0))
    assert server.bodies[0]["max_tokens"] == 64
    assert server.bodies[0]["temperature"] == 0


async def test_polish_characters_go_out_as_utf8_and_come_back_intact():
    server = FakeServer(completion(PANGRAM))
    response = await make_provider(server).complete(ask(PANGRAM))
    assert PANGRAM.encode() in server.requests[0].content
    assert response.text == PANGRAM


async def test_key_is_sent_as_a_bearer_token():
    server = FakeServer(completion("ok"))
    await make_provider(server, api_key=SecretStr("test-key")).complete(ask())
    assert server.requests[0].headers["Authorization"] == "Bearer test-key"


async def test_no_key_no_authorization_header():
    server = FakeServer(completion("ok"))
    await make_provider(server).complete(ask())
    assert "Authorization" not in server.requests[0].headers


async def test_empty_content_is_an_empty_answer():
    server = FakeServer(completion(None))
    response = await make_provider(server).complete(ask())
    assert response.text == ""


async def test_truncated_plain_answer_is_returned_with_its_finish_reason():
    server = FakeServer(completion("Zdanie urwane w poł", finish_reason="length"))
    response = await make_provider(server).complete(ask(max_tokens=5))
    assert response.text == "Zdanie urwane w poł"
    assert response.finish_reason == "length"


# --- Structured output: validate-or-retry --------------------------------------------


async def test_structured_answer_is_parsed():
    server = FakeServer(completion(VALID))
    response = await make_provider(server).complete(ask(response_schema=Finding))

    assert response.parsed_as(Finding) == Finding(sentence=PANGRAM, word_count=6)
    body = server.bodies[0]
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "Finding", "schema": Finding.model_json_schema()},
    }


async def test_schema_instruction_becomes_the_system_message():
    server = FakeServer(completion(VALID))
    await make_provider(server).complete(ask(response_schema=Finding))
    first, user = server.bodies[0]["messages"]
    assert first["role"] == "system"
    assert '"word_count"' in first["content"]
    assert user == {"role": "user", "content": "Pytanie?"}


async def test_schema_instruction_extends_an_existing_system_message():
    server = FakeServer(completion(VALID))
    request = ChatRequest(
        messages=(
            ChatMessage(role="system", content="Jesteś asystentem."),
            ChatMessage(role="user", content="Pytanie?"),
        ),
        response_schema=Finding,
    )
    await make_provider(server).complete(request)
    messages = server.bodies[0]["messages"]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[0]["content"].startswith("Jesteś asystentem.\n\n")
    assert '"word_count"' in messages[0]["content"]


async def test_without_json_schema_mode_the_schema_is_asked_for_in_the_prompt_only():
    server = FakeServer(completion(VALID))
    provider = make_provider(server, make_entry(modes=["chat"]))
    response = await provider.complete(ask(response_schema=Finding))
    assert "response_format" not in server.bodies[0]
    assert '"word_count"' in server.bodies[0]["messages"][0]["content"]
    assert response.parsed_as(Finding).word_count == 6


async def test_invalid_json_then_valid_is_retried_with_the_validation_error():
    server = FakeServer(
        completion("{sentence: no quotes}", prompt_tokens=10, completion_tokens=4),
        completion(VALID, prompt_tokens=30, completion_tokens=9),
    )
    response = await make_provider(server).complete(ask(response_schema=Finding))

    assert response.parsed_as(Finding).sentence == PANGRAM
    assert len(response.call_ids) == 2
    assert len(set(response.call_ids)) == 2
    assert (response.prompt_tokens, response.completion_tokens) == (40, 13)
    *_, wrong, correction = server.bodies[1]["messages"]
    assert wrong == {"role": "assistant", "content": "{sentence: no quotes}"}
    assert correction["role"] == "user"
    assert "Invalid JSON" in correction["content"]


async def test_schema_mismatch_names_the_field_in_the_retry():
    server = FakeServer(
        completion('{"sentence": "x", "word_count": -1}'),
        completion(VALID),
    )
    await make_provider(server).complete(ask(response_schema=Finding))
    correction = server.bodies[1]["messages"][-1]["content"]
    assert "- word_count: Input should be greater than or equal to 0" in correction
    # The model's own wrong value is not echoed back.
    assert "-1" not in correction


async def test_invalid_until_the_retries_run_out_raises():
    server = FakeServer(*(completion("nie JSON") for _ in range(3)))
    with pytest.raises(LLMError) as caught:
        await make_provider(server).complete(ask(response_schema=Finding, max_retries=2))
    assert caught.value.kind == "invalid_output"
    assert len(server.requests) == 3
    assert caught.value.call_id is not None
    assert caught.value.call_id in str(caught.value)


async def test_no_retries_means_one_attempt():
    server = FakeServer(completion("nie JSON"))
    with pytest.raises(LLMError, match="invalid_output"):
        await make_provider(server).complete(ask(response_schema=Finding, max_retries=0))
    assert len(server.requests) == 1


async def test_truncated_structured_answer_is_not_retried():
    server = FakeServer(completion('{"sentence": "Zaż', finish_reason="length"))
    with pytest.raises(LLMError) as caught:
        await make_provider(server).complete(ask(response_schema=Finding))
    assert caught.value.kind == "truncated"
    assert len(server.requests) == 1


# --- Quirks --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "text"),
    [
        ("<think>\nRozważam.\n</think>\n\nOdpowiedź.", "Odpowiedź."),
        # The template opened the thought in the prompt: only the close tag comes back.
        ("Rozważam.\n</think>\n\nOdpowiedź.", "Odpowiedź."),
        ("<think>Pierwsza.</think><think>Druga.</think>Odpowiedź.", "Odpowiedź."),
        # Cut off while thinking: there is no answer.
        ("<think>\nRozważam bez końca", ""),
        ("Odpowiedź bez myślenia.", "Odpowiedź bez myślenia."),
        ("  Odpowiedź ze spacją.\n", "  Odpowiedź ze spacją.\n"),
    ],
)
async def test_strip_think_quirk(content, text):
    server = FakeServer(completion(content))
    response = await make_provider(server).complete(ask())
    assert response.text == text


async def test_without_the_quirk_the_text_is_verbatim():
    content = "<think>Rozważam.</think>Odpowiedź."
    server = FakeServer(completion(content))
    response = await make_provider(server, make_entry(quirks=[])).complete(ask())
    assert response.text == content


async def test_thinking_is_stripped_before_validation():
    server = FakeServer(completion(f"<think>Liczę słowa.</think>\n{VALID}"))
    response = await make_provider(server).complete(ask(response_schema=Finding))
    assert response.parsed_as(Finding).word_count == 6


async def test_reasoning_content_is_not_the_answer():
    body = completion("Odpowiedź.")
    body["choices"][0]["message"]["reasoning_content"] = "Rozważam."
    response = await make_provider(FakeServer(body)).complete(ask())
    assert response.text == "Odpowiedź."


# --- Failures ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (httpx.ConnectError("refused"), "unreachable"),
        (httpx.RemoteProtocolError("closed"), "unreachable"),
        (httpx.ReadTimeout("slow"), "timeout"),
        (httpx.ConnectTimeout("slow"), "timeout"),
    ],
)
async def test_transport_failures_are_llm_errors(error, kind):
    with pytest.raises(LLMError) as caught:
        await make_provider(FakeServer(error)).complete(ask())
    assert caught.value.kind == kind
    assert caught.value.call_id is not None
    assert isinstance(caught.value.__cause__, httpx.HTTPError)


async def test_error_status_names_the_status_and_type_but_not_the_message():
    error = {
        "error": {
            "code": 400,
            "type": "exceed_context_size_error",
            "message": "request exceeds the context: Zażółć gęślą jaźń",
        }
    }
    server = FakeServer(httpx.Response(400, json=error))
    with pytest.raises(LLMError) as caught:
        await make_provider(server).complete(ask())
    assert caught.value.kind == "http_status"
    assert caught.value.status == 400
    assert "HTTP 400 (exceed_context_size_error)" in str(caught.value)
    assert "Zażółć" not in str(caught.value)


async def test_error_status_without_a_json_body():
    server = FakeServer(httpx.Response(502, text="Bad Gateway"))
    with pytest.raises(LLMError, match=r"http_status: HTTP 502 \(call"):
        await make_provider(server).complete(ask())


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"text": "legacy completion"}]}),
        httpx.Response(200, json=["a", "list"]),
    ],
)
async def test_unexpected_response_shape_is_a_bad_response(response):
    with pytest.raises(LLMError) as caught:
        await make_provider(FakeServer(response)).complete(ask())
    assert caught.value.kind == "bad_response"


# --- Egress --------------------------------------------------------------------------


def test_endpoint_outside_the_allow_list_is_refused_before_any_client():
    server = FakeServer()
    with pytest.raises(EgressBlocked) as caught:
        make_provider(server, allow=AllowList.parse(["127.0.0.1:9999"]))
    assert caught.value.target == "127.0.0.1:8081"
    assert server.requests == []


def test_empty_allow_list_refuses_everything():
    with pytest.raises(EgressBlocked):
        make_provider(FakeServer(), allow=AllowList())


def test_endpoint_by_name_is_refused():
    entry = make_entry(endpoint="http://localhost:8081/v1")
    with pytest.raises(EgressBlocked) as caught:
        make_provider(FakeServer(), entry)
    assert caught.value.target == "name:localhost"


def test_ipv6_endpoint_is_checked_in_allow_list_spelling():
    entry = make_entry(endpoint="http://[::1]:8081/v1")
    make_provider(FakeServer(), entry, allow=AllowList.parse(["[::1]:8081"]))
    with pytest.raises(EgressBlocked) as caught:
        make_provider(FakeServer(), entry)
    assert caught.value.target == "[::1]:8081"


def test_default_port_of_the_scheme_is_checked():
    entry = make_entry(endpoint="https://10.0.0.2/v1")
    make_provider(FakeServer(), entry, allow=AllowList.parse(["10.0.0.2:443"]))
    with pytest.raises(EgressBlocked):
        make_provider(FakeServer(), entry, allow=AllowList.parse(["10.0.0.2:80"]))


def test_socket_must_be_on_the_allow_list(tmp_path):
    path = tmp_path / "llm.sock"
    entry = make_entry(endpoint=None, socket=str(path))
    make_provider(FakeServer(), entry, allow=AllowList.parse([f"unix:{path}"]))
    with pytest.raises(EgressBlocked) as caught:
        make_provider(FakeServer(), entry)
    assert caught.value.target == f"unix:{path}"


@pytest.mark.parametrize("variable", ["HTTP_PROXY", "http_proxy", "ALL_PROXY"])
async def test_ambient_proxy_variables_do_not_reroute_the_call(monkeypatch, variable):
    """Real transport, connect recorded and refused: the call goes to the endpoint only."""
    monkeypatch.setenv(variable, "http://127.0.0.1:3128")
    targets = []

    def connect(sock, address):
        targets.append(address)
        raise ConnectionRefusedError(address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    provider = OpenAICompatProvider(
        make_entry(), config_version=VERSION, allow=ALLOW, calllog=RecordingCallLog()
    )
    with pytest.raises(LLMError, match="unreachable"):
        await provider.complete(ask())
    await provider.aclose()
    assert targets
    assert {address[:2] for address in targets} == {("127.0.0.1", 8081)}


async def test_hook_refusal_wrapped_in_an_exception_group_comes_out_plain():
    refusal = EgressBlocked("socket.connect", "127.0.0.1:8081")
    group = ExceptionGroup("happy eyeballs", [ExceptionGroup("inner", [refusal])])
    with pytest.raises(EgressBlocked) as caught:
        await make_provider(FakeServer(group)).complete(ask())
    assert caught.value is refusal


async def test_other_exception_groups_are_not_swallowed():
    group = ExceptionGroup("other", [ValueError("x")])
    with pytest.raises(ExceptionGroup):
        await make_provider(FakeServer(group)).complete(ask())


# --- A real unix socket (the transport the jail uses) --------------------------------


async def test_real_unix_socket_round_trip_without_a_name_lookup(tmp_path):
    """No mock transport: httpx over AF_UNIX. The unit-test block refuses any name lookup
    and any TCP connect, so this also shows that ``localhost`` in the URL is never resolved."""
    path = tmp_path / "llm.sock"
    seen: list[bytes] = []
    reply = json.dumps(completion(PANGRAM), ensure_ascii=False).encode()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        length = next(
            int(line.split(b":")[1])
            for line in head.split(b"\r\n")
            if line.lower().startswith(b"content-length:")
        )
        seen.append(head + await reader.readexactly(length))
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(reply)}\r\n\r\n".encode()
            + reply
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_unix_server(handle, path=str(path))
    entry = make_entry(endpoint=None, socket=str(path))
    provider = OpenAICompatProvider(
        entry,
        config_version=VERSION,
        allow=AllowList.parse([f"unix:{path}"]),
        calllog=RecordingCallLog(),
    )
    try:
        response = await provider.complete(ask(PANGRAM))
    finally:
        await provider.aclose()
        server.close()
        await server.wait_closed()

    assert response.text == PANGRAM
    assert seen[0].startswith(b"POST /v1/chat/completions HTTP/1.1\r\n")
    assert PANGRAM.encode() in seen[0]


def test_unit_block_is_active_here():
    """Positive control for the test above: a TCP connect in this module does raise."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock, pytest.raises(RuntimeError):
        sock.connect(("127.0.0.1", 9))


# --- Call log (0.4): each HTTP request written ahead, then its outcome -----------------


async def test_a_call_leaves_its_request_and_outcome_with_the_bytes_sent_and_received():
    log = RecordingCallLog()
    server = FakeServer(completion(PANGRAM))
    response = await make_provider(server, calllog=log).complete(ask(PANGRAM))

    assert [entry.entry for entry in log.entries] == ["request", "outcome"]
    (call,) = log.calls
    request, outcome = call.request, call.outcome
    sent, received = server.requests[0].content, server.responses[0].content
    assert call.call_id == response.call_id
    assert (request.model_id, request.config_version) == ("test-model", VERSION)
    assert (request.adapter, request.endpoint) == ("openai_compat", ENDPOINT)
    assert request.body.raw() == sent
    assert request.body.sha256 == hashlib.sha256(sent).hexdigest()
    assert PANGRAM in request.body.text
    assert outcome.body.raw() == received
    assert outcome.body.sha256 == hashlib.sha256(received).hexdigest()
    assert (outcome.status, outcome.error, outcome.http_status) == ("ok", None, 200)
    assert outcome.finish_reason == "stop"
    assert (outcome.prompt_tokens, outcome.completion_tokens) == (11, 7)
    assert 0 <= outcome.latency_ms <= response.latency_ms
    assert request.started_at == outcome.started_at
    assert request.started_at.utcoffset() == timedelta(0)


async def test_the_request_is_on_record_before_it_is_sent():
    log = RecordingCallLog()
    stored_when_sent = []

    def handler(request):
        stored_when_sent.append([(entry.entry, entry.body.raw()) for entry in log.entries])
        return httpx.Response(200, json=completion("ok"))

    provider = make_provider(handler, calllog=log)
    await provider.complete(ask(PANGRAM))
    sent = log.calls[0].request.body.raw()
    assert stored_when_sent == [[("request", sent)]]


async def test_nothing_is_sent_when_the_request_cannot_be_stored():
    server = FakeServer(completion(PANGRAM))
    log = RecordingCallLog(refuse={"request"})
    with pytest.raises(CallLogError, match="No space left"):
        await make_provider(server, calllog=log).complete(ask())
    assert server.requests == []
    assert log.entries == []


async def test_no_answer_is_returned_when_its_outcome_cannot_be_stored():
    server = FakeServer(completion(PANGRAM))
    log = RecordingCallLog(refuse={"outcome"})
    with pytest.raises(CallLogError, match="No space left"):
        await make_provider(server, calllog=log).complete(ask())
    # The request went out and is on record; how it ended is not.
    (call,) = log.calls
    assert call.outcome is None
    assert call.request.body.raw() == server.requests[0].content


async def test_a_failing_call_log_is_reported_over_the_call_error():
    server = FakeServer(httpx.ConnectError("refused"))
    with pytest.raises(CallLogError) as caught:
        await make_provider(server, calllog=RecordingCallLog(refuse={"outcome"})).complete(ask())
    assert isinstance(caught.value.__context__, LLMError)


async def test_the_key_is_not_in_the_call_log():
    log = RecordingCallLog()
    server = FakeServer(completion("ok"))
    await make_provider(server, api_key=SecretStr("test-key-4f1d"), calllog=log).complete(ask())
    assert server.requests[0].headers["Authorization"] == "Bearer test-key-4f1d"
    for entry in log.entries:
        assert "test-key-4f1d" not in entry.model_dump_json()


async def test_a_socket_endpoint_is_recorded_by_its_path(tmp_path):
    path = tmp_path / "llm.sock"
    log = RecordingCallLog()
    entry = make_entry(endpoint=None, socket=str(path))
    provider = make_provider(
        FakeServer(completion("ok")), entry, allow=AllowList.parse([f"unix:{path}"]), calllog=log
    )
    await provider.complete(ask())
    assert log.calls[0].request.endpoint == f"unix:{path}"


async def test_the_outcome_keeps_what_the_answer_drops():
    body = completion("<think>Rozważam.</think>Odpowiedź.")
    body["choices"][0]["message"]["reasoning_content"] = "Myśl serwera."
    log = RecordingCallLog()
    response = await make_provider(FakeServer(body), calllog=log).complete(ask())
    assert response.text == "Odpowiedź."
    raw = log.calls[0].outcome.body.text
    assert "<think>Rozważam.</think>" in raw
    assert "Myśl serwera." in raw


async def test_validate_or_retry_leaves_one_call_per_attempt():
    log = RecordingCallLog()
    server = FakeServer(completion("{sentence: no quotes}"), completion(VALID))
    response = await make_provider(server, calllog=log).complete(ask(response_schema=Finding))

    first, second = log.calls
    assert (first.call_id, second.call_id) == response.call_ids
    assert first.outcome.status == "schema_invalid"
    assert first.outcome.error.startswith("- (whole answer): Invalid JSON")
    assert (second.outcome.status, second.outcome.error) == ("ok", None)
    assert "does not validate against the JSON Schema" in second.request.body.text


async def test_retries_running_out_leave_every_attempt():
    log = RecordingCallLog()
    server = FakeServer(*(completion("nie JSON") for _ in range(3)))
    with pytest.raises(LLMError) as caught:
        await make_provider(server, calllog=log).complete(ask(response_schema=Finding))
    assert [call.outcome.status for call in log.calls] == ["schema_invalid"] * 3
    assert caught.value.call_id == log.calls[-1].call_id


async def test_a_truncated_structured_answer_is_recorded_with_its_tokens():
    log = RecordingCallLog()
    server = FakeServer(completion('{"sentence": "Zaż', finish_reason="length"))
    with pytest.raises(LLMError, match="truncated") as caught:
        await make_provider(server, calllog=log).complete(ask(response_schema=Finding))
    (call,) = log.calls
    assert call.outcome.status == "truncated"
    assert call.outcome.error == str(caught.value)
    assert (call.outcome.finish_reason, call.outcome.completion_tokens) == ("length", 7)
    assert call.outcome.body.raw() == server.responses[0].content


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (httpx.ConnectError("refused"), "unreachable"),
        (httpx.ReadTimeout("slow"), "timeout"),
    ],
)
async def test_a_transport_failure_leaves_an_outcome_with_the_error(error, status):
    log = RecordingCallLog()
    server = FakeServer(error)
    with pytest.raises(LLMError) as caught:
        await make_provider(server, calllog=log).complete(ask(PANGRAM))
    (call,) = log.calls
    assert call.call_id == caught.value.call_id
    assert (call.outcome.status, call.outcome.error) == (status, str(caught.value))
    assert (call.outcome.body, call.outcome.http_status) == (None, None)
    # What was sent is on record even though no answer came.
    assert call.request.body.raw() == server.requests[0].content


async def test_an_error_status_is_recorded_with_the_servers_body():
    """The server's message may quote the request: it stays out of the exception and the
    application log, and goes to the call log, the store meant for it."""
    error = {"error": {"type": "exceed_context_size_error", "message": f"za długie: {PANGRAM}"}}
    log = RecordingCallLog()
    with pytest.raises(LLMError) as caught:
        await make_provider(FakeServer(httpx.Response(400, json=error)), calllog=log).complete(
            ask()
        )
    (call,) = log.calls
    assert (call.outcome.status, call.outcome.http_status) == ("http_status", 400)
    assert PANGRAM in call.outcome.body.text
    assert PANGRAM not in str(caught.value)


async def test_a_non_utf8_answer_is_recorded_byte_for_byte():
    content = b"\xff\xfe" + "błąd".encode("cp1250")
    log = RecordingCallLog()
    with pytest.raises(LLMError, match="bad_response"):
        await make_provider(FakeServer(httpx.Response(200, content=content)), calllog=log).complete(
            ask()
        )
    (call,) = log.calls
    assert call.outcome.status == "bad_response"
    assert call.outcome.body.encoding == "base64"
    assert call.outcome.body.raw() == content


async def test_a_hook_refusal_is_recorded_as_egress_blocked():
    refusal = EgressBlocked("socket.connect", "127.0.0.1:8081")
    log = RecordingCallLog()
    with pytest.raises(EgressBlocked):
        await make_provider(
            FakeServer(ExceptionGroup("eyeballs", [refusal])), calllog=log
        ).complete(ask())
    (call,) = log.calls
    assert call.outcome.status == "egress_blocked"
    assert call.outcome.error == str(refusal)
    assert call.outcome.body is None


async def test_an_unexpected_exception_is_recorded_and_raised():
    log = RecordingCallLog()
    with pytest.raises(ExceptionGroup):
        await make_provider(
            FakeServer(ExceptionGroup("other", [ValueError("x")])), calllog=log
        ).complete(ask())
    assert log.calls[0].outcome.status == "error"
    assert log.calls[0].outcome.error.startswith("ExceptionGroup: other")


async def test_a_cancelled_call_is_recorded():
    async def hang(request):
        await asyncio.Event().wait()

    log = RecordingCallLog()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(make_provider(hang, calllog=log).complete(ask()), timeout=0.05)
    (call,) = log.calls
    outcome = call.outcome
    assert (outcome.status, outcome.error, outcome.body) == ("cancelled", "CancelledError", None)


async def test_calls_reach_a_jsonl_call_log(tmp_path):
    log = JsonlCallLog(tmp_path)
    server = FakeServer(completion(PANGRAM), completion(VALID))
    first = await make_provider(server, calllog=log).complete(ask())
    second = await make_provider(server, calllog=log).complete(ask(response_schema=Finding))
    (path,) = tmp_path.glob("*.jsonl")
    calls = log.read(date.fromisoformat(path.stem))
    assert [call.call_id for call in calls] == [first.call_id, second.call_id]
    assert all(call.outcome.status == "ok" for call in calls)


# --- Contract types ------------------------------------------------------------------


def test_request_needs_a_message():
    with pytest.raises(ValidationError):
        ChatRequest(messages=())


@pytest.mark.parametrize(
    "fields", [{"max_retries": -1}, {"max_retries": 6}, {"max_tokens": 0}, {"temperature": 3}]
)
def test_request_limits_are_bounded(fields):
    with pytest.raises(ValidationError):
        ask(**fields)


def test_response_schema_must_be_a_pydantic_model():
    with pytest.raises(ValidationError):
        ask(response_schema=dict)


def test_parsed_as_checks_the_type():
    class Other(BaseModel):
        x: int

    response = ChatResponse(
        text=VALID,
        parsed=Finding(sentence=PANGRAM, word_count=6),
        model_id="m",
        config_version=VERSION,
        finish_reason="stop",
        latency_ms=1,
        call_ids=("a" * 32,),
    )
    assert response.parsed_as(Finding).word_count == 6
    with pytest.raises(TypeError, match="Other"):
        response.parsed_as(Other)
    assert response.model_dump()["parsed"] == {"sentence": PANGRAM, "word_count": 6}


# --- Token count (1.4, ingest step 4): /tokenize on the server's root -------------------

TOKENIZE = make_entry(modes=["chat", "json_schema", "tokenize"])


def tokens(count):
    return {"tokens": list(range(1000, 1000 + count))}


async def test_count_posts_the_text_to_tokenize_on_the_servers_root():
    server = FakeServer(tokens(13))
    count = await make_provider(server, TOKENIZE).count_tokens(PANGRAM)
    assert count is not None
    assert count.tokens == 13
    (request,) = server.requests
    assert request.method == "POST"
    # Beside /v1, not under it; nothing in the query string (the router refuses ?model=).
    assert str(request.url) == "http://127.0.0.1:8081/tokenize"
    assert request.url.query == b""
    assert json.loads(request.content) == {
        "model": "served-test-model",
        "content": PANGRAM,
        "add_special": False,
    }
    assert PANGRAM.encode() in request.content


async def test_count_keeps_a_path_before_v1():
    entry = make_entry(endpoint="http://127.0.0.1:8081/llm/v1/", modes=["tokenize"])
    server = FakeServer(tokens(2))
    await make_provider(server, entry).count_tokens("ab")
    assert server.requests[0].url.path == "/llm/tokenize"


async def test_count_over_a_socket_goes_to_the_root_path(tmp_path):
    path = tmp_path / "llm.sock"
    entry = make_entry(endpoint=None, socket=str(path), modes=["tokenize"])
    server = FakeServer(tokens(3))
    provider = make_provider(server, entry, allow=AllowList.parse([f"unix:{path}"]))
    count = await provider.count_tokens("abc")
    assert count is not None
    assert count.tokens == 3
    assert str(server.requests[0].url) == "http://localhost/tokenize"


async def test_count_for_any_entry_names_its_served_name():
    # The retrieval token counter (1.6) counts in an embedder's tokenizer: an entry with only
    # the tokenize mode is enough.
    entry = make_entry(id="embedder-x", served_name="served-embedder-x", modes=["tokenize"])
    server = FakeServer(tokens(5))
    count = await make_provider(server, entry).count_tokens("tekst")
    assert count is not None
    assert count.tokens == 5
    assert server.bodies[0]["model"] == "served-embedder-x"


async def test_count_sends_the_key():
    server = FakeServer(tokens(1))
    await make_provider(server, TOKENIZE, api_key=SecretStr("test-key-4f1d")).count_tokens("a")
    assert server.requests[0].headers["Authorization"] == "Bearer test-key-4f1d"


async def test_count_of_an_empty_text():
    server = FakeServer({"tokens": []})
    count = await make_provider(server, TOKENIZE).count_tokens("")
    assert count is not None
    assert count.tokens == 0


async def test_without_the_mode_there_is_no_count_and_no_call():
    server = FakeServer()
    log = RecordingCallLog()
    assert await make_provider(server, calllog=log).count_tokens(PANGRAM) is None
    assert server.requests == []
    assert log.entries == []


async def test_a_count_is_in_the_call_log_as_a_tokenize_call():
    log = RecordingCallLog()
    server = FakeServer(tokens(13))
    await make_provider(server, TOKENIZE, calllog=log).count_tokens(PANGRAM)
    (call,) = log.calls
    request, outcome = call.request, call.outcome
    assert request.operation == "tokenize"
    assert (request.model_id, request.config_version) == ("test-model", VERSION)
    # The configured address, as for a chat call; the operation says which path.
    assert (request.adapter, request.endpoint) == ("openai_compat", ENDPOINT)
    assert request.body.raw() == server.requests[0].content
    assert outcome.body.raw() == server.responses[0].content
    assert (outcome.status, outcome.error, outcome.http_status) == ("ok", None, 200)
    assert (outcome.finish_reason, outcome.prompt_tokens, outcome.completion_tokens) == (
        None,
        None,
        None,
    )
    assert request.started_at == outcome.started_at


async def test_a_chat_call_is_in_the_call_log_as_a_chat_call():
    log = RecordingCallLog()
    await make_provider(FakeServer(completion("ok")), TOKENIZE, calllog=log).complete(ask())
    assert log.calls[0].request.operation == "chat"


async def test_a_count_is_on_record_before_it_is_sent_and_not_sent_without_it():
    log = RecordingCallLog()
    stored_when_sent = []

    def handler(request):
        stored_when_sent.append([entry.entry for entry in log.entries])
        return httpx.Response(200, json=tokens(1))

    await make_provider(handler, TOKENIZE, calllog=log).count_tokens("a")
    assert stored_when_sent == [["request"]]

    server = FakeServer(tokens(1))
    refusing = RecordingCallLog(refuse={"request"})
    with pytest.raises(CallLogError):
        await make_provider(server, TOKENIZE, calllog=refusing).count_tokens("a")
    assert server.requests == []


async def test_no_count_is_returned_when_its_outcome_cannot_be_stored():
    log = RecordingCallLog(refuse={"outcome"})
    with pytest.raises(CallLogError):
        await make_provider(FakeServer(tokens(1)), TOKENIZE, calllog=log).count_tokens("a")
    assert log.calls[0].outcome is None


async def test_a_server_without_tokenize_is_an_http_status_error():
    log = RecordingCallLog()
    server = FakeServer(httpx.Response(404, json={"error": {"type": "not_found_error"}}))
    with pytest.raises(LLMError) as caught:
        await make_provider(server, TOKENIZE, calllog=log).count_tokens(PANGRAM)
    assert (caught.value.kind, caught.value.status) == ("http_status", 404)
    assert "not_found_error" in str(caught.value)
    (call,) = log.calls
    assert (call.outcome.status, call.outcome.http_status) == ("http_status", 404)
    assert call.call_id == caught.value.call_id


@pytest.mark.parametrize(
    "answer",
    [
        {"tokens": [{"id": 1, "piece": "a"}]},  # with_pieces, which we do not ask for
        {"tokens": "1 2 3"},
        {"count": 3},
        completion("3"),
        # Review R4 M3: strict token ids, JSON integers that are not negative.
        {"tokens": ["1", "2"]},
        {"tokens": [True, False]},
        {"tokens": [1.0]},
        {"tokens": [1e3]},
        {"tokens": [-5, 10]},
        {"tokens": [1, None]},
    ],
)
async def test_an_answer_that_is_not_token_ids_is_a_bad_response(answer):
    log = RecordingCallLog()
    with pytest.raises(LLMError) as caught:
        await make_provider(FakeServer(answer), TOKENIZE, calllog=log).count_tokens("abc")
    assert caught.value.kind == "bad_response"
    assert log.calls[0].outcome.status == "bad_response"


async def test_a_non_json_count_answer_is_a_bad_response():
    server = FakeServer(httpx.Response(200, content=b"\xff not json"))
    with pytest.raises(LLMError, match="bad_response"):
        await make_provider(server, TOKENIZE).count_tokens("abc")


@pytest.mark.parametrize(
    ("error", "status"),
    [(httpx.ConnectError("refused"), "unreachable"), (httpx.ReadTimeout("slow"), "timeout")],
)
async def test_a_count_that_fails_in_transport_is_recorded(error, status):
    log = RecordingCallLog()
    with pytest.raises(LLMError) as caught:
        await make_provider(FakeServer(error), TOKENIZE, calllog=log).count_tokens(PANGRAM)
    assert caught.value.kind == status
    (call,) = log.calls
    assert (call.request.operation, call.outcome.status) == ("tokenize", status)


async def test_a_hook_refusal_of_a_count_comes_out_plain_and_is_recorded():
    refusal = EgressBlocked("socket.connect", "127.0.0.1:8081")
    log = RecordingCallLog()
    server = FakeServer(ExceptionGroup("eyeballs", [refusal]))
    with pytest.raises(EgressBlocked) as caught:
        await make_provider(server, TOKENIZE, calllog=log).count_tokens("a")
    assert caught.value is refusal
    assert log.calls[0].outcome.status == "egress_blocked"


async def test_counts_and_chat_calls_reach_a_jsonl_call_log(tmp_path):
    log = JsonlCallLog(tmp_path)
    server = FakeServer(tokens(4), completion(PANGRAM))
    provider = make_provider(server, TOKENIZE, calllog=log)
    await provider.count_tokens("abcd")
    await provider.complete(ask())
    (path,) = tmp_path.glob("*.jsonl")
    calls = log.read(date.fromisoformat(path.stem))
    assert [call.request.operation for call in calls] == ["tokenize", "chat"]
    assert [json.loads(line)["operation"] for line in path.read_text().splitlines()[::2]] == [
        "tokenize",
        "chat",
    ]


async def test_real_unix_socket_count_without_a_name_lookup(tmp_path):
    """The jail's transport: a count over AF_UNIX reaches POST /tokenize, not /v1/tokenize."""
    path = tmp_path / "llm.sock"
    seen: list[bytes] = []
    reply = json.dumps(tokens(7)).encode()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        length = next(
            int(line.split(b":")[1])
            for line in head.split(b"\r\n")
            if line.lower().startswith(b"content-length:")
        )
        seen.append(head + await reader.readexactly(length))
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(reply)}\r\n\r\n".encode()
            + reply
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_unix_server(handle, path=str(path))
    entry = make_entry(endpoint=None, socket=str(path), modes=["chat", "tokenize"])
    provider = OpenAICompatProvider(
        entry,
        config_version=VERSION,
        allow=AllowList.parse([f"unix:{path}"]),
        calllog=RecordingCallLog(),
    )
    try:
        count = await provider.count_tokens(PANGRAM)
    finally:
        await provider.aclose()
        server.close()
        await server.wait_closed()

    assert count is not None
    assert count.tokens == 7
    assert seen[0].startswith(b"POST /tokenize HTTP/1.1\r\n")
    assert b'"model": "served-test-model"' in seen[0]
    assert PANGRAM.encode() in seen[0]


@pytest.mark.parametrize("endpoint", ["http://127.0.0.1:8081", "http://127.0.0.1:8081/api"])
def test_mode_tokenize_needs_an_endpoint_ending_in_v1(endpoint):
    with pytest.raises(ValidationError, match="ends in /v1"):
        make_entry(endpoint=endpoint, modes=["chat", "tokenize"])
    # Without the mode such an endpoint stays allowed, as before.
    make_entry(endpoint=endpoint)


def test_modes_are_sorted_with_tokenize():
    assert make_entry(modes=["tokenize", "chat", "json_schema"]).modes == (
        "chat",
        "json_schema",
        "tokenize",
    )


@pytest.mark.parametrize(
    ("length", "estimate"), [(0, 0), (1, 1), (7, 5), (8, 6), (14, 10), (15, 11), (1400, 1000)]
)
def test_the_fallback_estimate_is_1_4_characters_per_token_rounded_up(length, estimate):
    # Exact arithmetic: 1400 / 1.4 in floats is 1000.0000000000001, which would round to 1001.
    assert fallback_token_count("ż" * length) == estimate
    assert estimate * 7 >= length * 5 > (estimate - 1) * 7


async def test_strict_token_ids_still_take_large_ids_and_ignore_other_fields():
    server = FakeServer({"tokens": [0, 151643, 10**12], "pieces": None})
    count = await make_provider(server, TOKENIZE).count_tokens("abc")
    assert count is not None
    assert count.tokens == 3


# --- Requests refused before any call (review R4 M4, M5) --------------------------------


async def test_an_entry_without_the_chat_mode_refuses_a_chat_request():
    entry = make_entry(id="embedder-x", modes=["tokenize"])
    server = FakeServer(completion("ok"))
    log = RecordingCallLog()
    with pytest.raises(LLMError) as caught:
        await make_provider(server, entry, calllog=log).complete(ask())
    assert caught.value.kind == "bad_request"
    assert "embedder-x does not list the mode chat" in str(caught.value)
    assert caught.value.call_id is None
    assert caught.value.call_ids == ()
    assert (server.requests, log.entries) == ([], [])


@pytest.mark.parametrize("operation", ["chat", "tokenize"])
async def test_a_lone_surrogate_is_refused_before_the_request_entry(operation):
    # Text the loader cannot give (strict UTF-8), but a caller could: there are no bytes to
    # send or to log, so there is no call.
    text = "Zażółć \ud800 jaźń"
    server = FakeServer(tokens(1), completion("ok"))
    log = RecordingCallLog()
    provider = make_provider(server, TOKENIZE, calllog=log)
    call = provider.complete(ask(text)) if operation == "chat" else provider.count_tokens(text)
    with pytest.raises(LLMError) as caught:
        await call
    assert caught.value.kind == "bad_request"
    assert "not valid Unicode" in str(caught.value)
    assert "jaźń" not in str(caught.value)
    assert isinstance(caught.value.__cause__, UnicodeEncodeError)
    assert caught.value.call_ids == ()
    assert (server.requests, log.entries) == ([], [])


# --- Call ids on a count and on LLMError (user decision P10, 2026-11-12) ----------------


def logged_ids(log):
    return tuple(call.call_id for call in log.calls)


async def test_a_count_carries_the_id_of_its_call():
    log = RecordingCallLog()
    count = await make_provider(FakeServer(tokens(13)), TOKENIZE, calllog=log).count_tokens(PANGRAM)
    assert count == TokenCount(tokens=13, call_id=log.calls[0].call_id)
    assert log.calls[0].request.operation == "tokenize"


async def test_each_count_is_one_call_with_its_own_id():
    log = RecordingCallLog()
    provider = make_provider(FakeServer(tokens(1), tokens(2), tokens(3)), TOKENIZE, calllog=log)
    counts = [await provider.count_tokens(text) for text in ("a", "ab", "a")]
    assert [count.tokens for count in counts if count is not None] == [1, 2, 3]
    # The same text counted twice is two calls: the provider keeps nothing between requests.
    assert tuple(count.call_id for count in counts if count is not None) == logged_ids(log)
    assert len(set(logged_ids(log))) == 3


def test_a_count_needs_its_call_id():
    with pytest.raises(ValidationError):
        TokenCount(tokens=3)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        TokenCount(tokens=-1, call_id="a" * 32)


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(500, json={"error": {"type": "server_error"}}),
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
        {"tokens": "1 2 3"},
    ],
)
async def test_a_failed_count_carries_the_id_of_its_call(answer):
    log = RecordingCallLog()
    with pytest.raises(LLMError) as caught:
        await make_provider(FakeServer(answer), TOKENIZE, calllog=log).count_tokens(PANGRAM)
    assert caught.value.call_ids == logged_ids(log)
    assert len(caught.value.call_ids) == 1
    assert caught.value.call_id == log.calls[0].call_id
    assert log.calls[0].outcome.error == str(caught.value)


@pytest.mark.parametrize(
    ("second", "kind"),
    [
        (httpx.Response(500, json={"error": {"type": "server_error"}}), "http_status"),
        (httpx.ConnectError("refused"), "unreachable"),
        (httpx.ReadTimeout("slow"), "timeout"),
        (httpx.Response(200, text="not json"), "bad_response"),
        (completion('{"sentence": "Zaż', finish_reason="length"), "truncated"),
    ],
)
async def test_an_error_on_a_retry_carries_every_attempt_in_order(second, kind):
    log = RecordingCallLog()
    server = FakeServer(completion("nie JSON"), second)
    with pytest.raises(LLMError) as caught:
        await make_provider(server, calllog=log).complete(ask(response_schema=Finding))
    error = caught.value
    assert error.kind == kind
    first, failed = log.calls
    assert error.call_ids == (first.call_id, failed.call_id)
    assert error.call_id == failed.call_id
    assert (first.outcome.status, failed.outcome.status) == ("schema_invalid", kind)
    assert f"(calls {first.call_id}, {failed.call_id})" in str(error)
    # The failed call's outcome records the error as the caller got it.
    assert failed.outcome.error == str(error)


@pytest.mark.parametrize("retries", [0, 1, 2, 5])
async def test_invalid_output_carries_every_attempt_in_order(retries):
    log = RecordingCallLog()
    server = FakeServer(*(completion("nie JSON") for _ in range(retries + 1)))
    with pytest.raises(LLMError) as caught:
        await make_provider(server, calllog=log).complete(
            ask(response_schema=Finding, max_retries=retries)
        )
    assert caught.value.kind == "invalid_output"
    assert caught.value.call_ids == logged_ids(log)
    assert len(caught.value.call_ids) == retries + 1
    assert [call.outcome.status for call in log.calls] == ["schema_invalid"] * (retries + 1)
    assert all(call_id in str(caught.value) for call_id in caught.value.call_ids)


async def test_an_error_on_the_first_attempt_names_that_call_only():
    log = RecordingCallLog()
    server = FakeServer(httpx.Response(503, text="busy"))
    with pytest.raises(LLMError) as caught:
        await make_provider(server, calllog=log).complete(ask(response_schema=Finding))
    (call,) = log.calls
    assert caught.value.call_ids == (call.call_id,)
    assert str(caught.value) == f"http_status: HTTP 503 (call {call.call_id})"


async def test_the_answer_carries_every_attempt_in_order():
    log = RecordingCallLog()
    server = FakeServer(completion("nie JSON"), completion("{}"), completion(VALID))
    response = await make_provider(server, calllog=log).complete(ask(response_schema=Finding))
    assert response.call_ids == logged_ids(log)
    assert len(response.call_ids) == 3


async def test_requests_do_not_share_call_ids():
    log = RecordingCallLog()
    provider = make_provider(
        FakeServer(tokens(1), completion("nie JSON"), completion(VALID), httpx.ConnectError("x")),
        TOKENIZE,
        calllog=log,
    )
    count = await provider.count_tokens("a")
    answer = await provider.complete(ask(response_schema=Finding))
    with pytest.raises(LLMError) as caught:
        await provider.complete(ask())
    assert count is not None
    first, second, third, fourth = logged_ids(log)
    assert count.call_id == first
    assert answer.call_ids == (second, third)
    assert caught.value.call_ids == (fourth,)


async def test_a_retry_refused_before_its_call_keeps_the_attempts_before_it(monkeypatch):
    # A retry prompt that cannot be encoded: unreachable from a real answer (the response is
    # parsed from strict JSON), so it is planted, to pin that no attempt is dropped.
    monkeypatch.setattr(openai_compat, "_retry_prompt", lambda _: "\ud800")
    log = RecordingCallLog()
    server = FakeServer(completion("nie JSON"), completion(VALID))
    with pytest.raises(LLMError) as caught:
        await make_provider(server, calllog=log).complete(ask(response_schema=Finding))
    assert caught.value.kind == "bad_request"
    assert caught.value.call_ids == logged_ids(log)
    assert len(server.requests) == len(log.calls) == 1


async def test_an_egress_refusal_on_a_retry_leaves_both_attempts_in_the_call_log():
    # EgressBlocked is not an LLMError and carries no call ids; the call log has both calls.
    refusal = EgressBlocked("socket.connect", "127.0.0.1:8081")
    log = RecordingCallLog()
    server = FakeServer(completion("nie JSON"), ExceptionGroup("eyeballs", [refusal]))
    with pytest.raises(EgressBlocked):
        await make_provider(server, calllog=log).complete(ask(response_schema=Finding))
    assert [call.outcome.status for call in log.calls] == ["schema_invalid", "egress_blocked"]


def test_llm_error_names_none_one_or_several_calls():
    assert str(LLMError("timeout", "ReadTimeout")) == "timeout: ReadTimeout"
    assert LLMError("timeout", "ReadTimeout").call_id is None
    one = LLMError("timeout", "ReadTimeout", call_ids=["a" * 32])
    assert (one.call_ids, one.call_id) == (("a" * 32,), "a" * 32)
    assert str(one) == f"timeout: ReadTimeout (call {'a' * 32})"
    several = LLMError("invalid_output", "no answer", call_ids=("a" * 32, "b" * 32))
    assert several.call_id == "b" * 32
    assert str(several) == f"invalid_output: no answer (calls {'a' * 32}, {'b' * 32})"
    assert several.status is None


# --- Call ids: further edges of P10 ---------------------------------------------------------


async def test_concurrent_counts_each_carry_the_id_of_their_own_call():
    # Two requests in flight at once on one provider must not mix their ids.
    log = RecordingCallLog()

    def server(request: httpx.Request) -> httpx.Response:
        content = json.loads(request.content)["content"]
        return httpx.Response(200, json=tokens(len(content)))

    provider = make_provider(server, TOKENIZE, calllog=log)
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    counts = await asyncio.gather(*(provider.count_tokens(text) for text in texts))
    by_id = {call.call_id: json.loads(call.request.body.text)["content"] for call in log.calls}
    assert len(by_id) == len(texts)
    for text, count in zip(texts, counts, strict=True):
        assert count is not None
        assert by_id[count.call_id] == text
        assert count.tokens == len(text)


async def test_concurrent_failed_requests_do_not_share_attempt_lists():
    log = RecordingCallLog()
    provider = make_provider(lambda _: httpx.Response(503, text="busy"), TOKENIZE, calllog=log)
    results = await asyncio.gather(
        provider.count_tokens("a"), provider.complete(ask()), return_exceptions=True
    )
    ids = [r.call_ids for r in results if isinstance(r, LLMError)]
    assert len(ids) == 2
    assert all(len(one) == 1 for one in ids)
    assert {one[0] for one in ids} == set(logged_ids(log))


async def test_an_error_on_the_third_attempt_names_all_three_in_order():
    log = RecordingCallLog()
    server = FakeServer(completion("nie JSON"), completion("{}"), httpx.Response(502, text="bad"))
    with pytest.raises(LLMError) as caught:
        await make_provider(server, calllog=log).complete(
            ask(response_schema=Finding, max_retries=2)
        )
    assert caught.value.kind == "http_status"
    assert caught.value.call_ids == logged_ids(log)
    assert [c.outcome.status for c in log.calls] == [
        "schema_invalid",
        "schema_invalid",
        "http_status",
    ]
    assert caught.value.call_id == log.calls[-1].call_id


async def test_a_plain_chat_answer_names_exactly_its_one_call():
    log = RecordingCallLog()
    response = await make_provider(FakeServer(completion("ok")), calllog=log).complete(ask())
    assert response.call_ids == logged_ids(log)
    assert len(response.call_ids) == 1


async def test_call_ids_of_counts_and_errors_find_their_entries_in_a_jsonl_call_log(tmp_path):
    log = JsonlCallLog(tmp_path)
    server = FakeServer(tokens(4), completion("nie JSON"), httpx.Response(500, text="x"))
    provider = make_provider(server, TOKENIZE, calllog=log)
    count = await provider.count_tokens("abcd")
    with pytest.raises(LLMError) as caught:
        await provider.complete(ask(response_schema=Finding))
    (path,) = tmp_path.glob("*.jsonl")
    stored = {c.request.call_id: c for c in log.read(date.fromisoformat(path.stem))}
    assert count is not None
    assert stored[count.call_id].request.operation == "tokenize"
    assert tuple(stored[i].request.operation for i in caught.value.call_ids) == ("chat", "chat")
    assert [stored[i].outcome.status for i in caught.value.call_ids] == [
        "schema_invalid",
        "http_status",
    ]
    assert set(stored) == {count.call_id, *caught.value.call_ids}
