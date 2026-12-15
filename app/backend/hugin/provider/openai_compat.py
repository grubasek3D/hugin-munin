"""The chat adapter: plain ``httpx`` to an OpenAI-compatible ``/v1/chat/completions``, and to
the server's ``/tokenize`` for a token count.

Everything chat-specific stays here: how a schema is forced, validate-or-retry, thinking
tags. The transport (TCP or unix socket, the allow-list, the model lock, the write-ahead
call and its call ids, the count) is ``hugin.provider.transport``, shared with the
embedding adapter. Callers see only the contract.
"""

import dataclasses
import json
import logging
import time
from collections.abc import Iterable
from typing import Any

import httpx
from pydantic import BaseModel, Field, SecretStr, ValidationError

from hugin.calllog import CallLog
from hugin.core.egress import AllowList
from hugin.provider.contract import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    LLMError,
    ModelEntry,
    TokenCount,
)
from hugin.provider.transport import ModelTransport, Recorded, ms_since

logger = logging.getLogger(__name__)

_COMPLETIONS = "chat/completions"
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


@dataclasses.dataclass(frozen=True, slots=True)
class _Answer:
    """What one HTTP call gave back, quirks already handled. With a schema asked for, either
    ``parsed`` or ``invalid`` is set."""

    text: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    parsed: BaseModel | None = None
    invalid: ValidationError | None = None


# The response shape we rely on, validated like any other boundary; extra fields
# (reasoning_content, timings) are ignored here.
class _Message(BaseModel):
    content: str | None = None


class _Choice(BaseModel):
    message: _Message
    finish_reason: str | None = None


class _Usage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class _Completion(BaseModel):
    choices: list[_Choice] = Field(min_length=1)
    usage: _Usage | None = None


class OpenAICompatProvider:
    """A ``ModelProvider`` for one registry entry, over one ``ModelTransport`` (one
    ``httpx.AsyncClient``, closed by ``aclose``).

    The entry's address is checked against the allow-list before the client exists.
    ``calllog`` gets every call. When it cannot store the request, nothing is sent; when it
    cannot store the outcome, its answer is not returned. Both raise ``CallLogError``.
    """

    def __init__(
        self,
        entry: ModelEntry,
        *,
        config_version: str,
        allow: AllowList,
        calllog: CallLog,
        api_key: SecretStr | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._transport = ModelTransport(
            entry,
            model_id=entry.id,
            config_version=config_version,
            adapter=entry.adapter,
            allow=allow,
            calllog=calllog,
            error=LLMError,
            api_key=api_key,
            transport=transport,
        )
        self.model_id = entry.id
        self.config_version = config_version
        self.context_window = entry.context_window
        self._entry = entry

    async def aclose(self) -> None:
        await self._transport.aclose()

    async def count_tokens(self, text: str) -> TokenCount | None:
        """Tokens of ``text`` from the server's ``/tokenize``, no special tokens added (the
        chat template's are the caller's margin), with the count's call id; None, with no
        call, when the entry does not list the mode ``tokenize``.

        Works for any registry entry with that mode: the body names the entry's served name.
        One call like a chat call: written ahead with the operation ``tokenize``, on the
        same address and allow-list; ``LLMError`` when the server fails or answers
        something other than token ids.
        """
        if "tokenize" not in self._entry.modes:
            return None
        calls: list[str] = []
        tokens = await self._transport.count(self._entry.served_name, text, calls=calls)
        (call_id,) = calls
        return TokenCount(tokens=tokens, call_id=call_id)

    async def complete(self, request: ChatRequest) -> ChatResponse:
        if "chat" not in self._entry.modes:
            # Before any call: an entry kept for counting only (an embedder) is no chat model.
            raise LLMError("bad_request", f"model {self.model_id} does not list the mode chat")
        started = time.perf_counter()
        calls: list[str] = []
        if request.response_schema is None:
            answer = await self._chat(self._body(request, list(request.messages)), calls)
            return self._response([answer], calls, started, parsed=None)
        return await self._complete_structured(request, request.response_schema, calls, started)

    async def _complete_structured(
        self, request: ChatRequest, schema: type[BaseModel], calls: list[str], started: float
    ) -> ChatResponse:
        """Validate-or-retry: re-prompt with the validation errors, then give up. Each attempt
        is a call of its own; ``calls`` gathers their ids in order."""
        messages = _with_schema_instruction(list(request.messages), schema)
        answers: list[_Answer] = []
        for retries_left in range(request.max_retries, -1, -1):
            answer = await self._chat(self._body(request, messages), calls, schema)
            answers.append(answer)
            if answer.invalid is None:
                return self._response(answers, calls, started, parsed=answer.parsed)
            logger.info(
                "model call %s: answer does not match %s, %d retries left",
                calls[-1],
                schema.__name__,
                retries_left,
            )
            messages = [
                *messages,
                ChatMessage(role="assistant", content=answer.text),
                ChatMessage(role="user", content=_retry_prompt(answer.invalid)),
            ]
        raise LLMError(
            "invalid_output",
            f"no answer matching {schema.__name__} after {len(answers)} attempts",
            call_ids=calls,
        )

    def _body(self, request: ChatRequest, messages: list[ChatMessage]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._entry.served_name,
            "messages": [message.model_dump() for message in messages],
        }
        if request.max_tokens is not None:
            body["max_tokens"] = request.max_tokens
        if request.temperature is not None:
            body["temperature"] = request.temperature
        schema = request.response_schema
        if schema is not None and "json_schema" in self._entry.modes:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
            }
        return body

    async def _chat(
        self, body: dict[str, Any], calls: list[str], schema: type[BaseModel] | None = None
    ) -> _Answer:
        """One chat completion; with a schema, the answer is validated inside the call, so its
        outcome entry records a schema-invalid or truncated answer as such."""
        check = None if schema is None else lambda answer: _validated(answer, schema)
        return await self._transport.call(
            "chat", _COMPLETIONS, body, self._read, check, calls=calls, record=_recorded
        )

    def _read(self, response: httpx.Response) -> _Answer:
        self._transport.refuse_error_status(response)
        try:
            completion = _Completion.model_validate_json(response.content)
        except ValidationError as exc:
            raise LLMError("bad_response", "not an OpenAI-style chat completion") from exc
        choice = completion.choices[0]
        text = choice.message.content or ""
        if "strip_think" in self._entry.quirks:
            text = _strip_think(text)
        usage = completion.usage or _Usage()
        return _Answer(
            text=text,
            finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
        )

    def _response(
        self, answers: list[_Answer], calls: list[str], started: float, *, parsed: BaseModel | None
    ) -> ChatResponse:
        last = answers[-1]
        return ChatResponse(
            text=last.text,
            parsed=parsed,
            model_id=self.model_id,
            config_version=self.config_version,
            finish_reason=last.finish_reason,
            latency_ms=ms_since(started),
            prompt_tokens=_total(answer.prompt_tokens for answer in answers),
            completion_tokens=_total(answer.completion_tokens for answer in answers),
            call_ids=tuple(calls),
        )


def _with_schema_instruction(
    messages: list[ChatMessage], schema: type[BaseModel]
) -> list[ChatMessage]:
    """Tell the model the schema, also when the server forces it: grammar alone gives the
    shape, not what the fields mean."""
    instruction = (
        "Reply with one JSON object only, with no code fence and no other text. "
        "It must validate against this JSON Schema:\n"
        + json.dumps(schema.model_json_schema(), ensure_ascii=False)
    )
    # Chat templates (Qwen's among them) accept one system message, at the start.
    match messages:
        case [ChatMessage(role="system", content=content), *rest]:
            return [ChatMessage(role="system", content=f"{content}\n\n{instruction}"), *rest]
        case _:
            return [ChatMessage(role="system", content=instruction), *messages]


def _validated(answer: _Answer, schema: type[BaseModel]) -> _Answer:
    if answer.finish_reason == "length":
        # The same limit would cut the retry short too.
        raise LLMError("truncated", "structured answer hit the token limit")
    try:
        return dataclasses.replace(answer, parsed=schema.model_validate_json(answer.text))
    except ValidationError as exc:
        return dataclasses.replace(answer, invalid=exc)


def _recorded(answer: _Answer) -> Recorded:
    """What the outcome entry of a chat call keeps of its answer."""
    return Recorded(
        finish_reason=answer.finish_reason,
        prompt_tokens=answer.prompt_tokens,
        completion_tokens=answer.completion_tokens,
        schema_problems=None if answer.invalid is None else _problems(answer.invalid),
    )


def _problems(exc: ValidationError) -> str:
    # Locations and messages only: the input values are the model's own answer.
    return "\n".join(
        f"- {'.'.join(str(part) for part in error['loc']) or '(whole answer)'}: {error['msg']}"
        for error in exc.errors(include_url=False, include_input=False, include_context=False)
    )


def _retry_prompt(exc: ValidationError) -> str:
    return (
        "That answer does not validate against the JSON Schema:\n"
        f"{_problems(exc)}\n"
        "Reply again with the corrected JSON object only."
    )


def _strip_think(text: str) -> str:
    """The answer after the last ``</think>``; an unclosed ``<think>`` is all thought."""
    _, closed, answer = text.rpartition(_THINK_CLOSE)
    if closed:
        return answer.lstrip()
    if text.lstrip().startswith(_THINK_OPEN):
        return ""
    return text


def _total(counts: Iterable[int | None]) -> int | None:
    known = [count for count in counts if count is not None]
    return sum(known) if known else None
