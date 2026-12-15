"""The model-provider contract: the one interface the rest of the app uses to reach a model.

In: messages and an optional response schema. Out: the answer and its metadata. Nothing
outside ``hugin.provider`` knows which model runs, where, or how (.ai/rules/backend.md).

A provider also counts tokens in its model's tokenizer (``count_tokens``), for the context
budget of ingest (design note ``tech/ingest-v1.md`` §6). A model whose entry does not list the
mode ``tokenize`` gives no count; the caller then uses ``fallback_token_count``.

Every result and every ``LLMError`` names the calls it took by their ids in the call log
(``ChatResponse.call_ids``, ``TokenCount.call_id``, ``LLMError.call_ids``), so a run's record
can point at each of its calls without searching the log by time and operation (user
decision P10, 2026-11-12).
"""

import math
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Final, Literal, Protocol, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SerializeAsAny,
    field_validator,
    model_validator,
)

from hugin.core.egress import EgressBlocked

__all__ = [
    "FALLBACK_CHARS_PER_TOKEN",
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "EgressBlocked",
    "LLMError",
    "LLMErrorKind",
    "ModelCallError",
    "ModelEntry",
    "ModelProvider",
    "TokenCount",
    "fallback_token_count",
]

type Role = Literal["system", "user", "assistant"]
# tokenize: the server counts tokens at /tokenize on its root, beside /v1 (llama.cpp's form).
type Mode = Literal["chat", "json_schema", "tokenize"]
type Quirk = Literal["strip_think"]
type LLMErrorKind = Literal[
    "unreachable",
    "timeout",
    "http_status",
    "bad_response",
    "truncated",
    "invalid_output",
    "bad_request",
]

# Code points per token assumed for a model that cannot count (ingest-v1 §6, decision 7):
# under every ratio measured on case 1 (prose 2.58, raw grids 4.12, the grid rendering about
# 1.55), so the estimate is high and a document is split early rather than cut.
FALLBACK_CHARS_PER_TOKEN: Final = Fraction(7, 5)


def fallback_token_count(text: str) -> int:
    """A conservative token count without a tokenizer: code points over
    ``FALLBACK_CHARS_PER_TOKEN`` (1.4), rounded up. The caller records it as an estimate."""
    return math.ceil(len(text) / FALLBACK_CHARS_PER_TOKEN)


class ModelCallError(Exception):
    """A model call gave no usable answer. The base of ``LLMError`` (chat and token counts)
    and ``EmbeddingError`` (``hugin.provider.embed_contract``); each fixes its own kinds.

    ``kind`` names what went wrong, ``reason`` says it without content, ``status`` is the
    HTTP status when the server answered with an error. ``call_ids``: every call made for
    the request, in order, each in the call log, the one that failed last; empty when
    nothing was sent. ``call_id`` is the last one. The message names the kind and the calls,
    never content.

    A copy or a pickle keeps every attribute: ``BaseException`` rebuilds the error from
    ``(kind, message)`` and then restores the instance dictionary, ids and status included.
    """

    kind: str

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        call_ids: Sequence[str] = (),
        status: int | None = None,
    ) -> None:
        super().__init__(kind, message)
        self.kind = kind
        self.reason = message
        self.call_ids = tuple(call_ids)
        self.status = status

    def __str__(self) -> str:
        match self.call_ids:
            case ():
                calls = ""
            case (call_id,):
                calls = f" (call {call_id})"
            case _:
                calls = f" (calls {', '.join(self.call_ids)})"
        return f"{self.kind}: {self.reason}{calls}"

    @property
    def call_id(self) -> str | None:
        return self.call_ids[-1] if self.call_ids else None


class LLMError(ModelCallError):
    """The model gave no usable answer.

    ``kind``: ``unreachable`` and ``timeout`` (transport), ``http_status`` (the server
    answered with an error), ``bad_response`` (not an OpenAI-style completion), ``truncated``
    (a structured answer hit the token limit), ``invalid_output`` (no schema-valid answer
    after the retries), ``bad_request`` (refused before the call: the entry does not list
    the mode the request needs, or the request's text is not valid Unicode; nothing of it
    was sent or logged). The message names the kind and the calls, never content.

    ``call_ids``: every call made for the request, in order, each in the call log: the
    attempts of validate-or-retry, the one that failed last. Empty when nothing was sent;
    a ``bad_request`` met on a retry keeps the attempts before it. ``call_id`` is the last
    one: the call that failed, or for ``invalid_output`` the last schema-invalid attempt.
    """

    kind: LLMErrorKind

    def __init__(
        self,
        kind: LLMErrorKind,
        message: str,
        *,
        call_ids: Sequence[str] = (),
        status: int | None = None,
    ) -> None:
        super().__init__(kind, message, call_ids=call_ids, status=status)


class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Role
    content: str


class ChatRequest(BaseModel):
    """What the app asks.

    ``response_schema``: the answer must validate against it (validate-or-retry).
    ``max_tokens`` and ``temperature``: None leaves them to the server.
    ``max_retries``: re-prompts after a schema-invalid answer, then ``LLMError``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    messages: tuple[ChatMessage, ...] = Field(min_length=1)
    response_schema: type[BaseModel] | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_retries: int = Field(default=2, ge=0, le=5)


class ChatResponse(BaseModel):
    """The answer and what it took.

    Latency and token counts cover every attempt. ``call_ids`` lists the attempts in order;
    the last one gave this answer, the earlier ones were schema-invalid.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    parsed: SerializeAsAny[BaseModel] | None = None
    model_id: str
    config_version: str
    finish_reason: str | None
    latency_ms: int = Field(ge=0)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    call_ids: tuple[str, ...] = Field(min_length=1)

    @property
    def call_id(self) -> str:
        return self.call_ids[-1]

    def parsed_as[T: BaseModel](self, schema: type[T]) -> T:
        """The parsed answer, typed; ``TypeError`` if it was not parsed as ``schema``."""
        if not isinstance(self.parsed, schema):
            raise TypeError(f"the answer was not parsed as {schema.__name__}")
        return self.parsed


class TokenCount(BaseModel):
    """A text's tokens in the model's tokenizer, and the id of the call that counted them in
    the call log (operation ``tokenize``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tokens: int = Field(ge=0)
    call_id: str = Field(min_length=1)


def endpoint_without_credentials(value: HttpUrl | None) -> HttpUrl | None:
    """``value`` unless it carries a user, a password or a query: a key in the URL would land
    in the config version and in every call-log record. For every registry that names a
    model server (``models.toml``, ``embedders.toml``)."""
    if value is not None and (value.username or value.password or value.query):
        raise ValueError("the endpoint carries no credentials and no query; use key_ref")
    return value


def check_one_address(endpoint: HttpUrl | None, socket: Path | None) -> None:
    """A model server is reached at exactly one address: an endpoint, or the absolute path
    of a unix socket."""
    if (endpoint is None) == (socket is None):
        raise ValueError("give exactly one of endpoint and socket")
    if socket is not None and not socket.is_absolute():
        raise ValueError("a unix socket path must be absolute")


class ModelEntry(BaseModel):
    """One model in ``config/models.toml``: a model is configuration, not code."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    served_name: str = Field(min_length=1)
    endpoint: HttpUrl | None = None
    socket: Path | None = None
    # The key's name in the secret source (an environment variable locally), never the key.
    # Name-shaped, so a key pasted here by mistake fails validation instead of hashing into
    # the config version and the call log.
    key_ref: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    context_window: int = Field(gt=0)
    adapter: Literal["openai_compat"]
    modes: tuple[Mode, ...] = Field(min_length=1)
    quirks: tuple[Quirk, ...] = ()
    connect_timeout_s: float = Field(default=5.0, gt=0)
    read_timeout_s: float = Field(default=300.0, gt=0)

    @field_validator("endpoint")
    @classmethod
    def _no_credentials(cls, value: HttpUrl | None) -> HttpUrl | None:
        return endpoint_without_credentials(value)

    @field_validator("modes", "quirks")
    @classmethod
    def _sorted_unique(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        # The order in the file must not change the config version.
        return tuple(sorted(set(value)))

    @model_validator(mode="after")
    def _one_address(self) -> Self:
        check_one_address(self.endpoint, self.socket)
        return self

    @model_validator(mode="after")
    def _tokenize_beside_v1(self) -> Self:
        # /tokenize is on the server's root, which is the endpoint without its /v1; any
        # other endpoint leaves the root a guess.
        path = "" if self.endpoint is None else (self.endpoint.path or "").rstrip("/")
        if "tokenize" in self.modes and self.endpoint is not None and not path.endswith("/v1"):
            raise ValueError("mode tokenize needs an endpoint that ends in /v1")
        return self


class ModelProvider(Protocol):
    """What the app holds to talk to a model. Built by ``hugin.provider.registry``."""

    @property
    def model_id(self) -> str: ...

    @property
    def config_version(self) -> str: ...

    @property
    def context_window(self) -> int: ...

    async def complete(self, request: ChatRequest) -> ChatResponse:
        """The model's answer; ``LLMError`` (``bad_request``) for a model whose entry does not
        list the mode ``chat``, such as an embedder kept only for counting."""
        ...

    async def count_tokens(self, text: str) -> TokenCount | None:
        """Tokens of ``text`` in the model's tokenizer, no special tokens added, with the
        count's call id; None when the model cannot count (no mode ``tokenize``). A count is
        a model call: it goes to the call log, and it raises ``LLMError`` or
        ``EgressBlocked`` as ``complete`` does."""
        ...

    async def aclose(self) -> None: ...
