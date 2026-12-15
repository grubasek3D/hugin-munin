"""The embedding adapter: plain ``httpx`` to an OpenAI-compatible ``/v1/embeddings``, and to the
server's ``/tokenize`` for the embedder's own token count (design note ``tech/retrieval-v1.md``
sections 3.2 and 4.2; served by llama.cpp router presets).

It runs on the transport the chat adapter uses (``hugin.provider.transport``): the same
address allow-list, the same model lock, the same write-ahead call log with call ids. The
call log keeps its schema (decision 2026-10-27, retrieval point 11): an embedding call is a
request entry with the adapter ``openai_compat_embeddings``, the embedder id as model id,
the entry's config version, the placement's address and the request bytes verbatim (the
served name in the body says which placement answered); its outcome holds the response
bytes and ``usage.prompt_tokens``. The call log knows two operations, ``chat`` and
``tokenize``; an embedding is recorded as ``chat``, the one that is not a count
(``EMBED_OPERATION``), and the adapter's name tells it apart.

Vectors travel as base64 float32 (``encoding_format``), which the router supports: a third
of the bytes of the decimal form in the call log, and the values exactly as computed. An
answer in the decimal form is read too.

``engine`` reads what serves a placement (the server's build, the preset's arguments) from
the server's own descriptions, for the record of an index build; those two reads are not
model calls and are not in the call log (``ModelTransport.describe``).
"""

import base64
import binascii
import dataclasses
import functools
import math
import struct
import time
from collections.abc import Iterable, Sequence
from typing import Any, Final

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from hugin.calllog import CallLog, Operation
from hugin.core.egress import AllowList
from hugin.provider.contract import TokenCount
from hugin.provider.embed_contract import (
    NORM_TOLERANCE,
    EmbedderEntry,
    EmbeddingError,
    EmbedKind,
    EmbedResult,
    Normalisation,
    Placement,
)
from hugin.provider.transport import ModelTransport, Recorded, error_type, ms_since

_EMBEDDINGS: Final = "embeddings"
# The call log's word for an embedding call: its schema has no other (see the module text).
EMBED_OPERATION: Final[Operation] = "chat"
# llama.cpp's error types for an input that does not fit the server's batch or context.
_TOO_LONG_TYPES: Final = frozenset({"exceed_context_size_error"})
_TOO_LONG_WORDS: Final = ("too large", "too long", "exceeds the available context")
# The preset arguments ``engine`` records (retrieval-v1 section 5.2, the index's ``engine``):
# those that can change a vector or how fast it is made. An allow-list, so an argument that
# names a file or carries a key (the model's path, an API key) is never recorded; the address
# and the alias are serving, not engine.
ENGINE_ARGS: Final = frozenset(
    {
        "--embeddings",
        "--pooling",
        "--ctx-size",
        "--batch-size",
        "--ubatch-size",
        "--cache-type-k",
        "--cache-type-v",
        "--device",
        "--flash-attn",
        "--n-gpu-layers",
        "--threads",
        "--threads-batch",
        "--parallel",
    }
)


class _Item(BaseModel):
    index: int = Field(ge=0, strict=True)
    # base64 of little-endian float32 values, or the decimal form.
    embedding: str | list[float]


class _Usage(BaseModel):
    prompt_tokens: int | None = None


class _EmbeddingList(BaseModel):
    """The response shape we rely on; extra fields (object, model) are ignored."""

    model_config = ConfigDict(extra="ignore")

    data: list[_Item]
    usage: _Usage | None = None


class _Props(BaseModel):
    """llama.cpp's ``/props``: only its build string is read."""

    model_config = ConfigDict(extra="ignore")

    build_info: str = Field(min_length=1, max_length=200)


class _ModelStatus(BaseModel):
    model_config = ConfigDict(extra="ignore")

    args: list[str] | None = None


class _ModelItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    status: _ModelStatus | None = None


class _ModelList(BaseModel):
    """``/v1/models``; the router adds each preset's ``status.args``, a plain server none."""

    model_config = ConfigDict(extra="ignore")

    data: list[_ModelItem]


@dataclasses.dataclass(frozen=True, slots=True)
class _Batch:
    """What one embedding call gave back: the items in the server's order, decoded."""

    items: tuple[tuple[int, tuple[float, ...]], ...]
    prompt_tokens: int | None


class OpenAICompatEmbedder:
    """An ``EmbeddingProvider`` for one registry entry at one placement, over one
    ``ModelTransport`` (one ``httpx.AsyncClient``, closed by ``aclose``).

    The placement's address is checked against the allow-list before the client exists.
    ``embed`` adds the kind's prefix to every text, sends batches of the placement's
    ``max_batch`` texts, one call each, and refuses an answer unless it holds one vector per
    text, indexed 0 to n-1, each of ``dimensions`` finite values with an L2 norm within
    ``NORM_TOLERANCE`` of 1 when the entry says ``l2``. It never cuts a text: a text the
    server refuses as too long is ``EmbeddingError("input_too_long")``.
    """

    def __init__(
        self,
        entry: EmbedderEntry,
        placement: Placement,
        *,
        compat_hash: str,
        config_version: str,
        allow: AllowList,
        calllog: CallLog,
        api_key: SecretStr | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        try:
            where = entry.placements[placement]
        except KeyError:
            raise ValueError(f"embedder {entry.id} has no placement {placement}") from None
        self._transport = ModelTransport(
            where,
            model_id=entry.id,
            config_version=config_version,
            adapter=entry.adapter,
            allow=allow,
            calllog=calllog,
            error=EmbeddingError,
            api_key=api_key,
            transport=transport,
            name=f"{entry.id} ({placement})",
        )
        self.embedder_id = entry.id
        self.compat_hash = compat_hash
        self.config_version = config_version
        self.placement: Placement = placement
        self.dimensions = entry.dimensions
        self.max_input_tokens = entry.max_input_tokens
        self._entry = entry
        self._served_name = where.served_name
        self._max_batch = where.max_batch

    async def aclose(self) -> None:
        await self._transport.aclose()

    def prefix(self, kind: EmbedKind) -> str:
        return self._entry.prefix(kind)

    async def engine(self) -> dict[str, Any]:
        """What serves this placement, as the server reports it: ``build``, the server's
        build string (llama.cpp's ``build_info``; the router's, which starts its presets
        from the same binary), ``served_name``, and ``args``, the preset's arguments of
        ``ENGINE_ARGS`` as the router lists them (a flag without a value is ``True``; empty
        when the server lists none). Two reads of the server's descriptions, no model call:
        no text is sent and no model is loaded (``ModelTransport.describe``)."""
        transport = self._transport
        try:
            props = _Props.model_validate(await transport.describe(transport.props_url))
            models = _ModelList.model_validate(await transport.describe(transport.models_url))
        except ValidationError as exc:
            raise EmbeddingError("bad_response", "not a llama.cpp server description") from exc
        item = next((item for item in models.data if item.id == self._served_name), None)
        if item is None:
            raise EmbeddingError("bad_response", f"the server lists no model {self._served_name}")
        argv = item.status.args if item.status is not None and item.status.args else []
        return {"build": props.build_info, "served_name": self._served_name, "args": _args(argv)}

    async def count_tokens(self, text: str) -> TokenCount:
        """Tokens of ``text`` in the embedder's tokenizer, no prefix and no special tokens
        added, from the server's ``/tokenize`` with this placement's served name in the
        body; one call, operation ``tokenize``."""
        calls: list[str] = []
        tokens = await self._transport.count(self._served_name, text, calls=calls)
        (call_id,) = calls
        return TokenCount(tokens=tokens, call_id=call_id)

    async def embed(self, texts: Sequence[str], kind: EmbedKind) -> EmbedResult:
        if isinstance(texts, str):
            raise EmbeddingError("bad_request", "texts is one string, not a sequence of texts")
        texts = list(texts)
        if not texts:
            raise EmbeddingError("bad_request", "nothing to embed")
        if empty := [number for number, text in enumerate(texts) if not text]:
            raise EmbeddingError("bad_request", f"text {empty[0]} is empty")
        if kind not in ("passage", "query"):
            raise EmbeddingError("bad_request", "kind is neither 'passage' nor 'query'")
        prefix = self.prefix(kind)
        started = time.perf_counter()
        calls: list[str] = []
        vectors: list[tuple[float, ...]] = []
        tokens: list[int | None] = []
        for first in range(0, len(texts), self._max_batch):
            batch = [prefix + text for text in texts[first : first + self._max_batch]]
            body = {"model": self._served_name, "input": batch, "encoding_format": "base64"}
            got = await self._transport.call(
                EMBED_OPERATION,
                _EMBEDDINGS,
                body,
                self._read,
                functools.partial(self._checked, size=len(batch), first=first),
                calls=calls,
                record=_recorded,
            )
            vectors.extend(vector for _, vector in got.items)
            tokens.append(got.prompt_tokens)
        return EmbedResult(
            vectors=tuple(vectors),
            kind=kind,
            prefix=prefix,
            embedder_id=self.embedder_id,
            compat_hash=self.compat_hash,
            config_version=self.config_version,
            placement=self.placement,
            latency_ms=ms_since(started),
            prompt_tokens=_total(tokens),
            call_ids=tuple(calls),
        )

    def _read(self, response: httpx.Response) -> _Batch:
        """The answer's items, decoded, in the server's order; the checks come after, so the
        outcome entry keeps the usage of an answer that is refused."""
        if response.is_error and _too_long(response):
            raise EmbeddingError(
                "input_too_long",
                f"the server refused a text as too long (HTTP {response.status_code}"
                f"{error_type(response)})",
                status=response.status_code,
            )
        self._transport.refuse_error_status(response)
        try:
            answer = _EmbeddingList.model_validate_json(response.content)
            items = tuple((item.index, _decoded(item.embedding)) for item in answer.data)
        except (ValidationError, ValueError) as exc:
            raise EmbeddingError("bad_response", "not an OpenAI-style embedding list") from exc
        usage = answer.usage or _Usage()
        return _Batch(items, usage.prompt_tokens)

    def _checked(self, batch: _Batch, *, size: int, first: int) -> _Batch:
        """The batch in input order, every vector checked; ``first`` is the position of the
        batch's first text in the request, for the messages."""
        return _checked_batch(
            batch,
            size=size,
            first=first,
            dimensions=self.dimensions,
            normalisation=self._entry.normalisation,
        )


def _checked_batch(
    batch: _Batch, *, size: int, first: int, dimensions: int, normalisation: Normalisation
) -> _Batch:
    """The adapter's checks of an answer (see ``OpenAICompatEmbedder``): the batch in input
    order, one vector per text indexed 0 to n-1, each of ``dimensions`` finite values with an
    L2 norm within ``NORM_TOLERANCE`` of 1 under ``l2``."""
    where = f"batch at text {first}"
    if sorted(index for index, _ in batch.items) != list(range(size)):
        raise EmbeddingError(
            "wrong_count",
            f"{where}: {len(batch.items)} embeddings for {size} texts, or indexes not 0 to "
            f"{size - 1}",
        )
    ordered = tuple(sorted(batch.items, key=lambda item: item[0]))
    for index, vector in ordered:
        number = first + index
        if len(vector) != dimensions:
            raise EmbeddingError(
                "wrong_dimensions",
                f"text {number}: {len(vector)} dimensions, not {dimensions}",
            )
        if not all(math.isfinite(value) for value in vector):
            raise EmbeddingError("not_finite", f"text {number}: a value is not finite")
        if normalisation == "l2":
            norm = math.sqrt(math.fsum(value * value for value in vector))
            if abs(norm - 1) > NORM_TOLERANCE:
                raise EmbeddingError(
                    "not_normalised",
                    f"text {number}: L2 norm off 1 by more than {NORM_TOLERANCE}",
                )
    return dataclasses.replace(batch, items=ordered)


class _EmbeddingRequest(BaseModel):
    """The request body the adapter sends (``embed``); other fields are ignored."""

    model_config = ConfigDict(extra="ignore", hide_input_in_errors=True)

    model: str = Field(min_length=1)
    input: list[str] = Field(min_length=1)


@dataclasses.dataclass(frozen=True, slots=True)
class RecordedEmbedding:
    """One embedding call read back from the call log: the served name and the strings the
    request carried (prefix included, as sent), the vectors in input order, and the usage."""

    served_name: str
    inputs: tuple[str, ...] = dataclasses.field(repr=False)
    vectors: tuple[tuple[float, ...], ...] = dataclasses.field(repr=False)
    prompt_tokens: int | None


def recorded_embedding(
    request: bytes, response: bytes, *, dimensions: int, normalisation: Normalisation
) -> RecordedEmbedding:
    """An embedding call from its request and response bytes as the call log keeps them,
    read and checked exactly as the adapter reads and checks a live answer (package 1.9: a
    stored sheet run is re-scored from its recorded query vectors, with no model call).
    ``EmbeddingError`` ``bad_response`` for bytes that are not the adapter's request or an
    OpenAI-style embedding list, or the refusals of a live answer. Names no text or value."""
    try:
        sent = _EmbeddingRequest.model_validate_json(request)
        answer = _EmbeddingList.model_validate_json(response)
        items = tuple((item.index, _decoded(item.embedding)) for item in answer.data)
    except (ValidationError, ValueError) as exc:
        raise EmbeddingError("bad_response", "not a recorded embedding call") from exc
    usage = answer.usage or _Usage()
    batch = _checked_batch(
        _Batch(items, usage.prompt_tokens),
        size=len(sent.input),
        first=0,
        dimensions=dimensions,
        normalisation=normalisation,
    )
    return RecordedEmbedding(
        served_name=sent.model,
        inputs=tuple(sent.input),
        vectors=tuple(vector for _, vector in batch.items),
        prompt_tokens=batch.prompt_tokens,
    )


def _decoded(embedding: str | list[float]) -> tuple[float, ...]:
    """A vector from base64 of little-endian float32 values, or from the decimal form;
    ``ValueError`` when the base64 is broken or not whole float32 values."""
    if isinstance(embedding, list):
        return tuple(embedding)
    try:
        raw = base64.b64decode(embedding, validate=True)
    except binascii.Error as exc:
        raise ValueError("not base64") from exc
    if len(raw) % 4:
        raise ValueError("not a whole number of float32 values")
    return struct.unpack(f"<{len(raw) // 4}f", raw)


def _too_long(response: httpx.Response) -> bool:
    """Whether an error answer says the input does not fit. The server's message is read
    here only, never passed on: it may quote the request."""
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        return False
    if not isinstance(error, dict):
        return False
    if error.get("type") in _TOO_LONG_TYPES:
        return True
    message = error.get("message")
    return isinstance(message, str) and any(word in message.lower() for word in _TOO_LONG_WORDS)


def _args(argv: Sequence[str]) -> dict[str, str | bool]:
    """The ``ENGINE_ARGS`` of a command line: ``--name value``, or ``True`` for a flag that
    the next argument does not follow with a value."""
    found: dict[str, str | bool] = {}
    for position, arg in enumerate(argv):
        if arg not in ENGINE_ARGS:
            continue
        following = argv[position + 1] if position + 1 < len(argv) else None
        found[arg] = True if following is None or following.startswith("--") else following
    return found


def _recorded(batch: _Batch) -> Recorded:
    return Recorded(prompt_tokens=batch.prompt_tokens)


def _total(counts: Iterable[int | None]) -> int | None:
    """The sum, or None when any batch reported no usage: a partial sum looks complete."""
    known = list(counts)
    return None if None in known or not known else sum(c for c in known if c is not None)
