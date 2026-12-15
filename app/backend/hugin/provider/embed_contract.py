"""The embedding contract: how the app turns texts into vectors (design note
``tech/retrieval-v1.md`` section 4.2).

In: texts and their kind, ``passage`` (a procedure chunk) or ``query`` (derived from a case).
Out: one vector per text, in order, with what the retrieval store needs to refuse a vector
from another configuration (``compat_hash``) and the ids of the calls in the call log. The
adapter adds the kind's prefix, so a caller cannot forget it. Nothing outside
``hugin.provider`` knows which embedder runs, where, or how.

A query is case-derived text (``.ai/rules/data-handling.md``): it goes to the call log and
nowhere else. Nothing here logs or raises with a text or a vector in it.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Final, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator

from hugin.provider.contract import (
    ModelCallError,
    TokenCount,
    check_one_address,
    endpoint_without_credentials,
)

__all__ = [
    "NORM_TOLERANCE",
    "EmbedKind",
    "EmbedResult",
    "EmbedderEntry",
    "EmbedderPlacement",
    "EmbeddingError",
    "EmbeddingErrorKind",
    "EmbeddingProvider",
    "Placement",
]

# passage: a chunk of a procedure, embedded into an index. query: a text searched for, derived
# from a case. The registry gives each its own prefix.
type EmbedKind = Literal["passage", "query"]
# Where one embedder runs: two router presets over the same model file, so the same
# compatibility hash (retrieval-v1 section 4.5). The settings choose one per use.
type Placement = Literal["cpu", "gpu"]
type Pooling = Literal["cls", "mean", "last"]
type Normalisation = Literal["l2", "none"]
type Truncation = Literal["refuse"]
type EmbeddingErrorKind = Literal[
    "unreachable",
    "timeout",
    "http_status",
    "bad_response",
    "bad_request",
    "input_too_long",
    "wrong_count",
    "wrong_dimensions",
    "not_finite",
    "not_normalised",
]

# How far a vector's L2 norm may be from 1 when the registry says ``l2`` (retrieval-v1
# section 4.2); the router's float32 vectors are within 1e-4 (W4's router check).
NORM_TOLERANCE: Final = 1e-3


class EmbeddingError(ModelCallError):
    """The embedder gave no usable vectors, or no usable token count.

    ``kind``, as for ``LLMError``: ``unreachable`` and ``timeout`` (transport),
    ``http_status`` (the server answered with an error), ``bad_response`` (not an
    OpenAI-style embedding list, or not a ``/tokenize`` answer), ``bad_request`` (refused
    before any call: no text, an empty text, or a text that is not valid Unicode). And the
    refusals of an answer that came back (retrieval-v1 section 4.2):

    - ``input_too_long``: the server refused a text as too long for one batch; the adapter
      never cuts a text, and the server does not either;
    - ``wrong_count``: not exactly one embedding per input, indexed 0 to n-1;
    - ``wrong_dimensions``: a vector whose length is not the registry's ``dimensions``;
    - ``not_finite``: a NaN or an infinity in a vector;
    - ``not_normalised``: the registry says ``l2`` and a vector's L2 norm is off 1 by more
      than ``NORM_TOLERANCE``.

    ``call_ids``: every call made for the request, in order, the failed one last; a request
    split into batches names the batches that went before it. The message names the kind,
    the batch and the position of a bad vector, never a text or a value.
    """

    kind: EmbeddingErrorKind

    def __init__(
        self,
        kind: EmbeddingErrorKind,
        message: str,
        *,
        call_ids: Sequence[str] = (),
        status: int | None = None,
    ) -> None:
        super().__init__(kind, message, call_ids=call_ids, status=status)


class EmbedderPlacement(BaseModel):
    """One place an embedder can be reached: a router preset over the model file.

    The address is a model server's root ``/v1`` (embeddings at ``/v1/embeddings``, counts at
    ``/tokenize`` beside it), or the server's unix socket. ``key_ref`` is the key's name in
    the secret source, never the key. ``max_batch`` texts go in one call.
    ``read_timeout_s`` covers a model switch on the router (about 6 s each way).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    served_name: str = Field(min_length=1)
    endpoint: HttpUrl | None = None
    socket: Path | None = None
    key_ref: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    max_batch: int = Field(default=32, ge=1, le=256)
    connect_timeout_s: float = Field(default=5.0, gt=0)
    read_timeout_s: float = Field(default=60.0, gt=0)

    @field_validator("endpoint")
    @classmethod
    def _no_credentials(cls, value: HttpUrl | None) -> HttpUrl | None:
        return endpoint_without_credentials(value)

    @model_validator(mode="after")
    def _one_address(self) -> Self:
        check_one_address(self.endpoint, self.socket)
        # /tokenize is on the server's root, the endpoint without its /v1.
        if self.endpoint is not None and not (self.endpoint.path or "").rstrip("/").endswith("/v1"):
            raise ValueError("an embedder's endpoint must end in /v1")
        return self


class EmbedderEntry(BaseModel):
    """One embedding model in ``config/embedders.toml`` (design note ``tech/retrieval-v1.md``
    section 4.1), with the places it can be reached.

    Identity, hashed into the compatibility hash (``IDENTITY_FIELDS``): ``id``, ``revision``
    (``<repository>@<commit>`` the file came from), ``file_sha256``, ``quant``,
    ``dimensions``, ``pooling``, ``normalisation`` (what the server returns; the adapter
    verifies ``l2``), ``passage_prefix``, ``max_input_tokens`` (the longest text a chunker
    may hand over, in the model's tokens without special tokens) and ``truncation``
    (``refuse``: a longer text is an error, never cut).

    Not hashed: ``query_prefix`` (recorded with every index, so a run without it needs no
    new index), and the serving fields ``file``, ``adapter`` and ``placements``. Two
    placements of one entry share its compatibility hash: vectors built on one are searched
    with queries from the other.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+@[0-9a-f]{40}$")
    file_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    quant: str = Field(min_length=1)
    dimensions: int = Field(gt=0)
    pooling: Pooling
    normalisation: Normalisation
    passage_prefix: str = ""
    max_input_tokens: int = Field(gt=0)
    truncation: Truncation = "refuse"
    query_prefix: str = ""
    file: str = Field(pattern=r"^[^/\\]+$")
    adapter: Literal["openai_compat_embeddings"]
    placements: dict[Placement, EmbedderPlacement] = Field(min_length=1)

    IDENTITY_FIELDS: ClassVar[tuple[str, ...]] = (
        "id",
        "revision",
        "file_sha256",
        "quant",
        "dimensions",
        "pooling",
        "normalisation",
        "passage_prefix",
        "max_input_tokens",
        "truncation",
    )

    def identity(self) -> dict[str, Any]:
        """The identity fields and their values, as JSON values; the index stores them."""
        return self.model_dump(mode="json", include=set(self.IDENTITY_FIELDS))

    def prefix(self, kind: EmbedKind) -> str:
        match kind:
            case "passage":
                return self.passage_prefix
            case "query":
                return self.query_prefix


class EmbedResult(BaseModel):
    """The vectors of one ``embed`` request, in the order of its texts, and what made them.

    ``prefix`` is what the adapter put before every text (empty for a Qwen3 passage); the
    store hashes ``prefix + text`` as the string embedded. ``compat_hash`` names the
    embedder's identity (model file, pooling, dimensions, passage prefix, input cap): an
    index built under another hash refuses these vectors. ``config_version`` names the whole
    registry entry, as in the call log. ``latency_ms`` and ``prompt_tokens`` cover every
    batch; ``prompt_tokens`` is None when the server reported no usage. ``call_ids``: one
    call per batch, in order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    vectors: tuple[tuple[float, ...], ...] = Field(min_length=1)
    kind: EmbedKind
    prefix: str
    embedder_id: str = Field(min_length=1)
    compat_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_version: str = Field(pattern=r"^[0-9a-f]{64}$")
    placement: Placement
    latency_ms: int = Field(ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    call_ids: tuple[str, ...] = Field(min_length=1)

    @property
    def call_id(self) -> str:
        return self.call_ids[-1]

    @property
    def dimensions(self) -> int:
        return len(self.vectors[0])


class EmbeddingProvider(Protocol):
    """What the app holds to embed texts with one embedder at one placement. Built by
    ``hugin.provider.embed_registry.open_embedder``."""

    @property
    def embedder_id(self) -> str: ...

    @property
    def compat_hash(self) -> str: ...

    @property
    def config_version(self) -> str: ...

    @property
    def placement(self) -> Placement: ...

    @property
    def dimensions(self) -> int: ...

    @property
    def max_input_tokens(self) -> int:
        """The longest text, in the embedder's tokens without special tokens added, that a
        chunker may hand over (the registry's cap, not the server's)."""
        ...

    def prefix(self, kind: EmbedKind) -> str:
        """What ``embed`` puts before every text of ``kind``."""
        ...

    async def engine(self) -> dict[str, Any]:
        """What serves this placement, as the server reports it (its build, the served name,
        the preset's arguments that shape a vector), for the record of an index build. No
        model call: nothing is embedded and nothing is written to the call log."""
        ...

    async def embed(self, texts: Sequence[str], kind: EmbedKind) -> EmbedResult:
        """One vector per text, in order, after the kind's prefix is added; batches of the
        placement's ``max_batch``, one call each, every call in the call log before it is
        sent. Raises ``EmbeddingError``, ``EgressBlocked`` or ``CallLogError``."""
        ...

    async def count_tokens(self, text: str) -> TokenCount:
        """Tokens of ``text`` in the embedder's own tokenizer (the server's ``/tokenize``
        with the embedder's served name in the body), no prefix and no special tokens added,
        with the count's call id. One call in the call log, like an embedding; raises as
        ``embed`` does."""
        ...

    async def aclose(self) -> None: ...
