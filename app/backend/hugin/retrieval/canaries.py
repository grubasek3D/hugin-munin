"""The agreement canaries of the retrieval indexes (design note ``tech/retrieval-v1.md``
section 4.6).

Eight fixed texts in ``testdata/retrieval/canaries.yaml`` (``Settings.retrieval_canaries_path``):
four clause texts, embedded as passages, and four short invented query-like sentences,
embedded as queries; none comes from a case. An index build stores their vectors from the
building placement (``retrieval_canary``); the agreement check (``canary_check``) embeds them
again on the query placement and compares.

A canary vector is keyed by the canary's number and the SHA-256 of the exact string embedded,
the kind's prefix included (``embedded_text_sha256``): a changed text or a changed prefix is
seen, and the check refuses to compare it.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from hugin.provider import EmbeddingError, EmbeddingProvider, EmbedKind
from hugin.retrieval.store import CanaryVector, embedded_text_sha256

# What section 4.6 asks for: four of each kind.
N_PER_KIND: Final = 4
# The file is ours, but read as untrusted input all the same (security.md): a size cap.
_MAX_BYTES: Final = 64 * 1024


class CanaryError(ValueError):
    """The canary file is missing, not valid, or not what section 4.6 asks for."""


class Canary(BaseModel):
    """One canary. ``source`` is the clause id a passage text was taken from; a query has
    none."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    number: int = Field(ge=0)
    kind: EmbedKind
    text: str = Field(min_length=1, max_length=1000)
    source: str | None = None

    @model_validator(mode="after")
    def _source_by_kind(self) -> Self:
        if self.text != self.text.strip():
            raise ValueError(f"canary {self.number}: the text has white space at an end")
        if (self.kind == "passage") != (self.source is not None):
            raise ValueError(
                f"canary {self.number}: a passage names its source clause, a query none"
            )
        return self


class _CanaryFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    canaries: tuple[Canary, ...]

    @model_validator(mode="after")
    def _shape(self) -> Self:
        numbers = [canary.number for canary in self.canaries]
        if numbers != list(range(len(numbers))):
            raise ValueError("the canaries are not numbered 0, 1, 2, ... in order")
        for kind in ("passage", "query"):
            n = sum(canary.kind == kind for canary in self.canaries)
            if n != N_PER_KIND:
                raise ValueError(f"{n} canaries of kind {kind}, not {N_PER_KIND}")
        if len({canary.text for canary in self.canaries}) != len(self.canaries):
            raise ValueError("two canaries have the same text")
        return self


def load_canaries(path: Path) -> tuple[Canary, ...]:
    """The canaries of ``path``, in number order; ``CanaryError`` when the file is missing,
    too big, not YAML, or not four passages and four queries numbered from 0."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise CanaryError(f"canary file {path}: {exc.strerror}") from exc
    if len(raw) > _MAX_BYTES:
        raise CanaryError(f"canary file {path}: over {_MAX_BYTES} bytes")
    try:
        parsed = _CanaryFile.model_validate(yaml.safe_load(raw.decode("utf-8")))
    except (UnicodeDecodeError, yaml.YAMLError, ValidationError) as exc:
        raise CanaryError(f"canary file {path}: {exc}") from exc
    return parsed.canaries


async def embed_canaries(
    embedder: EmbeddingProvider, canaries: Sequence[Canary]
) -> list[CanaryVector]:
    """The canaries' vectors from ``embedder``, in number order, each with the hash of the
    string embedded: one ``embed`` request per kind (both are in the call log)."""
    vectors: dict[int, CanaryVector] = {}
    kinds: tuple[Literal["passage", "query"], ...] = ("passage", "query")
    for kind in kinds:
        group = [canary for canary in canaries if canary.kind == kind]
        if not group:
            continue
        result = await embedder.embed([canary.text for canary in group], kind)
        if len(result.vectors) != len(group):
            raise EmbeddingError(
                "wrong_count", f"{len(result.vectors)} vectors for {len(group)} canaries"
            )
        for canary, vector in zip(group, result.vectors, strict=True):
            digest = embedded_text_sha256(result.prefix, canary.text)
            vectors[canary.number] = CanaryVector(canary.number, digest, vector)
    return [vectors[no] for no in sorted(vectors)]
