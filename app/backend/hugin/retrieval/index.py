"""Index builds and re-index (design note ``tech/retrieval-v1.md`` sections 5.2, 5.4 and 9 step 6).

One index per chunker variant and embedder configuration: the four ``VARIANTS`` (the clause
chunk with the title and the section heading, the bare clause, fixed windows of 64/16 and of
128/32 tokens; decision 2026-10-27). A build is a new ``retrieval_index`` row, ``building``
until every chunk has its vector, then ``ready``; it records everything that made it
(``index_spec``): the embedder's identity and ``compat_hash``, the query prefix of the day,
the chunker and its parameters, the corpus hash, the placement and the engine as the server
reports it. Its chunks and their vectors go in batches, one transaction each; the canary
vectors of the building placement come last, before ``ready``. A build that fails half-way
stays ``building``: the search never uses it, and ``retrieval retire --stale`` removes it.

Re-index (section 5.4): an index is never changed. ``build_variant`` builds a new index when
no ready index of the variant has the same spec (another corpus, chunker parameters, engine,
placement or embedder configuration), or when asked to; once the new one is ready, every
older ready index of the variant is retired, kept until it is deleted explicitly.

Builds run on the build placement (``Settings.embed_build_placement``), and so does the token
count of the chunkers, so the router does not switch models between counting and embedding.
The store's calls are blocking and run on the build's event loop: a build is a command, with
nothing else on its loop.
"""

import asyncio
import dataclasses
import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final
from uuid import UUID

from hugin.provider import EmbedderEntry, EmbeddingProvider, compat_hash
from hugin.retrieval.canaries import Canary, embed_canaries
from hugin.retrieval.chunk_clause import clause_chunks
from hugin.retrieval.chunk_fixed import fixed_chunks
from hugin.retrieval.chunks import Chunk
from hugin.retrieval.procedures import Procedure
from hugin.retrieval.store import (
    Chunker,
    IndexMismatchError,
    IndexRow,
    IndexSpec,
    IndexStore,
    RetrievalStoreError,
)
from hugin.retrieval.tokens import TokenCounter

# Chunks per store transaction and per embedding request (the adapter splits a request into
# calls of its placement's max_batch).
BUILD_BATCH: Final = 32


@dataclasses.dataclass(frozen=True, slots=True)
class Variant:
    """One chunker variant: its name on the command line and in reports, the chunker, and
    its parameters as ``retrieval_index.chunker_params`` stores them."""

    name: str
    chunker: Chunker
    params: Mapping[str, Any]


VARIANTS: Final[tuple[Variant, ...]] = (
    Variant("clause-title_section", "clause", MappingProxyType({"context": "title_section"})),
    Variant("clause-none", "clause", MappingProxyType({"context": "none"})),
    Variant("fixed-64-16", "fixed", MappingProxyType({"size": 64, "overlap": 16})),
    Variant("fixed-128-32", "fixed", MappingProxyType({"size": 128, "overlap": 32})),
)


def variant_named(name: str) -> Variant:
    for variant in VARIANTS:
        if variant.name == name:
            return variant
    known = ", ".join(variant.name for variant in VARIANTS)
    raise ValueError(f"no chunker variant {name!r} (known: {known})")


def variant_of(spec: IndexSpec) -> Variant | None:
    """The variant an index was built with, or None for parameters no variant has."""
    for variant in VARIANTS:
        if variant.chunker == spec.chunker and dict(variant.params) == dict(spec.chunker_params):
            return variant
    return None


def corpus_sha256(procedures: Sequence[Procedure]) -> str:
    """The hash of the corpus as the chunkers read it: the canonical JSON of each file's code
    and the SHA-256 of its normalised text (NFC, ``\\n``; the text the spans count in), in
    code order. A change to any file, or a file more or less, changes it."""
    files = sorted(
        (procedure.code, hashlib.sha256(procedure.text.encode("utf-8")).hexdigest())
        for procedure in procedures
    )
    canonical = json.dumps(files, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def chunk_corpus(
    procedures: Sequence[Procedure],
    variant: Variant,
    counter: TokenCounter,
    *,
    max_input_tokens: int | None,
) -> list[Chunk]:
    """Every procedure's chunks for ``variant``, in file order; a chunk over
    ``max_input_tokens`` (less the end-of-text token) is an error, never cut (``None``: no
    limit, for a caller that reports the long chunks itself). Blocking: with
    ``RouterTokenCounter`` it makes model calls; from async code, run it in a thread."""
    chunks: list[Chunk] = []
    for procedure in procedures:
        match variant.chunker:
            case "clause":
                chunks += clause_chunks(
                    procedure,
                    counter,
                    context=variant.params["context"],
                    max_input_tokens=max_input_tokens,
                )
            case "fixed":
                chunks += fixed_chunks(
                    procedure,
                    counter,
                    size=variant.params["size"],
                    overlap=variant.params["overlap"],
                    max_input_tokens=max_input_tokens,
                )
    return chunks


def index_spec(
    entry: EmbedderEntry,
    embedder: EmbeddingProvider,
    variant: Variant,
    corpus: str,
    engine: Mapping[str, Any],
) -> IndexSpec:
    """What a build of ``variant`` with ``embedder`` declares: the identity and query prefix
    of ``entry`` (the registry entry the embedder was opened from), its placement, ``corpus``
    (``corpus_sha256``) and ``engine`` (``embedder.engine()``). Refuses an entry that is not
    the embedder's configuration."""
    if entry.id != embedder.embedder_id or compat_hash(entry) != embedder.compat_hash:
        raise IndexMismatchError(
            f"registry entry {entry.id!r} is not the configuration of embedder"
            f" {embedder.embedder_id!r}"
        )
    return IndexSpec(
        embedder_id=entry.id,
        compat_hash=embedder.compat_hash,
        identity=entry.identity(),
        query_prefix=embedder.prefix("query"),
        chunker=variant.chunker,
        chunker_params=dict(variant.params),
        corpus_sha256=corpus,
        placement=embedder.placement,
        engine=dict(engine),
        dims=embedder.dimensions,
    )


def same_spec(a: IndexSpec, b: IndexSpec) -> bool:
    """Whether two specs describe the same build, field by field (the JSON fields by value)."""
    return all(
        _plain(getattr(a, field.name)) == _plain(getattr(b, field.name))
        for field in dataclasses.fields(IndexSpec)
    )


def _plain(value: object) -> object:
    return dict(value) if isinstance(value, Mapping) else value


async def build_index(
    store: IndexStore,
    embedder: EmbeddingProvider,
    spec: IndexSpec,
    chunks: Sequence[Chunk],
    canaries: Sequence[Canary],
    *,
    batch: int = BUILD_BATCH,
    clock: Callable[[], float] = time.perf_counter,
) -> IndexRow:
    """A new ready index of ``chunks``: the row, the chunks with their vectors in batches of
    ``batch`` (one embedding request and one transaction each), the canary vectors, then
    ``ready`` with ``built_ms``, the time from the row to ``ready``. Every embedding answer
    must come from ``spec``'s configuration and placement. On any failure the index stays
    ``building``; the exception says which and carries no text."""
    if not chunks:
        raise RetrievalStoreError("no chunks to build an index of")
    if batch < 1:
        raise ValueError("batch must be at least 1")
    started = clock()
    row = store.create_index(spec)
    for first in range(0, len(chunks), batch):
        part = chunks[first : first + batch]
        result = await embedder.embed([chunk.embed_text for chunk in part], "passage")
        if (result.compat_hash, result.placement) != (spec.compat_hash, spec.placement):
            raise IndexMismatchError(
                f"index {row.index_id}: the embedder answered from another configuration or"
                " placement than the build's"
            )
        store.add_chunks(row.index_id, part, result.vectors, passage_prefix=result.prefix)
    if canaries:
        store.add_canaries(row.index_id, await embed_canaries(embedder, canaries))
    return store.mark_ready(row.index_id, built_ms=round((clock() - started) * 1000))


@dataclasses.dataclass(frozen=True, slots=True)
class BuildOutcome:
    """What ``build_variant`` did: ``index`` is the variant's ready index, new when ``built``,
    else the one that already had the spec; ``retired`` the older indexes it retired;
    ``count_ms`` the time the chunking and its token count took (0 when nothing was built)."""

    variant: Variant
    index: IndexRow
    built: bool
    retired: tuple[UUID, ...]
    count_ms: int


async def build_variant(
    store: IndexStore,
    embedder: EmbeddingProvider,
    spec: IndexSpec,
    make_chunks: Callable[[], list[Chunk]],
    canaries: Sequence[Canary],
    *,
    rebuild: bool = False,
    clock: Callable[[], float] = time.perf_counter,
) -> BuildOutcome:
    """Build ``spec``'s variant unless a ready index with the same spec exists (or build
    anyway with ``rebuild``), then retire every other ready index of the variant (same
    embedder id, chunker and parameters). ``make_chunks`` chunks the corpus; it runs in a
    thread, because a router-backed token counter blocks."""
    variant = variant_of(spec)
    if variant is None:
        params = dict(spec.chunker_params)
        raise RetrievalStoreError(f"chunker {spec.chunker} with {params} is no variant")
    ready = [
        row
        for row in store.list_indexes(embedder_id=spec.embedder_id, state="ready")
        if variant_of(row.spec) == variant
    ]
    if not rebuild:
        for row in reversed(ready):
            if same_spec(row.spec, spec):
                return BuildOutcome(variant, row, built=False, retired=(), count_ms=0)
    started = clock()
    chunks = await asyncio.to_thread(make_chunks)
    count_ms = round((clock() - started) * 1000)
    index = await build_index(store, embedder, spec, chunks, canaries, clock=clock)
    retired = tuple(store.retire(row.index_id).index_id for row in ready)
    return BuildOutcome(variant, index, built=True, retired=retired, count_ms=count_ms)
