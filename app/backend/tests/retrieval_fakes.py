"""Test doubles for the retrieval index, search and agreement check (retrieval step 6).

``FakeEmbedder`` is an ``EmbeddingProvider`` with no server: each text gets a unit vector
seeded by the SHA-256 of the text **without** its prefix, so a query equal to a passage's text
lands on that passage; ``noise`` nudges every vector by a fixed, text-seeded amount, which
models another placement of the same model. ``FakeStore`` is an ``IndexStore`` in memory: it
runs the store's own checks before what would be SQL, keeps the states of a build, and ranks
by the exact cosine distance with the store's order for ties (document, then chunk number),
and gives a ready index's chunks back as ``read_chunks`` does (package 1.9).
"""

import hashlib
import itertools
import math
import random
import uuid
from datetime import UTC, datetime, timedelta

from hugin.provider import EmbeddingError, EmbedResult, TokenCount
from hugin.retrieval import store as store_module
from hugin.retrieval.store import (
    VECTOR_TABLES,
    CanaryVector,
    Hit,
    IndexMismatchError,
    IndexNotFoundError,
    IndexRow,
    IndexSizes,
    IndexStateError,
    RetrievalStoreError,
    StoredChunk,
    embedded_text_sha256,
    vector_literal,
)

# The migration's vector table the store tests write into, and the embedder it belongs to: the
# id is read from hugin.retrieval.store.VECTOR_TABLES, never written here.
VECTOR_TABLE = "retrieval_vec_qwen3_06b"
EMBEDDER = next(e for e, table in VECTOR_TABLES.items() if table.name == VECTOR_TABLE)
DIMS = VECTOR_TABLES[EMBEDDER].dims
COMPAT = "c" * 64
CONFIG = "d" * 64
QUERY_PREFIX = "Instruct: find the clause\nQuery:"
ENGINE = {"build": "b1-test", "served_name": "fake-gpu", "args": {"--threads": "4"}}


def unit_vector(seed: str, dims: int = DIMS, *, noise: float = 0.0) -> tuple[float, ...]:
    rng = random.Random(hashlib.sha256(seed.encode()).digest())  # noqa: S311 (test vectors)
    values = [rng.gauss(0.0, 1.0) for _ in range(dims)]
    if noise:
        jitter = random.Random(hashlib.sha256(b"noise:" + seed.encode()).digest())  # noqa: S311
        values = [value + noise * jitter.gauss(0.0, 1.0) for value in values]
    norm = math.sqrt(math.fsum(value * value for value in values))
    return tuple(value / norm for value in values)


class FakeEmbedder:
    """An ``EmbeddingProvider`` for tests. ``fail_on_call`` makes the n-th ``embed`` call
    (from 0) raise ``EmbeddingError``; ``answer_placement`` and ``answer_compat`` make the
    answers claim another placement or configuration. ``calls`` keeps (kind, texts)."""

    def __init__(
        self,
        *,
        embedder_id: str = EMBEDDER,
        compat_hash: str = COMPAT,
        placement: str = "gpu",
        dims: int = DIMS,
        query_prefix: str = QUERY_PREFIX,
        passage_prefix: str = "",
        noise: float = 0.0,
        engine: dict | None = None,
        fail_on_call: int | None = None,
        answer_placement: str | None = None,
        answer_compat: str | None = None,
    ) -> None:
        self.embedder_id = embedder_id
        self.compat_hash = compat_hash
        self.config_version = CONFIG
        self.placement = placement
        self.dimensions = dims
        self.max_input_tokens = 512
        self._prefixes = {"passage": passage_prefix, "query": query_prefix}
        self._noise = noise
        self._engine = dict(ENGINE if engine is None else engine)
        self._fail_on_call = fail_on_call
        self._answer_placement = answer_placement or placement
        self._answer_compat = answer_compat or compat_hash
        self.calls: list[tuple[str, tuple[str, ...]]] = []
        self.counted: list[str] = []
        self.closed = False
        self._ids = itertools.count()

    def prefix(self, kind: str) -> str:
        return self._prefixes[kind]

    async def engine(self) -> dict:
        return dict(self._engine)

    async def embed(self, texts, kind) -> EmbedResult:
        if self._fail_on_call is not None and len(self.calls) == self._fail_on_call:
            self.calls.append((kind, tuple(texts)))
            raise EmbeddingError("unreachable", "the fake embedder fails this call")
        self.calls.append((kind, tuple(texts)))
        return EmbedResult(
            vectors=tuple(unit_vector(text, self.dimensions, noise=self._noise) for text in texts),
            kind=kind,
            prefix=self._prefixes[kind],
            embedder_id=self.embedder_id,
            compat_hash=self._answer_compat,
            config_version=self.config_version,
            placement=self._answer_placement,
            latency_ms=1,
            prompt_tokens=sum(len(text.split()) for text in texts),
            call_ids=(f"fake-{next(self._ids)}",),
        )

    async def count_tokens(self, text: str) -> TokenCount:
        self.counted.append(text)
        return TokenCount(tokens=max(1, len(text.split())), call_id=f"count-{next(self._ids)}")

    async def aclose(self) -> None:
        self.closed = True


class FakeStore:
    """An ``IndexStore`` in memory with the store's refusals. ``calls`` names every method
    called, in order; ``args`` keeps every argument passed to ``search``."""

    def __init__(self) -> None:
        self.rows: dict[uuid.UUID, IndexRow] = {}
        self.chunks: dict[uuid.UUID, dict[tuple[str, int], tuple]] = {}
        self.canary_rows: dict[uuid.UUID, dict[int, CanaryVector]] = {}
        self.calls: list[str] = []
        self.search_args: list[tuple] = []
        self._clock = datetime(2026, 11, 13, tzinfo=UTC)

    def _row(self, index_id, *states):
        row = self.rows.get(index_id)
        if row is None:
            raise IndexNotFoundError(f"no index {index_id}")
        if states and row.state not in states:
            raise IndexStateError(f"index {index_id} is {row.state}, not {' or '.join(states)}")
        return row

    def _set(self, row, **changes):
        fields = {
            "index_id": row.index_id,
            "spec": row.spec,
            "state": row.state,
            "n_chunks": row.n_chunks,
            "built_ms": row.built_ms,
            "created_at": row.created_at,
        }
        fields.update(changes)
        self.rows[row.index_id] = IndexRow(**fields)
        return self.rows[row.index_id]

    def create_index(self, spec):
        self.calls.append("create_index")
        store_module._check_spec(spec)
        self._clock += timedelta(seconds=1)
        row = IndexRow(uuid.uuid4(), spec, "building", None, None, self._clock)
        self.rows[row.index_id] = row
        self.chunks[row.index_id] = {}
        self.canary_rows[row.index_id] = {}
        return row

    def add_chunks(self, index_id, chunks, vectors, *, passage_prefix):
        self.calls.append("add_chunks")
        if len(chunks) != len(vectors) or not chunks:
            raise RetrievalStoreError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        for chunk in chunks:
            store_module._check_chunk(chunk)
        row = self._row(index_id, "building")
        for vector in vectors:
            vector_literal(vector, row.spec.dims)
        stored = self.chunks[index_id]
        keys = [(chunk.doc_code, chunk.chunk_no) for chunk in chunks]
        if len(set(keys)) != len(keys) or any(key in stored for key in keys):
            raise RetrievalStoreError(f"index {index_id}: a chunk of this batch is stored already")
        for chunk, vector in zip(chunks, vectors, strict=True):
            digest = embedded_text_sha256(passage_prefix, chunk.embed_text)
            stored[(chunk.doc_code, chunk.chunk_no)] = (chunk, tuple(vector), digest)

    def add_canaries(self, index_id, canaries):
        self.calls.append("add_canaries")
        row = self._row(index_id, "building")
        for canary in canaries:
            vector_literal(canary.vector, row.spec.dims)
            if canary.text_no in self.canary_rows[index_id]:
                raise RetrievalStoreError(f"index {index_id}: a canary is stored already")
            self.canary_rows[index_id][canary.text_no] = canary

    def mark_ready(self, index_id, *, built_ms):
        self.calls.append("mark_ready")
        row = self._row(index_id, "building")
        n_chunks = len(self.chunks[index_id])
        if n_chunks == 0:
            raise IndexStateError(f"index {index_id} has 0 chunks and 0 vectors")
        return self._set(row, state="ready", n_chunks=n_chunks, built_ms=built_ms)

    def retire(self, index_id):
        self.calls.append("retire")
        return self._set(self._row(index_id), state="retired")

    def delete(self, index_id):
        self.calls.append("delete")
        self._row(index_id, "building", "retired")
        n_chunks = len(self.chunks.pop(index_id))
        del self.rows[index_id]
        del self.canary_rows[index_id]
        return n_chunks

    def get_index(self, index_id):
        self.calls.append("get_index")
        return self._row(index_id)

    def list_indexes(self, *, embedder_id=None, state=None):
        self.calls.append("list_indexes")
        rows = [
            row
            for row in self.rows.values()
            if (embedder_id is None or row.spec.embedder_id == embedder_id)
            and (state is None or row.state == state)
        ]
        return sorted(rows, key=lambda row: (row.created_at, str(row.index_id)))

    def canaries(self, index_id):
        self.calls.append("canaries")
        self._row(index_id)
        return [self.canary_rows[index_id][no] for no in sorted(self.canary_rows[index_id])]

    def sizes(self, index):
        self.calls.append("sizes")
        chunks = self.chunks[index.index_id].values()
        text = sum(len(chunk.text.encode()) for chunk, _, _ in chunks)
        return IndexSizes(text, len(chunks) * (4 * index.spec.dims + 8), 0)

    def relation_sizes(self, embedder_id):
        self.calls.append("relation_sizes")
        return {"retrieval_index": 8192, f"{VECTOR_TABLE}_hnsw": None}

    def read_chunks(self, index):
        self.calls.append("read_chunks")
        stored = self._row(index.index_id)
        if stored.spec.compat_hash != index.spec.compat_hash:
            raise IndexMismatchError(f"index {index.index_id}: the stored row has another hash")
        if stored.state != "ready":
            raise IndexStateError(f"index {index.index_id} is {stored.state}, not ready")
        return [
            StoredChunk(
                chunk.doc_code,
                chunk.chunk_no,
                chunk.clause_ids,
                chunk.char_start,
                chunk.char_end,
                chunk.text,
                digest,
            )
            for (_, _), (chunk, _, digest) in sorted(self.chunks[index.index_id].items())
        ]

    def search(self, index, query, *, compat_hash, k, mode="hnsw", ef_search=40):
        self.calls.append("search")
        self.search_args.append((index, query, compat_hash, k, mode, ef_search))
        store_module._check_search(index, query, compat_hash, k, mode, ef_search)
        stored = self._row(index.index_id)
        if stored.spec.compat_hash != index.spec.compat_hash:
            raise IndexMismatchError(f"index {index.index_id}: the stored row has another hash")
        if stored.state != "ready":
            raise IndexStateError(f"index {index.index_id} is {stored.state}, not ready")
        ranked = sorted(
            (1.0 - _cosine(vector, query), doc_code, chunk_no, chunk)
            for (doc_code, chunk_no), (chunk, vector, _) in self.chunks[index.index_id].items()
        )
        return [
            Hit(doc_code, chunk_no, chunk.clause_ids, chunk.char_start, chunk.char_end, distance)
            for distance, doc_code, chunk_no, chunk in ranked[:k]
        ]


def _cosine(a, b):
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(math.fsum(x * x for x in a)) * math.sqrt(math.fsum(y * y for y in b)))
