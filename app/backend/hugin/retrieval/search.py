"""The search of a ready index (design note ``tech/retrieval-v1.md`` sections 4.3, 4.4 and 5.3).

``Retriever`` embeds query texts on the query placement and ranks the chunks of one index for
each. Every search is refused before any SQL unless the query vectors come from the index's
embedder configuration (``compat_hash``), are queries, not passages, and have the index's
dimension (``check_queries``); the store checks the hash and the state again inside its
transaction. ``hnsw`` uses the vector index (iterative scan, ``ef_search``, default 40);
``exact`` scans every vector, the reference.

A query is derived from a case (``.ai/rules/data-handling.md``): its text goes to the embedder,
and so to the call log, and nowhere else. Only its vector reaches the store, as a parameter of
one ``select``; it is never written. Nothing here logs, and no error carries a text or a vector.
"""

from collections.abc import Sequence
from typing import Final

from hugin.provider import EmbeddingProvider, EmbedResult
from hugin.retrieval.store import (
    Hit,
    IndexMismatchError,
    IndexRow,
    IndexStateError,
    IndexStore,
    SearchMode,
)

DEFAULT_K: Final = 10
DEFAULT_EF_SEARCH: Final = 40


def check_embedder(index: IndexRow, embedder: EmbeddingProvider) -> None:
    """Refuse an embedder whose configuration is not the index's, before any model call."""
    if (embedder.embedder_id, embedder.compat_hash) != (
        index.spec.embedder_id,
        index.spec.compat_hash,
    ):
        raise IndexMismatchError(
            f"index {index.index_id} was built by another embedder configuration than"
            f" {embedder.embedder_id!r} ({embedder.placement})"
        )
    if embedder.dimensions != index.spec.dims:
        raise IndexMismatchError(
            f"index {index.index_id} has {index.spec.dims} dimensions, the embedder"
            f" {embedder.dimensions}"
        )


def check_queries(index: IndexRow, queries: EmbedResult) -> None:
    """The refusal of section 4.4, on every search and before any SQL: the vectors must come
    from the index's embedder configuration, be of kind ``query``, and have the index's
    dimension; the index must be ready."""
    if (queries.embedder_id, queries.compat_hash) != (
        index.spec.embedder_id,
        index.spec.compat_hash,
    ):
        raise IndexMismatchError(
            f"index {index.index_id} was built by another embedder configuration than the query's"
        )
    if queries.kind != "query":
        raise IndexMismatchError(
            f"index {index.index_id}: the vectors are passages, not queries (no query prefix)"
        )
    if wrong := [n for n, vector in enumerate(queries.vectors) if len(vector) != index.spec.dims]:
        raise IndexMismatchError(
            f"index {index.index_id} has {index.spec.dims} dimensions, query {wrong[0]}"
            f" {len(queries.vectors[wrong[0]])}"
        )
    if index.state != "ready":
        raise IndexStateError(f"index {index.index_id} is {index.state}, not ready")


class Retriever:
    """Query texts in, ranked chunks of one index out, one list per text.

    ``embedder`` is opened on the query placement (``Settings.embed_query_placement``); an
    index built on another placement of the same embedder has the same ``compat_hash`` and is
    searched as is. ``store`` is the retrieval store (``IndexStore``).
    """

    def __init__(self, store: IndexStore, embedder: EmbeddingProvider) -> None:
        self._store = store
        self._embedder = embedder

    async def embed(self, index: IndexRow, texts: Sequence[str]) -> EmbedResult:
        """The query vectors of ``texts`` (the query prefix added by the adapter), after the
        embedder is checked against ``index``: a refused query is never sent."""
        check_embedder(index, self._embedder)
        if index.state != "ready":
            raise IndexStateError(f"index {index.index_id} is {index.state}, not ready")
        return await self._embedder.embed(texts, "query")

    def search(
        self,
        index: IndexRow,
        queries: EmbedResult,
        *,
        k: int = DEFAULT_K,
        mode: SearchMode = "hnsw",
        ef_search: int = DEFAULT_EF_SEARCH,
    ) -> list[list[Hit]]:
        """The ``k`` nearest chunks of ``index`` for each query vector, nearest first (fewer
        when the index has fewer chunks). Refused before any SQL by ``check_queries``."""
        check_queries(index, queries)
        return [
            self._store.search(
                index,
                vector,
                compat_hash=queries.compat_hash,
                k=k,
                mode=mode,
                ef_search=ef_search,
            )
            for vector in queries.vectors
        ]

    async def query(
        self,
        index: IndexRow,
        texts: Sequence[str],
        *,
        k: int = DEFAULT_K,
        mode: SearchMode = "hnsw",
        ef_search: int = DEFAULT_EF_SEARCH,
    ) -> list[list[Hit]]:
        """``embed`` then ``search``."""
        queries = await self.embed(index, texts)
        return self.search(index, queries, k=k, mode=mode, ef_search=ef_search)
