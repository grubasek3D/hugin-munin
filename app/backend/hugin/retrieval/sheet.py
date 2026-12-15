"""The retrieval sheet's runner (design note ``tech/retrieval-v1.md`` section 7, step 7).

For the ready indexes it is given (one per chunker variant of the active embedder) and the
queries of ``hugin.retrieval.queries``:

1. **Agreement first** (section 4.6): the canaries are embedded on the query placement and
   compared with each index's build; a refusal (``AgreementError``) stops the run before any
   query is embedded.
2. **Embed** each query on its own call (``kind`` ``query``, the adapter adds the prefix), so
   its latency is its own. All the indexes share the embedder's configuration, so one vector
   serves them all.
3. **Search** each index with each query: the exact scan over every chunk (the reference; the
   gold's rank is known however low it falls), then HNSW for each ``ef_search`` at depth
   ``HNSW_DEPTH``, its top ten compared with the exact top ten.
4. **Score** with ``hugin.retrieval.metrics`` (the hit rule of 2026-10-27: overlap of at least
   half the shorter span; ranks over chunks, not de-duplicated; the clause-level view) in each
   gold view of ``hugin.retrieval.queries``. A hard negative also gets the rank of its
   ``confusable_with`` clause.

``hugin.retrieval.sheet_report`` turns the ``SheetRun`` into the run's files and the printed
table; ``python -m hugin retrieval-sheet`` (``hugin.retrieval.commands``) wires both.

A query text goes to the embedder only (and so to the call log). Nothing here logs, writes or
raises with a text; results name a query by its id.
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from hugin.provider import EmbeddingProvider, EmbedResult
from hugin.retrieval.canaries import Canary
from hugin.retrieval.canary_check import AgreementReport, check_agreement, require_agreement
from hugin.retrieval.index import corpus_sha256
from hugin.retrieval.metrics import Gold, QueryScore, Span, clause_view, is_hit, score_query
from hugin.retrieval.procedures import Procedure
from hugin.retrieval.queries import GOLD_VIEWS, GoldView, SheetQuery, check_gold, gold_of
from hugin.retrieval.search import Retriever, check_embedder
from hugin.retrieval.store import Hit, IndexRow, IndexStore, RetrievalStoreError, SearchMode

# HNSW is searched this deep: section 7.2 compares its top ten with the exact top ten.
HNSW_DEPTH: Final = 10
DEFAULT_EF_SEARCH: Final = (40,)
EF_SEARCH_MAX: Final = 1000  # pgvector's bound, as the store checks it
# Chunks kept per result row (section 7.4: the top five with their distances).
TOP_KEPT: Final = 5


class SheetError(RetrievalStoreError):
    """The sheet cannot run on what it was given. Names ids and counts, never a text."""


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """How an index is searched: ``exact``, or ``hnsw`` with its ``ef_search``."""

    mode: SearchMode
    ef_search: int | None = None

    def __post_init__(self) -> None:
        if (self.mode == "hnsw") != (self.ef_search is not None):
            raise ValueError("ef_search is given for hnsw, and for hnsw only")

    @property
    def label(self) -> str:
        return "exact" if self.ef_search is None else f"hnsw ef {self.ef_search}"


EXACT: Final = SearchConfig("exact")


@dataclass(frozen=True, slots=True)
class SheetIndex:
    """A ready index and the name of its chunker variant."""

    variant: str
    row: IndexRow


# Called with each exact ranking, its index and its query (``run_sheet``'s ``on_exact``).
type ExactHook = Callable[[SheetIndex, SheetQuery, Sequence[Hit]], None]


@dataclass(frozen=True, slots=True)
class EmbeddedQuery:
    """A query and the result of its own embedding call (one vector)."""

    query: SheetQuery
    result: EmbedResult


@dataclass(frozen=True, slots=True)
class QueryResult:
    """One query searched in one index one way, scored.

    ``scores`` has an entry for each gold view in which the query has gold. ``depth`` is how
    many chunks were asked for (every chunk for the exact scan). ``exact_overlap``: for HNSW,
    the share of the exact scan's first ``HNSW_DEPTH`` chunks that HNSW also returned in its
    first ``HNSW_DEPTH`` (recall@10 of the approximation; 1.0 when they agree).
    ``confusable_rank``: for a hard negative, the chunk rank of the first chunk that hits its
    ``confusable_with`` clause. ``search_ms`` is the wall time of the search, ``embed_ms`` the
    query's embedding call.
    """

    variant: str
    index_id: str
    search: SearchConfig
    query: SheetQuery
    depth: int
    scores: Mapping[GoldView, QueryScore]
    top: tuple[Hit, ...]
    exact_overlap: float | None
    confusable_rank: int | None
    embed_ms: int
    search_ms: float
    embed_call_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EmbedderInfo:
    """What embedded the queries: for the manifest."""

    embedder_id: str
    config_version: str
    compat_hash: str
    placement: str
    query_prefix: str
    engine: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class SheetRun:
    indexes: tuple[SheetIndex, ...]
    searches: tuple[SearchConfig, ...]
    queries: tuple[SheetQuery, ...]
    results: tuple[QueryResult, ...]
    agreement: tuple[AgreementReport, ...]
    embedder: EmbedderInfo
    corpus_sha256: str


def clause_spans(procedures: Sequence[Procedure]) -> dict[str, Span]:
    """Every clause's span, by clause id: the gold side of the hit rule."""
    return {
        clause.id: Span(procedure.code, clause.char_start, clause.char_end)
        for procedure in procedures
        for clause in procedure.clauses
    }


def score_ranking(
    query: SheetQuery, ranked: Sequence[Hit], spans: Mapping[str, Span]
) -> dict[GoldView, QueryScore]:
    """The query's score in each gold view where it has gold, on ``ranked`` (best first)."""
    return score_spans(query, [_span(hit) for hit in ranked], spans)


def score_spans(
    query: SheetQuery, chunks: Sequence[Span], spans: Mapping[str, Span]
) -> dict[GoldView, QueryScore]:
    """``score_ranking`` on the ranked chunks' spans (any ranking: dense, BM25, fused)."""
    clauses = clause_view(chunks, spans)
    scores: dict[GoldView, QueryScore] = {}
    for view in GOLD_VIEWS:
        if gold := gold_of(query, view):
            golds = [Gold(clause, spans[clause]) for clause in gold]
            scores[view] = score_query(query.id, chunks, golds, spans, clauses=clauses)
    return scores


def confusable_rank(
    query: SheetQuery, ranked: Sequence[Hit], spans: Mapping[str, Span]
) -> int | None:
    """For a hard negative, the 1-based chunk rank of its ``confusable_with`` clause."""
    return confusable_rank_spans(query, [_span(hit) for hit in ranked], spans)


def confusable_rank_spans(
    query: SheetQuery, chunks: Sequence[Span], spans: Mapping[str, Span]
) -> int | None:
    """``confusable_rank`` on the ranked chunks' spans."""
    if query.confusable_with is None:
        return None
    clause = spans[query.confusable_with]
    return next((n for n, chunk in enumerate(chunks, start=1) if is_hit(chunk, clause)), None)


def top_overlap(hnsw: Sequence[Hit], exact: Sequence[Hit], depth: int = HNSW_DEPTH) -> float:
    """The share of the first ``depth`` chunks of ``exact`` that are among the first ``depth``
    of ``hnsw`` (1.0 for no exact chunk)."""
    exact_keys = {(hit.doc_code, hit.chunk_no) for hit in exact[:depth]}
    if not exact_keys:
        return 1.0
    found = sum(1 for hit in hnsw[:depth] if (hit.doc_code, hit.chunk_no) in exact_keys)
    return found / len(exact_keys)


def _span(hit: Hit) -> Span:
    return Span(hit.doc_code, hit.char_start, hit.char_end)


async def run_sheet(
    store: IndexStore,
    embedder: EmbeddingProvider,
    indexes: Sequence[SheetIndex],
    queries: Sequence[SheetQuery],
    procedures: Sequence[Procedure],
    canaries: Sequence[Canary],
    *,
    ef_searches: Sequence[int] = DEFAULT_EF_SEARCH,
    clock: Callable[[], float] = time.perf_counter,
    on_exact: ExactHook | None = None,
) -> SheetRun:
    """Check, embed, search and score (the module's steps 1 to 4). Refuses before any model
    call: no index or no query, an index of another embedder configuration or of another
    corpus than ``procedures``, a gold clause the corpus lacks.

    ``on_exact`` is given each exact ranking (every chunk of the index, nearest first) with
    its index and query, after the search is timed: the hybrid part of the sheet
    (``hugin.retrieval.hybrid``, package 1.9) ranks and fuses from it."""
    if not indexes:
        raise SheetError("no index to search")
    if not queries:
        raise SheetError("no query to search with")
    spans = clause_spans(procedures)
    check_gold(queries, spans)
    corpus = corpus_sha256(procedures)
    for index in indexes:
        check_embedder(index.row, embedder)
        if index.row.spec.corpus_sha256 != corpus:
            raise SheetError(
                f"index {index.row.index_id} ({index.variant}) was built from another corpus"
                f" ({index.row.spec.corpus_sha256[:12]}) than the procedures read now"
                f" ({corpus[:12]})"
            )
    if bad := [ef for ef in ef_searches if not 1 <= ef <= EF_SEARCH_MAX]:
        raise SheetError(f"ef_search {bad[0]} is not 1 to {EF_SEARCH_MAX}")
    searches = (EXACT, *(SearchConfig("hnsw", ef) for ef in dict.fromkeys(ef_searches)))

    reports = await check_agreement(
        store, embedder, canaries, indexes=[index.row for index in indexes]
    )
    require_agreement(reports)
    engine = await embedder.engine()
    embedded = [
        EmbeddedQuery(query, await embedder.embed([query.text], "query")) for query in queries
    ]
    prefixes = {item.result.prefix for item in embedded}
    if len(prefixes) != 1:
        raise SheetError("the query prefix changed during the run")

    retriever = Retriever(store, embedder)
    results: list[QueryResult] = []
    for index in indexes:
        everything = index.row.n_chunks or HNSW_DEPTH
        for item in embedded:
            exact: list[Hit] = []
            for search in searches:
                depth = everything if search.mode == "exact" else HNSW_DEPTH
                started = clock()
                (ranked,) = retriever.search(
                    index.row,
                    item.result,
                    k=depth,
                    mode=search.mode,
                    ef_search=search.ef_search or DEFAULT_EF_SEARCH[0],
                )
                search_ms = (clock() - started) * 1000
                overlap = None
                if search.mode == "exact":
                    exact = ranked
                    if on_exact is not None:
                        on_exact(index, item.query, ranked)
                else:
                    overlap = top_overlap(ranked, exact)
                results.append(
                    QueryResult(
                        variant=index.variant,
                        index_id=str(index.row.index_id),
                        search=search,
                        query=item.query,
                        depth=depth,
                        scores=score_ranking(item.query, ranked, spans),
                        top=tuple(ranked[:TOP_KEPT]),
                        exact_overlap=overlap,
                        confusable_rank=confusable_rank(item.query, ranked, spans),
                        embed_ms=item.result.latency_ms,
                        search_ms=search_ms,
                        embed_call_ids=item.result.call_ids,
                    )
                )
    return SheetRun(
        indexes=tuple(indexes),
        searches=searches,
        queries=tuple(queries),
        results=tuple(results),
        agreement=tuple(reports),
        embedder=EmbedderInfo(
            embedder_id=embedder.embedder_id,
            config_version=embedder.config_version,
            compat_hash=embedder.compat_hash,
            placement=embedder.placement,
            query_prefix=prefixes.pop(),
            engine=engine,
        ),
        corpus_sha256=corpus,
    )
