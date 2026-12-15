"""Retrieval metrics, the pure part (design note ``tech/retrieval-v1.md`` section 7).

**Hit rule** (decided 2026-10-27): a chunk is a hit for a gold clause when both lie in the
same document and the overlap of their spans is at least half of the *shorter* of the two
(a window inside a clause counts, a clause half inside a window counts, a clause that only
touches the edge does not). Ranks are counted in chunks and are not de-duplicated: a second
chunk of the same clause takes a rank. The clause-level view maps the ranked chunks to
distinct clauses (each chunk gives the clauses it hits, in document order, a clause counted
at its first appearance) and ranks the gold in that list.

For one query ``recall@k`` is 1 if a gold clause is a hit among the first ``k`` ranked items
and ``mrr@k`` is ``1/rank`` of the first hit within ``k``, 0 if none. Over queries, recall is
a count (``34/54``) and MRR a mean. Nothing here reads a query text: a query is its id.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

DEFAULT_KS = (1, 3, 5)
TOP_N = 5  # depth of the coverage and distinct-clause figures


@dataclass(frozen=True, slots=True)
class Span:
    """``[start, end)`` code points of one document's normalised text."""

    doc: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end:
            raise ValueError(f"empty or reversed span {self.start}-{self.end}")

    @property
    def length(self) -> int:
        return self.end - self.start


def overlap(a: Span, b: Span) -> int:
    """Characters shared by two spans of the same document, 0 across documents."""
    if a.doc != b.doc:
        return 0
    return max(0, min(a.end, b.end) - max(a.start, b.start))


def is_hit(chunk: Span, gold: Span) -> bool:
    """The user's hit rule: overlap at least half of the shorter span."""
    return 2 * overlap(chunk, gold) >= min(chunk.length, gold.length) and overlap(chunk, gold) > 0


@dataclass(frozen=True, slots=True)
class Gold:
    """A gold clause: its id and its span."""

    clause_id: str
    span: Span


@dataclass(frozen=True, slots=True)
class QueryScore:
    """Where the gold ranked for one query. ``None`` means no hit in the ranking given."""

    query_id: str
    chunk_rank: int | None  # 1-based, over chunks, no de-duplication
    clause_rank: int | None  # 1-based, over distinct clauses
    gold_found: int  # gold clauses hit by some chunk of the top ``TOP_N``
    gold_total: int
    distinct_clauses: int  # distinct clauses in the top ``TOP_N`` chunks


@dataclass(frozen=True, slots=True)
class Rate:
    hits: int
    total: int

    @property
    def value(self) -> float:
        return self.hits / self.total if self.total else 0.0

    def __str__(self) -> str:
        return f"{self.hits}/{self.total} ({100 * self.value:.1f}%)"


def clause_view(ranked: Sequence[Span], clause_spans: Mapping[str, Span]) -> list[str]:
    """Distinct clause ids in order of first appearance in the ranked chunks."""
    # A chunk hits clauses of its own document only, so each looks at those alone: the sheet
    # ranks every chunk of an index (about 200) against every clause (125) for each query.
    by_doc: dict[str, list[tuple[str, Span]]] = {}
    for clause_id, span in sorted(clause_spans.items(), key=lambda kv: (kv[1].doc, kv[1].start)):
        by_doc.setdefault(span.doc, []).append((clause_id, span))
    seen: dict[str, None] = {}
    for chunk in ranked:
        for clause_id, span in by_doc.get(chunk.doc, ()):
            if is_hit(chunk, span):
                seen.setdefault(clause_id)
    return list(seen)


def score_query(
    query_id: str,
    ranked: Sequence[Span],
    gold: Sequence[Gold],
    clause_spans: Mapping[str, Span],
    *,
    clauses: Sequence[str] | None = None,
) -> QueryScore:
    """Score one query. ``ranked`` is best first; an empty ``gold`` is refused. ``clauses`` is
    ``clause_view(ranked, clause_spans)`` when the caller has it already: it does not depend
    on the gold, so a ranking scored against several gold sets needs it once."""
    if not gold:
        raise ValueError(f"{query_id}: empty gold set")
    chunk_rank = next(
        (i for i, c in enumerate(ranked, start=1) if any(is_hit(c, g.span) for g in gold)),
        None,
    )
    gold_ids = {g.clause_id for g in gold}
    if clauses is None:
        clauses = clause_view(ranked, clause_spans)
    clause_rank = next(
        (i for i, cid in enumerate(clauses, start=1) if cid in gold_ids),
        None,
    )
    top = ranked[:TOP_N]
    found = sum(1 for g in gold if any(is_hit(c, g.span) for c in top))
    return QueryScore(
        query_id=query_id,
        chunk_rank=chunk_rank,
        clause_rank=clause_rank,
        gold_found=found,
        gold_total=len(gold),
        distinct_clauses=len(clause_view(top, clause_spans)),
    )


def recall_at_k(scores: Sequence[QueryScore], k: int, *, clause_level: bool = False) -> Rate:
    ranks = [s.clause_rank if clause_level else s.chunk_rank for s in scores]
    return Rate(sum(1 for r in ranks if r is not None and r <= k), len(ranks))


def mrr_at_k(scores: Sequence[QueryScore], k: int, *, clause_level: bool = False) -> float:
    ranks = [s.clause_rank if clause_level else s.chunk_rank for s in scores]
    if not ranks:
        return 0.0
    return sum(1 / r for r in ranks if r is not None and r <= k) / len(ranks)


@dataclass(frozen=True, slots=True)
class Summary:
    n: int
    recall: dict[int, Rate]
    mrr: dict[int, float]
    clause_recall: dict[int, Rate]
    clause_mrr: dict[int, float]
    gold_coverage_top5: float  # mean share of a query's gold clauses found in the top 5
    distinct_clauses_top5: float  # mean number of distinct clauses in the top 5

    def as_dict(self) -> dict[str, object]:
        """JSON-ready: counts as ``{"hits": h, "total": t}``."""

        def rates(d: dict[int, Rate]) -> dict[str, object]:
            return {f"@{k}": {"hits": r.hits, "total": r.total} for k, r in d.items()}

        return {
            "n": self.n,
            "recall": rates(self.recall),
            "mrr": {f"@{k}": v for k, v in self.mrr.items()},
            "clause_recall": rates(self.clause_recall),
            "clause_mrr": {f"@{k}": v for k, v in self.clause_mrr.items()},
            "gold_coverage_top5": self.gold_coverage_top5,
            "distinct_clauses_top5": self.distinct_clauses_top5,
        }


def summarise(scores: Sequence[QueryScore], ks: Sequence[int] = DEFAULT_KS) -> Summary:
    if any(k < 1 for k in ks):
        raise ValueError("k must be at least 1")
    n = len(scores)
    coverage = sum(s.gold_found / s.gold_total for s in scores) / n if n else 0.0
    distinct = sum(s.distinct_clauses for s in scores) / n if n else 0.0
    return Summary(
        n=n,
        recall={k: recall_at_k(scores, k) for k in ks},
        mrr={k: mrr_at_k(scores, k) for k in ks},
        clause_recall={k: recall_at_k(scores, k, clause_level=True) for k in ks},
        clause_mrr={k: mrr_at_k(scores, k, clause_level=True) for k in ks},
        gold_coverage_top5=coverage,
        distinct_clauses_top5=distinct,
    )


def sign_test(
    a: Sequence[QueryScore], b: Sequence[QueryScore], k: int = 3
) -> tuple[int, int, float]:
    """Paired sign test on hit@k of two configurations over the same queries.

    Returns (queries only ``a`` hit, queries only ``b`` hit, exact two-sided p). Queries are
    paired by id; both lists must hold the same ids. Few discordant queries mean noise.
    """
    ids_a = [s.query_id for s in a]
    if sorted(ids_a) != sorted(s.query_id for s in b) or len(set(ids_a)) != len(ids_a):
        raise ValueError("the two lists must hold the same, distinct query ids")
    hit_b = {s.query_id: _hit(s, k) for s in b}
    only_a = sum(1 for s in a if _hit(s, k) and not hit_b[s.query_id])
    only_b = sum(1 for s in a if not _hit(s, k) and hit_b[s.query_id])
    m = only_a + only_b
    if m == 0:
        return 0, 0, 1.0
    tail = sum(math.comb(m, i) for i in range(min(only_a, only_b) + 1)) / 2**m
    return only_a, only_b, min(1.0, 2 * tail)


def _hit(score: QueryScore, k: int) -> bool:
    return score.chunk_rank is not None and score.chunk_rank <= k
