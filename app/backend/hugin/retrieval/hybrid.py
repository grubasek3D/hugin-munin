"""Dense, BM25 and their RRF fusion side by side on the retrieval sheet (package 1.9).

For each index the sheet searches, a ``LexicalIndex``: BM25 (``hugin.retrieval.lexical``) over
the index's own chunks, read from the store (``read_chunks``). Each chunk is indexed under the
very string its vector was embedded from: the clause chunker is run again on the procedures
(title and section heading for ``clause-title_section``, the bare clause for ``clause-none``),
a fixed window is its stored slice (which must be the procedure's text at its span), and every
text is checked against the chunk's stored ``embed_sha256`` (passage prefix included), so a
lexical index that does not hold what the dense index embedded is refused (``HybridError``).
No token counter is needed for that check.

For each query and index, from the dense **exact** ranking (every chunk, nearest first; the
reference of the sheet), three rankings over the same chunks, scored by the sheet's own hit
rule and gold views (``hugin.retrieval.sheet.score_spans``):

- ``dense``: the exact ranking as it is;
- ``bm25``: the chunks that share a token with the query, best first (fewer than all, none
  for a query with no token the index holds: such a query is a miss);
- ``rrf``: reciprocal rank fusion (``hugin.retrieval.fusion``, k = 60) of the two.

HNSW rankings are not fused: the exact scan is the reference, and at ``ef_search`` 100 HNSW
returned the exact top ten on every query (runs of 2026-11-13 and 2026-11-15).

Files, beside a sheet run's own (``python -m hugin retrieval-sheet CASE_ID --hybrid``) or in a
directory of their own for a re-scored stored run (``python -m hugin retrieval hybrid RUN_ID``,
``hugin.retrieval.hybrid_replay``): ``hybrid.jsonl`` (one row per query, index and method; no
query text), ``hybrid-summary.json`` (every number of the printed section; all of it follows
from ``hybrid.jsonl``). ``render_hybrid`` prints the section from the summary.

A query's text is read here for BM25 only and never written, logged or raised.
"""

import json
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, TextIO

from hugin.core.private_dirs import make_private_dirs
from hugin.retrieval.chunk_clause import clause_chunks
from hugin.retrieval.fusion import RRF_K, rrf
from hugin.retrieval.index import variant_of
from hugin.retrieval.lexical import Bm25Index, ChunkKey, LexicalConfig
from hugin.retrieval.metrics import DEFAULT_KS, QueryScore, Span, sign_test, summarise
from hugin.retrieval.procedures import Procedure
from hugin.retrieval.queries import GOLD_VIEWS, GoldView, QuerySet, SheetQuery, gold_of
from hugin.retrieval.sheet import (
    TOP_KEPT,
    SheetError,
    SheetIndex,
    confusable_rank_spans,
    score_spans,
)
from hugin.retrieval.sheet_report import REPORT_SETS, SIGN_TEST_K, is_noise, report_views
from hugin.retrieval.store import Hit, StoredChunk, embedded_text_sha256
from hugin.retrieval.tokens import WhitespaceCounter

type Json = dict[str, Any]
type Method = Literal["dense", "bm25", "rrf"]

METHODS: Final[tuple[Method, ...]] = ("dense", "bm25", "rrf")
# What a row's ``top[].value`` is, per method.
VALUE_OF: Final[Mapping[Method, str]] = {
    "dense": "cosine distance (lower is nearer)",
    "bm25": "BM25 score (higher is better)",
    "rrf": "RRF score (higher is better)",
}
HYBRID_RESULTS_NAME: Final = "hybrid.jsonl"
HYBRID_SUMMARY_NAME: Final = "hybrid-summary.json"
HYBRID_MANIFEST_NAME: Final = "hybrid-manifest.json"


class HybridError(SheetError):
    """The lexical side cannot be built or fused. Names ids and counts, never a text."""


@dataclass(frozen=True, slots=True)
class LexicalIndex:
    """BM25 over the chunks of one index, and those chunks by key."""

    variant: str
    index_id: str
    chunks: Mapping[ChunkKey, StoredChunk]
    bm25: Bm25Index


@dataclass(frozen=True, slots=True)
class Ranked:
    """One ranked chunk of any method; ``value`` is the method's own (``VALUE_OF``)."""

    doc_code: str
    chunk_no: int
    clause_ids: tuple[str, ...]
    value: float


@dataclass(frozen=True, slots=True)
class HybridResult:
    """One query ranked in one index by one method, scored in each gold view it has gold in.
    ``ranked`` is how many chunks the ranking holds (BM25: those sharing a token)."""

    variant: str
    index_id: str
    method: Method
    query: SheetQuery
    ranked: int
    scores: Mapping[GoldView, QueryScore]
    top: tuple[Ranked, ...]
    confusable_rank: int | None


# --- The lexical index ---------------------------------------------------------------------


def lexical_texts(
    index: SheetIndex, stored: Sequence[StoredChunk], procedures: Sequence[Procedure]
) -> dict[ChunkKey, str]:
    """The string each chunk of ``index`` was embedded from (without the passage prefix),
    checked against its stored ``embed_sha256``; see the module's docstring."""
    spec = index.row.spec
    variant = variant_of(spec)
    name = f"index {index.row.index_id} ({index.variant})"
    if variant is None:
        raise HybridError(f"{name}: chunker parameters of no known variant")
    if index.row.n_chunks is not None and len(stored) != index.row.n_chunks:
        raise HybridError(f"{name}: {len(stored)} chunks read, the index has {index.row.n_chunks}")
    prefix = spec.identity.get("passage_prefix", "")
    if not isinstance(prefix, str):
        raise HybridError(f"{name}: the passage prefix in its identity is not a string")
    # Each chunk's candidate text and span: the clause chunker run again (it needs no real
    # token count when no limit is checked), or the stored slice of a fixed window.
    candidates: dict[ChunkKey, tuple[str, int, int]] = {}
    match variant.chunker:
        case "clause":
            counter = WhitespaceCounter()
            for procedure in procedures:
                for rebuilt in clause_chunks(
                    procedure, counter, context=variant.params["context"], max_input_tokens=None
                ):
                    candidates[(rebuilt.doc_code, rebuilt.chunk_no)] = (
                        rebuilt.embed_text,
                        rebuilt.char_start,
                        rebuilt.char_end,
                    )
        case "fixed":
            # A window is embedded as stored, which must be the procedure's text at its span.
            files = {procedure.code: procedure.text for procedure in procedures}
            candidates = {
                (window.doc_code, window.chunk_no): (
                    window.text,
                    window.char_start,
                    window.char_end,
                )
                for window in stored
                if files.get(window.doc_code, "")[window.char_start : window.char_end]
                == window.text
            }
    found: dict[ChunkKey, str] = {}
    for chunk in stored:
        key = (chunk.doc_code, chunk.chunk_no)
        if key in found:
            raise HybridError(f"{name}: chunk {chunk.doc_code}/{chunk.chunk_no} is read twice")
        text, start, end = candidates.get(key, ("", -1, -1))
        same_span = (start, end) == (chunk.char_start, chunk.char_end)
        if not same_span or embedded_text_sha256(prefix, text) != chunk.embed_sha256:
            raise HybridError(
                f"{name}: chunk {chunk.doc_code}/{chunk.chunk_no} was embedded from another"
                " text or span than the lexical index would hold"
            )
        found[key] = text
    return found


def lexical_index(
    index: SheetIndex,
    stored: Sequence[StoredChunk],
    procedures: Sequence[Procedure],
    config: LexicalConfig | None = None,
) -> LexicalIndex:
    """BM25 over ``index``'s chunks (``stored``, from ``read_chunks``), each under the string
    it was embedded from."""
    texts = lexical_texts(index, stored, procedures)
    chunks = {(chunk.doc_code, chunk.chunk_no): chunk for chunk in stored}
    return LexicalIndex(
        variant=index.variant,
        index_id=str(index.row.index_id),
        chunks=chunks,
        bm25=Bm25Index(((key, texts[key]) for key in sorted(chunks)), config),
    )


# --- Rankings ------------------------------------------------------------------------------


def hybrid_results(
    lexical: LexicalIndex,
    query: SheetQuery,
    dense: Sequence[Hit],
    spans: Mapping[str, Span],
    *,
    rrf_k: int = RRF_K,
) -> tuple[HybridResult, ...]:
    """The query's ``dense``, ``bm25`` and ``rrf`` results in ``lexical``'s index, from the
    exact ``dense`` ranking (every chunk of the index once, nearest first)."""
    keys = [(hit.doc_code, hit.chunk_no) for hit in dense]
    if len(keys) != len(lexical.chunks) or set(keys) != set(lexical.chunks):
        raise HybridError(
            f"index {lexical.index_id}: the dense ranking does not hold every chunk once"
            f" ({len(keys)} ranked, {len(lexical.chunks)} chunks): fusion needs the exact scan"
        )
    for hit in dense:
        chunk = lexical.chunks[(hit.doc_code, hit.chunk_no)]
        if (hit.char_start, hit.char_end) != (chunk.char_start, chunk.char_end):
            raise HybridError(
                f"index {lexical.index_id}: chunk {hit.doc_code}/{hit.chunk_no} has another span"
                " in the search than in the chunk table"
            )
    bm25 = lexical.bm25.rank(query.text)
    fused = rrf([keys, [key for key, _ in bm25]], k=rrf_k)
    rankings: dict[Method, list[tuple[ChunkKey, float]]] = {
        "dense": [(key, hit.distance) for key, hit in zip(keys, dense, strict=True)],
        "bm25": bm25,
        "rrf": [(key, float(score)) for key, score in fused],
    }
    return tuple(
        _result(lexical, query, method, ranking, spans) for method, ranking in rankings.items()
    )


def _result(
    lexical: LexicalIndex,
    query: SheetQuery,
    method: Method,
    ranking: Sequence[tuple[ChunkKey, float]],
    spans: Mapping[str, Span],
) -> HybridResult:
    chunks = [lexical.chunks[key] for key, _ in ranking]
    chunk_spans = [Span(c.doc_code, c.char_start, c.char_end) for c in chunks]
    return HybridResult(
        variant=lexical.variant,
        index_id=lexical.index_id,
        method=method,
        query=query,
        ranked=len(ranking),
        scores=score_spans(query, chunk_spans, spans),
        top=tuple(
            Ranked(chunk.doc_code, chunk.chunk_no, chunk.clause_ids, value)
            for chunk, (_, value) in zip(chunks[:TOP_KEPT], ranking, strict=False)
        ),
        confusable_rank=confusable_rank_spans(query, chunk_spans, spans),
    )


class HybridCollector:
    """``run_sheet``'s ``on_exact`` hook: the hybrid results of every exact ranking, in the
    order the sheet searches (index, then query)."""

    def __init__(
        self,
        lexical: Mapping[str, LexicalIndex],
        spans: Mapping[str, Span],
        *,
        rrf_k: int = RRF_K,
    ) -> None:
        self._lexical = lexical
        self._spans = spans
        self.rrf_k = rrf_k
        self.results: list[HybridResult] = []

    def __call__(self, index: SheetIndex, query: SheetQuery, ranked: Sequence[Hit]) -> None:
        lexical = self._lexical.get(str(index.row.index_id))
        if lexical is None:
            raise HybridError(f"index {index.row.index_id} has no lexical index")
        self.results.extend(hybrid_results(lexical, query, ranked, self._spans, rrf_k=self.rrf_k))


# --- hybrid.jsonl --------------------------------------------------------------------------


def hybrid_row(run_id: str, result: HybridResult) -> Json:
    """One line of ``hybrid.jsonl``. Names the query by its id; never its text."""
    query = result.query
    return {
        "run_id": run_id,
        "variant": result.variant,
        "index_id": result.index_id,
        "method": result.method,
        "query_set": query.query_set,
        "query_id": query.id,
        "kind": query.kind,
        "gold": {view: list(gold_of(query, view)) for view in GOLD_VIEWS},
        "ranks": {
            view: _score_json(result.scores[view]) if view in result.scores else None
            for view in GOLD_VIEWS
        },
        "ranked": result.ranked,
        "value": VALUE_OF[result.method],
        "top": [
            {
                "doc_code": item.doc_code,
                "chunk_no": item.chunk_no,
                "clause_ids": list(item.clause_ids),
                "value": item.value,
            }
            for item in result.top
        ],
        "confusable_with": query.confusable_with,
        "confusable_rank": result.confusable_rank,
    }


def _score_json(score: QueryScore) -> Json:
    return {
        "chunk_rank": score.chunk_rank,
        "clause_rank": score.clause_rank,
        "gold_found_top5": score.gold_found,
        "gold_total": score.gold_total,
        "distinct_clauses_top5": score.distinct_clauses,
    }


# --- hybrid-summary.json -------------------------------------------------------------------


def lexical_record(config: LexicalConfig, rrf_k: int) -> Json:
    """How the lexical side and the fusion were made, for a manifest and the summary."""
    return {
        "bm25": config.as_dict(),
        "fusion": {"method": "rrf", "k": rrf_k},
        "dense": "the exact scan of the same index (every chunk); HNSW is not fused",
        "lexical_text": (
            "each chunk's embedded text (clause chunker rebuilt from the procedures, fixed"
            " windows as stored), checked against the chunk's embed_sha256"
        ),
        "methods": dict(VALUE_OF),
    }


def build_hybrid_summary(
    results: Sequence[HybridResult],
    *,
    run_id: str,
    case_id: str,
    config: LexicalConfig,
    rrf_k: int,
) -> Json:
    """Every number of the hybrid section; see the module's docstring."""
    grouped: dict[tuple[str, Method], list[HybridResult]] = defaultdict(list)
    for result in results:
        grouped[(result.variant, result.method)].append(result)
    variants = list(dict.fromkeys(result.variant for result in results))
    present = {result.query.query_set for result in results}
    sets = _sets(present)
    return {
        "run_id": run_id,
        "case_id": case_id,
        "ks": list(DEFAULT_KS),
        "lexical": lexical_record(config, rrf_k),
        "metrics": _metrics(variants, grouped, sets),
        "against_dense": _against_dense(variants, grouped, sets),
        "hard_negatives": _hard_negatives(variants, grouped),
        "bm25_coverage": _coverage(variants, grouped),
    }


def _sets(present: set[QuerySet]) -> list[tuple[str, frozenset[QuerySet]]]:
    return [
        (name, members)
        for name, members in REPORT_SETS.items()
        if members <= present or (len(members) == 1 and members & present)
    ]


def _chosen(
    results: Iterable[HybridResult], members: frozenset[QuerySet], view: GoldView
) -> list[HybridResult]:
    return [r for r in results if r.query.query_set in members and view in r.scores]


def _metrics(
    variants: Sequence[str],
    grouped: Mapping[tuple[str, Method], list[HybridResult]],
    sets: Sequence[tuple[str, frozenset[QuerySet]]],
) -> list[Json]:
    entries = []
    for variant in variants:
        for method in METHODS:
            results = grouped.get((variant, method), [])
            for set_name, members in sets:
                for view in report_views(set_name):
                    chosen = _chosen(results, members, view)
                    entries.append(
                        {
                            "variant": variant,
                            "index_id": results[0].index_id if results else None,
                            "method": method,
                            "query_set": set_name,
                            "gold": view,
                            "summary": summarise([r.scores[view] for r in chosen]).as_dict(),
                        }
                    )
    return entries


def _against_dense(
    variants: Sequence[str],
    grouped: Mapping[tuple[str, Method], list[HybridResult]],
    sets: Sequence[tuple[str, frozenset[QuerySet]]],
) -> list[Json]:
    """BM25 and RRF against dense on the strict gold, per variant and set: the counts at each
    k, MRR@5, and the paired sign test on hit@``SIGN_TEST_K``."""
    entries = []
    for variant in variants:
        dense = grouped.get((variant, "dense"), [])
        for method in ("bm25", "rrf"):
            other = grouped.get((variant, method), [])
            for set_name, members in sets:
                base = [r.scores["strict"] for r in _chosen(dense, members, "strict")]
                new = [r.scores["strict"] for r in _chosen(other, members, "strict")]
                if not base:
                    continue
                a, b = summarise(base), summarise(new)
                only_method, only_dense, p = sign_test(new, base, k=SIGN_TEST_K)
                entries.append(
                    {
                        "variant": variant,
                        "method": method,
                        "query_set": set_name,
                        "gold": "strict",
                        "n": a.n,
                        "recall": {
                            f"@{k}": {
                                "dense": a.recall[k].hits,
                                "method": b.recall[k].hits,
                                "delta": b.recall[k].hits - a.recall[k].hits,
                            }
                            for k in DEFAULT_KS
                        },
                        "mrr": {
                            f"@{k}": {
                                "dense": a.mrr[k],
                                "method": b.mrr[k],
                                "delta": b.mrr[k] - a.mrr[k],
                            }
                            for k in DEFAULT_KS
                        },
                        "sign_test": {
                            "k": SIGN_TEST_K,
                            "only_method": only_method,
                            "only_dense": only_dense,
                            "p": p,
                            "noise": is_noise(only_method, only_dense),
                        },
                    }
                )
    return entries


def _hard_negatives(
    variants: Sequence[str], grouped: Mapping[tuple[str, Method], list[HybridResult]]
) -> list[Json]:
    entries = []
    for variant in variants:
        for method in METHODS:
            negatives = [r for r in grouped.get((variant, method), []) if r.query.confusable_with]
            if not negatives:
                continue
            above = [r.query.id for r in negatives if _confusable_above(r)]
            entries.append(
                {
                    "variant": variant,
                    "method": method,
                    "confusable_above_gold": {"hits": len(above), "total": len(negatives)},
                    "query_ids": above,
                }
            )
    return entries


def _confusable_above(result: HybridResult) -> bool:
    if result.confusable_rank is None:
        return False
    gold = result.scores["strict"].chunk_rank
    return gold is None or result.confusable_rank < gold


def _coverage(
    variants: Sequence[str], grouped: Mapping[tuple[str, Method], list[HybridResult]]
) -> list[Json]:
    """How much BM25 ranks: queries with no chunk at all, and the mean chunks ranked."""
    entries = []
    for variant in variants:
        results = grouped.get((variant, "bm25"), [])
        dense = grouped.get((variant, "dense"), [])
        if not results:
            continue
        entries.append(
            {
                "variant": variant,
                "queries": len(results),
                "queries_with_no_chunk": sum(1 for r in results if r.ranked == 0),
                "mean_chunks_ranked": sum(r.ranked for r in results) / len(results),
                "chunks_in_index": dense[0].ranked if dense else None,
            }
        )
    return entries


# --- The printed section -------------------------------------------------------------------


def render_hybrid(summary: Json) -> str:
    """The hybrid section as markdown, from its summary."""
    lexical = summary["lexical"]
    bm25 = lexical["bm25"]
    lines = [
        "## Dense, BM25 and RRF fusion side by side (exact scan)",
        "",
        f"- BM25 (k1 {bm25['k1']}, b {bm25['b']}, tokens `{bm25['tokenizer']}`) over each"
        " index's own chunks, each under the text its vector was embedded from; RRF with"
        f" k = {lexical['fusion']['k']} of the dense exact ranking and the BM25 ranking."
        " Parameters are the usual defaults, not tuned on these queries.",
        "- A query whose tokens no chunk holds gets no BM25 ranking: a miss for BM25; RRF then"
        " keeps the dense order.",
        "",
        "| variant | set | method | n | R@1 | R@3 | R@5 | MRR@1 | MRR@3 | MRR@5 | clause R@5"
        " | clause MRR@5 |",
        "|" + "---|" * 12,
    ]
    for entry in summary["metrics"]:
        if entry["gold"] != "strict":
            continue
        s = entry["summary"]
        cells = [entry["variant"], entry["query_set"], entry["method"], str(s["n"])]
        cells += [_rate(s["recall"][f"@{k}"]) for k in DEFAULT_KS]
        cells += [f"{s['mrr'][f'@{k}']:.3f}" for k in DEFAULT_KS]
        cells += [_rate(s["clause_recall"]["@5"]), f"{s['clause_mrr']['@5']:.3f}"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", *_against_lines(summary), *_negative_lines(summary), *_coverage_lines(summary)]
    return "\n".join(lines) + "\n"


def _rate(rate: Json) -> str:
    total = rate["total"]
    share = 100 * rate["hits"] / total if total else 0.0
    return f"{rate['hits']}/{total} ({share:.0f}%)"


def _against_lines(summary: Json) -> list[str]:
    entries = summary["against_dense"]
    if not entries:
        return []
    lines = [
        f"## Against dense-only (strict gold, chunk level; sign test on hit@{SIGN_TEST_K})",
        "",
        "Counts are queries, dense then the method (difference). Only m and only d count the"
        " queries one hits and the other misses; p is the exact two-sided sign test; a net"
        " difference of one or two queries is noise.",
        "",
        "| variant | set | method | n | R@1 | R@3 | R@5 | MRR@5 | only m | only d | p | note |",
        "|" + "---|" * 12,
    ]
    for e in entries:
        cells = [e["variant"], e["query_set"], e["method"], str(e["n"])]
        cells += [_change(e["recall"][f"@{k}"], "d") for k in DEFAULT_KS]
        cells += [_change(e["mrr"]["@5"], ".3f")]
        test = e["sign_test"]
        cells += [str(test["only_method"]), str(test["only_dense"]), f"{test['p']:.3f}"]
        cells += ["noise" if test["noise"] else ""]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", *(_sentence(e) for e in entries if e["query_set"] in ("key", "paraphrase"))]
    return [*lines, ""]


def _change(cell: Json, form: str) -> str:
    sign = "+" if cell["delta"] > 0 else ""
    return f"{cell['dense']:{form}} → {cell['method']:{form}} ({sign}{cell['delta']:{form}})"


def _sentence(e: Json) -> str:
    """The plan's check, one sentence per variant, set and method."""
    r5, mrr, test = e["recall"]["@5"], e["mrr"]["@5"], e["sign_test"]
    name = "RRF fusion" if e["method"] == "rrf" else "BM25 alone"
    verdict = "noise" if test["noise"] else f"p {test['p']:.3f}"
    return (
        f"- {e['variant']}, {e['query_set']} ({e['n']} queries): {name} changes R@5 from"
        f" {r5['dense']} to {r5['method']} ({r5['delta']:+d}) and MRR@5 from {mrr['dense']:.3f}"
        f" to {mrr['method']:.3f} ({mrr['delta']:+.3f}) against dense-only; hit@{test['k']}"
        f" only {e['method']} {test['only_method']}, only dense {test['only_dense']} ({verdict})."
    )


def _negative_lines(summary: Json) -> list[str]:
    entries = summary["hard_negatives"]
    if not entries:
        return []
    lines = [
        "## Hard negatives by method: the confusable clause ranks above the gold",
        "",
        "| variant | method | above gold | queries |",
        "|---|---|---|---|",
    ]
    for e in entries:
        ids = ", ".join(e["query_ids"]) or "none"
        lines.append(
            f"| {e['variant']} | {e['method']} | {_rate(e['confusable_above_gold'])} | {ids} |"
        )
    return [*lines, ""]


def _coverage_lines(summary: Json) -> list[str]:
    entries = summary["bm25_coverage"]
    if not entries:
        return []
    lines = [
        "## What BM25 ranks",
        "",
        "| variant | queries | with no chunk | mean chunks ranked | chunks in the index |",
        "|---|---|---|---|---|",
    ]
    for e in entries:
        lines.append(
            f"| {e['variant']} | {e['queries']} | {e['queries_with_no_chunk']} |"
            f" {e['mean_chunks_ranked']:.1f} | {e['chunks_in_index']} |"
        )
    return [*lines, ""]


# --- Files ---------------------------------------------------------------------------------


def write_hybrid(
    directory: Path, rows: Sequence[Json], summary: Json, manifest: Json | None = None
) -> list[str]:
    """``hybrid.jsonl``, ``hybrid-summary.json`` and, when given, ``hybrid-manifest.json`` in
    ``directory`` (made, owner only, when missing), each new and readable by the owner only;
    the names written."""
    if not directory.exists():
        make_private_dirs(directory.parent)
        directory.mkdir(mode=0o700)
    with _owner_only(directory / HYBRID_RESULTS_NAME) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    names = [HYBRID_RESULTS_NAME]
    files = [(HYBRID_SUMMARY_NAME, summary)]
    if manifest is not None:
        files.append((HYBRID_MANIFEST_NAME, manifest))
    for name, data in files:
        with _owner_only(directory / name) as handle:
            handle.write(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        names.append(name)
    return names


def _owner_only(path: Path) -> TextIO:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    return os.fdopen(fd, "w", encoding="utf-8")
