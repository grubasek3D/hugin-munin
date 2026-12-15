"""The retrieval sheet's report (design note ``tech/retrieval-v1.md`` section 7.4).

A run writes ``<Settings.retrieval_runs_dir>/<run_id>/`` (``var/retrieval/`` by default;
``var/`` is sensitive storage and gitignored):

- ``results.jsonl``: one row per query, index and search (``result_row``): the query's id,
  set and kind, its gold clause ids in each view, where the gold ranked (chunk and clause
  level), the top five chunks with their distances, the share of the exact top ten that HNSW
  also returned, timings and the ids of the query's embedding calls in the call log. No query text.
- ``summary.json``: every metric (``build_summary``): recall@k and MRR@k for k = 1, 3, 5 per
  index, search, query set and gold view, at chunk and clause level, per kind; hard negatives;
  HNSW against the exact scan; sign tests between variants; latency. Everything but the
  latency follows from ``results.jsonl``, so a later record of the run (the evaluation
  pipeline) can be built from the files alone.
- ``manifest.json``: what made the numbers (``build_manifest``): the case and its key file's
  hash, the query sets and where they come from, the corpus hash, the embedder's
  ``config_version``, ``compat_hash``, placement, query prefix and engine, each index (id,
  variant, build placement and engine, size, build time), the searches, the agreement check,
  the code version.

``render`` prints the sheet as markdown from the summary and manifest, so the terminal shows
exactly what the files hold. It says where the queries come from (the key, written by the case
author: an upper bound; the paraphrases), that the case is synthetic, and prints weak numbers
as they are.
"""

import hashlib
import json
import math
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TextIO

from hugin.core.config import REPO_ROOT
from hugin.core.private_dirs import make_private_dirs
from hugin.retrieval.metrics import DEFAULT_KS, QueryScore, sign_test, summarise
from hugin.retrieval.queries import (
    EXCLUDED_PROCEDURE,
    GOLD_VIEWS,
    GoldView,
    QuerySet,
    gold_of,
)
from hugin.retrieval.sheet import EXACT, HNSW_DEPTH, QueryResult, SearchConfig, SheetRun
from hugin.retrieval.store import IndexSizes

type Json = dict[str, Any]

RESULTS_NAME: Final = "results.jsonl"
SUMMARY_NAME: Final = "summary.json"
MANIFEST_NAME: Final = "manifest.json"

# The sets the summary reports: ``key`` is the answer key's two sets together (the headline,
# 54 queries on case 1).
REPORT_SETS: Final[Mapping[str, frozenset[QuerySet]]] = {
    "key": frozenset({"fact", "deviation"}),
    "fact": frozenset({"fact"}),
    "deviation": frozenset({"deviation"}),
    "paraphrase": frozenset({"paraphrase"}),
}
# Sets with a lenient gold of their own; elsewhere lenient is strict and is not reported.
_LENIENT_REPORTED: Final = frozenset({"key", "deviation"})
SIGN_TEST_K: Final = 3
# Section 7.2: a paired difference of one or two queries is noise, and the sheet says so for the
# pairs where it is the case.
NOISE_QUERIES: Final = 2

HIT_RULE: Final = (
    "a chunk hits a gold clause when both are in the same document and they overlap by at"
    " least half of the shorter span; ranks count chunks, not de-duplicated; the clause level"
    " maps the ranked chunks to distinct clauses (decision 2026-10-27), each clause at its first"
    " appearance; a chunk that hits several clauses gives them in document order, so its second"
    " clause takes the next clause rank"
)
GOLD_VIEWS_TEXT: Final = {
    "strict": "facts: any clause of clause_refs; deviations: clause_id; paraphrases: gold",
    "lenient": "deviations: clause_id or any of also_acceptable; other sets as strict",
    "no_st_pr_09": (
        f"strict without the clauses of {EXCLUDED_PROCEDURE}; a query left without gold is not"
        " scored (the corpus and the ranking are unchanged)"
    ),
}
KEY_SOURCE: Final = (
    "statements of the answer key, written by the case author, who also wrote the procedures:"
    " their wording overlaps the clauses more than a pipeline's would, so these numbers are an"
    " upper bound (retrieval-v1 section 7.1, the oracle caveat)"
)
PARAPHRASE_SOURCE: Final = (
    "written from the procedures alone by another model than the case author (decision"
    " 2026-10-27); hard negatives name a near clause that must not outrank the gold"
)


@dataclass(frozen=True, slots=True)
class CaseInfo:
    """The case the queries come from, as its manifest and key describe it."""

    case_id: str
    data_origin: str
    key_path: Path
    key_sha256: str
    key_format: int
    key_author: str


# --- results.jsonl -----------------------------------------------------------------------------


def result_row(run_id: str, result: QueryResult) -> Json:
    """One line of ``results.jsonl``. Names the query by its id; never its text."""
    query = result.query
    return {
        "run_id": run_id,
        "variant": result.variant,
        "index_id": result.index_id,
        "search": result.search.mode,
        "ef_search": result.search.ef_search,
        "depth": result.depth,
        "query_set": query.query_set,
        "query_id": query.id,
        "kind": query.kind,
        "gold": {view: list(gold_of(query, view)) for view in GOLD_VIEWS},
        "ranks": {
            view: _score_json(result.scores[view]) if view in result.scores else None
            for view in GOLD_VIEWS
        },
        "top": [
            {
                "doc_code": hit.doc_code,
                "chunk_no": hit.chunk_no,
                "clause_ids": list(hit.clause_ids),
                "distance": hit.distance,
            }
            for hit in result.top
        ],
        "exact_overlap_at_10": result.exact_overlap,
        "confusable_with": query.confusable_with,
        "confusable_rank": result.confusable_rank,
        "embed_ms": result.embed_ms,
        "search_ms": round(result.search_ms, 3),
        "embed_call_ids": list(result.embed_call_ids),
    }


def _score_json(score: QueryScore) -> Json:
    return {
        "chunk_rank": score.chunk_rank,
        "clause_rank": score.clause_rank,
        "gold_found_top5": score.gold_found,
        "gold_total": score.gold_total,
        "distinct_clauses_top5": score.distinct_clauses,
    }


# --- summary.json ------------------------------------------------------------------------------


def report_views(set_name: str) -> tuple[GoldView, ...]:
    if set_name in _LENIENT_REPORTED:
        return GOLD_VIEWS
    return tuple(view for view in GOLD_VIEWS if view != "lenient")


def build_summary(run: SheetRun, run_id: str, case_id: str) -> Json:
    """Every metric of the run; see the module's docstring."""
    by_config = _by_config(run)
    return {
        "run_id": run_id,
        "case_id": case_id,
        "ks": list(DEFAULT_KS),
        "metrics": _metrics(run, by_config),
        "hard_negatives": _hard_negatives(run, by_config),
        "hnsw_vs_exact": _hnsw_vs_exact(run, by_config),
        "sign_tests": _sign_tests(run, by_config),
        "latency_ms": _latency(run, by_config),
    }


type _ConfigResults = dict[tuple[str, SearchConfig], list[QueryResult]]


def _by_config(run: SheetRun) -> _ConfigResults:
    grouped: _ConfigResults = defaultdict(list)
    for result in run.results:
        grouped[(result.variant, result.search)].append(result)
    return grouped


def _configs(run: SheetRun) -> Iterable[tuple[str, str, SearchConfig]]:
    for index in run.indexes:
        for search in run.searches:
            yield index.variant, str(index.row.index_id), search


def _metrics(run: SheetRun, by_config: _ConfigResults) -> list[Json]:
    entries = []
    for variant, index_id, search in _configs(run):
        results = by_config[(variant, search)]
        for set_name, members in _sets_in(run):
            chosen = [result for result in results if result.query.query_set in members]
            for view in report_views(set_name):
                scored = [result for result in chosen if view in result.scores]
                entry: Json = {
                    "variant": variant,
                    "index_id": index_id,
                    "search": search.mode,
                    "ef_search": search.ef_search,
                    "query_set": set_name,
                    "gold": view,
                    "summary": summarise([result.scores[view] for result in scored]).as_dict(),
                }
                if set_name != "key":
                    entry["by_kind"] = {
                        kind: summarise(
                            [r.scores[view] for r in scored if r.query.kind == kind]
                        ).as_dict()
                        for kind in sorted({r.query.kind for r in scored})
                    }
                entries.append(entry)
    return entries


def _sets_in(run: SheetRun) -> list[tuple[str, frozenset[QuerySet]]]:
    """The report sets the run has queries of; ``key`` only when it has both of its sets
    (with one it would repeat that set)."""
    present = {query.query_set for query in run.queries}
    return [
        (name, members)
        for name, members in REPORT_SETS.items()
        if members <= present or (len(members) == 1 and members & present)
    ]


def _hard_negatives(run: SheetRun, by_config: _ConfigResults) -> list[Json]:
    entries = []
    for variant, _, search in _configs(run):
        negatives = [r for r in by_config[(variant, search)] if r.query.confusable_with]
        if not negatives:
            continue
        above = [r.query.id for r in negatives if _confusable_above(r)]
        entries.append(
            {
                "variant": variant,
                "search": search.mode,
                "ef_search": search.ef_search,
                "confusable_above_gold": {"hits": len(above), "total": len(negatives)},
                "query_ids": above,
            }
        )
    return entries


def _confusable_above(result: QueryResult) -> bool:
    """The confusable clause ranks above every strict gold clause (or the gold is absent)."""
    if result.confusable_rank is None:
        return False
    gold = result.scores["strict"].chunk_rank
    return gold is None or result.confusable_rank < gold


def _hnsw_vs_exact(run: SheetRun, by_config: _ConfigResults) -> list[Json]:
    entries = []
    for variant, _, search in _configs(run):
        if search.mode != "hnsw":
            continue
        exact = {r.query.id: r for r in by_config[(variant, EXACT)]}
        results = by_config[(variant, search)]
        overlaps = [r.exact_overlap or 0.0 for r in results]
        differs = {
            f"@{k}": sum(
                1
                for r in results
                if _hit(r.scores["strict"], k) != _hit(exact[r.query.id].scores["strict"], k)
            )
            for k in DEFAULT_KS
        }
        entries.append(
            {
                "variant": variant,
                "ef_search": search.ef_search,
                "queries": len(results),
                "mean_overlap_at_10": sum(overlaps) / len(results),
                "queries_with_full_overlap": sum(1 for overlap in overlaps if overlap == 1.0),
                "strict_hit_differs": differs,
            }
        )
    return entries


def _hit(score: QueryScore, k: int) -> bool:
    return score.chunk_rank is not None and score.chunk_rank <= k


def is_noise(only_a: int, only_b: int) -> bool:
    """Whether two variants differ by one or two queries net, which section 7.2 calls noise."""
    return 1 <= abs(only_a - only_b) <= NOISE_QUERIES


def _sign_tests(run: SheetRun, by_config: _ConfigResults) -> list[Json]:
    """Each pair of variants, on the exact scan and the strict gold, hit@3 per query."""
    entries = []
    variants = [index.variant for index in run.indexes]
    exact = EXACT
    for set_name in ("key", "paraphrase"):
        members = REPORT_SETS[set_name]
        scores = {
            variant: [
                r.scores["strict"]
                for r in by_config[(variant, exact)]
                if r.query.query_set in members
            ]
            for variant in variants
        }
        for n, a in enumerate(variants):
            for b in variants[n + 1 :]:
                if not scores[a]:
                    continue
                only_a, only_b, p = sign_test(scores[a], scores[b], k=SIGN_TEST_K)
                entries.append(
                    {
                        "query_set": set_name,
                        "gold": "strict",
                        "search": exact.mode,
                        "k": SIGN_TEST_K,
                        "a": a,
                        "b": b,
                        "only_a": only_a,
                        "only_b": only_b,
                        "p": p,
                    }
                )
    return entries


def _latency(run: SheetRun, by_config: _ConfigResults) -> Json:
    first: dict[str, int] = {}
    for result in run.results:
        first.setdefault(result.query.id, result.embed_ms)
    return {
        "embed": {"placement": run.embedder.placement, **_spread(list(first.values()))},
        "search": [
            {
                "variant": variant,
                "search": search.mode,
                "ef_search": search.ef_search,
                **_spread([r.search_ms for r in by_config[(variant, search)]]),
            }
            for variant, _, search in _configs(run)
        ],
    }


def _spread(values: Sequence[float]) -> Json:
    return {
        "n": len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values, default=None),
    }


def percentile(values: Sequence[float], p: float) -> float | None:
    """The nearest-rank percentile (the smallest value with at least ``p`` per cent of the
    values at or below it); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(p / 100 * len(ordered))) - 1]


# --- manifest.json -----------------------------------------------------------------------------


def build_manifest(
    run: SheetRun,
    *,
    run_id: str,
    created_at: str,
    case: CaseInfo,
    paraphrase_path: Path | None,
    procedures_dir: Path,
    index_sizes: Mapping[str, IndexSizes],
) -> Json:
    """What made the numbers; see the module's docstring."""
    counts: dict[str, int] = defaultdict(int)
    for query in run.queries:
        counts[query.query_set] += 1
    sets: Json = {}
    for name in ("fact", "deviation"):
        if counts[name]:
            sets[name] = {"n": counts[name], "source": KEY_SOURCE, "author": case.key_author}
    if counts["paraphrase"] and paraphrase_path is not None:
        sets["paraphrase"] = {
            "n": counts["paraphrase"],
            "hard_negatives": sum(1 for q in run.queries if q.confusable_with),
            "source": PARAPHRASE_SOURCE,
            "path": shown_path(paraphrase_path),
            "sha256": _file_sha256(paraphrase_path),
        }
    return {
        "run_id": run_id,
        "created_at": created_at,
        "command": "python -m hugin retrieval-sheet",
        "case": {
            "case_id": case.case_id,
            "data_origin": case.data_origin,
            "key": {
                "path": shown_path(case.key_path),
                "sha256": case.key_sha256,
                "key_format": case.key_format,
                "author": case.key_author,
            },
        },
        "query_sets": sets,
        "gold_views": dict(GOLD_VIEWS_TEXT),
        "hit_rule": HIT_RULE,
        "corpus": {"path": shown_path(procedures_dir), "sha256": run.corpus_sha256},
        "embedder": {
            "embedder_id": run.embedder.embedder_id,
            "config_version": run.embedder.config_version,
            "compat_hash": run.embedder.compat_hash,
            "query_placement": run.embedder.placement,
            "query_prefix": run.embedder.query_prefix,
            "query_engine": dict(run.embedder.engine),
        },
        "indexes": [
            {
                "variant": index.variant,
                "index_id": str(index.row.index_id),
                "chunker": index.row.spec.chunker,
                "chunker_params": dict(index.row.spec.chunker_params),
                "n_chunks": index.row.n_chunks,
                "build_placement": index.row.spec.placement,
                "build_engine": dict(index.row.spec.engine),
                "built_ms": index.row.built_ms,
                "created_at": index.row.created_at.isoformat(),
                "query_prefix_at_build": index.row.spec.query_prefix,
                "size_bytes": _sizes(index_sizes.get(str(index.row.index_id))),
            }
            for index in run.indexes
        ],
        "searches": [
            {"search": search.mode, "ef_search": search.ef_search} for search in run.searches
        ],
        "depth": {"exact": "every chunk of the index", "hnsw": HNSW_DEPTH},
        "ks": list(DEFAULT_KS),
        "agreement": [
            {
                "index_id": str(report.index.index_id),
                "build_placement": report.index.spec.placement,
                "check_placement": report.placement,
                "min_cosine": report.min_cosine,
                "level": report.level,
                "passed": report.passed,
                "nearest_in_same_order": report.same_order,
                "query_canaries": len(report.orders),
            }
            for report in run.agreement
        ],
        "code": code_version(),
    }


def _sizes(sizes: IndexSizes | None) -> Json | None:
    if sizes is None:
        return None
    return {"chunks": sizes.chunks, "vectors": sizes.vectors, "canaries": sizes.canaries}


def shown_path(path: Path) -> str:
    """A path under the repository relative to it; another path by its name only."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return path.name


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_version(root: Path = REPO_ROOT) -> Json:
    """The commit checked out (read from ``.git``, no ``git`` process; None when unreadable)
    and the SHA-256 of the ``hugin`` package's sources, which also covers uncommitted work."""
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"git_commit": _git_commit(root / ".git"), "source_sha256": digest.hexdigest()}


def _git_commit(git: Path) -> str | None:
    try:
        head = (git / "HEAD").read_text(encoding="ascii").strip()
        if not head.startswith("ref: "):
            return head
        ref = head.removeprefix("ref: ")
        loose = git / ref
        if loose.is_file():
            return loose.read_text(encoding="ascii").strip()
        for line in (git / "packed-refs").read_text(encoding="ascii").splitlines():
            if line.endswith(f" {ref}"):
                return line.split(" ", 1)[0]
    except (OSError, UnicodeDecodeError):
        return None
    return None


# --- Files -------------------------------------------------------------------------------------


def write_run(directory: Path, rows: Sequence[Json], summary: Json, manifest: Json) -> None:
    """The run's three files in a new directory (readable by the owner only, as ``var/`` is
    sensitive storage); refuses a directory that exists."""
    make_private_dirs(directory.parent)
    directory.mkdir(mode=0o700)
    with _owner_only(directory / RESULTS_NAME) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    for name, data in ((SUMMARY_NAME, summary), (MANIFEST_NAME, manifest)):
        with _owner_only(directory / name) as handle:
            handle.write(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def _owner_only(path: Path) -> TextIO:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    return os.fdopen(fd, "w", encoding="utf-8")


# --- The printed sheet -------------------------------------------------------------------------


def render(manifest: Json, summary: Json, rows: Sequence[Json]) -> str:
    """The sheet as markdown, from the run's files."""
    lines = _header(manifest, summary)
    lines += _strict_table(summary)
    lines += _other_views_table(summary)
    lines += _kind_table(summary)
    lines += _hnsw_table(summary)
    lines += _hard_negative_table(summary)
    lines += _sign_table(summary)
    lines += _latency_lines(summary)
    lines += _rank_table(manifest, rows)
    return "\n".join(lines) + "\n"


def _header(manifest: Json, summary: Json) -> list[str]:
    case = manifest["case"]
    embedder = manifest["embedder"]
    sets = manifest["query_sets"]
    agreement = manifest["agreement"]
    origin = case["data_origin"]
    invented = " (an invented case, not a hospital's)" if origin == "synthetic" else ""
    lines = [
        f"# Retrieval sheet: {case['case_id']}, run {summary['run_id']}",
        "",
        f"- Case: {case['case_id']}, data origin **{origin}**{invented}.",
    ]
    key_sets = [f"{sets[name]['n']} {name}s" for name in ("fact", "deviation") if name in sets]
    if key_sets:
        lines.append(f"- Queries from the key ({', '.join(key_sets)}): {KEY_SOURCE}.")
    if "paraphrase" in sets:
        para = sets["paraphrase"]
        lines.append(
            f"- Paraphrase queries ({para['n']}, of which {para['hard_negatives']} hard"
            f" negatives): {PARAPHRASE_SOURCE}."
        )
    lines += [
        f"- Embedder {embedder['embedder_id']}, queries on the {embedder['query_placement']}"
        f" placement (config {embedder['config_version'][:12]}, compat"
        f" {embedder['compat_hash'][:12]}); indexes built on"
        f" {', '.join(sorted({i['build_placement'] for i in manifest['indexes']}))}.",
        f"- Query prefix (the embedder's query instruction, configuration text, not case text):"
        f" `{' '.join(embedder['query_prefix'].split())}`.",
        f"- Agreement before embedding (retrieval-v1 4.6): {sum(a['passed'] for a in agreement)}"
        f" of {len(agreement)} indexes passed, lowest cosine"
        f" {min(a['min_cosine'] for a in agreement):.6f} (level {agreement[0]['level']}).",
        f"- Hit rule: {HIT_RULE}.",
        f"- Counts are queries: {_one_query(sets)} Weak numbers are printed as they are.",
        "",
    ]
    return lines


def _one_query(sets: Json) -> str:
    n = sum(sets[name]["n"] for name in ("fact", "deviation") if name in sets)
    n = n or sum(entry["n"] for entry in sets.values())
    return f"with {n} queries in a set, one query is {100 / n:.1f} points." if n else ""


def _rate(rate: Json) -> str:
    total = rate["total"]
    share = 100 * rate["hits"] / total if total else 0.0
    return f"{rate['hits']}/{total} ({share:.0f}%)"


def _search_label(entry: Json) -> str:
    return "exact" if entry["ef_search"] is None else f"hnsw ef {entry['ef_search']}"


def _metric_row(entry: Json, *, view: bool) -> str:
    s = entry["summary"]
    cells = [entry["variant"], entry["query_set"]]
    cells += [entry["gold"]] if view else [_search_label(entry)]
    cells += [str(s["n"])]
    cells += [_rate(s["recall"][f"@{k}"]) for k in DEFAULT_KS]
    cells += [f"{s['mrr'][f'@{k}']:.3f}" for k in DEFAULT_KS]
    cells += [_rate(s["clause_recall"][f"@{k}"]) for k in DEFAULT_KS]
    cells += [f"{s['clause_mrr']['@5']:.3f}"]
    return "| " + " | ".join(cells) + " |"


_METRIC_COLUMNS: Final = (
    "n | R@1 | R@3 | R@5 | MRR@1 | MRR@3 | MRR@5 | clause R@1 | clause R@3 | clause R@5"
    " | clause MRR@5"
)


def _strict_table(summary: Json) -> list[str]:
    lines = [
        "## Recall and MRR, strict gold (chunk level, then clause level)",
        "",
        f"| variant | set | search | {_METRIC_COLUMNS} |",
        "|" + "---|" * 14,
    ]
    lines += [
        _metric_row(entry, view=False) for entry in summary["metrics"] if entry["gold"] == "strict"
    ]
    return [*lines, ""]


def _other_views_table(summary: Json) -> list[str]:
    entries = [e for e in summary["metrics"] if e["gold"] != "strict" and e["ef_search"] is None]
    if not entries:
        return []
    lines = [
        f"## Other gold views, exact scan (lenient; without {EXCLUDED_PROCEDURE})",
        "",
        f"| variant | set | gold | {_METRIC_COLUMNS} |",
        "|" + "---|" * 14,
    ]
    return [*lines, *(_metric_row(entry, view=True) for entry in entries), ""]


def _kind_table(summary: Json) -> list[str]:
    entries = [
        e
        for e in summary["metrics"]
        if e["gold"] == "strict" and e["ef_search"] is None and "by_kind" in e
    ]
    variants = list(dict.fromkeys(e["variant"] for e in entries))
    if not entries:
        return []
    cells: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    counts: dict[tuple[str, str], int] = {}
    for entry in entries:
        for kind, s in entry["by_kind"].items():
            cell = f"{_rate(s['recall']['@5'])}, {s['mrr']['@5']:.2f}"
            cells[(entry["query_set"], kind)][entry["variant"]] = cell
            counts[(entry["query_set"], kind)] = s["n"]
    lines = [
        "## By kind, exact scan, strict gold, chunk level: R@5, MRR@5",
        "",
        "| set | kind | n | " + " | ".join(variants) + " |",
        "|" + "---|" * (3 + len(variants)),
    ]
    for (set_name, kind), by_variant in cells.items():
        row = [set_name, kind, str(counts[(set_name, kind)])]
        row += [by_variant.get(variant, "") for variant in variants]
        lines.append("| " + " | ".join(row) + " |")
    return [*lines, ""]


def _hnsw_table(summary: Json) -> list[str]:
    entries = summary["hnsw_vs_exact"]
    if not entries:
        return []
    lines = [
        f"## HNSW against the exact scan (top {HNSW_DEPTH}; strict hit@k that differs)",
        "",
        "| variant | ef_search | queries | mean overlap | full overlap | differs @1 | @3 | @5 |",
        "|" + "---|" * 8,
    ]
    for e in entries:
        d = e["strict_hit_differs"]
        lines.append(
            f"| {e['variant']} | {e['ef_search']} | {e['queries']} |"
            f" {e['mean_overlap_at_10']:.3f} | {e['queries_with_full_overlap']} |"
            f" {d['@1']} | {d['@3']} | {d['@5']} |"
        )
    return [*lines, ""]


def _hard_negative_table(summary: Json) -> list[str]:
    entries = summary["hard_negatives"]
    if not entries:
        return []
    lines = [
        "## Hard negatives: the confusable clause ranks above the gold",
        "",
        "| variant | search | above gold | queries |",
        "|---|---|---|---|",
    ]
    for e in entries:
        ids = ", ".join(e["query_ids"]) or "none"
        lines.append(
            f"| {e['variant']} | {_search_label(e)} | {_rate(e['confusable_above_gold'])} | {ids} |"
        )
    return [*lines, ""]


def _sign_table(summary: Json) -> list[str]:
    entries = summary["sign_tests"]
    if not entries:
        return []
    noise = [is_noise(e["only_a"], e["only_b"]) for e in entries]
    intro = (
        "Only a and only b count the queries one variant hits and the other misses; p is the"
        " exact two-sided sign test."
    )
    if any(noise):
        intro += (
            " The pairs marked noise differ by one or two queries: a difference that small is"
            " noise."
        )
    lines = [
        f"## Paired sign test, hit@{SIGN_TEST_K}, exact scan, strict gold",
        "",
        intro,
        "",
        "| set | a | b | only a | only b | p | note |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {e['query_set']} | {e['a']} | {e['b']} | {e['only_a']} | {e['only_b']} | {e['p']:.3f}"
        f" | {'noise' if marked else ''} |"
        for e, marked in zip(entries, noise, strict=True)
    ]
    return [*lines, ""]


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _latency_lines(summary: Json) -> list[str]:
    latency = summary["latency_ms"]
    embed = latency["embed"]
    lines = [
        "## Latency (ms per query)",
        "",
        f"Embedding, one call per query on the {embed['placement']} placement: p50"
        f" {_ms(embed['p50'])}, p95 {_ms(embed['p95'])}, max {_ms(embed['max'])}"
        f" (n {embed['n']}).",
        "",
        "| variant | search | p50 | p95 | max |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {e['variant']} | {_search_label(e)} | {_ms(e['p50'])} | {_ms(e['p95'])} |"
        f" {_ms(e['max'])} |"
        for e in latency["search"]
    ]
    return [*lines, ""]


def _rank_table(manifest: Json, rows: Sequence[Json]) -> list[str]:
    variants = [index["variant"] for index in manifest["indexes"]]
    ranks: dict[str, dict[str, str]] = defaultdict(dict)
    about: dict[str, tuple[str, str]] = {}
    for row in rows:
        if row["search"] != "exact":
            continue
        strict = row["ranks"]["strict"]
        rank = strict["chunk_rank"] if strict else None
        ranks[row["query_id"]][row["variant"]] = "-" if rank is None else str(rank)
        about[row["query_id"]] = (row["query_set"], row["kind"])
    lines = [
        "## Where the gold ranked, per query (exact scan, strict gold, chunk rank; - none)",
        "",
        "| query | set | kind | " + " | ".join(variants) + " |",
        "|" + "---|" * (3 + len(variants)),
    ]
    for query_id, by_variant in ranks.items():
        set_name, kind = about[query_id]
        cells = [query_id, set_name, kind, *(by_variant.get(v, "") for v in variants)]
        lines.append("| " + " | ".join(cells) + " |")
    return [*lines, ""]
