"""The retrieval sheet's numbers, checked against a second, naive scorer.

The store of the command is scripted: for every fact of case 1 it returns a ranking of chunks
built from the real clause spans of ``testdata/procedures`` (whole clauses, half-clause windows
that must count, and windows that touch a clause by a few characters and must not), with HNSW
dropping the first chunk for some queries. The expected recall@k and MRR@k for k = 1, 3, 5, at
chunk and clause level, strict and without ST-PR-09, are worked out here by a plain
re-statement of the decision of 2026-10-27 (a chunk is a hit if the overlap is at least half
of the shorter span; ranks over chunks without de-duplication; clause view = distinct clauses
in order of first appearance) and compared with ``summary.json`` and the printed sheet. Nothing
in this module calls ``hugin.retrieval.metrics``.
"""

import math
from pathlib import Path

import pytest

from hugin.core.config import REPO_ROOT
from hugin.eval import read_key
from hugin.retrieval import load_procedures
from hugin.retrieval.queries import key_queries
from hugin.retrieval.store import Hit
from tests.retrieval_fakes import unit_vector
from tests.test_retrieval_sheet import Sheet, read_run, run_dir

pytestmark = pytest.mark.unit

CASES = REPO_ROOT / "testdata" / "cases"
EXCLUDED = "ST-PR-09."


@pytest.fixture(scope="module")
def spans():
    """clause id -> (doc, start, end), read from the procedures here."""
    return {
        clause.id: (procedure.code, clause.char_start, clause.char_end)
        for procedure in load_procedures(REPO_ROOT / "testdata" / "procedures")
        for clause in procedure.clauses
    }


def chunk(spans, kind, clause_id, no):
    """A chunk shaped by ``kind`` around a clause: the whole clause; its first half (a hit by
    the rule); a window touching it by 10 characters (not a hit unless the clause is short)."""
    doc, start, end = spans[clause_id]
    if kind == "whole":
        lo, hi = start, end
    elif kind == "half":
        lo, hi = start, start + (end - start) // 2
    else:
        lo, hi = end - 10, end + 30
    return Hit(doc, no, (clause_id,), lo, hi, 0.1 + no / 1000)


def script(spans, queries):
    """query id -> the exact ranking (best first) and the HNSW ranking."""
    decoys = [c for c in spans if c.startswith(("ST-PR-04.", "ST-PR-05."))]
    exact, hnsw = {}, {}
    for i, query in enumerate(queries):
        before = i % 6
        shape = ("whole", "half", "touch")[i % 3]
        gold = query.gold[-1]
        ranking = [
            chunk(spans, "whole", decoys[(i * 5 + j) % len(decoys)], j) for j in range(before)
        ]
        ranking.append(chunk(spans, shape, gold, before))
        if shape == "touch":
            ranking += [chunk(spans, "whole", decoys[(i + 40) % len(decoys)], before + 1)]
            ranking.append(chunk(spans, "whole", gold, before + 2))
        ranking += [chunk(spans, "whole", decoys[(i * 3 + 7) % len(decoys)], 20 + i)]
        exact[query.id] = ranking
        # HNSW misses the first chunk of every fifth query (and returns the next ten).
        hnsw[query.id] = ranking[1:] if i % 5 == 0 else ranking
    return exact, hnsw


# --- The naive scorer ----------------------------------------------------------------------------


def clauses_hit(hit, spans):
    """The clauses a chunk hits, in document order."""
    found = []
    for clause_id, (doc, start, end) in sorted(spans.items(), key=lambda kv: kv[1]):
        if doc != hit.doc_code:
            continue
        common = min(end, hit.char_end) - max(start, hit.char_start)
        if common > 0 and 2 * common >= min(end - start, hit.char_end - hit.char_start):
            found.append(clause_id)
    return found


def ranks(ranking, gold, spans):
    """(chunk rank, clause rank) of the first gold hit, None where there is none."""
    chunk_rank = next(
        (n for n, h in enumerate(ranking, 1) if set(clauses_hit(h, spans)) & set(gold)), None
    )
    distinct = []
    for h in ranking:
        for clause_id in clauses_hit(h, spans):
            if clause_id not in distinct:
                distinct.append(clause_id)
    clause_rank = next((n for n, c in enumerate(distinct, 1) if c in gold), None)
    return chunk_rank, clause_rank


def expected(rankings, queries, spans, *, without_09):
    """{'recall': [(hits, n) for k in 1, 3, 5], 'mrr': ..., same for clause} over the queries."""
    chunk_ranks, clause_ranks = [], []
    for query in queries:
        gold = [c for c in query.gold if not (without_09 and c.startswith(EXCLUDED))]
        if not gold:
            continue
        a, b = ranks(rankings[query.id], gold, spans)
        chunk_ranks.append(a)
        clause_ranks.append(b)

    def figures(values):
        recall = [
            (sum(1 for r in values if r is not None and r <= k), len(values)) for k in (1, 3, 5)
        ]
        mrr = [
            sum(1 / r for r in values if r is not None and r <= k) / len(values) for k in (1, 3, 5)
        ]
        return recall, mrr

    return figures(chunk_ranks), figures(clause_ranks), chunk_ranks


def reported(summary, variant, search, gold):
    (found,) = [
        e["summary"]
        for e in summary["metrics"]
        if (e["variant"], e["search"], e["query_set"], e["gold"]) == (variant, search, "fact", gold)
    ]
    recall = [
        (found["recall"][f"@{k}"]["hits"], found["recall"][f"@{k}"]["total"]) for k in (1, 3, 5)
    ]
    clause = [
        (found["clause_recall"][f"@{k}"]["hits"], found["clause_recall"][f"@{k}"]["total"])
        for k in (1, 3, 5)
    ]
    return (
        (recall, [found["mrr"][f"@{k}"] for k in (1, 3, 5)]),
        (clause, [found["clause_mrr"][f"@{k}"] for k in (1, 3, 5)]),
    )


# --- The run -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scripted(spans, tmp_path_factory):
    key = read_key(CASES, "case-01")
    facts = [q for q in key_queries(key) if q.query_set == "fact"]
    assert len(facts) == 40
    exact, hnsw = script(spans, facts)
    # Another ranking for the second variant: the first chunk of the exact one moved to rank 4.
    other = {q: (r[1:4] + r[:1] + r[4:]) if len(r) > 4 else r for q, r in exact.items()}
    by_vector = {tuple(unit_vector(q.text)): q.id for q in facts}
    with pytest.MonkeyPatch.context() as monkeypatch:
        sheet = Sheet(monkeypatch, tmp_path_factory.mktemp("scripted"))
        sheet.build("clause-none", "fixed-64-16")

        real = sheet.store.search

        def search(index, query, *, compat_hash, k, mode="hnsw", ef_search=40):
            query_id = by_vector.get(tuple(query))
            if query_id is None:  # a canary of the agreement check
                return real(
                    index, query, compat_hash=compat_hash, k=k, mode=mode, ef_search=ef_search
                )
            if index.spec.chunker == "clause":
                table = exact if mode == "exact" else hnsw
            else:
                table = other
            return list(table[query_id][:k])

        monkeypatch.setattr(sheet.store, "search", search)
        run = sheet.run(
            "retrieval-sheet", "case-01", "--allow-evict", "--set", "fact",
            "--variant", "clause-none", "--variant", "fixed-64-16",
        )  # fmt: skip
    return facts, exact, hnsw, other, sheet, run


def test_the_scripted_command_ran(scripted):
    *_, run = scripted
    assert run[0] == 0, run[2]


@pytest.mark.parametrize("without_09", [False, True])
def test_the_exact_scan_numbers_follow_the_hit_rule(scripted, spans, without_09):
    facts, exact, _, _, sheet, (_, out, _) = scripted
    _, summary, _ = read_run(run_dir(sheet, out))
    chunk_level, clause_level, _ = expected(exact, facts, spans, without_09=without_09)
    got_chunk, got_clause = reported(
        summary, "clause-none", "exact", "no_st_pr_09" if without_09 else "strict"
    )
    assert got_chunk[0] == chunk_level[0]
    assert got_chunk[1] == pytest.approx(chunk_level[1])
    assert got_clause[0] == clause_level[0]
    assert got_clause[1] == pytest.approx(clause_level[1])


def test_the_scripted_ranks_vary_so_the_comparison_means_something(scripted, spans):
    facts, exact, _, _, _, _ = scripted
    _, _, chunk_ranks = expected(exact, facts, spans, without_09=False)
    assert len(set(chunk_ranks)) >= 4


def test_the_five_queries_that_cite_st_pr_09_alone_are_not_scored_without_it(scripted, spans):
    facts, *_ = scripted
    alone = [q.id for q in facts if q.gold and all(c.startswith(EXCLUDED) for c in q.gold)]
    assert alone == ["f.017", "f.035", "f.050", "f.051"]
    *_, sheet, (_, out, _) = scripted
    _, summary, _ = read_run(run_dir(sheet, out))
    for variant in ("clause-none", "fixed-64-16"):
        counts = {
            e["gold"]: e["summary"]["n"]
            for e in summary["metrics"]
            if (e["variant"], e["search"], e["query_set"]) == (variant, "exact", "fact")
        }
        assert counts == {"strict": 40, "no_st_pr_09": 36}


def test_hnsw_is_scored_on_its_own_ranking_and_compared_with_the_exact_scan(scripted, spans):
    facts, exact, hnsw, _, sheet, (_, out, _) = scripted
    _, summary, _ = read_run(run_dir(sheet, out))
    chunk_level, clause_level, _ = expected(hnsw, facts, spans, without_09=False)
    got_chunk, got_clause = reported(summary, "clause-none", "hnsw", "strict")
    assert got_chunk[0] == chunk_level[0]
    assert got_chunk[1] == pytest.approx(chunk_level[1])
    assert got_clause[0] == clause_level[0]
    # Overlap: each of the 8 queries with a dropped first chunk keeps all but the one chunk of
    # the exact top ten that fell off, unless the ranking is shorter than ten.
    overlaps = []
    for query in facts:
        top = {(h.doc_code, h.chunk_no) for h in exact[query.id][:10]}
        got = {(h.doc_code, h.chunk_no) for h in hnsw[query.id][:10]}
        overlaps.append(len(top & got) / len(top))
    (entry,) = [e for e in summary["hnsw_vs_exact"] if e["variant"] == "clause-none"]
    assert entry["mean_overlap_at_10"] == pytest.approx(sum(overlaps) / 40)
    assert entry["queries_with_full_overlap"] == sum(1 for o in overlaps if o == 1.0)


def test_the_sign_test_pairs_the_variants_on_hit_at_3(scripted, spans):
    facts, exact, _, other, sheet, (_, out, _) = scripted
    _, summary, _ = read_run(run_dir(sheet, out))
    hit_a, hit_b = {}, {}
    for query in facts:
        a, _ = ranks(exact[query.id], query.gold, spans)
        b, _ = ranks(other[query.id], query.gold, spans)
        hit_a[query.id] = a is not None and a <= 3
        hit_b[query.id] = b is not None and b <= 3
    only_a = sum(1 for q in hit_a if hit_a[q] and not hit_b[q])
    only_b = sum(1 for q in hit_a if hit_b[q] and not hit_a[q])
    m = only_a + only_b
    tail = sum(math.comb(m, i) for i in range(min(only_a, only_b) + 1)) / 2**m if m else 0.5
    (found,) = [
        e for e in summary["sign_tests"]
        if e["query_set"] == "key" and {e["a"], e["b"]} == {"clause-none", "fixed-64-16"}
    ]  # fmt: skip
    mine = {"clause-none": only_a, "fixed-64-16": only_b}
    assert (found["only_a"], found["only_b"]) == (mine[found["a"]], mine[found["b"]])
    assert found["p"] == pytest.approx(min(1.0, 2 * tail))
    assert (only_a, only_b) != (0, 0)


def test_the_printed_table_carries_the_exact_figures(scripted, spans):
    facts, exact, _, _, sheet, (_, out, _) = scripted
    chunk_level, _, _ = expected(exact, facts, spans, without_09=False)
    hits_at_5, total = chunk_level[0][2]
    assert f"{hits_at_5}/{total} (" in out
    assert Path(run_dir(sheet, out)).name in out
