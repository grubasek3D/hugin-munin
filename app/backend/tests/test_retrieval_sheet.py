"""Retrieval step 7: the retrieval sheet's runner, report and command (``hugin.retrieval.sheet``,
``hugin.retrieval.sheet_report``, ``python -m hugin retrieval-sheet``).

Three parts:

- a small example scored by hand: fixed rankings over five invented clause spans, the ranks,
  recall@k and MRR@k for k = 1, 3, 5 at chunk and clause level, with and without ST-PR-09,
  strict and lenient, worked out in the comments and compared with the summary;
- the whole command on the fake embedder and the fake store, over the repository's procedures,
  case 1's key and the paraphrase set: the files, the printed sheet, the order of the calls,
  the same numbers on a second run;
- the rule that a query's text goes to the embedder and nowhere else: not in the run's files,
  the printed sheet, the error stream or the application log at DEBUG.
"""

import hashlib
import io
import json
import logging
import operator
import stat
import uuid
from datetime import UTC, datetime

import pytest

from hugin import __main__ as cli
from hugin.core.config import REPO_ROOT, Settings
from hugin.eval import read_key
from hugin.provider import compat_hash
from hugin.retrieval import commands as commands_module
from hugin.retrieval import load_procedures
from hugin.retrieval.metrics import Span
from hugin.retrieval.queries import SheetQuery, key_queries, paraphrase_queries
from hugin.retrieval.sheet import (
    EXACT,
    EmbedderInfo,
    QueryResult,
    SearchConfig,
    SheetError,
    SheetIndex,
    SheetRun,
    confusable_rank,
    run_sheet,
    score_ranking,
    top_overlap,
)
from hugin.retrieval.sheet_report import build_summary, is_noise, percentile, render
from hugin.retrieval.store import Hit, IndexRow, IndexSpec
from tests import retrieval_fakes
from tests.retrieval_fakes import EMBEDDER, QUERY_PREFIX, FakeEmbedder, FakeStore
from tests.test_retrieval_index import _toml_entry, fake_entry

pytestmark = pytest.mark.unit

A, N = "ST-PR-01", "ST-PR-09"
# Five invented clause spans: three of ST-PR-01, two of ST-PR-09.
SPANS = {
    f"{A}.1.1": Span(A, 0, 100),
    f"{A}.1.2": Span(A, 100, 200),
    f"{A}.1.3": Span(A, 200, 300),
    f"{N}.1.1": Span(N, 0, 100),
    f"{N}.1.2": Span(N, 100, 200),
}


def hit(doc, start, end):
    return Hit(doc, start // 10, (), start, end, 0.0)


def query(query_id, query_set, kind, gold, **more):
    return SheetQuery(id=query_id, query_set=query_set, kind=kind, gold=gold, text="-", **more)


# Each ranking, best first, with the hits worked out by the rule (overlap >= half the shorter):
QUERIES_AND_RANKINGS = [
    # q1: [A 0-100] hits 1.1.1; [A 20-90] inside 1.1.1, takes rank 2 (no de-duplication);
    # [A 150-260] overlaps 1.1.2 by 50 and 1.1.3 by 60, the shorter is 100: hits both.
    # Chunk rank 3; clauses 1.1.1, 1.1.2, 1.1.3: clause rank 2.
    (
        query("q1", "fact", "order", (f"{A}.1.2",)),
        [hit(A, 0, 100), hit(A, 20, 90), hit(A, 150, 260)],
    ),
    # q2: gold 09.1.1 and 01.1.3. Strict: chunk 1, clause 1. Without ST-PR-09 the gold is
    # 01.1.3, hit by [A 240-300] (overlap 60 of 60): chunk 2, clause 2.
    (
        query("q2", "fact", "order", (f"{N}.1.1", f"{A}.1.3")),
        [hit(N, 0, 100), hit(A, 240, 300), hit(A, 0, 100)],
    ),
    # q3: gold 09.1.2 only. [N 180-260] overlaps it by 20 of a shorter 80: no hit. [N 100-200]
    # at 5: chunk 5; clauses 1.1.1, 1.1.2, 1.1.3, 09.1.2: clause 4. Not scored without 09.
    (
        query("q3", "fact", "documentation_act", (f"{N}.1.2",)),
        [hit(A, 0, 100), hit(A, 100, 200), hit(A, 200, 300), hit(N, 180, 260), hit(N, 100, 200)],
    ),
    # d1: strict 01.1.1 at chunk 3, clause 3 (1.1.2, 09.1.1, 1.1.1); lenient adds 01.1.2: 1, 1.
    (
        query("d1", "deviation", "care_process", (f"{A}.1.1",), lenient=(f"{A}.1.1", f"{A}.1.2")),
        [hit(A, 100, 200), hit(N, 0, 100), hit(A, 0, 100)],
    ),
    # d2: gold 01.1.3. [A 280-340] overlaps it by 20 of a shorter 60: no hit. [A 200-300] at 6:
    # chunk 6, past 5; the clause list is 09.1.1, 09.1.2, 1.1.1, 1.1.2, 1.1.3: clause 5.
    (
        query("d2", "deviation", "care_process", (f"{A}.1.3",)),
        [
            hit(N, 0, 100),
            hit(N, 100, 200),
            hit(A, 0, 100),
            hit(A, 100, 200),
            hit(A, 280, 340),
            hit(A, 200, 300),
        ],
    ),
    # n1: gold 01.1.1 at chunk 2, clause 2; the confusable 01.1.2 at 1: above the gold.
    (
        query("n1", "paraphrase", "hard_negative", (f"{A}.1.1",), confusable_with=f"{A}.1.2"),
        [hit(A, 100, 200), hit(A, 0, 100)],
    ),
    # p1: gold 09.1.1 at 1; not scored without 09.
    (query("p1", "paraphrase", "paraphrase", (f"{N}.1.1",)), [hit(N, 0, 100)]),
]  # fmt: skip
# HNSW where it differs from the exact scan: q1 misses [A 20-90] (2 of the exact 3, gold at
# chunk 2); d1 has [A 0-100] first (gold at 1: hit@1 differs, the same three chunks).
HNSW_RANKINGS = {
    "q1": [hit(A, 0, 100), hit(A, 150, 260)],
    "d1": [hit(A, 0, 100), hit(A, 100, 200), hit(N, 0, 100)],
}
HNSW = SearchConfig("hnsw", 40)


def index_row(variant="clause-none"):
    spec = IndexSpec(
        embedder_id=EMBEDDER,
        compat_hash="c" * 64,
        identity={},
        query_prefix=QUERY_PREFIX,
        chunker="clause",
        chunker_params={"context": "none"},
        corpus_sha256="0" * 64,
        placement="gpu",
        engine={"build": "b1-test"},
        dims=1024,
    )
    return IndexRow(uuid.uuid4(), spec, "ready", 7, 1, datetime(2026, 11, 13, tzinfo=UTC))


def result(search, item, ranked, index):
    return QueryResult(
        variant=index.variant,
        index_id=str(index.row.index_id),
        search=search,
        query=item,
        depth=len(ranked),
        scores=score_ranking(item, ranked, SPANS),
        top=tuple(ranked[:5]),
        exact_overlap=None,
        confusable_rank=confusable_rank(item, ranked, SPANS),
        embed_ms=1,
        search_ms=1.0,
        embed_call_ids=("c-1",),
    )


@pytest.fixture
def hand_summary():
    index = SheetIndex("clause-none", index_row())
    results = []
    for item, ranked in QUERIES_AND_RANKINGS:
        results.append(result(EXACT, item, ranked, index))
        hnsw = HNSW_RANKINGS.get(item.id, ranked)
        found = result(HNSW, item, hnsw, index)
        results.append(
            QueryResult(**{**_fields(found), "exact_overlap": top_overlap(hnsw, ranked)})
        )
    run = SheetRun(
        indexes=(index,),
        searches=(EXACT, HNSW),
        queries=tuple(item for item, _ in QUERIES_AND_RANKINGS),
        results=tuple(results),
        agreement=(),
        embedder=EmbedderInfo(EMBEDDER, "d" * 64, "c" * 64, "cpu", QUERY_PREFIX, {}),
        corpus_sha256="0" * 64,
    )
    return build_summary(run, "run-1", "case-x")


def _fields(item):
    return {name: getattr(item, name) for name in item.__dataclass_fields__}


def entry(summary, query_set, gold, search="exact"):
    (found,) = [
        e["summary"]
        for e in summary["metrics"]
        if (e["query_set"], e["gold"], e["search"]) == (query_set, gold, search)
    ]
    return found


def rates(summary_entry, name):
    return [(r["hits"], r["total"]) for r in summary_entry[name].values()]


# --- The hand-scored example -------------------------------------------------------------------


def test_the_ranks_of_the_hand_example():
    ranks = {}
    for item, ranked in QUERIES_AND_RANKINGS:
        scores = score_ranking(item, ranked, SPANS)
        ranks[item.id] = {view: (s.chunk_rank, s.clause_rank) for view, s in scores.items()}
    assert ranks["q1"] == {"strict": (3, 2), "lenient": (3, 2), "no_st_pr_09": (3, 2)}
    assert ranks["q2"] == {"strict": (1, 1), "lenient": (1, 1), "no_st_pr_09": (2, 2)}
    assert ranks["q3"] == {"strict": (5, 4), "lenient": (5, 4)}
    assert ranks["d1"] == {"strict": (3, 3), "lenient": (1, 1), "no_st_pr_09": (3, 3)}
    assert ranks["d2"] == {"strict": (6, 5), "lenient": (6, 5), "no_st_pr_09": (6, 5)}
    assert ranks["n1"] == {"strict": (2, 2), "lenient": (2, 2), "no_st_pr_09": (2, 2)}
    assert ranks["p1"] == {"strict": (1, 1), "lenient": (1, 1)}
    n1, ranked = QUERIES_AND_RANKINGS[5]
    assert confusable_rank(n1, ranked, SPANS) == 1


def test_facts_strict_by_hand(hand_summary):
    # Chunk ranks 3, 1, 5; clause ranks 2, 1, 4.
    s = entry(hand_summary, "fact", "strict")
    assert s["n"] == 3
    assert rates(s, "recall") == [(1, 3), (2, 3), (3, 3)]
    assert s["mrr"] == pytest.approx({"@1": 1 / 3, "@3": 4 / 9, "@5": 23 / 45})
    assert rates(s, "clause_recall") == [(1, 3), (2, 3), (3, 3)]
    assert s["clause_mrr"]["@5"] == pytest.approx(7 / 12)


def test_facts_without_st_pr_09_by_hand(hand_summary):
    # q3 is dropped; q1 at 3 (clause 2), q2 at 2 (clause 2).
    s = entry(hand_summary, "fact", "no_st_pr_09")
    assert s["n"] == 2
    assert rates(s, "recall") == [(0, 2), (2, 2), (2, 2)]
    assert s["mrr"] == pytest.approx({"@1": 0.0, "@3": 5 / 12, "@5": 5 / 12})
    assert rates(s, "clause_recall") == [(0, 2), (2, 2), (2, 2)]
    assert s["clause_mrr"]["@5"] == pytest.approx(1 / 2)


def test_deviations_strict_and_lenient_by_hand(hand_summary):
    # Strict: chunk 3 and 6 (clause 3 and 5). Lenient: chunk 1 and 6 (clause 1 and 5).
    strict = entry(hand_summary, "deviation", "strict")
    assert rates(strict, "recall") == [(0, 2), (1, 2), (1, 2)]
    assert strict["mrr"] == pytest.approx({"@1": 0.0, "@3": 1 / 6, "@5": 1 / 6})
    assert rates(strict, "clause_recall") == [(0, 2), (1, 2), (2, 2)]
    assert strict["clause_mrr"]["@5"] == pytest.approx(4 / 15)
    lenient = entry(hand_summary, "deviation", "lenient")
    assert rates(lenient, "recall") == [(1, 2), (1, 2), (1, 2)]
    assert lenient["mrr"]["@5"] == pytest.approx(1 / 2)
    assert lenient["clause_mrr"]["@5"] == pytest.approx(3 / 5)


def test_the_key_set_is_facts_and_deviations_together_by_hand(hand_summary):
    # Strict chunk ranks 3, 1, 5, 3, 6; clause ranks 2, 1, 4, 3, 5.
    strict = entry(hand_summary, "key", "strict")
    assert strict["n"] == 5
    assert rates(strict, "recall") == [(1, 5), (3, 5), (4, 5)]
    assert strict["mrr"]["@5"] == pytest.approx(28 / 75)
    assert rates(strict, "clause_recall") == [(1, 5), (3, 5), (5, 5)]
    assert strict["clause_mrr"]["@5"] == pytest.approx(137 / 300)
    # Lenient: the facts as strict, d1 at 1: chunk ranks 3, 1, 5, 1, 6.
    lenient = entry(hand_summary, "key", "lenient")
    assert rates(lenient, "recall") == [(2, 5), (3, 5), (4, 5)]
    assert lenient["mrr"]["@5"] == pytest.approx(38 / 75)
    # Without ST-PR-09: q1 3, q2 2, d1 3, d2 6.
    without = entry(hand_summary, "key", "no_st_pr_09")
    assert without["n"] == 4
    assert rates(without, "recall") == [(0, 4), (3, 4), (3, 4)]
    assert without["mrr"]["@5"] == pytest.approx(7 / 24)


def test_paraphrases_and_hard_negatives_by_hand(hand_summary):
    strict = entry(hand_summary, "paraphrase", "strict")
    assert rates(strict, "recall") == [(1, 2), (2, 2), (2, 2)]
    assert strict["mrr"]["@5"] == pytest.approx(3 / 4)
    assert entry(hand_summary, "paraphrase", "no_st_pr_09")["n"] == 1
    assert not [e for e in hand_summary["metrics"] if e["gold"] == "lenient"
                and e["query_set"] in ("fact", "paraphrase")]  # fmt: skip
    (exact,) = [e for e in hand_summary["hard_negatives"] if e["search"] == "exact"]
    assert exact["confusable_above_gold"] == {"hits": 1, "total": 1}
    assert exact["query_ids"] == ["n1"]


def test_the_breakdown_by_kind_by_hand(hand_summary):
    (facts,) = [
        e
        for e in hand_summary["metrics"]
        if (e["query_set"], e["gold"], e["search"]) == ("fact", "strict", "exact")
    ]
    order, documentation = facts["by_kind"]["order"], facts["by_kind"]["documentation_act"]
    assert rates(order, "recall") == [(1, 2), (2, 2), (2, 2)]  # ranks 3 and 1
    assert rates(documentation, "recall") == [(0, 1), (0, 1), (1, 1)]  # rank 5
    assert not [e for e in hand_summary["metrics"] if e["query_set"] == "key" and "by_kind" in e]


def test_hnsw_against_the_exact_scan_by_hand(hand_summary):
    (found,) = hand_summary["hnsw_vs_exact"]
    # q1 has 2 of the exact 3, the six others all: (2/3 + 6) / 7.
    assert found["mean_overlap_at_10"] == pytest.approx(20 / 21)
    assert found["queries_with_full_overlap"] == 6
    # d1: gold at 1 by HNSW, at 3 exactly; q1: 2 against 3, the same at @3 and @5.
    assert found["strict_hit_differs"] == {"@1": 1, "@3": 0, "@5": 0}
    hnsw_facts = entry(hand_summary, "fact", "strict", search="hnsw")
    assert hnsw_facts["mrr"]["@5"] == pytest.approx((1 / 2 + 1 + 1 / 5) / 3)


def test_top_overlap_and_percentile():
    exact = [hit(A, n * 10, n * 10 + 5) for n in range(12)]
    assert top_overlap(exact[::-1], exact) == pytest.approx(0.8)  # chunks 2..9 of 0..9
    assert top_overlap(exact[:10], exact) == 1.0
    assert top_overlap([], []) == 1.0
    assert percentile([5, 1, 3, 2, 4], 50) == 3
    assert percentile([5, 1, 3, 2, 4], 95) == 5
    assert percentile(list(range(1, 101)), 95) == 95
    assert percentile([], 50) is None


# --- The command on the fakes ------------------------------------------------------------------


def _dot(a, b):
    # The fake vectors are unit vectors, so the cosine is the dot product; this keeps the
    # fake store's ranking of 648 searches fast.
    return sum(map(operator.mul, a, b))


class Sheet:
    """The four variants built on a fake store with the fake embedder, the repository's
    corpus and canaries, case 1's key and the paraphrase set; ``run`` runs a command."""

    def __init__(self, monkeypatch, tmp_path, *, check_noise=0.0):
        self.store = FakeStore()
        self.embedders = []
        entry = fake_entry()
        registry = tmp_path / "embedders.toml"
        registry.write_text(_toml_entry(entry), encoding="utf-8")
        self.runs = tmp_path / "runs"
        self.settings = Settings(
            _env_file=None,
            embedder_registry_path=registry,
            active_embedder=EMBEDDER,
            database_url=None,
            calllog_dir=tmp_path / "calllog",
            retrieval_runs_dir=self.runs,
        )

        def open_fake(settings, *, placement, **_):
            noise = check_noise if placement == settings.embed_query_placement else 0.0
            embedder = FakeEmbedder(
                compat_hash=compat_hash(entry), placement=placement, noise=noise
            )
            self.embedders.append(embedder)
            return embedder

        monkeypatch.setattr(commands_module, "connect", lambda _settings: _Conn())
        monkeypatch.setattr(commands_module, "RetrievalStore", lambda _conn: self.store)
        monkeypatch.setattr(commands_module, "open_embedder", open_fake)
        monkeypatch.setattr(retrieval_fakes, "_cosine", _dot)

    def run(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        args = cli._parser().parse_args(list(argv))
        if args.command == "retrieval-sheet":
            code = commands_module.run_sheet_command(args, self.settings, out, err)
        else:
            code = commands_module.run(args, self.settings, out, err)
        return code, out.getvalue(), err.getvalue()

    def build(self, *variants):
        chosen = [arg for name in variants for arg in ("--variant", name)]
        code, _, err = self.run("retrieval", "build", "--allow-evict", *chosen)
        assert code == 0, err

    def run_dirs(self):
        return sorted(self.runs.iterdir()) if self.runs.exists() else []


class _Conn:
    def close(self):
        pass


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    """Two runs of the whole sheet (four variants, three sets) on the same fakes."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        sheet = Sheet(monkeypatch, tmp_path_factory.mktemp("sheet"))
        sheet.build()
        first = sheet.run("retrieval-sheet", "case-01", "--allow-evict")
        second = sheet.run("retrieval-sheet", "case-01", "--allow-evict", *TWO)
    return sheet, first, second


TWO = ("--variant", "clause-none", "--variant", "fixed-128-32")


def run_dir(sheet, out):
    """The directory of the run whose printed sheet is ``out`` (its last line names it)."""
    run_id = out.rstrip().splitlines()[-1].removeprefix("files: ").split("/")[0]
    return sheet.runs / run_id


def read_run(directory):
    rows = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines()]
    summary = json.loads((directory / "summary.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    return rows, summary, manifest


def all_queries():
    key = read_key(REPO_ROOT / "testdata" / "cases", "case-01")
    paraphrases = REPO_ROOT / "testdata" / "retrieval" / "paraphrases.yaml"
    return key_queries(key) + paraphrase_queries(paraphrases)


def test_the_sheet_runs_on_the_fake_embedder_and_writes_its_three_files(full_run):
    sheet, (code, out, err), _ = full_run
    assert code == 0, err
    first = run_dir(sheet, out)
    assert stat.S_IMODE(first.stat().st_mode) == 0o700
    for name in ("results.jsonl", "summary.json", "manifest.json"):
        assert stat.S_IMODE((first / name).stat().st_mode) == 0o600
    rows, summary, manifest = read_run(first)
    ids = [q.id for q in all_queries()]
    assert len(ids) == 81
    # One row per query, variant and search (exact, hnsw at ef 40).
    assert len(rows) == 81 * 4 * 2
    assert {(r["variant"], r["search"], r["ef_search"]) for r in rows} == {
        (v, s, ef)
        for v in ("clause-title_section", "clause-none", "fixed-64-16", "fixed-128-32")
        for s, ef in (("exact", None), ("hnsw", 40))
    }
    assert [r["query_id"] for r in rows[::2][:81]] == ids
    assert all(len(r["top"]) == 5 for r in rows)
    assert all(r["depth"] == 10 for r in rows if r["search"] == "hnsw")
    n_chunks = {str(row.index_id): row.n_chunks for row in sheet.store.list_indexes()}
    assert all(r["depth"] == n_chunks[r["index_id"]] for r in rows if r["search"] == "exact")
    assert summary["run_id"] == manifest["run_id"] == first.name == rows[0]["run_id"]
    assert f"files: {first.name}/ (results.jsonl, summary.json, manifest.json)" in out


def test_the_summary_counts_every_set_and_gold_view(full_run):
    sheet, (_, out, _), _ = full_run
    _, summary, _ = read_run(run_dir(sheet, out))
    n = {
        (e["variant"], e["search"], e["query_set"], e["gold"]): e["summary"]["n"]
        for e in summary["metrics"]
    }
    for variant in ("clause-title_section", "clause-none", "fixed-64-16", "fixed-128-32"):
        for search in ("exact", "hnsw"):
            assert n[(variant, search, "key", "strict")] == 54
            assert n[(variant, search, "key", "lenient")] == 54
            assert n[(variant, search, "key", "no_st_pr_09")] == 50
            assert n[(variant, search, "fact", "strict")] == 40
            assert n[(variant, search, "deviation", "lenient")] == 14
            assert n[(variant, search, "paraphrase", "strict")] == 27
            assert n[(variant, search, "paraphrase", "no_st_pr_09")] == 26
            assert (variant, search, "fact", "lenient") not in n
    assert len(summary["hard_negatives"]) == 8
    assert all(e["confusable_above_gold"]["total"] == 5 for e in summary["hard_negatives"])
    assert len(summary["hnsw_vs_exact"]) == 4
    # Six pairs of variants, for the key and the paraphrases.
    assert len(summary["sign_tests"]) == 12
    assert summary["latency_ms"]["embed"]["n"] == 81


def test_the_manifest_names_what_made_the_numbers(full_run):
    sheet, (_, out, _), _ = full_run
    _, _, manifest = read_run(run_dir(sheet, out))
    key_file = REPO_ROOT / "testdata" / "cases" / "case-01" / "key" / "key.yaml"
    case = manifest["case"]
    assert case["case_id"] == "case-01"
    assert case["data_origin"] == "synthetic"
    assert case["key"]["path"] == "testdata/cases/case-01/key/key.yaml"
    assert case["key"]["sha256"] == hashlib.sha256(key_file.read_bytes()).hexdigest()
    assert case["key"]["author"].startswith("Claude Opus")
    sets = manifest["query_sets"]
    assert (sets["fact"]["n"], sets["deviation"]["n"], sets["paraphrase"]["n"]) == (40, 14, 27)
    assert "upper bound" in sets["fact"]["source"]
    assert "another model than the case author" in sets["paraphrase"]["source"]
    assert sets["paraphrase"]["path"] == "testdata/retrieval/paraphrases.yaml"
    assert sets["paraphrase"]["hard_negatives"] == 5
    ready = sheet.store.list_indexes(state="ready")
    assert manifest["corpus"]["sha256"] == ready[0].spec.corpus_sha256
    embedder = manifest["embedder"]
    assert embedder["embedder_id"] == EMBEDDER
    assert embedder["query_placement"] == "cpu"
    assert embedder["query_prefix"] == QUERY_PREFIX
    assert embedder["compat_hash"] == ready[0].spec.compat_hash
    assert len(embedder["config_version"]) == 64
    assert embedder["query_engine"]["build"] == "b1-test"
    assert {i["index_id"] for i in manifest["indexes"]} == {str(r.index_id) for r in ready}
    assert all(i["build_placement"] == "gpu" and i["size_bytes"] for i in manifest["indexes"])
    assert [a["passed"] for a in manifest["agreement"]] == [True] * 4
    assert manifest["searches"] == [
        {"search": "exact", "ef_search": None},
        {"search": "hnsw", "ef_search": 40},
    ]
    assert len(manifest["code"]["source_sha256"]) == 64


def test_the_printed_sheet_says_where_its_queries_come_from(full_run):
    _, (_, out, _), _ = full_run
    assert out.startswith("# Retrieval sheet: case-01, run ")
    assert "data origin **synthetic** (an invented case, not a hospital's)" in out
    assert "Queries from the key (40 facts, 14 deviations)" in out
    assert "upper bound" in out
    assert "Paraphrase queries (27, of which 5 hard negatives)" in out
    assert "Weak numbers are printed as they are." in out
    for heading in (
        "## Recall and MRR, strict gold",
        "## Other gold views, exact scan",
        "## By kind",
        "## HNSW against the exact scan",
        "## Hard negatives",
        "## Paired sign test",
        "## Latency",
        "## Where the gold ranked, per query",
    ):
        assert heading in out
    assert "| clause-none | key | exact | 54 |" in out
    assert "| dev.14 | deviation | organisation |" in out


def test_the_printed_numbers_are_the_summarys(full_run):
    sheet, (_, out, _), _ = full_run
    _, summary, _ = read_run(run_dir(sheet, out))
    for e in summary["metrics"]:
        if e["gold"] == "strict":
            r = e["summary"]["recall"]["@5"]
            assert f"| {r['hits']}/{r['total']} (" in out


@pytest.mark.parametrize(
    ("only_a", "only_b", "noise"),
    [(0, 0, False), (3, 3, False), (1, 0, True), (0, 2, True), (5, 3, True), (3, 0, False)],
)
def test_a_net_difference_of_one_or_two_queries_is_noise(only_a, only_b, noise):
    assert is_noise(only_a, only_b) is noise


def _sign_section(out):
    return out.split("## Paired sign test", 1)[1].split("\n## ", 1)[0]


def _with_sign_tests(summary, pairs):
    entry = summary["sign_tests"][0]
    tests = [{**entry, "only_a": a, "only_b": b, "p": 1.0} for a, b in pairs]
    return {**summary, "sign_tests": tests}


def test_the_noise_sentence_is_printed_only_when_a_pair_differs_by_one_or_two(full_run):
    sheet, (_, out, _), _ = full_run
    rows, summary, manifest = read_run(run_dir(sheet, out))
    sentence = "a difference that small is noise"

    quiet = _sign_section(render(manifest, _with_sign_tests(summary, [(0, 0), (4, 1)]), rows))
    assert sentence not in quiet
    assert "| noise |" not in quiet
    assert "p is the exact two-sided sign test" in quiet

    noisy = _sign_section(render(manifest, _with_sign_tests(summary, [(2, 0), (4, 1)]), rows))
    assert sentence in noisy
    marked = [line for line in noisy.splitlines() if line.endswith("| noise |")]
    assert [line.split(" | ")[3:5] for line in marked] == [["2", "0"]]


def test_the_header_says_a_chunk_on_several_clauses_ranks_them_in_document_order(full_run):
    _, (_, out, _), _ = full_run
    header = out.split("\n## ", 1)[0]
    assert "a chunk that hits several clauses gives them in document order" in header


def test_a_second_run_on_the_same_inputs_gives_the_same_numbers(full_run):
    # The second run searches two of the four indexes: their numbers must be the first run's.
    sheet, (_, out_1, _), (code, out_2, err) = full_run
    assert code == 0, err
    first, second = read_run(run_dir(sheet, out_1)), read_run(run_dir(sheet, out_2))
    two = {"clause-none", "fixed-128-32"}
    timing = {"run_id", "search_ms", "embed_ms", "embed_call_ids"}

    def same(rows):
        return [
            {k: v for k, v in r.items() if k not in timing} for r in rows if r["variant"] in two
        ]

    assert same(first[0]) == same(second[0])
    assert len(same(second[0])) == 81 * 2 * 2
    for part in ("metrics", "hard_negatives", "hnsw_vs_exact"):
        assert [e for e in first[1][part] if e["variant"] in two] == second[1][part]
    pairs = [e for e in first[1]["sign_tests"] if {e["a"], e["b"]} == two]
    assert pairs == second[1]["sign_tests"]
    assert len(pairs) == 2
    assert first[2]["run_id"] != second[2]["run_id"]


def test_the_agreement_check_runs_before_any_query_is_embedded(full_run):
    sheet, *_ = full_run
    query_embedder = next(e for e in sheet.embedders if e.placement == "cpu")
    texts = [q.text for q in all_queries()]
    before = len(query_embedder.calls) - len(texts)
    # First the canaries (no query among them), then each query alone, as a query, in order.
    assert before >= 1
    assert not {t for _, batch in query_embedder.calls[:before] for t in batch} & set(texts)
    assert query_embedder.calls[before:] == [("query", (t,)) for t in texts]


# --- Refusals ----------------------------------------------------------------------------------


def test_the_sheet_refuses_without_allow_evict_before_reading_settings(capsys, monkeypatch):
    monkeypatch.setattr(cli, "startup", lambda: pytest.fail("settings were read"))
    assert cli.main(["retrieval-sheet", "case-01"]) == cli.EXIT_CONFIG
    assert "refused: retrieval-sheet calls the embedder" in capsys.readouterr().err


def test_a_refused_agreement_embeds_no_query_and_writes_nothing(monkeypatch, tmp_path):
    sheet = Sheet(monkeypatch, tmp_path, check_noise=0.5)
    sheet.build("clause-none")
    code, out, err = sheet.run(
        "retrieval-sheet", "case-01", "--variant", "clause-none", "--allow-evict"
    )
    assert code == commands_module.EXIT_FAILED
    assert "does not agree with the build" in err
    assert out == ""
    (query_embedder,) = [e for e in sheet.embedders if e.placement == "cpu"]
    texts = {q.text for q in all_queries()}
    assert not {t for _, batch in query_embedder.calls for t in batch} & texts
    assert sheet.run_dirs() == []


def test_a_variant_without_one_ready_index_is_refused(monkeypatch, tmp_path):
    sheet = Sheet(monkeypatch, tmp_path)
    sheet.build("clause-none")
    code, _, err = sheet.run("retrieval-sheet", "case-01", "--allow-evict")
    assert code == commands_module.EXIT_FAILED
    assert "variant clause-title_section: 0 ready indexes" in err
    code, _, err = sheet.run(
        "retrieval-sheet", "case-x9", "--allow-evict", "--variant", "clause-none"
    )
    assert code == commands_module.EXIT_CONFIG
    assert "case-x9/key/key.yaml" in err
    assert sheet.run_dirs() == []


async def test_an_index_of_another_corpus_or_a_bad_ef_search_is_refused_before_any_call(tmp_path):
    procedures = load_procedures(REPO_ROOT / "testdata" / "procedures")
    store, embedder = FakeStore(), FakeEmbedder(compat_hash="c" * 64)
    other = SheetIndex("clause-none", index_row())
    queries = [query("q1", "fact", "order", ("ST-PR-01.1.1",))]
    with pytest.raises(SheetError, match="another corpus"):
        await run_sheet(store, embedder, [other], queries, procedures, [])
    with pytest.raises(SheetError, match="no query"):
        await run_sheet(store, embedder, [other], [], procedures, [])
    with pytest.raises(SheetError, match="no index"):
        await run_sheet(store, embedder, [], queries, procedures, [])
    assert embedder.calls == []


# --- No query text outside the call log --------------------------------------------------------


def test_no_query_text_reaches_the_files_the_terminal_or_the_log(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    sheet = Sheet(monkeypatch, tmp_path)
    sheet.build("fixed-64-16")
    code, out, err = sheet.run(
        "retrieval-sheet", "case-01", "--variant", "fixed-64-16", "--allow-evict"
    )
    assert code == 0, err
    (directory,) = sheet.run_dirs()
    places = {
        "stdout": out,
        "stderr": err,
        "log": caplog.text + "".join(str(r.args) for r in caplog.records),
        "names": " ".join(path.name for path in directory.iterdir()),
    }
    places |= {path.name: path.read_text(encoding="utf-8") for path in directory.iterdir()}
    queries = all_queries()
    assert len(queries) == 81
    for name, text in places.items():
        for item in queries:
            assert item.text not in text, (name, item.id)
            # A cut piece of the text, as a truncated message would hold it.
            assert item.text[:24] not in text, (name, item.id)
    # The positive control: the texts did reach the embedder.
    (query_embedder,) = [e for e in sheet.embedders if e.placement == "cpu"]
    sent = {t for kind, batch in query_embedder.calls if kind == "query" for t in batch}
    assert {item.text for item in queries} <= sent


def test_an_error_while_embedding_names_no_query(monkeypatch, tmp_path):
    sheet = Sheet(monkeypatch, tmp_path)
    sheet.build("clause-none")
    # The query placement's embedder fails on its third call (after the canaries).
    real = commands_module.open_embedder

    def failing(settings, *, placement, **kw):
        embedder = real(settings, placement=placement, **kw)
        embedder._fail_on_call = 3
        return embedder

    monkeypatch.setattr(commands_module, "open_embedder", failing)
    code, out, err = sheet.run(
        "retrieval-sheet", "case-01", "--variant", "clause-none", "--allow-evict"
    )
    assert code == commands_module.EXIT_FAILED
    assert "error:" in err
    for item in all_queries():
        assert item.text[:24] not in err + out
    assert sheet.run_dirs() == []


def test_a_query_never_shows_in_a_result_or_run_repr():
    item, ranked = QUERIES_AND_RANKINGS[0]
    secret = SheetQuery(id="q9", query_set="fact", kind="order", gold=item.gold, text="SEKRET")
    found = QueryResult(**{**_fields(result(EXACT, item, ranked, SheetIndex("v", index_row()))),
                           "query": secret})  # fmt: skip
    assert "SEKRET" not in repr(found)


def test_the_printed_sheet_names_the_query_prefix_the_numbers_were_made_with(full_run):
    sheet, (_, out, _), _ = full_run
    _, _, manifest = read_run(run_dir(sheet, out))
    prefix = manifest["embedder"]["query_prefix"]
    assert prefix
    header = out.split("\n## ", 1)[0]
    assert prefix.strip() in header or prefix.splitlines()[0] in header


def test_the_printed_sheet_says_what_the_without_st_pr_09_view_is(full_run):
    _, (_, out, _), _ = full_run
    section = out.split("## Other gold views", 1)[1].split("\n## ", 1)[0]
    assert "without ST-PR-09" in section
    assert "| key | no_st_pr_09 |" in section


def test_every_summary_figure_follows_from_the_rows_of_the_run(full_run):
    sheet, (_, out, _), _ = full_run
    rows, summary, _ = read_run(run_dir(sheet, out))
    sets = {"key": ("fact", "deviation")}
    checked = 0
    for entry in summary["metrics"]:
        names = sets.get(entry["query_set"], (entry["query_set"],))
        mine = [
            r
            for r in rows
            if r["index_id"] == entry["index_id"]
            and r["search"] == entry["search"]
            and r["ef_search"] == entry["ef_search"]
            and r["query_set"] in names
            and r["gold"][entry["gold"]]
        ]
        for level, recall, mrr in (
            ("chunk_rank", "recall", "mrr"),
            ("clause_rank", "clause_recall", "clause_mrr"),
        ):
            ranks = [r["ranks"][entry["gold"]][level] for r in mine]
            for k in (1, 3, 5):
                got = entry["summary"][recall][f"@{k}"]
                assert got == {"hits": sum(1 for x in ranks if x and x <= k), "total": len(mine)}
                want = sum(1 / x for x in ranks if x and x <= k) / len(mine)
                assert entry["summary"][mrr][f"@{k}"] == pytest.approx(want)
                checked += 1
    assert checked > 100
