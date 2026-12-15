"""Package 1.6 step 7a: the hit rule, recall@k, MRR@k, the clause-level view, the sign test."""

from pathlib import Path

import pytest

from hugin.retrieval import WhitespaceCounter, fixed_chunks, load_procedures
from hugin.retrieval.metrics import (
    Gold,
    QueryScore,
    Rate,
    Span,
    clause_view,
    is_hit,
    mrr_at_k,
    overlap,
    recall_at_k,
    score_query,
    sign_test,
    summarise,
)

pytestmark = pytest.mark.unit

D = "ST-PR-01"
# Three clauses of 40, 40 and 100 characters, a gap of 2 between them.
CLAUSES = {
    "c1": Span(D, 0, 40),
    "c2": Span(D, 42, 82),
    "c3": Span(D, 84, 184),
}


def gold(*ids: str) -> list[Gold]:
    return [Gold(i, CLAUSES[i]) for i in ids]


def test_overlap_and_documents() -> None:
    assert overlap(Span(D, 0, 10), Span(D, 5, 20)) == 5
    assert overlap(Span(D, 0, 10), Span(D, 10, 20)) == 0
    assert overlap(Span(D, 0, 10), Span("ST-PR-02", 0, 10)) == 0


def test_span_must_not_be_empty() -> None:
    with pytest.raises(ValueError, match="span"):
        Span(D, 5, 5)


@pytest.mark.parametrize(
    ("chunk", "hit"),
    [
        (Span(D, 0, 40), True),  # the clause itself
        (Span(D, 0, 20), True),  # a window inside a clause: overlap 20 = all of the shorter
        (Span(D, 30, 100), False),  # overlap 10 of the shorter (40): a quarter
        (Span(D, 20, 82), True),  # overlap 20 of 40: exactly half counts
        (Span(D, 21, 82), False),  # overlap 19 of 40: just under half
        (Span(D, 40, 50), False),  # touches the edge only
        (Span("ST-PR-02", 0, 40), False),  # another document
    ],
)
def test_hit_rule(chunk: Span, hit: bool) -> None:
    assert is_hit(chunk, CLAUSES["c1"]) is hit


def test_hit_rule_uses_the_shorter_span() -> None:
    big_window = Span(D, 0, 500)  # holds c1 whole: a clause inside a window counts
    assert is_hit(big_window, CLAUSES["c1"])
    assert is_hit(big_window, CLAUSES["c3"])


def test_rank_is_in_chunks_and_not_deduplicated() -> None:
    ranked = [Span(D, 42, 60), Span(D, 60, 82), Span(D, 0, 40)]  # two chunks of c2, then c1
    s = score_query("f.001", ranked, gold("c1"), CLAUSES)
    assert s.chunk_rank == 3  # the second c2 chunk took a rank
    assert s.clause_rank == 2  # clause level: c2 once, then c1
    s2 = score_query("f.002", ranked, gold("c2"), CLAUSES)
    assert (s2.chunk_rank, s2.clause_rank) == (1, 1)


def test_any_gold_clause_is_a_hit_and_the_first_counts() -> None:
    ranked = [Span(D, 84, 184), Span(D, 0, 40)]
    s = score_query("f.003", ranked, gold("c1", "c3"), CLAUSES)
    assert s.chunk_rank == 1
    assert (s.gold_found, s.gold_total) == (2, 2)


def test_no_hit_and_empty_gold() -> None:
    s = score_query("f.004", [Span(D, 84, 184)], gold("c1"), CLAUSES)
    assert s.chunk_rank is None
    assert s.clause_rank is None
    assert s.gold_found == 0
    with pytest.raises(ValueError, match="empty gold"):
        score_query("f.005", [Span(D, 0, 40)], [], CLAUSES)


def test_a_window_over_two_clauses_gives_both_in_the_clause_view() -> None:
    wide = Span(D, 20, 104)  # half of c1 (20/40), all of c2, 20 of c3 (under half)
    assert clause_view([wide], CLAUSES) == ["c1", "c2"]
    assert clause_view([wide, Span(D, 0, 40)], CLAUSES) == ["c1", "c2"]  # first appearance only
    assert clause_view([], CLAUSES) == []


def test_top5_figures() -> None:
    ranked = [Span(D, 0, 40), Span(D, 0, 20), Span(D, 42, 82), Span(D, 20, 104)]
    s = score_query("f.006", ranked, gold("c1", "c2", "c3"), CLAUSES)
    assert s.gold_found == 2  # c3 never hit
    assert s.distinct_clauses == 2
    # Beyond the top 5 nothing counts for coverage.
    far = [Span(D, 84, 100)] * 5 + [Span(D, 0, 40)]
    s2 = score_query("f.007", far, gold("c1"), CLAUSES)
    assert s2.chunk_rank == 6
    assert s2.gold_found == 0


def scores(ranks: list[int | None]) -> list[QueryScore]:
    return [QueryScore(f"q{i}", r, r, 1, 1, 1) for i, r in enumerate(ranks)]


def test_recall_and_mrr_by_hand() -> None:
    sc = scores([1, 2, 3, 4, 5, 6, None, 1])
    assert recall_at_k(sc, 1) == Rate(2, 8)
    assert recall_at_k(sc, 3) == Rate(4, 8)
    assert recall_at_k(sc, 5) == Rate(6, 8)
    assert mrr_at_k(sc, 1) == pytest.approx(2 / 8)
    assert mrr_at_k(sc, 3) == pytest.approx((1 + 1 / 2 + 1 / 3 + 1) / 8)
    assert mrr_at_k(sc, 5) == pytest.approx((2 + 1 / 2 + 1 / 3 + 1 / 4 + 1 / 5) / 8)
    assert str(Rate(34, 54)) == "34/54 (63.0%)"


def test_empty_input_is_zero_not_an_error() -> None:
    assert recall_at_k([], 3) == Rate(0, 0)
    assert Rate(0, 0).value == 0.0
    assert mrr_at_k([], 3) == 0.0
    assert summarise([]).n == 0


def test_summary_and_json_shape() -> None:
    sc = [
        QueryScore("a", 1, 1, 2, 2, 3),
        QueryScore("b", 4, 2, 1, 2, 5),
        QueryScore("c", None, None, 0, 1, 4),
    ]
    s = summarise(sc)
    assert s.recall[3] == Rate(1, 3)
    assert s.recall[5] == Rate(2, 3)
    assert s.clause_recall[3] == Rate(2, 3)
    assert s.gold_coverage_top5 == pytest.approx((1 + 0.5 + 0) / 3)
    assert s.distinct_clauses_top5 == pytest.approx(4.0)
    d = s.as_dict()
    assert d["n"] == 3
    assert d["recall"] == {
        "@1": {"hits": 1, "total": 3},
        "@3": {"hits": 1, "total": 3},
        "@5": {"hits": 2, "total": 3},
    }
    with pytest.raises(ValueError, match="k must"):
        summarise(sc, ks=(0,))


def test_sign_test() -> None:
    a = scores([1, 1, 1, 1, 9, 9])
    b = scores([9, 9, 9, 9, 1, 1])
    assert sign_test(a, b) == (4, 2, pytest.approx(0.6875))
    assert sign_test(a, a) == (0, 0, 1.0)
    only_a = sign_test(scores([1] * 10), scores([9] * 10))
    assert only_a[:2] == (10, 0)
    assert only_a[2] == pytest.approx(2 / 1024)
    with pytest.raises(ValueError, match="same, distinct"):
        sign_test(a, a[:-1])


def test_real_procedures_end_to_end() -> None:
    """Windows of real files ranked by hand: the clause that contains a window is found."""
    root = Path(__file__).resolve().parents[3] / "testdata" / "procedures"
    p = next(x for x in load_procedures(root) if x.code == "ST-PR-02")
    spans = {c.id: Span(p.code, c.char_start, c.char_end) for c in p.clauses}
    chunks = fixed_chunks(p, WhitespaceCounter(), size=64, overlap=16)
    target = p.clauses[5]
    inside = next(c for c in chunks if target.id in c.clause_ids)
    ranked = [Span(p.code, inside.char_start, inside.char_end)]
    s = score_query("f.real", ranked, [Gold(target.id, spans[target.id])], spans)
    assert s.chunk_rank == 1
    assert target.id in clause_view(ranked, spans)
