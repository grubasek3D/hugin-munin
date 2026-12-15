"""Package 1.7, step A4: ``CaseStore.append_candidates`` on an in-memory graph that answers the
store's queries as Neo4j would (``tests/graph_memory.py``), with no server.

The case is ``tests/graph_cases.rich_case_model``: every label and edge type of the mapping,
two candidates already (``d01``, rejected, a tool's of another component; ``d02``, a
person's). The candidates appended here are built by the gate (``propose_candidate``) on
clauses of a synthetic corpus. The live counterpart is ``tests/test_candidates_store.py``.
"""

from collections import Counter
from datetime import UTC, datetime

import pytest
from neo4j.exceptions import ServiceUnavailable

from hugin.case import ByTool, CandidateRefusedError, CaseModel, propose_candidate
from hugin.case.candidates import add_candidates, withdraw_proposals
from hugin.case.model import CandidateDeviation
from hugin.case.values import ReviewDecision, TextSpan
from hugin.graph import CaseNotFoundError, CaseStore, GraphStoreError, to_graph
from hugin.graph import store as store_module
from hugin.graph.store import AppendResult, CandidatesChangedError, ReviewedCandidatesError
from tests.graph_cases import REVIEWER, rich_case_model
from tests.graph_memory import MemoryGraph, constraint_error

pytestmark = pytest.mark.unit

CLAUSES = frozenset({"ST-PR-79.1.1", "ST-PR-79.1.2", "ST-PR-79.1.3", "PR-OBS-4.2"})
OURS = "candidates-v1"
T = datetime(2026, 12, 13, 9, 0, tzinfo=UTC)


def proposal(
    deviation_id: str,
    clause_id: str = "ST-PR-79.1.1",
    *,
    run: str = "run-1",
    facts: tuple[str, ...] = ("f02",),
    observations: tuple[str, ...] = (),
    citations: tuple[TextSpan, ...] = (),
) -> CandidateDeviation:
    return propose_candidate(
        deviation_id=deviation_id,
        clause_id=clause_id,
        statement=f"Szablon kandydata {deviation_id}.",
        produced_by=ByTool(component=OURS, run_id=run),
        fact_ids=facts,
        observation_ids=observations,
        citations=citations,
    )


def reviewed(candidate: CandidateDeviation, state: str = "rejected") -> CandidateDeviation:
    """The candidate after a person's review act (tests may build one; the tool may not)."""
    fields = candidate.model_dump() | {
        "review_state": state,
        "reviewed_by": REVIEWER.model_dump(),
        "reviewed_at": T,
    }
    return CandidateDeviation.model_validate(fields)


def with_deviations(model: CaseModel, *deviations: CandidateDeviation) -> CaseModel:
    return model.model_copy(update={"deviations": deviations})


@pytest.fixture
def model() -> CaseModel:
    return rich_case_model()


def stored(model: CaseModel) -> tuple[MemoryGraph, CaseStore]:
    graph = MemoryGraph()
    cases = CaseStore(graph)  # type: ignore[arg-type]  # the graph answers as a driver
    cases.write(model)
    return graph, cases


def seen(model: CaseModel) -> list[str]:
    return [d.deviation_id for d in model.deviations]


def span_of(model: CaseModel) -> TextSpan:
    """A citation the gate accepts: a span of one of the case's sources."""
    return model.facts[1].citations[0]


# --- What the append writes -----------------------------------------------------------------------


def test_append_writes_only_the_candidates_and_their_edges(model):
    graph, cases = stored(model)
    nodes_before, edges_before = graph.snapshot()
    new = [
        proposal("d.ST-PR-79.1.1.f02", facts=("f02", "f01"), citations=(span_of(model),)),
        proposal("d.ST-PR-79.1.2.o1", "ST-PR-79.1.2", facts=(), observations=("o-temp-1400",)),
    ]
    result = cases.append_candidates(
        model.case_id, new, component=OURS, clauses=CLAUSES, seen=seen(model)
    )
    assert result == AppendResult(
        added=("d.ST-PR-79.1.1.f02", "d.ST-PR-79.1.2.o1"), removed=(), moved=0
    )

    nodes_after, edges_after = graph.snapshot()
    # Every node that was there is there, with every property as it was.
    assert {k: v for k, v in nodes_after.items() if k in nodes_before} == nodes_before
    made = {k: v for k, v in nodes_after.items() if k not in nodes_before}
    assert Counter(label for label, _ in made.values()) == {"CandidateDeviation": 2}
    counts_before = Counter(label for label, _ in nodes_before.values())
    counts_after = Counter(label for label, _ in nodes_after.values())
    assert counts_after - counts_before == Counter({"CandidateDeviation": 2})
    assert {props["seq"] for _, props in made.values()} == {2, 3}  # after d02 and d01
    # Every edge that was there is there; the new ones start at or end in the new nodes.
    assert set(edges_before) <= set(edges_after)
    new_edges = Counter(e[0] for e in edges_after if e not in edges_before)
    assert new_edges == {"HAS_DEVIATION": 2, "RESTS_ON": 3, "CITES": 1}
    for edge_type, start, end, _ in (e for e in edges_after if e not in edges_before):
        assert start in made or (edge_type == "HAS_DEVIATION" and end in made)

    # Read back: exactly the gate's model, the candidates after the case's own.
    expected = add_candidates(model, new, clauses=CLAUSES)
    read = cases.read(model.case_id)
    assert read == expected
    assert read.model_dump_json() == expected.model_dump_json()


def test_the_append_sends_case_text_only_as_parameters(model):
    graph, cases = stored(model)
    graph.queries.clear()
    new = [proposal("d.ST-PR-79.1.1.f02", citations=(span_of(model),))]
    cases.append_candidates(model.case_id, new, component=OURS, clauses=CLAUSES, seen=seen(model))
    texts = {new[0].statement, span_of(model).quote, *(f.statement for f in model.facts)}
    assert graph.queries
    for query in graph.queries:
        assert not [text for text in texts if text in query]
    constants = {
        store_module._READ,
        store_module._DELETE_PROPOSALS,
        store_module._RESEQUENCE,
        *store_module._CREATE_NODES.values(),
        *store_module._CREATE_EDGES.values(),
        *store_module.SCHEMA,
    }
    assert set(graph.queries) <= constants


def test_the_delete_checks_the_review_record_in_the_query_itself():
    query = store_module._DELETE_PROPOSALS
    assert query.startswith("MATCH (c:Case {case_id: $case_id})-[:HAS_DEVIATION]->")
    # The WHERE clause is exactly one conjunction of these checks: an OR anywhere, or a check
    # left out, changes the split (the tester's surviving mutant, AND to OR, fails here).
    where = query.split(" WHERE ", 1)[1].split(" DETACH DELETE ", 1)[0]
    assert where.split(" AND ") == [
        "d.deviation_id IN $ids",
        "d.produced_by_kind = 'tool'",
        "d.produced_by_component = $component",
        "d.review_state = 'proposal'",
        "NOT EXISTS { (d)-[:HAS_REVIEW]->() }",
    ]
    assert " OR " not in query.upper()


def test_an_empty_append_changes_nothing(model):
    graph, cases = stored(model)
    before = graph.snapshot()
    result = cases.append_candidates(
        model.case_id, [], component=OURS, clauses=CLAUSES, seen=seen(model)
    )
    assert result == AppendResult(added=(), removed=(), moved=0)
    assert graph.snapshot() == before


# --- One transaction ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        store_module._DELETE_PROPOSALS,
        store_module._RESEQUENCE,
        store_module._CREATE_NODES["CandidateDeviation"],
        store_module._CREATE_EDGES["RESTS_ON"],
        store_module._CREATE_EDGES["CITES"],
    ],
)
def test_a_failure_anywhere_in_the_append_leaves_the_store_as_it_was(model, query):
    # The stored case holds one fresh proposal before the rejected d01, so the rerun deletes,
    # moves d01 up and makes new nodes and edges: every step runs before the failure.
    first = proposal("d.ST-PR-79.1.1.f02", citations=(span_of(model),))
    base = with_deviations(model, model.deviations[0], first, model.deviations[1])
    graph, cases = stored(base)
    before = graph.snapshot()
    graph.fail_at[query] = ServiceUnavailable("the store went away")
    new = [proposal("d.ST-PR-79.1.1.f01", facts=("f01",), citations=(span_of(model),), run="r2")]
    with pytest.raises(ServiceUnavailable):
        cases.append_candidates(
            base.case_id,
            new,
            component=OURS,
            clauses=CLAUSES,
            seen=seen(base),
            replacing=[first.deviation_id],
        )
    assert query in graph.queries  # the failure came where it was planted
    assert graph.snapshot() == before
    assert cases.read(base.case_id) == base


def test_an_edge_the_server_did_not_make_fails_the_whole_append(model):
    graph, cases = stored(model)
    before = graph.snapshot()
    ghost = proposal("d.ST-PR-79.1.1.f02")

    def lose_the_fact(graph: MemoryGraph) -> None:
        # The fact goes between the read and the edge: the MATCH finds nothing to join.
        (key,) = graph.find("Fact", fact_id="f02")
        del graph.state.nodes[key]

    graph.before[store_module._CREATE_EDGES["RESTS_ON"]] = lose_the_fact
    with pytest.raises(GraphStoreError, match="RESTS_ON edges not all made"):
        cases.append_candidates(
            model.case_id, [ghost], component=OURS, clauses=CLAUSES, seen=seen(model)
        )
    assert graph.snapshot() == before


# --- The rerun rule in the store ------------------------------------------------------------------


def test_a_rerun_replaces_the_tools_fresh_proposals_and_closes_up_the_kept(model):
    a = proposal("d.ST-PR-79.1.1.f02", citations=(span_of(model),))
    b = proposal("d.ST-PR-79.1.2.o1", "ST-PR-79.1.2", facts=(), observations=("o-temp-1400",))
    base = with_deviations(model, a, model.deviations[0], b, model.deviations[1])
    graph, cases = stored(base)
    again = [
        proposal("d.ST-PR-79.1.1.f02", citations=(span_of(model),), run="run-2"),
        proposal("d.ST-PR-79.1.3.f04", "ST-PR-79.1.3", facts=("f04",), run="run-2"),
    ]
    result = cases.append_candidates(
        base.case_id,
        again,
        component=OURS,
        clauses=CLAUSES,
        seen=seen(base),
        replacing=[a.deviation_id, b.deviation_id],
    )
    assert result.added == ("d.ST-PR-79.1.1.f02", "d.ST-PR-79.1.3.f04")
    assert result.removed == (a.deviation_id, b.deviation_id)
    assert result.moved == 2  # d02 from 1 to 0, d01 from 3 to 1
    read = cases.read(base.case_id)
    kept = (model.deviations[0], model.deviations[1])
    assert read.deviations == (*kept, *again)
    assert read.deviations[2].produced_by == ByTool(component=OURS, run_id="run-2")
    # Nothing but the candidates changed: the rest of the case reads back as it was.
    for name in CaseModel.model_fields:
        if name != "deviations":
            assert getattr(read, name) == getattr(base, name)
    labels = Counter(label for label, _ in graph.snapshot()[0].values())
    assert labels == Counter(n.label for n in to_graph(read).nodes)


def test_a_candidate_with_a_review_act_is_never_replaced(model):
    ours = reviewed(proposal("d.ST-PR-79.1.1.f02"))
    base = with_deviations(model, *model.deviations, ours)
    graph, cases = stored(base)
    before = graph.snapshot()
    with pytest.raises(
        ReviewedCandidatesError,
        match=r"d\.ST-PR-79\.1\.1\.f02 is not replaced: it has a review act",
    ):
        cases.append_candidates(
            base.case_id,
            [],
            component=OURS,
            clauses=CLAUSES,
            seen=seen(base),
            replacing=[ours.deviation_id],
        )
    assert graph.snapshot() == before


@pytest.mark.parametrize("which", ["d01", "d02", "d.other"])
def test_another_producers_candidate_is_never_replaced(model, which):
    # d01 is a tool's but rejected; d02 is a person's and a fresh proposal; d.other is a fresh
    # proposal of another tool component (review defect 1: it was deleted before the fix).
    other = proposal("d.other").model_copy(update={"produced_by": ByTool(component="other-v1")})
    base = with_deviations(model, *model.deviations, other)
    graph, cases = stored(base)
    before = graph.snapshot()
    with pytest.raises(ReviewedCandidatesError, match=f"{which} is not replaced: another producer"):
        cases.append_candidates(
            base.case_id, [], component=OURS, clauses=CLAUSES, seen=seen(base), replacing=[which]
        )
    assert graph.snapshot() == before


def test_the_delete_query_rechecks_the_component(model):
    # The gate saw a proposal of ours on the read; by the delete, the node says another
    # component made it: the query's own check spares it and the count fails the append.
    fresh = proposal("d.ST-PR-79.1.1.f02")
    base = with_deviations(model, *model.deviations, fresh)
    graph, cases = stored(base)
    before = graph.snapshot()

    def relabel(graph: MemoryGraph) -> None:
        (key,) = graph.find("CandidateDeviation", deviation_id=fresh.deviation_id)
        graph.state.nodes[key].props["produced_by_component"] = "other-v1"

    graph.before[store_module._DELETE_PROPOSALS] = relabel
    with pytest.raises(ReviewedCandidatesError, match="no longer an unreviewed proposal"):
        cases.append_candidates(
            base.case_id,
            [],
            component=OURS,
            clauses=CLAUSES,
            seen=seen(base),
            replacing=[fresh.deviation_id],
        )
    assert graph.snapshot() == before


def test_a_replace_asked_by_another_component_takes_out_nothing_of_ours(model):
    fresh = proposal("d.ST-PR-79.1.1.f02")
    base = with_deviations(model, *model.deviations, fresh)
    graph, cases = stored(base)
    before = graph.snapshot()
    with pytest.raises(ReviewedCandidatesError, match="another producer"):
        cases.append_candidates(
            base.case_id,
            [],
            component="other-v1",
            clauses=CLAUSES,
            seen=seen(base),
            replacing=[fresh.deviation_id],
        )
    assert graph.snapshot() == before


def test_a_review_act_that_lands_after_the_read_fails_the_delete(model):
    fresh = proposal("d.ST-PR-79.1.1.f02")
    base = with_deviations(model, *model.deviations, fresh)
    graph, cases = stored(base)
    before = graph.snapshot()

    def review_it(graph: MemoryGraph) -> None:
        (key,) = graph.find("CandidateDeviation", deviation_id=fresh.deviation_id)
        act = graph.add_node("ReviewDecision", state="rejected")
        graph.add_edge("HAS_REVIEW", key, act)

    graph.before[store_module._DELETE_PROPOSALS] = review_it
    with pytest.raises(ReviewedCandidatesError, match="a review act landed meanwhile"):
        cases.append_candidates(
            base.case_id,
            [],
            component=OURS,
            clauses=CLAUSES,
            seen=seen(base),
            replacing=[fresh.deviation_id],
        )
    assert graph.snapshot() == before


def test_candidates_that_changed_since_the_read_are_refused(model):
    graph, cases = stored(model)
    before = graph.snapshot()
    with pytest.raises(CandidatesChangedError, match="changed since they were read"):
        cases.append_candidates(model.case_id, [], component=OURS, clauses=CLAUSES, seen=["d01"])
    with pytest.raises(CandidatesChangedError, match=r"d\.gone is no longer stored"):
        cases.append_candidates(
            model.case_id,
            [],
            component=OURS,
            clauses=CLAUSES,
            seen=seen(model),
            replacing=["d.gone"],
        )
    assert graph.snapshot() == before


def test_a_uniqueness_constraint_at_the_write_is_a_change_meanwhile(model):
    graph, cases = stored(model)
    error = constraint_error("Node(9) already exists with label `CandidateDeviation`")
    graph.fail_at[store_module._CREATE_NODES["CandidateDeviation"]] = error
    with pytest.raises(CandidatesChangedError, match="uniqueness constraint") as caught:
        cases.append_candidates(
            model.case_id, [proposal("d.x")], component=OURS, clauses=CLAUSES, seen=seen(model)
        )
    assert caught.value.__cause__ is error


# --- Only what the gate passes --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("candidate", "code"),
    [
        (proposal("d.a", "ST-PR-99.9.9"), "unknown_clause"),
        (proposal("d.a", facts=("f-unknown",)), "unknown_evidence"),
        (reviewed(proposal("d.a")), "not_a_proposal"),
        (proposal("d01"), "repeated_id"),
        (proposal("d.a", "PR-OBS-4.2", facts=("f02", "f01"), observations=("o-odd-1000",)), None),
    ],
)
def test_the_append_takes_only_what_the_gate_passes(model, candidate, code):
    graph, cases = stored(model)
    before = graph.snapshot()
    if code is None:
        # d01's clause on d01's facts and one observation, without its gap: another pair.
        cases.append_candidates(
            model.case_id, [candidate], component=OURS, clauses=CLAUSES, seen=seen(model)
        )
        assert cases.read(model.case_id).deviations[-1] == candidate
        return
    with pytest.raises(CandidateRefusedError) as caught:
        cases.append_candidates(
            model.case_id, [candidate], component=OURS, clauses=CLAUSES, seen=seen(model)
        )
    assert caught.value.code == code
    assert graph.snapshot() == before


def test_a_repeat_of_a_kept_pair_is_refused_by_the_gate_in_the_store(model):
    # d01's own pair: the command sifts it out first; reaching the store, it is a bug.
    d01 = model.deviations[1]
    again = proposal(
        "d.again",
        d01.clause_id,
        facts=d01.fact_ids,
        observations=d01.observation_ids,
    ).model_copy(update={"gap_ids": d01.gap_ids})
    _, cases = stored(model)
    with pytest.raises(CandidateRefusedError) as caught:
        cases.append_candidates(
            model.case_id, [again], component=OURS, clauses=CLAUSES, seen=seen(model)
        )
    assert caught.value.code == "repeated_pair"


def test_no_case_no_append():
    graph = MemoryGraph()
    with pytest.raises(CaseNotFoundError):
        CaseStore(graph).append_candidates(  # type: ignore[arg-type]
            "case-x", [], component=OURS, clauses=CLAUSES, seen=[]
        )


def test_clauses_must_be_a_set(model):
    _, cases = stored(model)
    with pytest.raises(TypeError, match="set of clause ids"):
        cases.append_candidates(
            model.case_id, [], component=OURS, clauses="ST-PR-79.1.1", seen=seen(model)
        )  # type: ignore[arg-type]


def test_withdraw_refuses_what_the_rerun_must_keep(model):
    # The gate's side of the rule, without a store.
    fresh = proposal("d.fresh")
    base = with_deviations(model, *model.deviations, fresh)
    assert withdraw_proposals(base, ["d.fresh"], component=OURS).deviations == model.deviations
    # d01: a tool's with no component, rejected; d02: a person's. Neither is ours.
    for kept in ("d01", "d02"):
        with pytest.raises(CandidateRefusedError) as caught:
            withdraw_proposals(base, [kept], component=OURS)
        assert caught.value.code == "other_producer"
    # Another component's fresh proposal (review defect 1), and ours asked by another one.
    other = proposal("d.other").model_copy(update={"produced_by": ByTool(component="other-v1")})
    with pytest.raises(CandidateRefusedError) as caught:
        withdraw_proposals(with_deviations(model, other), ["d.other"], component=OURS)
    assert caught.value.code == "other_producer"
    with pytest.raises(CandidateRefusedError) as caught:
        withdraw_proposals(base, ["d.fresh"], component="other-v1")
    assert caught.value.code == "other_producer"
    # Ours, reviewed: not a proposal.
    with pytest.raises(CandidateRefusedError) as caught:
        withdraw_proposals(with_deviations(model, reviewed(fresh)), ["d.fresh"], component=OURS)
    assert caught.value.code == "not_a_proposal"
    # Rejected, then the rejection withdrawn: a proposal again, but with a review record.
    act = ReviewDecision(state="rejected", reviewed_by=REVIEWER, reviewed_at=T)
    withdrawn = CandidateDeviation.model_validate(
        fresh.model_dump()
        | {
            "reviewed_by": REVIEWER.model_dump(),
            "reviewed_at": T,
            "review_history": [act.model_dump()],
        }
    )
    assert withdrawn.review_state == "proposal"
    with pytest.raises(CandidateRefusedError) as caught:
        withdraw_proposals(with_deviations(model, withdrawn), ["d.fresh"], component=OURS)
    assert caught.value.code == "not_a_proposal"
    with pytest.raises(CandidateRefusedError) as caught:
        withdraw_proposals(base, ["d.none"], component=OURS)
    assert caught.value.code == "not_held"
