"""Package 1.7, its decision-neutral part: ``add_candidates``, the tool's one way to add
candidate deviations to a case model, takes fresh tool proposals only (plan §1.7, V12, D148).

No model and no store. The base case is the rich case model of ``tests/graph_cases.py``; the
last tests run case 1's real key through the gate and the score sheet's scoring, as an oracle
of the plumbing (perfect facts, perfect pairs), not as a result about any model.
"""

import pickle
from collections.abc import Iterator
from dataclasses import replace

import pytest
import yaml

from hugin.case import (
    ByHuman,
    ByTool,
    CandidateDeviation,
    CandidateRefusedError,
    CaseModel,
    Fact,
    ReviewDecision,
    RoleRef,
    TextSpan,
    add_candidates,
    load_case,
    propose_candidate,
    source_stamps,
)
from hugin.core.config import REPO_ROOT
from hugin.eval import read_key
from hugin.eval.score import score_deviations
from hugin.graph.mapping import CaseGraph, GraphMappingError, from_graph, to_graph
from hugin.retrieval.procedures import load_procedures
from tests.graph_cases import T1, T2, rich_case_model

pytestmark = pytest.mark.unit

CASES = REPO_ROOT / "testdata" / "cases"
PROCEDURES = REPO_ROOT / "testdata" / "procedures"
GATE = ByTool(
    component="candidates-v0", run_id="run-c1", model_id="test-model", prompt_version="pairs-v0"
)
CLAUSES = frozenset({"PR-OBS-4.2", "ST-PR-01.4.1"})
STATEMENT = "Do porównania przez człowieka: pomiar o 18:00 i punkt procedury o częstości pomiarów."
REVIEWER = RoleRef(role_id="role.pelnomocnik_ds_jakosci", role_basis="operator_supplied")


@pytest.fixture(scope="module")
def model() -> CaseModel:
    return rich_case_model()


def candidate(**changes: object) -> CandidateDeviation:
    fields: dict[str, object] = {
        "deviation_id": "c.01",
        "fact_ids": ("f01",),
        "observation_ids": ("o-temp-1400",),
        "clause_id": "ST-PR-01.4.1",
        "statement": STATEMENT,
        "produced_by": GATE,
    }
    return CandidateDeviation(**(fields | changes))


def refusal(model: CaseModel, *candidates: CandidateDeviation) -> CandidateRefusedError:
    with pytest.raises(CandidateRefusedError) as caught:
        add_candidates(model, candidates, clauses=CLAUSES)
    return caught.value


# --- What enters -------------------------------------------------------------------------------


def test_a_tool_candidate_enters_as_a_proposal(model):
    new = add_candidates(model, [candidate()], clauses=CLAUSES)
    assert new.deviations == (*model.deviations, candidate())
    added = new.deviations[-1]
    assert added.review_state == "proposal"
    assert (added.reviewed_by, added.reviewed_at, added.review_history) == (None, None, ())
    assert added.produced_by == GATE


def test_the_rest_of_the_case_model_is_kept_and_the_input_is_untouched(model):
    before = model.model_dump_json()
    new = add_candidates(model, [candidate()], clauses=CLAUSES)
    assert model.model_dump_json() == before
    for name in CaseModel.model_fields:
        if name != "deviations":
            assert getattr(new, name) == getattr(model, name)


def test_the_models_own_deviations_stay_as_reviewed_and_the_new_ones_follow_in_order(model):
    # The rich case's d01 and d02 carry human review acts: the gate checks only what it adds.
    assert {d.review_state for d in model.deviations} != {"proposal"}
    second = candidate(deviation_id="c.02", fact_ids=(), gap_ids=("g01",), clause_id="PR-OBS-4.2")
    new = add_candidates(model, iter([candidate(), second]), clauses=CLAUSES)
    own = [d.deviation_id for d in model.deviations]
    assert [d.deviation_id for d in new.deviations] == [*own, "c.01", "c.02"]
    assert new.deviations[:2] == model.deviations


def test_no_candidate_gives_the_same_case_model(model):
    assert add_candidates(model, [], clauses=CLAUSES) == model


# --- Never asserted (V12, invariant 11) --------------------------------------------------------


def decided() -> Iterator[tuple[str, dict[str, object]]]:
    yield "accepted", {"review_state": "accepted", "reviewed_by": REVIEWER, "reviewed_at": T1}
    yield "rejected", {"review_state": "rejected", "reviewed_by": REVIEWER, "reviewed_at": T1}
    # A reviewer whose role the tool assigned is refused by the schema itself on a tool
    # candidate (tests/test_case_model.py); a person's acts reach the gate and stop here.
    withdrawn = (ReviewDecision(state="accepted", reviewed_by=REVIEWER, reviewed_at=T1),)
    yield (
        "withdrawn",
        {
            "review_state": "proposal",
            "reviewed_by": REVIEWER,
            "reviewed_at": T2,
            "review_history": withdrawn,
        },
    )


@pytest.mark.parametrize(("label", "state"), list(decided()), ids=[n for n, _ in decided()])
def test_a_candidate_that_is_not_a_fresh_proposal_is_refused(model, label, state):
    made = candidate(**state)  # the schema takes each of them: a person acted
    assert made.review_state == state["review_state"]
    refused = refusal(model, made)
    assert (refused.deviation_id, refused.code) == ("c.01", "not_a_proposal")


def test_a_candidate_made_by_a_person_is_not_the_tools_to_add(model):
    refused = refusal(model, candidate(produced_by=ByHuman(person=REVIEWER)))
    assert refused.code == "not_by_the_tool"


def test_propose_candidate_makes_a_fresh_tool_proposal_and_nothing_else():
    made = propose_candidate(
        deviation_id="c.01",
        clause_id="ST-PR-01.4.1",
        statement=STATEMENT,
        produced_by=GATE,
        fact_ids=["f01"],
        observation_ids=["o-temp-1400"],
    )
    assert made == candidate()
    assert (made.review_state, made.reviewed_by, made.review_history) == ("proposal", None, ())
    with pytest.raises(TypeError):
        propose_candidate(  # type: ignore[call-arg]
            deviation_id="c.01",
            clause_id="ST-PR-01.4.1",
            statement=STATEMENT,
            produced_by=GATE,
            fact_ids=["f01"],
            review_state="accepted",
        )
    with pytest.raises(CandidateRefusedError) as caught:
        propose_candidate(
            deviation_id="c.01",
            clause_id="ST-PR-01.4.1",
            statement=STATEMENT,
            produced_by=ByHuman(person=REVIEWER),  # type: ignore[arg-type]
            fact_ids=["f01"],
        )
    assert caught.value.code == "not_by_the_tool"


# --- Never invents a clause (D148); evidence and ids resolve (V10) -----------------------------


@pytest.mark.parametrize("clause", ["ST-PR-01.9.9", "PR-OBS-4.3", "ST-PR-01.4"])
def test_a_clause_outside_the_corpus_is_refused(model, clause):
    assert refusal(model, candidate(clause_id=clause)).code == "unknown_clause"


@pytest.mark.parametrize(
    "evidence",
    [
        {"fact_ids": ("f99",)},
        {"fact_ids": ("f01", "f99")},
        {"observation_ids": ("o-missing",)},
        {"fact_ids": (), "observation_ids": (), "gap_ids": ("g99",)},
        # A gap's id is not a fact's: each kind of evidence is looked up in its own list.
        {"fact_ids": ("g01",)},
    ],
)
def test_evidence_the_case_model_does_not_hold_is_refused(model, evidence):
    assert refusal(model, candidate(**evidence)).code == "unknown_evidence"


@pytest.mark.parametrize(
    "span",
    [
        TextSpan(source_id="s99", char_start=0, char_end=1, quote="x"),
        TextSpan(source_id="s01", char_start=0, char_end=1, quote="x", content_sha256="0" * 64),
    ],
    ids=["unknown source", "another text of a known source"],
)
def test_a_citation_outside_the_case_models_sources_is_refused(model, span):
    assert refusal(model, candidate(citations=(span,))).code == "unknown_source"


def test_the_same_clause_on_the_same_evidence_is_refused_under_another_id(model):
    again = candidate(deviation_id="c.02", observation_ids=("o-temp-1400",), fact_ids=("f01",))
    assert refusal(model, candidate(), again).deviation_id == "c.02"
    assert refusal(model, candidate(), again).code == "repeated_pair"
    # The model's own d01, whatever its review state, counts: same clause, same evidence.
    (d01,) = [d for d in model.deviations if d.deviation_id == "d01"]
    copy = candidate(
        deviation_id="c.03",
        clause_id=d01.clause_id,
        fact_ids=tuple(reversed(d01.fact_ids)),
        observation_ids=d01.observation_ids,
        gap_ids=d01.gap_ids,
    )
    assert refusal(model, copy).code == "repeated_pair"
    # Other evidence on the same clause is another candidate.
    other = candidate(deviation_id="c.04", fact_ids=("f02",))
    assert len(add_candidates(model, [candidate(), other], clauses=CLAUSES).deviations) == 4


@pytest.mark.parametrize("clauses", ["ST-PR-01.4.1", ["ST-PR-01.4.1"], ("ST-PR-01.4.1",)])
def test_clauses_must_be_a_set_so_a_string_cannot_pass_as_one(model, clauses):
    with pytest.raises(TypeError, match="set of clause ids"):
        add_candidates(model, [candidate()], clauses=clauses)
    assert add_candidates(model, [candidate()], clauses=set(CLAUSES)).deviations[-1] == candidate()


def test_an_id_already_in_the_model_or_in_the_batch_is_refused(model):
    assert refusal(model, candidate(deviation_id="d01")).code == "repeated_id"
    refused = refusal(model, candidate(), candidate(fact_ids=("f02",)))
    assert (refused.deviation_id, refused.code) == ("c.01", "repeated_id")


def test_one_refused_candidate_adds_none(model):
    before = model.model_dump_json()
    good = candidate()
    refusal(model, good, candidate(deviation_id="c.02", clause_id="ST-PR-01.9.9"))
    assert model.model_dump_json() == before


def test_a_refusal_names_the_id_and_the_rule_and_no_text(model):
    refused = refusal(model, candidate(clause_id="ST-PR-01.9.9"))
    assert str(refused) == "candidate c.01: unknown_clause"
    assert STATEMENT not in repr(refused)
    copied = pickle.loads(pickle.dumps(refused))  # noqa: S301
    assert (copied.deviation_id, copied.code) == ("c.01", "unknown_clause")
    assert str(copied) == str(refused)


# --- Stored as a proposal ------------------------------------------------------------------------


def test_a_gate_made_candidate_maps_to_the_graph_and_back_as_a_proposal(model):
    new = add_candidates(model, [candidate()], clauses=CLAUSES)
    read = from_graph(to_graph(new))
    assert read == new
    assert read.model_dump_json() == new.model_dump_json()
    (back,) = [d for d in read.deviations if d.deviation_id == "c.01"]
    assert (back.review_state, back.reviewed_by, back.produced_by) == ("proposal", None, GATE)


def test_the_stores_reader_refuses_a_tool_candidate_the_tool_decided(model):
    """The rich case's d01 is the tool's, rejected by a person. Stored with the reviewer's role
    assigned by the tool instead, it does not read back: the reader rebuilds the case model
    through the schema, which refuses it."""
    graph = to_graph(model)
    act = "CandidateDeviation/d01/ReviewDecision/0"
    assert [n.props["reviewed_by_role_basis"] for n in graph.nodes if n.key == act] == [
        "operator_supplied"
    ]
    nodes = tuple(
        replace(n, props={**n.props, "reviewed_by_role_basis": "assigned_by_tool"})
        if n.key == act
        else n
        for n in graph.nodes
    )
    with pytest.raises(GraphMappingError, match="not a valid case model"):
        from_graph(CaseGraph(nodes=nodes, edges=graph.edges))


# --- Case 1: the plumbing from the gate to the score sheet -------------------------------------


def key_case_model() -> tuple[CaseModel, dict[str, object]]:
    """Case 1 as a case model made of its key's own facts (as ``tests/test_score_sheet.py``
    builds it), and the key as YAML (its deviations' evidence is not in ``read_key``)."""
    case = load_case(CASES / "case-01")
    key = read_key(CASES, "case-01")
    texts = {s.source_id: case.content_of(s.source_id) for s in case.sources}
    facts = tuple(
        Fact(
            fact_id=k.id,
            kind=k.kind,
            statement=k.statement_pl,
            attribute=k.attribute,
            diagnosis_role=k.diagnosis_role,
            citations=tuple(
                TextSpan(
                    source_id=c.source_id,
                    char_start=c.char_start,
                    char_end=c.char_end,
                    quote=texts[c.source_id][c.char_start : c.char_end],
                )
                for c in k.citations
            ),
            produced_by=ByTool(component="ingest-v1"),
        )
        for k in key.facts
        if k.citations
    )
    model = CaseModel(schema_version=1, case_id="case-01", sources=source_stamps(case), facts=facts)
    raw = yaml.safe_load((CASES / "case-01" / "key" / "key.yaml").read_text(encoding="utf-8"))
    return model, raw


def test_oracle_case_1_key_evidence_through_the_gate_is_counted_14_of_14_by_the_sheet():
    """An oracle of the plumbing, not a result about any model: perfect facts (the key's
    own) and perfect pairs (one candidate per planted deviation, on its clause, resting on its
    evidence facts only). Every one passes the gate on the real corpus, and the sheet's place
    rule counts all 14 found and none invented: facts alone are enough evidence for a hit."""
    model, raw = key_case_model()
    clauses = {c.id for p in load_procedures(PROCEDURES) for c in p.clauses}
    proposed = [
        propose_candidate(
            deviation_id=f"c.{d['id']}",
            fact_ids=d["evidence"]["facts"],
            clause_id=d["clause_id"],
            statement="Do porównania przez człowieka.",
            produced_by=GATE,
        )
        for d in raw["deviations"]
    ]
    new = add_candidates(model, proposed, clauses=clauses)
    result = score_deviations(read_key(CASES, "case-01"), new)
    assert len(result.key_deviations) == 14
    assert [r.key_id for r in result.key_deviations if not r.found] == []
    assert {c.outcome for c in result.candidates} == {"hit"}
    assert {d.review_state for d in new.deviations} == {"proposal"}


def test_case_1_a_candidate_on_a_clause_the_corpus_lacks_never_reaches_the_sheet():
    model, _ = key_case_model()
    clauses = {c.id for p in load_procedures(PROCEDURES) for c in p.clauses}
    # One of the four clauses PC-001 to PC-004 propose: accepted, not applied (D173).
    invented = candidate(fact_ids=("f.016",), observation_ids=(), clause_id="ST-PR-01.4.6")
    with pytest.raises(CandidateRefusedError) as caught:
        add_candidates(model, [invented], clauses=clauses)
    assert caught.value.code == "unknown_clause"
