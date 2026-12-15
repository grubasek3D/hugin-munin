"""Package 1.7, step A4: the rerun rule's pure half (``hugin.deviations.rerun``): which stored
candidates a rerun may replace, and how the new ones meet the kept ones (design note
``tech/candidates-v1.md`` §7, D208 answer 10). The store's half is in
``tests/test_graph_store_append.py``, the command's in ``tests/test_candidates_command.py``."""

from datetime import UTC, datetime

import pytest

from hugin.case import ByHuman, ByTool, CaseModel, propose_candidate
from hugin.case.model import CandidateDeviation
from hugin.case.values import ReviewDecision
from hugin.deviations.rerun import earlier_candidates, is_ours, sift
from tests.graph_cases import REVIEWER, rich_case_model

pytestmark = pytest.mark.unit

T = datetime(2026, 12, 13, 9, 0, tzinfo=UTC)


def ours(deviation_id: str, clause: str = "ST-PR-79.1.1", facts: tuple[str, ...] = ("f02",)):
    return propose_candidate(
        deviation_id=deviation_id,
        clause_id=clause,
        statement="Szablon.",
        produced_by=ByTool(component="candidates-v1", run_id="run-1"),
        fact_ids=facts,
    )


def acted(candidate: CandidateDeviation, state: str, *, history: bool = False):
    fields = candidate.model_dump() | {
        "review_state": state,
        "reviewed_by": REVIEWER.model_dump(),
        "reviewed_at": T,
    }
    if history:
        act = ReviewDecision(state="rejected", reviewed_by=REVIEWER, reviewed_at=T)
        fields["review_history"] = [act.model_dump()]
    return CandidateDeviation.model_validate(fields)


def model_with(*deviations: CandidateDeviation) -> CaseModel:
    return rich_case_model().model_copy(update={"deviations": deviations})


def test_earlier_candidates_split_by_producer_and_review_record():
    fresh = ours("d.fresh")
    rejected = acted(ours("d.rejected", facts=("f01",)), "rejected")
    withdrawn = acted(ours("d.withdrawn", facts=("f03",)), "proposal", history=True)
    other_tool = ours("d.other", facts=("f04",)).model_copy(
        update={"produced_by": ByTool(component="other-v1")}
    )
    persons = rich_case_model().deviations[0]  # d02, a person's
    assert isinstance(persons.produced_by, ByHuman)
    earlier = earlier_candidates(model_with(fresh, rejected, withdrawn, other_tool, persons))
    assert earlier.seen == ("d.fresh", "d.rejected", "d.withdrawn", "d.other", "d02")
    assert earlier.ours == ("d.fresh", "d.rejected", "d.withdrawn")
    assert earlier.replaceable == ("d.fresh",)
    assert earlier.reviewed == ("d.rejected", "d.withdrawn")
    assert [k.deviation_id for k in earlier.kept] == ["d.rejected", "d.withdrawn", "d.other", "d02"]
    assert [is_ours(d) for d in (fresh, other_tool, persons)] == [True, False, False]


def test_a_case_with_no_candidates_has_nothing_earlier():
    earlier = earlier_candidates(model_with())
    assert (earlier.seen, earlier.ours, earlier.replaceable, earlier.kept) == ((), (), (), ())


def test_sift_drops_held_pairs_and_ids_and_keeps_the_order_of_the_rest():
    rejected = acted(ours("d.a"), "rejected")
    accepted = acted(ours("d.b", "ST-PR-79.1.2"), "accepted")
    held_id = acted(ours("d.c", "ST-PR-79.1.3", ("f01",)), "accepted")
    others = ours("d.o", "ST-PR-79.1.4").model_copy(
        update={"produced_by": ByTool(component="x-v1")}
    )
    new = [
        ours("d.new1", "ST-PR-79.1.5"),
        ours("d.a2"),  # d.a's pair under another id: the pair a person rejected
        ours("d.b", "ST-PR-79.1.2"),  # d.b's pair and id: accepted, held
        ours("d.c", "ST-PR-79.1.3", ("f02",)),  # d.c's id on other evidence
        ours("d.o2", "ST-PR-79.1.4"),  # another producer's fresh pair
        ours("d.new2", "ST-PR-79.1.6"),
    ]
    sifted = sift(new, [rejected, accepted, held_id, others])
    assert [c.deviation_id for c in sifted.stored] == ["d.new1", "d.new2"]
    assert sifted.dropped == {
        "d.a2": "rejected_pair",
        "d.b": "held_pair",
        "d.c": "held_id",
        "d.o2": "held_pair",
    }


def test_sift_with_nothing_kept_keeps_everything():
    new = [ours("d.1"), ours("d.2", "ST-PR-79.1.2")]
    sifted = sift(new, [])
    assert sifted.stored == tuple(new)
    assert sifted.dropped == {}


def test_a_pair_wins_over_an_id_when_both_are_held():
    rejected = acted(ours("d.a"), "rejected")
    accepted = acted(ours("d.b", "ST-PR-79.1.2"), "accepted")
    # d.b's id on d.a's pair: the rejection of the pair is what is counted.
    sifted = sift([ours("d.b")], [rejected, accepted])
    assert sifted.dropped == {"d.b": "rejected_pair"}
