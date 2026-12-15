"""Candidate deviations are made and enter a case model here, and only as proposals (plan §1.7).

A ``CandidateDeviation`` is proposed, never asserted: only a person moves it to accepted or
rejected (V12, invariant 11). The schema refuses a reviewer whose role the tool assigned, on a
candidate as on every reviewed item (``Derived``, D203); this module is the tool's one path, and
``tests/test_candidates_through_the_gate.py`` fails when code under ``hugin/`` builds a
candidate, or gives a case model candidates, anywhere else (the store's reader excepted).

- ``propose_candidate`` builds a tool candidate from the tool's own fields only: it has no
  parameter for a review state, a reviewer or a review history, so what it makes is a fresh
  proposal.
- ``add_candidates`` puts candidates into a case model. It takes only fresh tool proposals
  (state ``proposal``, no reviewer, no review time, no history, ``produced_by`` the tool), on a
  clause of the procedure corpus in use (the assistant never invents a clause, D148), resting
  on facts, observations and gaps the case model holds, citing only its sources, under a new
  id, and not a repeat of a candidate already there (the same clause on the same evidence).
- ``withdraw_proposals`` takes fresh proposals of one tool component out of a case model
  again, by id, and refuses any candidate that carries a review act (``not_a_proposal``), that
  another tool component or a person produced (``other_producer``), or that the model does
  not hold (``not_held``): a rerun replaces its own component's unreviewed candidates and never
  a reviewed one or another producer's (design note ``tech/candidates-v1.md`` §7, D208 answer
  10).
- ``without_candidates`` is the case model the checks read on a rerun: every candidate left
  out, so the new ones are proposed from the facts alone and met with the kept ones afterwards.
  It is never stored: ``CaseStore.append_candidates`` reads the stored case itself, withdraws
  only what the caller names, and passes the new candidates through ``add_candidates``.

It decides nothing that is open: how candidates are found (the pairing method, its prompt and
its answer schema) and who words the statement are the user's decisions. It writes nothing:
the store's ``append_candidates`` (package 1.7, step A4) is how a stored case receives them.

A refusal names the candidate's id and a code, never a statement or a quote: the message can
reach an application log (``.ai/rules/error-handling.md``).
"""

from collections.abc import Iterable, Sequence
from collections.abc import Set as AbstractSet
from typing import Literal

from hugin.case.model import CandidateDeviation, CaseModel
from hugin.case.values import ByTool, TextSpan

type Refusal = Literal[
    "not_by_the_tool",
    "not_a_proposal",
    "unknown_clause",
    "unknown_evidence",
    "unknown_source",
    "repeated_id",
    "repeated_pair",
    "not_held",
    "other_producer",
]


class CandidateRefusedError(ValueError):
    """A candidate the tool may not make or add. ``deviation_id`` is an id (``ID_PATTERN``),
    so the message holds no case text; ``code`` says which rule refused it."""

    def __init__(self, deviation_id: str, code: Refusal) -> None:
        super().__init__(deviation_id, code)
        self.deviation_id = deviation_id
        self.code: Refusal = code

    def __str__(self) -> str:
        return f"candidate {self.deviation_id}: {self.code}"


def propose_candidate(
    *,
    deviation_id: str,
    clause_id: str,
    statement: str,
    produced_by: ByTool,
    fact_ids: Sequence[str] = (),
    observation_ids: Sequence[str] = (),
    gap_ids: Sequence[str] = (),
    citations: Sequence[TextSpan] = (),
) -> CandidateDeviation:
    """A fresh tool proposal. The schema checks the fields (``ValidationError``, input
    hidden); ``add_candidates`` checks them against a case model and the corpus."""
    if not isinstance(produced_by, ByTool):
        raise CandidateRefusedError(deviation_id, "not_by_the_tool")
    return CandidateDeviation(
        deviation_id=deviation_id,
        clause_id=clause_id,
        statement=statement,
        produced_by=produced_by,
        fact_ids=tuple(fact_ids),
        observation_ids=tuple(observation_ids),
        gap_ids=tuple(gap_ids),
        citations=tuple(citations),
    )


def is_fresh_proposal(candidate: CandidateDeviation) -> bool:
    """A proposal no one has acted on: state ``proposal``, no reviewer, no review time, no
    history. Who produced it is not part of this test."""
    return (
        candidate.review_state == "proposal"
        and candidate.reviewed_by is None
        and candidate.reviewed_at is None
        and not candidate.review_history
    )


type Pair = tuple[str, frozenset[str], frozenset[str], frozenset[str]]


def candidate_pair(candidate: CandidateDeviation) -> Pair:
    """What a candidate proposes: its clause and its evidence, in any order. Two candidates
    with one pair are one proposal (``repeated_pair``)."""
    return (
        candidate.clause_id,
        frozenset(candidate.fact_ids),
        frozenset(candidate.observation_ids),
        frozenset(candidate.gap_ids),
    )


def add_candidates(
    model: CaseModel,
    candidates: Iterable[CandidateDeviation],
    *,
    clauses: AbstractSet[str],
) -> CaseModel:
    """``model`` with ``candidates`` after its own deviations, each one checked as the module
    docstring says. ``clauses`` are the clause ids of the procedure corpus the candidates were
    made against, as a set (a string would be a set of characters). All or nothing: the first
    refused candidate raises ``CandidateRefusedError`` and ``model`` stays as it was (frozen).
    The model's own deviations, reviewed or not, are kept as they are."""
    if not isinstance(clauses, AbstractSet):
        raise TypeError("clauses must be a set of clause ids")
    facts = {fact.fact_id for fact in model.facts}
    observations = {o.observation_id for o in model.observations}
    gaps = {gap.gap_id for gap in model.gaps}
    hashes = {source.source_id: source.content_sha256 for source in model.sources}
    taken = {d.deviation_id for d in model.deviations}
    pairs = {candidate_pair(d) for d in model.deviations}
    added: list[CandidateDeviation] = []
    for candidate in candidates:
        cid = candidate.deviation_id
        if not isinstance(candidate.produced_by, ByTool):
            raise CandidateRefusedError(cid, "not_by_the_tool")
        if not is_fresh_proposal(candidate):
            raise CandidateRefusedError(cid, "not_a_proposal")
        if candidate.clause_id not in clauses:
            raise CandidateRefusedError(cid, "unknown_clause")
        if not (
            set(candidate.fact_ids) <= facts
            and set(candidate.observation_ids) <= observations
            and set(candidate.gap_ids) <= gaps
        ):
            raise CandidateRefusedError(cid, "unknown_evidence")
        if any(
            span.source_id not in hashes
            or span.content_sha256 not in (None, hashes[span.source_id])
            for span in candidate.citations
        ):
            raise CandidateRefusedError(cid, "unknown_source")
        if cid in taken:
            raise CandidateRefusedError(cid, "repeated_id")
        if candidate_pair(candidate) in pairs:
            raise CandidateRefusedError(cid, "repeated_pair")
        taken.add(cid)
        pairs.add(candidate_pair(candidate))
        added.append(candidate)
    fields = {name: getattr(model, name) for name in CaseModel.model_fields}
    return CaseModel(**fields | {"deviations": (*model.deviations, *added)})


def withdraw_proposals(
    model: CaseModel, deviation_ids: Iterable[str], *, component: str
) -> CaseModel:
    """``model`` without the candidates ``deviation_ids`` names, the others kept in their
    order. Each named candidate must be held by ``model`` (else ``not_held``), produced by the
    tool component that asks, ``component`` (else ``other_producer``: another tool's or a
    person's candidate), and a fresh proposal (else ``not_a_proposal``): a candidate with a
    review act, or another producer's, is never taken out. All or nothing, as
    ``add_candidates``."""
    named = list(dict.fromkeys(deviation_ids))
    held = {d.deviation_id: d for d in model.deviations}
    for deviation_id in named:
        candidate = held.get(deviation_id)
        if candidate is None:
            raise CandidateRefusedError(deviation_id, "not_held")
        produced = candidate.produced_by
        if not isinstance(produced, ByTool) or produced.component != component:
            raise CandidateRefusedError(deviation_id, "other_producer")
        if not is_fresh_proposal(candidate):
            raise CandidateRefusedError(deviation_id, "not_a_proposal")
    gone = set(named)
    kept = tuple(d for d in model.deviations if d.deviation_id not in gone)
    fields = {name: getattr(model, name) for name in CaseModel.model_fields}
    return CaseModel(**fields | {"deviations": kept})


def without_candidates(model: CaseModel) -> CaseModel:
    """``model`` with no candidate at all: what the checks read on a rerun (module docstring).
    Never a model to store: the store's append reads the stored case itself."""
    fields = {name: getattr(model, name) for name in CaseModel.model_fields}
    return CaseModel(**fields | {"deviations": ()})
