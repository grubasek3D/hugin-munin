"""The rerun rule of the candidates command (design note ``tech/candidates-v1.md`` §7, D208
answer 10; package 1.7, step A4).

A stored case may already hold candidates. They fall in two groups:

- **replaceable**: fresh proposals of this tool (``ByTool`` of ``candidates-v1``, state
  ``proposal``, no reviewer, no history). A rerun with ``--replace`` takes them out and puts
  the new run's candidates in, in one transaction (``CaseStore.append_candidates``).
- **kept**: everything else: a candidate of this tool that carries any review act (accepted,
  rejected, or a decision withdrawn), and any candidate of another producer. A kept candidate
  is never replaced or deleted.

A case that holds any candidate of this tool is a rerun: without ``--replace`` it is refused
(``proposals_exist``), so a rerun is always asked for. With it, the new candidates are met
with the kept ones before they reach the gate (``sift``): one whose pair (clause and evidence)
a kept candidate holds is not proposed again, and is dropped and counted by why:
``rejected_pair`` when a person rejected that pair (its current state), ``held_pair``
otherwise; one whose id a kept candidate holds, on other evidence, is dropped as ``held_id``
(the reviewed candidate keeps its id and its review; the new evidence is in the run record).

Pure functions over case models; nothing here reads, writes or logs.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from hugin.case.candidates import candidate_pair, is_fresh_proposal
from hugin.case.model import CandidateDeviation, CaseModel
from hugin.case.values import ByTool
from hugin.deviations.propose import COMPONENT

type DropReason = Literal["rejected_pair", "held_pair", "held_id"]
DROP_REASONS: tuple[DropReason, ...] = ("rejected_pair", "held_pair", "held_id")


@dataclass(frozen=True, slots=True)
class Earlier:
    """The candidates a stored case holds, by the rerun rule. ``seen``: every candidate id,
    the store's check that nothing changed before the write."""

    seen: tuple[str, ...]
    ours: tuple[str, ...]
    replaceable: tuple[str, ...]
    kept: tuple[CandidateDeviation, ...]

    @property
    def reviewed(self) -> tuple[str, ...]:
        """This tool's candidates that carry a review act: kept, never replaced."""
        replaceable = set(self.replaceable)
        return tuple(i for i in self.ours if i not in replaceable)


def is_ours(candidate: CandidateDeviation) -> bool:
    """A candidate this tool (``candidates-v1``) produced, whatever its review state."""
    produced = candidate.produced_by
    return isinstance(produced, ByTool) and produced.component == COMPONENT


def earlier_candidates(model: CaseModel) -> Earlier:
    """Split the stored candidates of ``model`` (module docstring)."""
    ours = [d for d in model.deviations if is_ours(d)]
    replaceable = [d for d in ours if is_fresh_proposal(d)]
    gone = {d.deviation_id for d in replaceable}
    return Earlier(
        seen=tuple(d.deviation_id for d in model.deviations),
        ours=tuple(d.deviation_id for d in ours),
        replaceable=tuple(d.deviation_id for d in replaceable),
        kept=tuple(d for d in model.deviations if d.deviation_id not in gone),
    )


@dataclass(frozen=True, slots=True)
class Sifted:
    """The new candidates that go to the store, in the run's order, and why each other one
    was dropped, by id."""

    stored: tuple[CandidateDeviation, ...]
    dropped: dict[str, DropReason]


def sift(candidates: Sequence[CandidateDeviation], kept: Sequence[CandidateDeviation]) -> Sifted:
    """Meet the run's candidates with the kept ones (module docstring). A pair a kept
    candidate holds wins over an id it holds: the pair says what was proposed."""
    by_pair = {candidate_pair(k): k for k in kept}
    kept_ids = {k.deviation_id for k in kept}
    stored: list[CandidateDeviation] = []
    dropped: dict[str, DropReason] = {}
    for candidate in candidates:
        holder = by_pair.get(candidate_pair(candidate))
        if holder is not None:
            dropped[candidate.deviation_id] = (
                "rejected_pair" if holder.review_state == "rejected" else "held_pair"
            )
        elif candidate.deviation_id in kept_ids:
            dropped[candidate.deviation_id] = "held_id"
        else:
            stored.append(candidate)
    return Sifted(stored=tuple(stored), dropped=dropped)
