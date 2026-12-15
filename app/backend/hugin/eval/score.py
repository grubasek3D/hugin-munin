"""Score sheet v1, the pure part (plan 1.8; design note ``tech/00-poc-start.md`` §6,
``tech/eval-pipeline-v1.md`` §4.2): what a case model ingest stored found of its answer key.

**Facts.** The direction of 2026-10-27 (the key's header; decision log ``decisions.md``): a key fact
is matched by kind and by the overlap of the cited span, not by words.

- A key fact and an extracted fact **share a place** when a citation of one and a citation of
  the other lie in the same source and overlap by at least half of the shorter of the two
  spans: the retrieval sheet's hit rule (decided 2026-10-27, ``hugin.retrieval.metrics``). A
  quote inside the other counts; two spans that only touch do not.
- They **match** when they share a place and have the same kind; for a ``patient_attribute``
  also the same attribute (age, sex), for a ``diagnosis`` the same role.
- A key fact is **found** when at least one extracted fact matches it: facts from several
  documents about one event stay apart, and any of them counts (decision 2026-10-27,
  question 2). One extracted fact may find several key facts.
- A key fact marked ``scoring: acceptable_extra`` is **neutral**: it is outside the total, and
  an extracted fact that matches only such facts is neither matched nor unmatched.
- An extracted fact that matches no key fact is **unmatched**, listed by id for review. It is
  not called invented: it may be a true fact the key does not list (D154, point 17).
- **Values.** The numbers of a matched fact's statement (dates, clock times, numbers with
  their units, as ``hugin.ingest.values`` reads them: strict on value, lenient on form) must
  stand in the key's statement of a fact it matches or in the source text the key cites for
  it. A key fact is **found with agreeing values** only through an extracted fact whose
  numbers all stand there (or that states none). Ingest's own value check holds a statement
  to the text the fact cites; this one holds it to the key.

**Deviations** (package 1.7; ingest-v1 proposes none). A candidate's evidence is its own
citations, the citations of its facts and gaps and the cells of its observations.

- A candidate **hits** a planted deviation when its clause is the deviation's ``clause_id`` and
  its evidence shares a place with the deviation's citations; **lenient** when the clause is
  one of ``also_acceptable`` instead.
- A candidate that hits none is **neutral** when its clause is one of ``acceptable_extra`` or a
  defect's ``clause_ref``, less every clause some deviation lists in ``also_acceptable``
  (D155, P53 (b): there ``also_acceptable`` decides); otherwise it is **invented** (plan 1.8;
  P54 (a): a flagged trap of the case without deviations counts as invented).

Results carry ids, kinds, codes and counts. Statements and source text are read to compare
numbers and are never kept in a result.
"""

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from hugin.case import CaseModel, Fact, TextSpan
from hugin.eval.key import CaseKey, KeyCitation, KeyFact
from hugin.ingest.values import Evidence, check_values
from hugin.retrieval.metrics import Span, is_hit

logger = logging.getLogger(__name__)

NEUTRAL_MARK: Final = "acceptable_extra"

# matched: matches an expected key fact; neutral: matches only neutral ones.
type FactOutcome = Literal["matched", "neutral", "unmatched"]
# none: the statement holds no number. Only a fact that matches a key fact is compared.
# unchecked: the value reader raised on the statement; the fact does not count as agreeing.
type ValueOutcome = Literal["agree", "differ", "none", "unchecked"]
type CandidateOutcome = Literal["hit", "lenient", "neutral", "invented"]


# --- Facts ------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KeyFactResult:
    """One key fact: the extracted facts that match it, those of them whose numbers agree,
    those that share its place with another kind, and the sources where a match shares it."""

    key_id: str
    kind: str
    neutral: bool
    sources: tuple[str, ...]
    matched_by: tuple[str, ...] = ()
    agreeing: tuple[str, ...] = ()
    other_kind: tuple[str, ...] = ()
    found_in: tuple[str, ...] = ()

    @property
    def found(self) -> bool:
        return bool(self.matched_by)

    @property
    def found_with_values(self) -> bool:
        return bool(self.agreeing)

    @property
    def same_place(self) -> bool:
        """Found on place alone, whatever the kind."""
        return bool(self.matched_by or self.other_kind)


@dataclass(frozen=True, slots=True)
class FactResult:
    """One extracted fact: what it matches (key fact ids, expected and neutral), what it
    shares a place with under another kind, and its value check (``None`` when unmatched)."""

    fact_id: str
    kind: str
    sources: tuple[str, ...]
    outcome: FactOutcome
    matches: tuple[str, ...]
    other_kind: tuple[str, ...]
    values: ValueOutcome | None
    numbers: int
    numbers_missing: int


@dataclass(frozen=True, slots=True)
class FactScore:
    key_facts: tuple[KeyFactResult, ...]
    facts: tuple[FactResult, ...]

    @property
    def expected(self) -> tuple[KeyFactResult, ...]:
        return tuple(result for result in self.key_facts if not result.neutral)


def places(citations: Iterable[TextSpan | KeyCitation]) -> tuple[Span, ...]:
    return tuple(Span(c.source_id, c.char_start, c.char_end) for c in citations)


def shared_sources(a: Sequence[Span], b: Sequence[Span]) -> tuple[str, ...]:
    """The sources in which a span of ``a`` and a span of ``b`` share a place, in ``a``'s
    order; empty when they share none."""
    return tuple(dict.fromkeys(x.doc for x in a for y in b if is_hit(x, y)))


def key_kind(fact: KeyFact) -> tuple[str, str | None]:
    return fact.kind, fact.attribute or fact.diagnosis_role


def fact_kind(fact: Fact) -> tuple[str, str | None]:
    return fact.kind, fact.attribute or fact.diagnosis_role


def key_evidence(fact: KeyFact, texts: Mapping[str, str]) -> tuple[Evidence, ...]:
    """What a matched fact's numbers are held to: the key's statement and the text at each of
    its citations. ``KeyError`` for a source missing from ``texts`` (the caller checks)."""
    cited = (texts[c.source_id][c.char_start : c.char_end] for c in fact.citations)
    return (Evidence(fact.statement_pl), *(Evidence(text) for text in cited))


def score_facts(
    key_facts: Sequence[KeyFact], facts: Sequence[Fact], texts: Mapping[str, str]
) -> FactScore:
    """Every key fact against every extracted fact (module docstring). ``texts`` maps each
    source id to the text the offsets count on."""
    key_places = {k.id: places(k.citations) for k in key_facts}
    neutral = {k.id for k in key_facts if k.scoring == NEUTRAL_MARK}
    matched_by: dict[str, list[str]] = {k.id: [] for k in key_facts}
    agreeing: dict[str, list[str]] = {k.id: [] for k in key_facts}
    other_kind: dict[str, list[str]] = {k.id: [] for k in key_facts}
    found_in: dict[str, dict[str, None]] = {k.id: {} for k in key_facts}
    results = []
    for fact in facts:
        own = places(fact.citations)
        matches: list[KeyFact] = []
        others: list[str] = []
        for key_fact in key_facts:
            shared = shared_sources(own, key_places[key_fact.id])
            if not shared:
                continue
            if key_kind(key_fact) == fact_kind(fact):
                matches.append(key_fact)
                matched_by[key_fact.id].append(fact.fact_id)
                found_in[key_fact.id].update(dict.fromkeys(shared))
            else:
                others.append(key_fact.id)
                other_kind[key_fact.id].append(fact.fact_id)
        values: ValueOutcome | None = None
        numbers = missing = 0
        if matches:
            evidence = [piece for k in matches for piece in key_evidence(k, texts)]
            try:
                checked = check_values(fact.statement, evidence)
            except Exception as exc:  # degrade one fact, not the sheet (as ingest does)
                # Ids and the class only: the message may quote the statement or the source.
                logger.error(  # noqa: TRY400 (no traceback: it may quote case text)
                    "value check raised %s on fact %s; counted as values unchecked",
                    type(exc).__name__,
                    fact.fact_id,
                )
                values = "unchecked"
            else:
                numbers, missing = checked.values, len(checked.missing)
                values = "none" if not numbers else "differ" if missing else "agree"
            if values in ("agree", "none"):
                for key_fact in matches:
                    agreeing[key_fact.id].append(fact.fact_id)
        ids = tuple(k.id for k in matches)
        outcome: FactOutcome = (
            "unmatched" if not ids else "neutral" if all(i in neutral for i in ids) else "matched"
        )
        results.append(
            FactResult(
                fact_id=fact.fact_id,
                kind=fact.kind,
                sources=tuple(dict.fromkeys(span.doc for span in own)),
                outcome=outcome,
                matches=ids,
                other_kind=tuple(others),
                values=values,
                numbers=numbers,
                numbers_missing=missing,
            )
        )
    return FactScore(
        key_facts=tuple(
            KeyFactResult(
                key_id=k.id,
                kind=k.kind,
                neutral=k.id in neutral,
                sources=tuple(dict.fromkeys(span.doc for span in key_places[k.id])),
                matched_by=tuple(matched_by[k.id]),
                agreeing=tuple(agreeing[k.id]),
                other_kind=tuple(other_kind[k.id]),
                found_in=tuple(found_in[k.id]),
            )
            for k in key_facts
        ),
        facts=tuple(results),
    )


# --- Deviations ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KeyDeviationResult:
    """One planted deviation: the candidates that hit it (its clause), and those that hit it
    on the lenient gold (its clause or one of ``also_acceptable``; the hits included)."""

    key_id: str
    clause_id: str
    category: str
    hit_by: tuple[str, ...] = ()
    lenient_by: tuple[str, ...] = ()

    @property
    def found(self) -> bool:
        return bool(self.hit_by)

    @property
    def found_lenient(self) -> bool:
        return bool(self.lenient_by)


@dataclass(frozen=True, slots=True)
class CandidateResult:
    deviation_id: str
    clause_id: str
    outcome: CandidateOutcome
    deviations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DeviationScore:
    key_deviations: tuple[KeyDeviationResult, ...]
    candidates: tuple[CandidateResult, ...]
    neutral_clauses: frozenset[str]


def neutral_clauses(key: CaseKey) -> frozenset[str]:
    """The clauses a candidate may name without a hit and without inventing (module
    docstring): ``acceptable_extra`` and the defects' ``clause_ref``, less ``also_acceptable``."""
    lenient = {clause for deviation in key.deviations for clause in deviation.also_acceptable}
    extra = {item.clause_id for item in key.acceptable_extra}
    extra |= {d.clause_ref for d in key.defects if d.clause_ref is not None}
    return frozenset(extra - lenient)


def candidate_places(model: CaseModel) -> dict[str, tuple[Span, ...]]:
    """Each candidate's evidence as spans: its own citations, its facts' and gaps' citations,
    its observations' cells. V10 holds every id it names, so each lookup succeeds."""
    facts = {fact.fact_id: fact.citations for fact in model.facts}
    gaps = {gap.gap_id: gap.citations for gap in model.gaps}
    cells = {o.observation_id: (o.cell,) for o in model.observations}
    found = {}
    for candidate in model.deviations:
        spans = list(candidate.citations)
        spans += [span for i in candidate.fact_ids for span in facts[i]]
        spans += [span for i in candidate.gap_ids for span in gaps[i]]
        spans += [span for i in candidate.observation_ids for span in cells[i]]
        found[candidate.deviation_id] = places(spans)
    return found


def score_deviations(key: CaseKey, model: CaseModel) -> DeviationScore:
    """Every planted deviation against every candidate of the case model (module docstring)."""
    evidence = candidate_places(model)
    neutral = neutral_clauses(key)
    hit: dict[str, list[str]] = {}
    lenient: dict[str, list[str]] = {}
    results = []
    for deviation in key.deviations:
        gold = places(deviation.citations)
        clauses = {deviation.clause_id, *deviation.also_acceptable}
        for candidate in model.deviations:
            if candidate.clause_id not in clauses:
                continue
            if not shared_sources(evidence[candidate.deviation_id], gold):
                continue
            lenient.setdefault(deviation.id, []).append(candidate.deviation_id)
            if candidate.clause_id == deviation.clause_id:
                hit.setdefault(deviation.id, []).append(candidate.deviation_id)
        results.append(
            KeyDeviationResult(
                key_id=deviation.id,
                clause_id=deviation.clause_id,
                category=deviation.category,
                hit_by=tuple(hit.get(deviation.id, ())),
                lenient_by=tuple(lenient.get(deviation.id, ())),
            )
        )
    candidates = []
    for candidate in model.deviations:
        cid = candidate.deviation_id
        strict = tuple(d for d, ids in hit.items() if cid in ids)
        loose = tuple(d for d, ids in lenient.items() if cid in ids)
        outcome: CandidateOutcome = (
            "hit"
            if strict
            else "lenient"
            if loose
            else "neutral"
            if candidate.clause_id in neutral
            else "invented"
        )
        candidates.append(CandidateResult(cid, candidate.clause_id, outcome, loose))
    return DeviationScore(tuple(results), tuple(candidates), neutral)
