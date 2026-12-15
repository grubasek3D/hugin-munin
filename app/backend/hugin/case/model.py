"""The case model: what the tool extracts from the sources (D-E-schema.md §5, package 1.3).

Method-independent: sources, chronology, facts with citations, persons, stay segments, grid
observations, the "to clarify" list (gaps) and candidate deviations. Every item except a grid
observation carries the provenance block (``Derived``): it starts as a proposal and only a
person accepts it (V12); no review act names a reviewer whose role the tool assigned (D203).
There is no confidence field (D7) and no verdict field: avoidability, root cause and blame are
human decisions, never the tool's.

Quotes keep the source's words, canary markers included: the graph store is designated
sensitive storage, like the call log (user decision 2026-10-26). The tool's own words
(statements, questions, labels) never carry a placeholder, a marker or a PESEL-like number
(V13).

``CaseModel`` holds one case and checks that every reference resolves (V10 on the model
side). The graph store (package 1.3a) stores these objects as nodes; pydantic stays the
boundary on both sides of it.
"""

from typing import Annotated, ClassVar, Literal, Self

from pydantic import AfterValidator, Field, model_validator

from hugin.case.manifest import CaseInput
from hugin.case.values import (
    ID_PATTERN,
    CaseBase,
    CitedTimeStamp,
    Derived,
    Id,
    LongWords,
    PersonKey,
    ProducedBy,
    RoleRef,
    Sha256,
    TextSpan,
    ToolText,
    Words,
    check_order,
    iter_models,
)
from hugin.case.vocabularies import (
    doc_type_ids,
    gap_type_ids,
    grid_parameter_ids,
    question_ref_ids,
)

# --- Fact (§5.1) ---------------------------------------------------------------------------

# 22 kinds: the 19 of D10 and three the user added on 2026-10-26 (patient_attribute,
# diagnosis, complication). Kinds the model confuses are merged after package 1.4 measures.
type FactKind = Literal[
    "triage",
    "admission",
    "observation",
    "result",
    "order",
    "administration",
    "procedure",
    "anaesthesia",
    "consultation",
    "transfer",
    "handover",
    "deterioration_sign",
    "escalation_call",
    "resuscitation",
    "limitation_of_treatment",
    "death",
    "communication_with_family",
    "documentation_act",
    "patient_attribute",
    "diagnosis",
    "complication",
    "other",
]
# "ordered" and "done" must not merge: the order sheet holds conditional orders and orders
# written as intentions.
type FactStatus = Literal["done", "not_done", "ordered", "planned", "conditional", "unknown"]
# A patient attribute is the age or the sex (Brief 1 Q6, Q7), never data that identifies the
# patient, such as a birth date.
type PatientAttribute = Literal["age", "sex"]
# Which diagnosis: the three causes of death on the death certificate (karta zgonu: Q12-Q14),
# the clinical causal diagnosis before any autopsy (Q17), and the anatomopathological
# diagnosis of the autopsy report (Q21), which Q23 compares with the clinical one. The names
# are the documents' own: § 22 ust. 2-3 of the medical-records regulation (Dz.U. 2024 poz. 798)
# pairs rozpoznanie kliniczne with rozpoznanie anatomopatologiczne.
type DiagnosisRole = Literal[
    "przyczyna_bezposrednia",
    "przyczyna_wtorna",
    "przyczyna_wyjsciowa",
    "rozpoznanie_kliniczne",
    "rozpoznanie_anatomopatologiczne",
]


class FactLink(CaseBase):
    """A link to another fact: an order and its execution, two documents that disagree about
    one event (``contradicts``), a correction."""

    fact_id: Id
    relation: Literal[
        "carries_out", "ordered_by", "contradicts", "same_event_as", "corrects", "follows"
    ]


class Fact(Derived):
    """A claim read from the sources: the tool's short Polish paraphrase in ``statement``,
    the evidence in ``citations``. A fact without a quote is rejected (V11).

    ``attribute`` belongs to a ``patient_attribute`` fact and ``diagnosis_role`` to a
    ``diagnosis`` fact; each is required there and refused on any other kind. An ICD-10 code
    written in the document stays in the quote and the statement, not in a field (§8).
    """

    id_field: ClassVar[str] = "fact_id"

    fact_id: Id
    kind: FactKind
    statement: ToolText = Field(repr=False)
    status: FactStatus | None = None
    attribute: PatientAttribute | None = None
    diagnosis_role: DiagnosisRole | None = None
    performer: RoleRef | None = None
    links: tuple[FactLink, ...] = ()
    citations: tuple[TextSpan, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _fact_rules(self) -> Self:
        if (self.kind == "patient_attribute") != (self.attribute is not None):
            raise ValueError("attribute is required for a patient_attribute fact, and only there")
        if (self.kind == "diagnosis") != (self.diagnosis_role is not None):
            raise ValueError("diagnosis_role is required for a diagnosis fact, and only there")
        if any(link.fact_id == self.fact_id for link in self.links):
            raise ValueError("a fact cannot link to itself")
        return self


# --- StaySegment (§5.2) ----------------------------------------------------------------------


class StaySegment(Derived):
    """A stretch of the stay on one unit. Transfers are where handover gaps sit. Extracted
    from documents, so cited like a fact."""

    id_field: ClassVar[str] = "segment_id"

    segment_id: Id
    unit: Literal["SOR", "ward", "theatre", "recovery", "OAiIT", "other"]
    unit_as_written: Words | None = Field(default=None, repr=False)
    start: CitedTimeStamp | None = None
    end: CitedTimeStamp | None = None
    citations: tuple[TextSpan, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _order(self) -> Self:
        check_order(self.start, self.end, "the segment")
        return self


# --- PersonRef (§5.3) ------------------------------------------------------------------------


class RolePeriod(CaseBase):
    start: CitedTimeStamp | None = None
    end: CitedTimeStamp | None = None

    @model_validator(mode="after")
    def _order(self) -> Self:
        if self.start is None and self.end is None:
            raise ValueError("a period needs a start or an end")
        check_order(self.start, self.end, "the period")
        return self


class PersonRole(CaseBase):
    """A role a person held, for a period: lekarz prowadzący by day, dyżurny at night."""

    role: RoleRef
    period: RolePeriod | None = None


class PersonRef(Derived):
    """One person across documents, by pseudonym. The link between a signature and a post is
    a claim, so it is cited (our choice: at least one citation)."""

    id_field: ClassVar[str] = "person_ref"

    person_ref: PersonKey
    roles: tuple[PersonRole, ...] = ()
    citations: tuple[TextSpan, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _own_roles(self) -> Self:
        for held in self.roles:
            if held.role.person_ref not in (None, self.person_ref):
                raise ValueError("a role of this person names another person")
        return self


# --- Gap (§5.4) ------------------------------------------------------------------------------

NOT_RECORDED = "not_recorded"


def _known_question(value: str) -> str:
    if value not in question_ref_ids():
        raise ValueError("not a Brief 1 question or a Brief 4 checklist id (D8)")
    return value


def _known_gap_type(value: str) -> str:
    if value not in gap_type_ids():
        raise ValueError("not a gap_type of the vocabulary")
    return value


def _expected_document(value: str) -> str:
    if value != NOT_RECORDED and value not in doc_type_ids():
        raise ValueError(f"not a doc_type of the vocabulary, nor '{NOT_RECORDED}'")
    return value


class Gap(Derived):
    """An item of the "to clarify" list: a question the sources leave open, and the roles
    that may know the answer.

    Every gap points to a Brief 1 question or a Brief 4 checklist item (``question_ref``,
    required: D8); a gap that fits none shows a hole in the list, not an exception. A gap is
    a claim of absence, so it may rest on no citation; the quote that made it visible, when
    there is one, is a citation. The answer is a new source (``answered_by``).
    """

    id_field: ClassVar[str] = "gap_id"

    gap_id: Id
    question: ToolText = Field(repr=False)
    question_ref: Annotated[str, Field(max_length=128), AfterValidator(_known_question)]
    gap_type: Annotated[str, Field(max_length=128), AfterValidator(_known_gap_type)] | None = None
    why_it_matters: ToolText | None = Field(default=None, repr=False)
    # Where the answer should have been written: doc_type ids, or "not_recorded" when nobody
    # writes it down.
    expected_in: tuple[
        Annotated[str, Field(max_length=128), AfterValidator(_expected_document)], ...
    ] = ()
    suggested_roles: tuple[RoleRef, ...] = Field(min_length=1)
    state: Literal["open", "asked", "answered", "not_obtainable"] = "open"
    answered_by: tuple[Id, ...] = ()

    @model_validator(mode="after")
    def _gap_rules(self) -> Self:
        if NOT_RECORDED in self.expected_in and len(self.expected_in) > 1:
            raise ValueError(f"'{NOT_RECORDED}' cannot stand beside a document type")
        # "Roles, not names" (§5.4): a suggestion names a role and never a person.
        for role in self.suggested_roles:
            if not role.names_a_role or role.person_ref is not None:
                raise ValueError("a suggested role names a role (role_id or role_label), no person")
        if self.state == "answered" and not self.answered_by:
            raise ValueError("an answered gap names the sources that answer it")
        return self


# --- Observation: one cell of a grid document (package 1.3a) ---------------------------------


class Correction(CaseBase):
    """An earlier value of a cell, struck through. A correct paper correction gives the
    reason, the date and the person (RDM § 4 ust. 6); a defective one leaves them out, and
    that is kept as found."""

    value: Words = Field(repr=False)
    span: TextSpan
    reason: LongWords | None = Field(default=None, repr=False)
    corrected_at: CitedTimeStamp | None = None
    corrected_by: RoleRef | None = None


def _known_parameter(value: str) -> str:
    if value not in grid_parameter_ids():
        raise ValueError("not a parameter id of the grid list")
    return value


class Observation(CaseBase):
    """One cell of a wide grid (observation chart, order sheet, anaesthesia record, OAiIT
    chart), parsed by code, not by the model.

    ``cell`` is the span of the cell in the source text and the observation's citation.
    ``value`` is the current value as written, a printed empty cell „—” included (user,
    2026-10-27); ``corrections`` are the earlier values, oldest first. ``parameter`` is the
    row label as printed (in an order sheet, the order number); ``parameter_id`` is its id in
    the controlled list (style sheet 3.7), ``None`` for a label the list does not hold, which
    is kept and reported, never refused. An observation has no review state: it is a reading
    of a cell, not a claim a person accepts.
    """

    observation_id: Id
    cell: TextSpan
    time: CitedTimeStamp
    parameter: Words = Field(repr=False)
    # Added 2026-10-27 for grid-parser-v1 (provisional, for the user's review).
    parameter_id: Annotated[str, Field(max_length=128), AfterValidator(_known_parameter)] | None = (
        None
    )
    value: Words = Field(repr=False)
    unit: Words | None = Field(default=None, repr=False)
    author: RoleRef | None = None
    corrections: tuple[Correction, ...] = ()
    produced_by: ProducedBy


# --- Candidate deviation (package 1.7) -------------------------------------------------------

# Procedure clauses get stable ids in package 1.2; until then only the shape is checked.
type ClauseId = Annotated[str, Field(pattern=ID_PATTERN)]


class CandidateDeviation(Derived):
    """Evidence paired with the procedure clause it may depart from. Proposed, never
    asserted: it is created as a proposal and only a person accepts it (V12).

    The evidence is at least one fact, observation or gap (a missed round rests on
    observations, a missing record on a gap). It rests on their citations, so its own may be
    empty.

    The tool cannot accept or reject a candidate (plan §1.7): ``Derived`` refuses a review act
    whose reviewer's role the tool assigned, on every reviewed item (D203), so on a candidate
    the tool produced and on one a person entered alike.
    """

    id_field: ClassVar[str] = "deviation_id"

    deviation_id: Id
    fact_ids: tuple[Id, ...] = ()
    observation_ids: tuple[Id, ...] = ()
    gap_ids: tuple[Id, ...] = ()
    clause_id: ClauseId
    statement: ToolText = Field(repr=False)

    @model_validator(mode="after")
    def _has_evidence(self) -> Self:
        if not (self.fact_ids or self.observation_ids or self.gap_ids):
            raise ValueError("a deviation rests on at least one fact, observation or gap")
        return self


# --- The case model ----------------------------------------------------------------------------


class SourceStamp(CaseBase):
    """Which text a citation points to: the source and the hash of its normalised text."""

    source_id: Id
    content_sha256: Sha256
    text_normalisation: Annotated[str, Field(max_length=64)]


def source_stamps(case: CaseInput) -> tuple[SourceStamp, ...]:
    return tuple(
        SourceStamp(
            source_id=source.source_id,
            content_sha256=source.content_sha256,
            text_normalisation=source.text_normalisation,
        )
        for source in case.sources
    )


class CaseModel(CaseBase):
    """One case's model. Every reference inside it resolves (V10): spans to sources (and to
    the same text, when a span copies the hash), links to facts, deviations to their
    evidence, answers to sources, person keys to persons."""

    schema_version: Literal[1]
    case_id: Id
    sources: tuple[SourceStamp, ...] = Field(min_length=1)
    facts: tuple[Fact, ...] = ()
    segments: tuple[StaySegment, ...] = ()
    persons: tuple[PersonRef, ...] = ()
    gaps: tuple[Gap, ...] = ()
    observations: tuple[Observation, ...] = ()
    deviations: tuple[CandidateDeviation, ...] = ()

    @model_validator(mode="after")
    def _v10(self) -> Self:
        source_ids = _unique_ids("source", [source.source_id for source in self.sources])
        hashes = {source.source_id: source.content_sha256 for source in self.sources}
        fact_ids = _unique_ids("fact", [fact.fact_id for fact in self.facts])
        person_keys = _unique_ids("person", [person.person_ref for person in self.persons])
        gap_ids = _unique_ids("gap", [gap.gap_id for gap in self.gaps])
        observation_ids = _unique_ids("observation", [o.observation_id for o in self.observations])
        _unique_ids("segment", [segment.segment_id for segment in self.segments])
        _unique_ids("deviation", [d.deviation_id for d in self.deviations])

        # Who produced or reviewed an item is not a person of the case: the reviewer is not
        # in the sources, so those fields are not walked.
        for model in iter_models(self, skip=_REVIEW_FIELDS):
            if isinstance(model, TextSpan):
                if model.source_id not in source_ids:
                    raise ValueError(f"a span cites an unknown source {model.source_id} (V10)")
                if model.content_sha256 not in (None, hashes[model.source_id]):
                    raise ValueError(f"a span in {model.source_id} was computed on another text")
            if (
                isinstance(model, RoleRef)
                and model.person_ref is not None
                and model.person_ref not in person_keys
            ):
                raise ValueError(f"person_ref {model.person_ref} has no PersonRef (V10)")
        for fact in self.facts:
            if any(link.fact_id not in fact_ids for link in fact.links):
                raise ValueError(f"{fact.fact_id}: a link to an unknown fact (V10)")
        for gap in self.gaps:
            if any(source_id not in source_ids for source_id in gap.answered_by):
                raise ValueError(f"{gap.gap_id}: answered_by an unknown source (V10)")
        for deviation in self.deviations:
            for what, wanted, known in (
                ("fact", deviation.fact_ids, fact_ids),
                ("observation", deviation.observation_ids, observation_ids),
                ("gap", deviation.gap_ids, gap_ids),
            ):
                if not set(wanted) <= known:
                    raise ValueError(f"{deviation.deviation_id}: rests on an unknown {what} (V10)")
        return self


_REVIEW_FIELDS = frozenset({"produced_by", "reviewed_by", "review_history"})


def _unique_ids(what: str, ids: list[str]) -> frozenset[str]:
    if len(set(ids)) != len(ids):
        raise ValueError(f"{what} ids repeat")
    return frozenset(ids)
