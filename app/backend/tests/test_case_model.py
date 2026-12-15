"""Package 1.3: the case model — facts, segments, persons, gaps, grid observations, candidate
deviations, and the cross-references of ``CaseModel`` (V10-V13)."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

from hugin.case import (
    ByHuman,
    ByTool,
    CandidateDeviation,
    CaseModel,
    CitedTimeStamp,
    Correction,
    Fact,
    FactLink,
    Gap,
    Observation,
    PersonRef,
    PersonRole,
    ReviewDecision,
    RoleRef,
    StaySegment,
    TextSpan,
    load_case,
    source_stamps,
)
from hugin.case.model import DiagnosisRole, FactKind

pytestmark = pytest.mark.unit

FIXTURE = Path(__file__).parent / "fixtures" / "cases" / "case-t01"
CET = timezone(timedelta(hours=1))
REVIEW_AT = datetime(2026, 3, 25, 10, 0, tzinfo=CET)
TOOL = ByTool(model_id="test-model", run_id="run-1", prompt_version="facts-v0")
PARSER = ByTool(component="grid-parser-v1")
REVIEWER = RoleRef(role_id="role.pelnomocnik_ds_jakosci", role_basis="operator_supplied")
DOCTOR = RoleRef(role_id="role.lekarz_dyzurny", role_basis="assigned_by_tool")
NURSE = RoleRef(
    as_written="pielęgniarka dyżurna",
    role_id="role.pielegniarka_dyzurna",
    role_basis="stated_in_text",
)
MARKER = "HM-CANARY-0b9e4f7a-3c1d-4e2f-9a8b-1c2d3e4f5a6b"


@pytest.fixture(scope="module")
def case():
    return load_case(FIXTURE)


@pytest.fixture(scope="module")
def cite(case):
    """A span for ``quote`` in a fixture source, offsets computed by code (D5)."""

    def make(source_id, quote, **changes):
        start = case.content_of(source_id).index(quote)
        fields = {
            "source_id": source_id,
            "char_start": start,
            "char_end": start + len(quote),
            "quote": quote,
        }
        return TextSpan(**(fields | changes))

    return make


@pytest.fixture(scope="module")
def at(cite):
    """A cited time: a whole minute, or a whole day (inclusive ends)."""

    def make(source_id, quote, day, hour=0, minute=0, precision="minute", **changes):
        start = datetime(2026, 3, day, hour, minute, tzinfo=CET)
        end = {
            "minute": start.replace(second=59),
            "day": start.replace(hour=23, minute=59, second=59),
        }[precision]
        fields = {
            "as_written": quote,
            "start": start,
            "end": end,
            "precision": precision,
            "basis": "stated_in_text",
            "span": cite(source_id, quote),
        }
        return CitedTimeStamp(**(fields | changes))

    return make


@pytest.fixture
def fact(cite):
    def make(**changes):
        fields = {
            "fact_id": "f01",
            "kind": "observation",
            "statement": "Gorączka do 38,9 *C wieczorem 15.03.",
            "citations": (cite("s02", "Gorączka do 38,9 *C wieczorem"),),
            "produced_by": TOOL,
        }
        return Fact(**(fields | changes))

    return make


def gap(**changes):
    fields = {
        "gap_id": "g01",
        "question": "Kto i kiedy został powiadomiony o pogorszeniu w nocy 15/16.03?",
        "question_ref": "chk.l2.escalation_events",
        "gap_type": "gap.nieudana_eskalacja",
        "suggested_roles": (NURSE, DOCTOR),
        "produced_by": TOOL,
    }
    return Gap(**(fields | changes))


def deviation(**changes):
    fields = {
        "deviation_id": "d01",
        "fact_ids": ("f01",),
        "clause_id": "PR-OBS-4.2",
        "statement": "Pomiar o 18:00 nie występuje w karcie przy zleconej częstości co 4 h.",
        "produced_by": TOOL,
    }
    return CandidateDeviation(**(fields | changes))


# --- Fact (V11, D7, D10 and the three kinds added 2026-10-26) ---------------------------------


def test_fact_valid(fact):
    f = fact(status="done", performer=DOCTOR)
    assert f.review_state == "proposal"
    assert f.citations[0].quote == "Gorączka do 38,9 *C wieczorem"


def test_twenty_two_fact_kinds():
    kinds = get_args(FactKind.__value__)
    assert len(kinds) == 22
    assert {"patient_attribute", "diagnosis", "complication", "documentation_act", "other"} <= set(
        kinds
    )


def test_patient_attribute_is_age_or_sex(fact):
    age = fact(kind="patient_attribute", attribute="age", statement="Wiek pacjenta: 74 lata.")
    assert age.attribute == "age"
    assert fact(kind="patient_attribute", attribute="sex", statement="Płeć: M.").attribute == "sex"
    with pytest.raises(ValidationError, match="attribute"):
        fact(kind="patient_attribute", attribute="birth_date", statement="Data urodzenia.")


def test_diagnosis_roles_follow_the_death_certificate_and_the_two_diagnoses(fact):
    roles = get_args(DiagnosisRole.__value__)
    assert roles == (
        "przyczyna_bezposrednia",
        "przyczyna_wtorna",
        "przyczyna_wyjsciowa",
        "rozpoznanie_kliniczne",
        "rozpoznanie_anatomopatologiczne",
    )
    for role in roles:
        assert fact(kind="diagnosis", diagnosis_role=role).diagnosis_role == role


def test_complication_is_a_kind(fact):
    assert fact(kind="complication").kind == "complication"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"kind": "patient_attribute"}, "attribute is required"),
        ({"attribute": "age"}, "attribute is required"),
        ({"kind": "diagnosis"}, "diagnosis_role is required"),
        ({"diagnosis_role": "przyczyna_wtorna"}, "diagnosis_role is required"),
        ({"kind": "diagnosis", "diagnosis_role": "przyczyna_posrednia"}, "diagnosis_role"),
    ],
)
def test_kind_specific_fields(fact, changes, message):
    with pytest.raises(ValidationError, match=message):
        fact(**changes)


def test_fact_without_a_quote_is_rejected(fact):
    with pytest.raises(ValidationError, match="at least 1"):
        fact(citations=())
    with pytest.raises(ValidationError, match="quote"):
        fact(citations=({"source_id": "s02", "char_start": 0, "char_end": 1, "quote": ""},))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"kind": "diagnosis_role"}, "Input should be"),
        ({"status": "maybe"}, "Input should be"),
        ({"statement": ""}, "at least 1"),
        ({"statement": "x" * 4001}, "at most 4000"),
        ({"confidence": 0.9}, "Extra inputs"),  # D7: no confidence field
        ({"avoidable": True}, "Extra inputs"),  # no verdict field
        ({"links": (FactLink(fact_id="f01", relation="follows"),)}, "itself"),
    ],
)
def test_fact_rejected(fact, changes, message):
    with pytest.raises(ValidationError, match=message):
        fact(**changes)


def test_fact_accepted_needs_a_human(fact):
    with pytest.raises(ValidationError, match="V12"):
        fact(review_state="accepted")
    accepted = fact(review_state="accepted", reviewed_by=REVIEWER, reviewed_at=REVIEW_AT)
    assert accepted.reviewed_by == REVIEWER


def test_fact_times_and_author(fact, at, cite):
    f = fact(
        asserted_by=RoleRef(as_written="lek.", person_ref="lekarz-1"),
        recorded=at("s02", "15.03.2026 23:10", 15, 23, 10),
        effective=CitedTimeStamp(
            as_written="wieczorem",
            start=REVIEW_AT.replace(day=15, hour=18),
            end=REVIEW_AT.replace(day=15, hour=23, minute=59),
            precision="part_of_day",
            approximate=True,
            basis="derived",
            span=cite("s02", "wieczorem"),
        ),
    )
    assert f.effective.basis == "derived"
    with pytest.raises(ValidationError, match="needs a span"):
        fact(effective={"as_written": "wieczorem", "precision": "part_of_day", "basis": "derived"})


# --- V13 on the tool's own words ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("Zlecił lek. ${lekarz_1}.", "placeholder"),
        (f"Zlecił lek. {MARKER}.", "canary marker"),
        ("PESEL 44051401359 w nagłówku.", "PESEL"),
    ],
)
def test_v13_tool_words_hold_no_identity(fact, text, message):
    with pytest.raises(ValidationError, match=f"(?s)statement.*{message}") as caught:
        fact(statement=text)
    assert "lekarz_1" not in str(caught.value)
    assert MARKER not in str(caught.value)
    with pytest.raises(ValidationError, match=f"(?s)question.*{message}"):
        gap(question=text)
    with pytest.raises(ValidationError, match=f"(?s)why_it_matters.*{message}"):
        gap(why_it_matters=text)
    with pytest.raises(ValidationError, match=f"(?s)statement.*{message}"):
        deviation(statement=text)


def test_quotes_keep_markers_verbatim(fact):
    # The graph store is sensitive storage (user decision 2026-10-26): a quote may carry a
    # marker that the egress test put in the text.
    quote = f"Zatwierdził: lek. {MARKER}"
    marked = TextSpan(source_id="s02", char_start=100, char_end=100 + len(quote), quote=quote)
    assert fact(citations=(marked,)).citations[0].quote == quote


def test_tool_words_stay_out_of_repr(fact):
    shown = repr(fact())
    assert "Gorączka" not in shown
    assert "f01" in shown


# --- Gap (D8) --------------------------------------------------------------------------------


def test_gap_valid_with_a_brief1_question_or_a_checklist_item():
    assert gap().question_ref == "chk.l2.escalation_events"
    assert gap(question_ref="Q50").state == "open"
    # A gap is a claim of absence: it may rest on no citation.
    assert gap().citations == ()


def test_gap_without_question_ref_is_rejected():
    fields = gap().model_dump()
    del fields["question_ref"]
    with pytest.raises(ValidationError, match="question_ref"):
        Gap.model_validate(fields)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"question_ref": "Q9999"}, "D8"),
        ({"question_ref": "L1.01"}, "D8"),  # a Brief 1 D field id is not a question
        ({"question_ref": "other"}, "D8"),
        ({"gap_type": "gap.nie_ma_takiej"}, "gap_type"),
        ({"gap_type": "other"}, "gap_type"),
        ({"suggested_roles": ()}, "at least 1"),
        ({"suggested_roles": (RoleRef(as_written="ktoś z dyżuru"),)}, "names a role"),
        (
            {"suggested_roles": (DOCTOR.model_copy(update={"person_ref": "lekarz-1"}),)},
            "no person",
        ),
        ({"state": "answered"}, "answer"),
        ({"state": "closed"}, "Input should be"),
        ({"expected_in": ("doc.nie_ma_takiego",)}, "doc_type"),
        ({"expected_in": ("not_recorded", "doc.karta_obserwacji")}, "cannot stand beside"),
        ({"triggered_by": ()}, "Extra inputs"),  # the triggering quote is a citation
    ],
)
def test_gap_rejected(changes, message):
    with pytest.raises(ValidationError, match=message):
        gap(**changes)


def test_gap_answered_and_cited(cite):
    g = gap(
        state="answered",
        answered_by=("s04",),
        expected_in=("doc.karta_indywidualnej_opieki_pielegniarskiej", "src.ksiegi_raportow"),
        citations=(cite("s03", "Pielęgniarka dzwoniła do mnie przed trzecią"),),
        why_it_matters="Godzina powiadomienia rozstrzyga, czy eskalacja była skuteczna.",
    )
    assert g.answered_by == ("s04",)
    assert gap(expected_in=("not_recorded",)).expected_in == ("not_recorded",)


def test_gap_role_outside_the_vocabulary_by_label():
    role = RoleRef(role_label="koordynator transportu", role_basis="assigned_by_tool")
    assert gap(suggested_roles=(role,)).suggested_roles[0].role_label == "koordynator transportu"


def test_gap_decision_can_be_withdrawn():
    withdrawn = gap(
        review_state="proposal",
        reviewed_by=REVIEWER,
        reviewed_at=REVIEW_AT + timedelta(days=1),
        review_history=(
            ReviewDecision(state="rejected", reviewed_by=REVIEWER, reviewed_at=REVIEW_AT),
        ),
    )
    assert withdrawn.review_history[0].state == "rejected"


# --- StaySegment and PersonRef -----------------------------------------------------------------


def test_segment(cite, at):
    segment = StaySegment(
        segment_id="seg1",
        unit="ward",
        unit_as_written="Oddział Chorób Wewnętrznych",
        start=at("s01", "15.03.2026", 15, precision="day"),
        citations=(cite("s01", "Oddział Chorób Wewnętrznych"),),
        produced_by=TOOL,
    )
    assert segment.unit == "ward"
    with pytest.raises(ValidationError, match="citations"):
        StaySegment(segment_id="seg1", unit="ward", produced_by=TOOL)
    with pytest.raises(ValidationError, match="Input should be"):
        StaySegment(segment_id="seg1", unit="ICU", citations=segment.citations, produced_by=TOOL)


def test_segment_start_after_end_is_refused(cite, at):
    with pytest.raises(ValidationError, match="starts after it ends"):
        StaySegment(
            segment_id="seg1",
            unit="ward",
            start=at("s02", "15.03.2026 23:10", 15, 23, 10),
            end=at("s01", "06:00", 15, 6),
            citations=(cite("s01", "Oddział Chorób Wewnętrznych"),),
            produced_by=TOOL,
        )


def test_person(cite, at):
    person = PersonRef(
        person_ref="lekarz-1",
        roles=(
            PersonRole(
                role=DOCTOR,
                period={"start": at("s02", "15.03.2026 23:10", 15, 23, 10)},
            ),
        ),
        citations=(cite("s02", "Zatwierdził: lek. ${lekarz_1}"),),
        produced_by=TOOL,
    )
    assert person.roles[0].role.role_id == "role.lekarz_dyzurny"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"citations": ()}, "at least 1"),
        ({"person_ref": "${lekarz_1}"}, "pattern"),
        ({"person_ref": "HM-CANARY-1"}, "canary marker"),
        (
            {"roles": (PersonRole(role=RoleRef(as_written="lek.", person_ref="lekarz-2")),)},
            "another person",
        ),
        ({"roles": ({"role": DOCTOR, "period": {}},)}, "start or an end"),
    ],
)
def test_person_rejected(cite, changes, message):
    fields = {
        "person_ref": "lekarz-1",
        "citations": (cite("s02", "lek. ${lekarz_1}"),),
        "produced_by": TOOL,
    }
    with pytest.raises(ValidationError, match=message):
        PersonRef(**(fields | changes))


# --- Observation: a grid cell with its corrections ----------------------------------------------


# The cell of temp. at 14:00 in s01: two changes, then the current value.
FIRST_CHANGE = "[zmieniono: 38,2 — data: 15.03.2026 14:10; osoba: piel. ${piel_1_inicjaly}]"
SECOND_CHANGE = (
    "[zmieniono: 37,8 — powód: pomyłka, wpis w niewłaściwej rubryce; data: 15.03.2026 14:25; "
    "osoba: piel. ${piel_1_inicjaly}]"
)


def observation(cite, at, **changes):
    fields = {
        "observation_id": "o-temp-1400",
        "cell": cite("s01", f"{FIRST_CHANGE} {SECOND_CHANGE} 37,2"),
        "time": at("s01", "15.03.2026 14:00", 15, 14),
        "parameter": "temp.",
        "parameter_id": "par.temp",
        "value": "37,2",
        "unit": "*C",
        "author": RoleRef(as_written="piel.", person_ref="piel-1"),
        "corrections": (
            Correction(
                value="37,8",
                span=cite("s01", SECOND_CHANGE),
                reason="pomyłka, wpis w niewłaściwej rubryce",
                corrected_at=at("s01", "15.03.2026", 15, precision="day"),
                corrected_by=RoleRef(as_written="piel.", person_ref="piel-1"),
            ),
        ),
        "produced_by": PARSER,
    }
    return Observation(**(fields | changes))


def test_observation_with_a_correction(cite, at):
    o = observation(cite, at)
    assert o.value == "37,2"
    assert o.corrections[0].value == "37,8"
    assert o.produced_by.component == "grid-parser-v1"


def test_observation_parameter_id_is_optional(cite, at):
    # A label outside the controlled list is kept, with no id (user, 2026-10-27).
    assert observation(cite, at, parameter="MEWS", parameter_id=None).parameter_id is None
    # Every id of the list is accepted: a class prefix and a G2 order column too.
    for parameter_id in ("par.lek", "par.zlec_wykonanie"):
        assert observation(cite, at, parameter_id=parameter_id).parameter_id == parameter_id


def test_observation_with_a_defective_correction(cite, at):
    # 42% of paper corrections give no reason, date or person: kept as found.
    defective = Correction(value="38,2", span=cite("s01", FIRST_CHANGE))
    assert observation(cite, at, corrections=(defective,)).corrections[0].reason is None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"cell": None}, "cell"),
        ({"time": None}, "time"),
        ({"produced_by": None}, "produced_by"),
        (
            {
                "time": {
                    "as_written": "14:00",
                    "precision": "part_of_day",
                    "basis": "stated_in_text",
                }
            },
            "needs a span",
        ),
        ({"value": ""}, "at least 1"),
        ({"parameter": ""}, "at least 1"),
        ({"parameter_id": "par.unknown"}, "not a parameter id"),
        ({"parameter_id": "temp."}, "not a parameter id"),
        # An observation is a reading of a cell, not a claim a person accepts.
        ({"review_state": "accepted"}, "Extra inputs"),
        ({"citations": ()}, "Extra inputs"),
    ],
)
def test_observation_rejected(cite, at, changes, message):
    with pytest.raises(ValidationError, match=message):
        observation(cite, at, **changes)


# --- CandidateDeviation (V12) -------------------------------------------------------------------


def test_candidate_is_created_as_a_proposal():
    assert deviation().review_state == "proposal"


def test_candidate_cannot_be_stored_as_accepted_without_a_human_author():
    with pytest.raises(ValidationError, match="V12"):
        deviation(review_state="accepted")
    with pytest.raises(ValidationError, match="reviewed_by"):
        deviation(review_state="accepted", reviewed_by=TOOL, reviewed_at=REVIEW_AT)
    accepted = deviation(review_state="accepted", reviewed_by=REVIEWER, reviewed_at=REVIEW_AT)
    assert accepted.reviewed_by == REVIEWER


BY_THE_TOOL = RoleRef(role_id="role.pelnomocnik_ds_jakosci", role_basis="assigned_by_tool")
LATER = REVIEW_AT + timedelta(hours=1)


@pytest.mark.parametrize(
    "review",
    [
        {"review_state": "accepted", "reviewed_by": BY_THE_TOOL, "reviewed_at": REVIEW_AT},
        {"review_state": "rejected", "reviewed_by": BY_THE_TOOL, "reviewed_at": REVIEW_AT},
        # A person withdrew a decision the tool had recorded: the tool's act is still there.
        {
            "review_state": "proposal",
            "reviewed_by": REVIEWER,
            "reviewed_at": LATER,
            "review_history": (
                ReviewDecision(state="accepted", reviewed_by=BY_THE_TOOL, reviewed_at=REVIEW_AT),
            ),
        },
        # The tool withdrew a person's decision.
        {
            "review_state": "proposal",
            "reviewed_by": BY_THE_TOOL,
            "reviewed_at": LATER,
            "review_history": (
                ReviewDecision(state="rejected", reviewed_by=REVIEWER, reviewed_at=REVIEW_AT),
            ),
        },
    ],
    ids=["accepted", "rejected", "tool act in history", "withdrawn by the tool"],
)
def test_the_tool_cannot_review_its_own_candidate(review):
    """Plan §1.7: a candidate the tool produced is never decided by a reviewer whose role the
    tool assigned, now or in its history (the gap V12 left: any RoleRef could review). Since
    D203 the rule is ``Derived``'s, for every reviewed item (``tests/test_reviewer_rule.py``)."""
    with pytest.raises(ValidationError, match="the tool cannot review"):
        deviation(**review)


def test_a_person_still_reviews_the_tools_candidate():
    accepted = deviation(review_state="accepted", reviewed_by=REVIEWER, reviewed_at=REVIEW_AT)
    assert accepted.reviewed_by == REVIEWER


def test_the_rule_also_covers_a_candidate_a_person_entered():
    """D203 widened the narrow rule of 2026-12-12 (which let this candidate through): the rule
    is about the reviewer, not the producer, so a person's candidate is not decided by a
    reviewer whose role the tool assigned either. Who positively counts as a reviewer waits for
    the logins of phase 3."""
    with pytest.raises(ValidationError, match="CandidateDeviation d01, review act 0: the tool"):
        deviation(
            produced_by=ByHuman(person=REVIEWER),
            review_state="accepted",
            reviewed_by=BY_THE_TOOL,
            reviewed_at=REVIEW_AT,
        )


def test_a_tool_decided_candidate_cannot_be_read_back_from_json(model_fields):
    """The case model's JSON loader runs the same rule, so a stored or sent case model with a
    tool-decided candidate does not load."""
    rejected = deviation(review_state="rejected", reviewed_by=REVIEWER, reviewed_at=REVIEW_AT)
    data = json.loads(CaseModel(**(model_fields | {"deviations": (rejected,)})).model_dump_json())
    assert CaseModel.model_validate_json(json.dumps(data)).deviations == (rejected,)
    data["deviations"][0]["reviewed_by"]["role_basis"] = "assigned_by_tool"
    with pytest.raises(ValidationError, match="the tool cannot review"):
        CaseModel.model_validate_json(json.dumps(data))


def test_candidate_rests_on_evidence():
    assert deviation(fact_ids=(), observation_ids=("o1",)).observation_ids == ("o1",)
    assert deviation(fact_ids=(), gap_ids=("g01",)).gap_ids == ("g01",)
    with pytest.raises(ValidationError, match="at least one fact, observation or gap"):
        deviation(fact_ids=())


def test_candidate_clause_id_shape_only():
    assert deviation(clause_id="proc.obserwacja.4.2").clause_id
    with pytest.raises(ValidationError, match="pattern"):
        deviation(clause_id="§ 4 ust. 2")


# --- CaseModel (V10) ------------------------------------------------------------------------------


@pytest.fixture
def model_fields(case, cite, at, fact):
    return {
        "schema_version": 1,
        "case_id": "case-t01",
        "sources": source_stamps(case),
        "facts": (
            fact(asserted_by=RoleRef(as_written="lek.", person_ref="lekarz-1")),
            fact(
                fact_id="f02",
                kind="escalation_call",
                statement="Pielęgniarka dzwoniła do lekarza dyżurnego przed trzecią.",
                citations=(
                    cite(
                        "s03",
                        "Pielęgniarka dzwoniła do mnie przed trzecią",
                        content_sha256=case.sources[2].content_sha256,
                    ),
                ),
                links=(FactLink(fact_id="f01", relation="follows"),),
            ),
        ),
        "segments": (),
        "persons": (
            PersonRef(
                person_ref="lekarz-1",
                citations=(cite("s02", "lek. ${lekarz_1}"),),
                produced_by=TOOL,
            ),
        ),
        "gaps": (gap(state="answered", answered_by=("s04",)),),
        "observations": (observation(cite, at, author=None, corrections=()),),
        "deviations": (
            deviation(
                fact_ids=("f01",),
                observation_ids=("o-temp-1400",),
                gap_ids=("g01",),
                review_state="rejected",
                # The reviewer is not a person of the case: no PersonRef needed.
                reviewed_by=RoleRef(
                    role_id="role.pelnomocnik_ds_jakosci",
                    role_basis="operator_supplied",
                    person_ref="reviewer-1",
                ),
                reviewed_at=REVIEW_AT,
                produced_by=ByHuman(person=REVIEWER),
            ),
        ),
    }


def test_case_model_valid_and_round_trips(model_fields):
    model = CaseModel(**model_fields)
    assert CaseModel.model_validate_json(model.model_dump_json()) == model


def broken(fields, cite, what):
    """``fields`` of a valid case model with one reference broken."""
    facts, sources = fields["facts"], fields["sources"]
    wrong = cite("s02", "Gorączka", content_sha256="0" * 64)
    dangling = FactLink(fact_id="f99", relation="follows")
    return {
        "no sources": {"sources": ()},
        "span to a missing source": {"sources": sources[:1]},
        "repeated source": {"sources": sources + sources[:1]},
        "repeated fact": {"facts": facts + facts[:1]},
        "repeated observation": {"observations": fields["observations"] * 2},
        "link to a missing fact": {
            "facts": (facts[0], facts[1].model_copy(update={"links": (dangling,)}))
        },
        "answer from a missing source": {"gaps": (gap(state="answered", answered_by=("s99",)),)},
        "deviation of a missing fact": {"deviations": (deviation(fact_ids=("f99",)),)},
        "deviation of a missing observation": {
            "deviations": (deviation(fact_ids=(), observation_ids=("o99",)),)
        },
        "deviation of a missing gap": {"deviations": (deviation(fact_ids=(), gap_ids=("g99",)),)},
        "person key without a person": {"persons": ()},
        "span on another text": {
            "facts": (facts[0].model_copy(update={"citations": (wrong,)}), *facts[1:])
        },
    }[what]


@pytest.mark.parametrize(
    ("what", "message"),
    [
        ("no sources", "at least 1"),
        ("span to a missing source", "unknown source"),
        ("repeated source", "source ids repeat"),
        ("repeated fact", "fact ids repeat"),
        ("repeated observation", "observation ids repeat"),
        ("link to a missing fact", "f02: a link to an unknown fact"),
        ("answer from a missing source", "answered_by an unknown source"),
        ("deviation of a missing fact", "rests on an unknown fact"),
        ("deviation of a missing observation", "rests on an unknown observation"),
        ("deviation of a missing gap", "rests on an unknown gap"),
        ("person key without a person", "has no PersonRef"),
        ("span on another text", "another text"),
    ],
)
def test_case_model_references_resolve(model_fields, cite, what, message):
    with pytest.raises(ValidationError, match=message):
        CaseModel(**(model_fields | broken(model_fields, cite, what)))
