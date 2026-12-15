"""A case model that uses every node label, edge type and optional field of the graph store
(package 1.3a), built on the fixture case-t01 with offsets computed by code from its text (D5).

Shared by the mapping's unit tests (``test_graph_mapping.py``) and the store's round trip
(``test_graph_store.py``). Invented from start to end, like the fixture.
"""

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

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
from hugin.case.model import RolePeriod

FIXTURE = Path(__file__).parent / "fixtures" / "cases" / "case-t01"
CET = timezone(timedelta(hours=1))
WARSAW = ZoneInfo("Europe/Warsaw")

TOOL = ByTool(model_id="test-model", run_id="run-1", prompt_version="facts-v0")
PARSER = ByTool(component="grid-parser-v1")
# Reviewers are not persons of the case: no Person node, no REFERS_TO edge.
REVIEWER = RoleRef(
    role_id="role.pelnomocnik_ds_jakosci", role_basis="operator_supplied", person_ref="reviewer-1"
)
HEAD = RoleRef(
    as_written="kierownik", role_label="kierownik oddziału", role_basis="operator_supplied"
)
DOCTOR = RoleRef(role_id="role.lekarz_dyzurny", role_basis="assigned_by_tool")
NURSE = RoleRef(
    as_written="pielęgniarka dyżurna",
    # An alias: stored as role.pielegniarka_opiekujaca_sie_pacjentem.
    role_id="role.pielegniarka_dyzurna",
    role_basis="stated_in_text",
)
# Review times in three kinds of zone: a fixed offset, a named zone, UTC with microseconds.
T0 = datetime(2026, 3, 24, 9, 0, tzinfo=CET)
T1 = datetime(2026, 3, 25, 10, 30, tzinfo=WARSAW)
T2 = datetime(2026, 3, 26, 8, 15, 0, 123456, tzinfo=UTC)
# The cell of temp. at 14:00 in s01: two changes, then the current value.
FIRST_CHANGE = "[zmieniono: 38,2 — data: 15.03.2026 14:10; osoba: piel. ${piel_1_inicjaly}]"
SECOND_CHANGE = (
    "[zmieniono: 37,8 — powód: pomyłka, wpis w niewłaściwej rubryce; data: 15.03.2026 14:25; "
    "osoba: piel. ${piel_1_inicjaly}]"
)


def rich_case_model(case_id: str = "case-t01") -> CaseModel:
    case = load_case(FIXTURE)

    def cite(source_id: str, quote: str, after: str = "", **changes: object) -> TextSpan:
        text = case.content_of(source_id)
        start = text.index(quote, text.index(after) if after else 0)
        fields: dict[str, object] = {
            "source_id": source_id,
            "char_start": start,
            "char_end": start + len(quote),
            "quote": quote,
        }
        return TextSpan.model_validate(fields | changes)

    def at(
        source_id: str,
        quote: str,
        day: int,
        hour: int = 0,
        minute: int = 0,
        precision: str = "minute",
        after: str = "",
    ) -> CitedTimeStamp:
        start = datetime(2026, 3, day, hour, minute, tzinfo=CET)
        end = {
            "minute": start.replace(second=59),
            "day": start.replace(hour=23, minute=59, second=59),
        }[precision]
        return CitedTimeStamp(
            as_written=quote,
            start=start,
            end=end,
            precision=precision,
            basis="stated_in_text",
            span=cite(source_id, quote, after),
        )

    s01 = case.content_of("s01")
    fever = cite("s02", "Gorączka do 38,9 *C wieczorem")
    facts = (
        Fact(
            fact_id="f01",
            kind="observation",
            statement="Gorączka do 38,9 *C wieczorem 15.03.",
            status="done",
            performer=RoleRef(
                as_written="piel.",
                role_basis="stated_in_text",
                role_id=NURSE.role_id,
                person_ref="piel-2",
            ),
            citations=(
                fever,
                cite(
                    "s01",
                    "38,9",
                    prefix=s01[s01.index("38,9") - 8 : s01.index("38,9")],
                    suffix=s01[s01.index("38,9") + 4 : s01.index("38,9") + 10],
                    section_hint="temp. [*C]",
                    content_sha256=case.sources[0].content_sha256,
                ),
            ),
            asserted_by=RoleRef(as_written="lek.", person_ref="lekarz-1"),
            recorded=at("s02", "15.03.2026 23:10", 15, 23, 10),
            effective=CitedTimeStamp(
                as_written="wieczorem",
                start=datetime(2026, 3, 15, 18, 0, tzinfo=CET),
                end=datetime(2026, 3, 15, 23, 59, 59, tzinfo=CET),
                precision="part_of_day",
                approximate=True,
                basis="stated_in_text",
                span=cite("s02", "wieczorem"),
            ),
            produced_by=TOOL,
            # Accepted, withdrawn, then rejected by someone else: three acts.
            review_state="rejected",
            reviewed_by=HEAD,
            reviewed_at=T2,
            review_history=(
                ReviewDecision(state="accepted", reviewed_by=REVIEWER, reviewed_at=T0),
                ReviewDecision(state="proposal", reviewed_by=REVIEWER, reviewed_at=T1),
            ),
        ),
        Fact(
            fact_id="f02",
            kind="escalation_call",
            statement="Pielęgniarka dzwoniła do lekarza dyżurnego przed trzecią.",
            status="done",
            citations=(
                cite(
                    "s03",
                    "Pielęgniarka dzwoniła do mnie przed trzecią",
                    content_sha256=case.sources[2].content_sha256,
                ),
            ),
            # Points forward to f03, which is written after it; not in id order.
            links=(
                FactLink(fact_id="f03", relation="contradicts"),
                FactLink(fact_id="f01", relation="follows"),
            ),
            recorded=CitedTimeStamp(
                as_written="Mon, 16 Mar 2026 07:48:00 +0100",
                start=datetime(2026, 3, 16, 7, 48, tzinfo=CET),
                end=datetime(2026, 3, 16, 7, 48, tzinfo=CET),
                precision="second",
                basis="stated_in_text",
                span=cite("s03", "Mon, 16 Mar 2026 07:48:00 +0100"),
            ),
            effective=CitedTimeStamp(
                as_written="przed trzecią",
                end=datetime(2026, 3, 16, 2, 59, 59, tzinfo=CET),
                precision="hour",
                approximate=True,
                basis="stated_in_text",
                span=cite("s03", "przed trzecią"),
            ),
            produced_by=TOOL,
        ),
        Fact(
            fact_id="f03",
            kind="diagnosis",
            diagnosis_role="rozpoznanie_kliniczne",
            statement="Rozpoznanie kliniczne wpisane przez osobę oceniającą.",
            citations=(cite("s02", "trzeszczenia u podstawy prawej"),),
            links=(FactLink(fact_id="f01", relation="same_event_as"),),
            produced_by=ByHuman(person=REVIEWER),
            review_state="accepted",
            reviewed_by=REVIEWER,
            reviewed_at=T1,
        ),
        Fact(
            fact_id="f04",
            kind="patient_attribute",
            attribute="sex",
            statement="Płeć pacjenta nie wynika z wpisu.",
            status="unknown",
            citations=(cite("s02", "Pacjent: ${pacjent_nazwisko} ${pacjent_imie}"),),
            produced_by=ByTool(),
        ),
    )
    segments = (
        StaySegment(
            segment_id="seg1",
            unit="ward",
            unit_as_written="Oddział Chorób Wewnętrznych",
            start=at("s01", "15.03.2026", 15, precision="day"),
            end=at("s02", "15.03.2026 23:10", 15, 23, 10),
            citations=(cite("s01", "Oddział Chorób Wewnętrznych"),),
            produced_by=TOOL,
            review_state="accepted",
            reviewed_by=REVIEWER,
            reviewed_at=T0,
        ),
    )
    persons = (
        PersonRef(
            person_ref="lekarz-1",
            roles=(
                PersonRole(
                    role=RoleRef(
                        as_written="lek.",
                        role_id="role.lekarz_dyzurny",
                        role_basis="assigned_by_tool",
                    ),
                    period=RolePeriod(start=at("s02", "15.03.2026 23:10", 15, 23, 10)),
                ),
                PersonRole(
                    role=RoleRef(
                        role_id="role.lekarz_prowadzacy", role_basis="assigned_by_reviewer"
                    ),
                    period=RolePeriod(
                        start=at("s01", "15.03.2026", 15, precision="day"),
                        end=at("s01", "20.03.2026", 20, precision="day"),
                    ),
                ),
                PersonRole(role=RoleRef(as_written="lek.", person_ref="lekarz-1")),
            ),
            citations=(cite("s02", "lek. ${lekarz_1}"),),
            produced_by=TOOL,
        ),
        PersonRef(
            person_ref="piel-1",
            citations=(cite("s01", "piel. ${piel_1_inicjaly}"),),
            produced_by=PARSER,
        ),
        PersonRef(
            person_ref="piel-2",
            citations=(cite("s01", "piel. ${piel_2_inicjaly}"),),
            # A person record stated by another person: a REFERS_TO between persons.
            asserted_by=RoleRef(as_written="piel.", person_ref="piel-1"),
            produced_by=TOOL,
            review_state="accepted",
            reviewed_by=REVIEWER,
            reviewed_at=T2,
        ),
    )
    gaps = (
        Gap(
            gap_id="g01",
            question="Kto i kiedy został powiadomiony o pogorszeniu w nocy 15/16.03?",
            question_ref="chk.l2.escalation_events",
            gap_type="gap.nieudana_eskalacja",
            why_it_matters="Bez godziny powiadomienia nie da się ocenić czasu reakcji.",
            expected_in=("doc.karta_obserwacji", "doc.historia_choroby"),
            suggested_roles=(
                NURSE,
                RoleRef(role_label="koordynator transportu", role_basis="assigned_by_tool"),
            ),
            state="answered",
            answered_by=("s04", "s03"),
            citations=(cite("s03", "Przyszedłem ok. 3:20"),),
            # A time from the system, with no words and no span.
            recorded=CitedTimeStamp(
                start=datetime(2026, 3, 24, 9, 15, tzinfo=CET),
                end=datetime(2026, 3, 24, 9, 15, 59, tzinfo=CET),
                precision="minute",
                basis="system_metadata",
            ),
            produced_by=TOOL,
            # Rejected, then withdrawn: back to a proposal with its record.
            review_state="proposal",
            reviewed_by=REVIEWER,
            reviewed_at=T1,
            review_history=(
                ReviewDecision(state="rejected", reviewed_by=REVIEWER, reviewed_at=T0),
            ),
        ),
        Gap(
            gap_id="g02",
            question="Czy pomiar o 18:00 wykonano i nie zapisano?",
            question_ref="Q10",
            expected_in=("not_recorded",),
            suggested_roles=(DOCTOR,),
            produced_by=TOOL,
        ),
    )
    observations = (
        Observation(
            observation_id="o-temp-1400",
            cell=cite("s01", f"{FIRST_CHANGE} {SECOND_CHANGE} 37,2"),
            time=at("s01", "15.03.2026 14:00", 15, 14),
            parameter="temp.",
            parameter_id="par.temp",
            value="37,2",
            unit="*C",
            author=RoleRef(as_written="piel.", person_ref="piel-1"),
            corrections=(
                # A defective correction first (no reason, date or person), then a proper one.
                Correction(value="38,2", span=cite("s01", FIRST_CHANGE)),
                Correction(
                    value="37,8",
                    span=cite("s01", SECOND_CHANGE),
                    reason="pomyłka, wpis w niewłaściwej rubryce",
                    corrected_at=at("s01", "15.03.2026", 15, precision="day", after="pomyłka"),
                    corrected_by=RoleRef(as_written="piel.", person_ref="piel-1"),
                ),
            ),
            produced_by=PARSER,
        ),
        Observation(
            observation_id="o-odd-1000",
            # A printed empty cell is an observation whose value is the dash (2026-10-27).
            cell=cite("s01", "—", after="odd. [/min]"),
            time=at("s01", "10:00", 15, 10),
            parameter="odd.",
            value="—",
            unit="/min",
            produced_by=ByHuman(person=HEAD),
        ),
    )
    deviations = (
        CandidateDeviation(
            deviation_id="d01",
            fact_ids=("f02", "f01"),
            observation_ids=("o-odd-1000",),
            gap_ids=("g01",),
            clause_id="PR-OBS-4.2",
            statement="Brak pomiaru o 18:00 przy zleconej częstości co 4 h.",
            citations=(
                cite("s01", "Zlecona częstość pomiarów: temp., tętno, CTK, odd., SpO2 co 4 h"),
            ),
            produced_by=TOOL,
            review_state="rejected",
            reviewed_by=REVIEWER,
            reviewed_at=T2,
        ),
        CandidateDeviation(
            deviation_id="d02",
            observation_ids=("o-odd-1000", "o-temp-1400"),
            gap_ids=("g02",),
            clause_id="proc.obserwacja.4.2",
            statement="Częstość oddechu nie zapisana o 10:00 i 14:00.",
            effective=CitedTimeStamp(precision="unknown", basis="unknown"),
            produced_by=ByHuman(person=HEAD),
        ),
    )
    # Every list out of id order (review 1r, M4): a writer that numbered seq by id instead of
    # by the model's order would read back reordered and fail the round trip.
    return CaseModel(
        schema_version=1,
        case_id=case_id,
        sources=source_stamps(case),
        facts=(facts[3], *facts[:3]),  # f04, f01, f02, f03
        segments=segments,
        persons=(persons[2], persons[0], persons[1]),  # piel-2, lekarz-1, piel-1
        gaps=gaps[::-1],  # g02, g01
        observations=observations,  # o-temp-1400, o-odd-1000
        deviations=deviations[::-1],  # d02, d01
    )
