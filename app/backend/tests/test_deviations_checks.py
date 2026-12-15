"""Package 1.7, stage 1, step A3: the event matcher, the code checks, the grid adapters, the
episodes, the statements and the way through the gate (design note ``tech/candidates-v1.md``
§3, §4, §6, §10, §11).

Every case model here is synthetic and built in the test (or parsed from the grid fixture
``case-grids``); no test reads a case under ``testdata/cases/`` or an answer key. The typing
types a synthetic procedure, ``ST-PR-78``, so it inherits no choice from the real typing.
Times are on the case's clock, Europe/Warsaw (CET in March before the 29th, CEST after).
"""

import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
import yaml

from hugin.case import (
    ByTool,
    CaseModel,
    CitedTimeStamp,
    Fact,
    FactLink,
    Observation,
    SourceStamp,
    TextSpan,
    load_case,
    source_stamps,
)
from hugin.case.values import LONG_CHARS
from hugin.case.vocabularies import vocabularies
from hugin.deviations import (
    COMPONENT,
    CaseIndex,
    ChecksInputError,
    EventMatch,
    Occurrences,
    load_typing,
    parse_typing,
    propose_candidates,
)
from hugin.deviations.checks import (
    AbsenceItem,
    ClauseResult,
    Evidence,
    FrequencyItem,
    GridItem,
    IntervalItem,
    OrderItem,
    ThresholdItem,
    check_frequency,
    check_interval,
    check_order,
    check_presence,
    check_threshold,
    episodes,
)
from hugin.deviations.events import cell_number, match_event, occurrences, statement_numbers
from hugin.deviations.grid_adapters import CHARTS, check_grid
from hugin.deviations.propose import deviation_id
from hugin.deviations.statements import (
    STAGE_2_RESERVE,
    TEMPLATES,
    entry_wording,
    label_problems,
    statement,
)
from hugin.deviations.times import Minutes, When, format_when, when_of
from hugin.deviations.typing_format import (
    Event,
    FrequencyEntry,
    GridEntry,
    IntervalEntry,
    OrderEntry,
    PresenceEntry,
    ThresholdEntry,
)
from hugin.deviations.typing_loader import clause_text_sha256
from hugin.deviations.wording import ROLE_PATTERNS, wording_problems, words
from hugin.grid import EntryDelay, GridResult, OrderCheck, observations_of, parse_case
from hugin.retrieval import Procedure, load_procedures, parse_procedure
from tests.test_candidates_through_the_gate import leaks, python_files

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
PROCEDURES = REPO_ROOT / "testdata" / "procedures"
GRID_FIXTURE = Path(__file__).parent / "fixtures" / "cases" / "case-grids"
DEVIATIONS = REPO_ROOT / "app" / "backend" / "hugin" / "deviations"

CET = timezone(timedelta(hours=1))
CEST = timezone(timedelta(hours=2))
WARSAW = ZoneInfo("Europe/Warsaw")
RUN = "run-a3-test"
TOOL = ByTool(model_id="test-model", run_id="ingest-1", prompt_version="facts-v0")
PARSER = ByTool(component="grid-parser-v1")
SOURCES = (
    SourceStamp(source_id="s01", content_sha256="1" * 64, text_normalisation="nfc-lf-v1"),
    SourceStamp(source_id="s02", content_sha256="2" * 64, text_normalisation="nfc-lf-v1"),
)
SPAN = TextSpan(source_id="s01", char_start=0, char_end=1, quote="t")
H = "0" * 64  # an entry's text hash where no corpus is involved

# --- Building synthetic case models ----------------------------------------------------------


def at(day: int, hour: int, minute: int = 0, zone: timezone = CET, month: int = 3) -> datetime:
    return datetime(2026, month, day, hour, minute, tzinfo=zone)


def stamp(
    moment: datetime | None,
    precision: str = "minute",
    *,
    approximate: bool = False,
) -> CitedTimeStamp:
    if moment is None:
        start = end = None
    elif precision == "minute":
        start, end = moment, moment + timedelta(seconds=59)
    elif precision == "hour":
        start = moment.replace(minute=0)
        end = start + timedelta(minutes=59, seconds=59)
    else:  # day
        start = moment.replace(hour=0, minute=0)
        end = start + timedelta(hours=23, minutes=59, seconds=59)
    return CitedTimeStamp(
        as_written="t",
        start=start,
        end=end,
        precision=precision,
        approximate=approximate,
        basis="stated_in_text",
        span=SPAN,
    )


def fact(
    fact_id: str,
    kind: str,
    text: str,
    when: CitedTimeStamp | None = None,
    *,
    status: str | None = "done",
    links: Sequence[tuple[str, str]] = (),
) -> Fact:
    return Fact(
        fact_id=fact_id,
        kind=kind,
        statement=text,
        status=status,
        effective=when,
        links=tuple(FactLink(fact_id=other, relation=rel) for other, rel in links),
        citations=(SPAN,),
        produced_by=TOOL,
    )


def obs(
    observation_id: str, parameter_id: str, value: str, when: datetime, source: str = "s02"
) -> Observation:
    return Observation(
        observation_id=observation_id,
        cell=TextSpan(source_id=source, char_start=0, char_end=len(value), quote=value),
        time=stamp(when),
        parameter="p",
        parameter_id=parameter_id,
        value=value,
        produced_by=PARSER,
    )


def case(facts: Sequence[Fact] = (), observations: Sequence[Observation] = ()) -> CaseModel:
    return CaseModel(
        schema_version=1,
        case_id="case-t99",
        sources=SOURCES,
        facts=tuple(facts),
        observations=tuple(observations),
    )


EVENTS: dict[str, dict[str, Any]] = {
    "ev.score_high": {
        "label": "wynik próby 7 lub więcej",
        "observations": {"parameter_id": "par.news2", "min": 7},
    },
    "ev.score_mid": {
        "label": "wynik próby 5 lub 6",
        "observations": {"parameter_id": "par.news2", "min": 5, "max": 6},
    },
    "ev.call": {
        "label": "powiadomienie o wyniku próby",
        "facts": {
            "kinds": ["escalation_call", "consultation"],
            "statuses": ["done", "unknown"],
            "stems": [["powiadom", "wezwa"]],
        },
    },
    "ev.assessment": {
        "label": "ocena stanu przy łóżku",
        "facts": {"kinds": ["consultation"], "statuses": ["done"], "stems": [["zbada", "ocen"]]},
    },
    "ev.culture": {
        "label": "pobranie posiewu",
        "facts": {"kinds": ["procedure", "order"], "statuses": ["done"], "stems": [["posiew"]]},
    },
    "ev.antibiotic": {
        "label": "podanie antybiotyku",
        "facts": {"kinds": ["administration"], "statuses": ["done"], "stems": [["antybiot"]]},
    },
    "ev.night_staff": {
        "label": "obsada dyżuru nocnego",
        "facts": {
            "kinds": ["other"],
            "statuses": ["done", "unknown"],
            "stems": [["dyżur"], ["nocn"]],
        },
    },
    "ev.saturation": {
        "label": "pomiar saturacji",
        "observations": {"parameter_id": "par.spo2"},
    },
    "ev.incision": {
        "label": "nacięcie skóry",
        "observations": {"parameter_id": "par.zdarzenie", "stems": [["nacię"]]},
    },
}


def found(model: CaseModel, events: dict[str, dict[str, Any]] = EVENTS) -> dict[str, Occurrences]:
    index = CaseIndex.of(model)
    result = {}
    for event_id, raw in events.items():
        event = Event.model_validate(raw)
        result[event_id] = occurrences(index, match_event(index, event_id, event), event.label)
    return result


def entry(cls: type, **fields: Any) -> Any:
    return cls.model_validate({"text_sha256": H, **fields})


INTERVAL = entry(
    IntervalEntry,
    kind="interval",
    **{"from": "ev.call"},
    to="ev.assessment",
    within_minutes=30,
    limit_from="clause",
)
TRIGGERED = entry(
    IntervalEntry,
    kind="interval",
    trigger="ev.score_mid",
    **{"from": "ev.call"},
    to="ev.assessment",
    within_minutes=30,
    limit_from="clause",
)
BEFORE = entry(
    IntervalEntry,
    kind="interval",
    direction="before",
    **{"from": "ev.antibiotic"},
    to="ev.incision",
    within_minutes=60,
    horizon_minutes=120,
    limit_from="clause",
)
ORDER = entry(OrderEntry, kind="order", first="ev.culture", then="ev.antibiotic")
PRESENCE = entry(
    PresenceEntry,
    kind="presence",
    trigger="ev.score_high",
    expect="ev.call",
    within_minutes=15,
    limit_from="interpretation",
    limit_word="natychmiast",
    not_checked=["kto powiadomił"],
)
THRESHOLD = entry(
    ThresholdEntry, kind="threshold", subject="ev.night_staff", at_least=3, limit_from="clause"
)
FREQUENCY = entry(
    FrequencyEntry,
    kind="frequency",
    parameter_id="par.news2",
    bands=[{"min": 5, "max": 6, "within_minutes": 60}, {"min": 7, "within_minutes": 30}],
    limit_from="clause",
)

CALL = "Powiadomiono o wyniku próby."
SEEN = "Zbadano pacjenta przy łóżku."


def call(fact_id: str, when: CitedTimeStamp | None, **kw: Any) -> Fact:
    return fact(fact_id, "escalation_call", CALL, when, **kw)


def seen(fact_id: str, when: CitedTimeStamp | None, **kw: Any) -> Fact:
    return fact(fact_id, "consultation", SEEN, when, **kw)


def count(result: ClauseResult, key: str) -> int:
    """A count of the result: only counts that happened are kept."""
    return result.counts.get(key, 0)


def only(result: ClauseResult) -> Any:
    (item,) = result.items
    return item


# --- Times ------------------------------------------------------------------------------------


def test_usable_times_need_both_bounds_and_no_approximation():
    assert when_of(stamp(at(15, 22, 30))) == When(at(15, 21, 30, UTC), at(15, 21, 30, UTC))
    hour = when_of(stamp(at(15, 22, 30), "hour"))
    assert hour is not None
    assert (hour.lo, hour.hi) == (at(15, 22, 0), at(15, 22, 59))
    assert when_of(None) is None
    assert when_of(stamp(None, approximate=True)) is None
    assert when_of(stamp(at(15, 22), "hour", approximate=True)) is None


def test_times_print_on_the_case_clock():
    one = when_of(stamp(at(16, 1, 5)))
    assert one is not None
    assert format_when(one, WARSAW) == "16.03.2026 01:05"
    hour = when_of(stamp(at(16, 1, 5), "hour"))
    assert hour is not None
    assert format_when(hour, WARSAW) == "16.03.2026 01:00\u201301:59"
    day = when_of(stamp(at(16, 1, 5), "day"))
    assert day is not None
    assert format_when(day, WARSAW) == "16.03.2026"


# --- The matcher (§3) ---------------------------------------------------------------------------


def match(model: CaseModel, event_id: str, *, guard: bool = True) -> EventMatch:
    index = CaseIndex.of(model)
    return match_event(index, event_id, Event.model_validate(EVENTS[event_id]), guard=guard)


@pytest.mark.parametrize(
    ("text", "outcome"),
    [
        ("Powiadomiono o wyniku próby.", "match"),
        ("POWIADOMIONO o wyniku.", "match"),  # folded
        ("Wezwano do pacjenta.", "match"),
        ("Lekarza nie wezwano.", "refused"),
        ("Brak powiadomienia o wyniku.", "refused"),
        ("Bez powiadomienia.", "refused"),
        ("Nie a b powiadomiono.", "refused"),  # three words before: guarded
        ("Nie a b c powiadomiono.", "match"),  # four words before: not guarded
        ("Niepowiadomiony o wyniku.", "none"),  # a stem starts a word, never inside one
        ("Zapowiadano zmianę.", "none"),
        ("Powiadomiono o wyniku, nie zmieniono leczenia.", "match"),
        # A3 rework: the guard stops at the end of a sentence clause (sentences of this test).
        ("Bez poprawy, wezwano do pacjenta.", "match"),
        ("Brak poprawy; wezwano do pacjenta.", "match"),
        ("Brak poprawy: wezwano do pacjenta.", "match"),
        ("Brak poprawy \u2013 wezwano do pacjenta.", "match"),
        ("Bez zmian \u2014 wezwano do pacjenta.", "match"),
        ("Bez zmian - wezwano do pacjenta.", "match"),
        ("Bez poprawy. Wezwano do pacjenta.", "match"),
        ("Bez poprawy! Wezwano do pacjenta.", "match"),
        ("Brak tel. wezwania do pacjenta.", "refused"),  # an abbreviation's dot ends nothing
        ("Nie-wezwanie do pacjenta.", "refused"),  # a hyphen inside a word ends no clause
        ("Pacjent spokojny, nie wezwano do pacjenta.", "refused"),
    ],
)
def test_stems_start_words_and_the_guard_refuses_a_negated_hit(text, outcome):
    got = match(case([fact("f1", "escalation_call", text, stamp(at(15, 22)))]), "ev.call")
    assert (got.fact_ids, got.refused_fact_ids) == {
        "match": (("f1",), ()),
        "refused": ((), ("f1",)),
        "none": ((), ()),
    }[outcome]


def test_the_guard_keeps_a_match_after_a_negated_clause():
    """The typing review's sentence: "Bez poprawy, lekarz zbadał" keeps its match."""
    model = case(
        [seen("f1", None), fact("f2", "consultation", "Bez poprawy, lekarz zbadał pacjenta.")]
    )
    got = match(model, "ev.assessment")
    assert (got.fact_ids, got.refused_fact_ids) == (("f1", "f2"), ())
    negated = case([fact("f3", "consultation", "Lekarz nie zbadał pacjenta, bez poprawy.")])
    assert match(negated, "ev.assessment").refused_fact_ids == ("f3",)


def test_every_stem_group_must_hit_and_one_negated_group_refuses():
    model = case(
        [
            fact("f1", "other", "Na dyżurze nocnym były 2 osoby.", None),
            fact("f2", "other", "Na dyżurze dziennym były 4 osoby.", None),
            fact("f3", "other", "Dyżur, ale nie nocny.", None),
        ]
    )
    got = match(model, "ev.night_staff")
    assert (got.fact_ids, got.refused_fact_ids) == (("f1",), ("f3",))
    loose = match(model, "ev.night_staff", guard=False)  # stage 2's prefilter
    assert loose.fact_ids == ("f1", "f3")


def test_kinds_and_statuses_select_and_not_done_never_matches():
    model = case(
        [
            call("f1", stamp(at(15, 22))),
            call("f2", stamp(at(15, 22)), status="not_done"),
            call("f3", stamp(at(15, 22)), status=None),  # counts as unknown
            fact("f4", "documentation_act", CALL, stamp(at(15, 22))),  # kind not listed
            call("f5", stamp(at(15, 22)), status="planned"),
        ]
    )
    got = match(model, "ev.call")
    assert got.fact_ids == ("f1", "f3")
    assert got.refused_fact_ids == ()


def test_observation_selectors_read_bands_and_value_words():
    model = case(
        observations=[
            obs("o1", "par.news2", "7", at(15, 22)),
            obs("o2", "par.news2", "6", at(15, 22, 30)),
            obs("o3", "par.news2", "—", at(15, 23)),
            obs("o4", "par.temp", "8", at(15, 23)),
            obs("o5", "par.zdarzenie", "nacięcie skóry", at(16, 11, 50)),
            obs("o6", "par.zdarzenie", "nie wykonano nacięcia", at(16, 12)),
            obs("o7", "par.spo2", "—", at(16, 12)),
            obs("o8", "par.spo2", "94", at(16, 12)),
        ]
    )
    assert match(model, "ev.score_high").observation_ids == ("o1",)
    assert match(model, "ev.score_mid").observation_ids == ("o2",)
    incision = match(model, "ev.incision")
    assert (incision.observation_ids, incision.refused_observation_ids) == (("o5",), ("o6",))
    assert match(model, "ev.saturation").observation_ids == ("o8",)  # „—” is no event


@pytest.mark.parametrize(
    ("value", "number"),
    [
        ("37,4", Decimal("37.4")),
        ("6", Decimal(6)),
        ("-200", Decimal(-200)),
        ("\u2212200", Decimal(-200)),
        ("—", None),
        ("120/80", None),
        ("brak", None),
    ],
)
def test_a_cell_reads_as_one_number(value, number):
    assert cell_number(value) == number


def test_a_statement_gives_its_plain_numbers_only():
    text = "Dnia 15.03.2026 o 22:30 (15.03) były 2 osoby na 30 łóżek."
    assert statement_numbers(text) == (Decimal(2), Decimal(30))


def test_linked_facts_are_one_occurrence_and_not_done_adds_nothing():
    model = case(
        [
            call("f1", None, links=[("f2", "same_event_as")]),
            fact("f2", "documentation_act", "Wpis o powiadomieniu.", stamp(at(15, 22, 30))),
            fact("f3", "escalation_call", CALL, stamp(at(15, 21)), status="not_done"),
            call("f4", stamp(at(15, 23)), links=[("f3", "same_event_as")]),
        ]
    )
    calls = found(model)["ev.call"]
    assert [(o.anchor_id, o.fact_ids) for o in calls.timed] == [
        ("f1", ("f1", "f2")),  # untimed f1 takes f2's time
        ("f4", ("f4",)),  # the not_done member lends no id and no time
    ]
    assert calls.untimed == ()
    hand_built = EventMatch("ev.call", fact_ids=("f3",))
    assert occurrences(CaseIndex.of(model), hand_built, "x").timed == ()


def test_a_contradiction_is_one_occurrence_with_a_range():
    model = case(
        [
            call("f1", stamp(at(16, 0, 50)), links=[("f2", "contradicts")]),
            call("f2", stamp(at(16, 1, 5))),
        ]
    )
    (one,) = found(model)["ev.call"].timed
    assert one.fact_ids == ("f1", "f2")
    assert one.when == When(at(15, 23, 50, UTC), at(16, 0, 5, UTC))


def test_untimed_and_approximate_occurrences_are_kept_apart():
    model = case([call("f1", None), call("f2", stamp(None, approximate=True))])
    calls = found(model)["ev.call"]
    assert calls.timed == ()
    assert [(o.anchor_id, o.approximate) for o in calls.untimed] == [("f1", False), ("f2", True)]


# --- interval (§4) ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("then", "minutes"),
    [(at(15, 23, 20), 50), (at(15, 23, 1), 31)],
)
def test_interval_over_the_limit_is_a_departure(then, minutes):
    model = case([call("f1", stamp(at(15, 22, 30))), seen("f2", stamp(then))])
    item = only(check_interval("ST-PR-78.1.2", INTERVAL, found(model)))
    assert isinstance(item, IntervalItem)
    assert (item.anchor_id, item.minutes, item.limit) == ("f1", Minutes(minutes, minutes), 30)
    assert item.evidence.fact_ids == ("f1", "f2")
    assert item.evidence.context_ids == ()


@pytest.mark.parametrize("then", [at(15, 23, 0), at(15, 22, 30), at(15, 22, 45)])
def test_interval_within_the_limit_is_no_departure(then):
    model = case([call("f1", stamp(at(15, 22, 30))), seen("f2", stamp(then))])
    result = check_interval("ST-PR-78.1.2", INTERVAL, found(model))
    assert result.items == ()
    assert count(result, "within") == 1


def test_interval_without_a_trigger_measures_from_the_first_from_only():
    """The typing's reading (step A2): no trigger, one anchor, the earliest timed ``from``."""
    model = case(
        [
            call("f1", None),  # untimed: opens nothing, counted
            call("f2", stamp(at(15, 22, 30))),
            call("f3", stamp(at(15, 23, 0))),  # later: never judged, though 40 min would depart
            seen("f4", stamp(at(15, 23, 40))),
        ]
    )
    result = check_interval("ST-PR-78.1.2", INTERVAL, found(model))
    item = only(result)
    assert (item.anchor_id, item.minutes) == ("f2", Minutes(70, 70))
    assert (count(result, "later_from"), count(result, "untimed")) == (1, 1)


def test_interval_after_each_trigger_and_triggers_on_one_from_give_one_item():
    model = case(
        [
            call("f1", stamp(at(15, 22, 45))),
            call("f2", stamp(at(16, 4, 0))),
            seen("f3", stamp(at(16, 4, 50))),
        ],
        [
            obs("o1", "par.news2", "6", at(15, 22, 20)),
            obs("o2", "par.news2", "5", at(15, 22, 40)),
            obs("o3", "par.news2", "6", at(16, 3, 50)),
        ],
    )
    result = check_interval("ST-PR-78.1.3", TRIGGERED, found(model))
    # f1: the assessment at 4:50 is 6 h 5 min after it, past the horizon: an absence.
    assert [(i.anchor_id, i.form) for i in result.items] == [("f1", "absence"), ("f2", "interval")]
    assert result.items[0].evidence.observation_ids == ("o1", "o2")
    assert result.items[1].evidence.observation_ids == ("o3",)
    assert [[i.anchor_id for i in e] for e in episodes(result.items, result.horizon)] == [
        ["f1", "f2"]  # 22:20 and 3:50 lie within one horizon of 6 h
    ]


def unbounded(cls: type, **fields: Any) -> Any:
    """An entry past the loader's 14-day bound, as a typing that bypassed the loader holds."""
    return cls.model_construct(text_sha256=H, limit_from="clause", **fields)


def test_minutes_past_any_date_are_held_at_the_ends_of_time():
    """The loader bounds minutes at 14 days; the checks must not overflow even without it."""
    huge = 10**15
    when = When(at(15, 22, 0, UTC), at(15, 22, 0, UTC))
    assert when.plus(huge) == datetime.max.replace(tzinfo=UTC)
    assert when.minus(huge) == datetime.min.replace(tzinfo=UTC)
    wide = unbounded(
        IntervalEntry,
        kind="interval",
        direction="after",
        trigger=None,
        from_="ev.call",
        to="ev.assessment",
        within_minutes=huge,
        horizon_minutes=huge,
    )
    model = case([call("f1", stamp(at(15, 22, 30))), seen("f2", stamp(at(15, 23, 30)))])
    assert count(check_interval("ST-PR-78.1.2", wide, found(model)), "within") == 1
    absent = check_interval("ST-PR-78.1.2", wide, found(case([call("f1", stamp(at(15, 22)))])))
    assert [i.form for i in absent.items] == ["absence"]
    presence = unbounded(
        PresenceEntry,
        kind="presence",
        trigger="ev.score_high",
        expect="ev.call",
        within_minutes=huge,
        horizon_minutes=huge,
    )
    triggered = case(observations=[score("o1", "9", at(15, 23)), score("o2", "9", at(16, 1))])
    result = check_presence("ST-PR-78.1.1", presence, found(triggered))
    assert len(episodes(result.items, result.horizon)) == 1
    back = unbounded(
        IntervalEntry,
        kind="interval",
        direction="before",
        trigger=None,
        from_="ev.antibiotic",
        to="ev.incision",
        within_minutes=huge,
        horizon_minutes=huge,
    )
    before = case([antibiotic("f1", at(16, 9))], [incision(at(16, 11, 50))])
    assert count(check_interval("ST-PR-78.2.3", back, found(before)), "within") == 1


def test_interval_takes_the_first_to_after_the_from():
    model = case(
        [
            seen("f0", stamp(at(15, 22, 0))),  # before the call: not looked at
            call("f1", stamp(at(15, 22, 30))),
            seen("f2", stamp(at(15, 22, 50))),
            seen("f3", stamp(at(15, 23, 50))),
        ]
    )
    result = check_interval("ST-PR-78.1.2", INTERVAL, found(model))
    assert (result.items, count(result, "within")) == ((), 1)


def test_interval_with_no_to_is_an_absence_naming_untimed_matches_as_context():
    model = case(
        [
            call("f1", stamp(at(15, 22, 30))),
            seen("f2", None),
            seen("f3", stamp(at(16, 5, 0))),  # 6.5 h later: past the default horizon
        ]
    )
    item = only(check_interval("ST-PR-78.1.2", INTERVAL, found(model)))
    assert isinstance(item, AbsenceItem)
    assert (item.anchor_id, item.window, item.untimed, item.later) == ("f1", 30, 1, None)
    assert item.evidence.fact_ids == ("f1", "f2")
    assert item.evidence.context_ids == ("f2",)


def test_an_untimed_from_opens_no_window():
    model = case([call("f1", None), seen("f2", stamp(at(15, 23)))])
    result = check_interval("ST-PR-78.1.2", INTERVAL, found(model))
    assert result.items == ()
    assert count(result, "untimed") == 1


def test_a_trigger_opens_the_window_and_triggers_share_their_from():
    model = case(
        [call("f1", stamp(at(15, 22, 45))), seen("f2", stamp(at(16, 0, 50)))],
        [obs("o1", "par.news2", "6", at(15, 22, 20)), obs("o2", "par.news2", "5", at(15, 22, 40))],
    )
    item = only(check_interval("ST-PR-78.1.3", TRIGGERED, found(model)))
    assert isinstance(item, IntervalItem)
    assert item.anchor_id == "f1"
    assert item.minutes == Minutes(125, 125)  # over midnight
    assert item.at == When(at(15, 21, 20, UTC), at(15, 21, 20, UTC))
    assert item.evidence.observation_ids == ("o1", "o2")
    assert item.evidence.fact_ids == ("f1", "f2")


def test_a_trigger_with_no_from_within_the_horizon_is_counted():
    model = case(
        [call("f1", stamp(at(16, 6, 0)))],  # 7 h 40 min later
        [obs("o1", "par.news2", "6", at(15, 22, 20))],
    )
    result = check_interval("ST-PR-78.1.3", TRIGGERED, found(model))
    assert (result.items, count(result, "no_from")) == ((), 1)


def test_a_contradiction_gives_a_range_of_minutes():
    model = case(
        [
            call("f1", stamp(at(16, 0, 50)), links=[("f2", "contradicts")]),
            call("f2", stamp(at(16, 1, 5))),
            seen("f3", stamp(at(16, 2, 40))),
        ]
    )
    interval = entry(
        IntervalEntry,
        kind="interval",
        **{"from": "ev.call"},
        to="ev.assessment",
        within_minutes=60,
        limit_from="clause",
    )
    item = only(check_interval("ST-PR-78.1.2", interval, found(model)))
    assert item.minutes == Minutes(95, 110)
    text = statement("ST-PR-78.1.2", interval, [item], WARSAW)
    assert text == (
        "Między: powiadomienie o wyniku próby (16.03.2026 00:50\u201301:05) a: ocena stanu przy"
        " łóżku (16.03.2026 02:40) upłynęło od 95 do 110 min; ST-PR-78.1.2 podaje 60 min."
    )


def test_a_contradiction_that_straddles_the_limit_is_not_decidable():
    model = case(
        [
            call("f1", stamp(at(16, 0, 50)), links=[("f2", "contradicts")]),
            call("f2", stamp(at(16, 1, 30))),
            seen("f3", stamp(at(16, 1, 45))),
        ]
    )
    result = check_interval("ST-PR-78.1.2", INTERVAL, found(model))
    assert (result.items, count(result, "not_decidable")) == ((), 1)


@pytest.mark.parametrize("precision", ["hour", "day"])
def test_a_coarse_time_that_could_be_within_is_not_decidable(precision):
    model = case([call("f1", stamp(at(15, 22, 50))), seen("f2", stamp(at(15, 23, 10), precision))])
    result = check_interval("ST-PR-78.1.2", INTERVAL, found(model))
    assert (result.items, count(result, "not_decidable")) == ((), 1)


def test_a_coarse_time_departs_when_every_reading_does():
    model = case([call("f1", stamp(at(15, 21, 10))), seen("f2", stamp(at(15, 23, 10), "hour"))])
    item = only(check_interval("ST-PR-78.1.2", INTERVAL, found(model)))
    assert item.minutes == Minutes(110, 169)


def test_a_clock_change_over_midnight_and_at_the_spring_change():
    midnight = case([call("f1", stamp(at(15, 23, 50))), seen("f2", stamp(at(16, 0, 25)))])
    item = only(check_interval("ST-PR-78.1.2", INTERVAL, found(midnight)))
    assert item.minutes == Minutes(35, 35)
    # 29.03.2026: 2:00 CET becomes 3:00 CEST; 1:50 to 3:10 on the clock is 20 minutes.
    spring = case(
        [
            call("f1", stamp(at(29, 1, 50, CET))),
            seen("f2", stamp(at(29, 3, 10, CEST))),
        ]
    )
    within = check_interval("ST-PR-78.1.2", INTERVAL, found(spring))
    assert (within.items, count(within, "within")) == ((), 1)
    tight = entry(
        IntervalEntry,
        kind="interval",
        **{"from": "ev.call"},
        to="ev.assessment",
        within_minutes=15,
        limit_from="clause",
    )
    item = only(check_interval("ST-PR-78.1.2", tight, found(spring)))
    assert item.minutes == Minutes(20, 20)
    assert statement("ST-PR-78.1.2", tight, [item], WARSAW) == (
        "Między: powiadomienie o wyniku próby (29.03.2026 01:50, czas zimowy) a: ocena stanu"
        " przy łóżku (29.03.2026 03:10, czas letni) upłynęło 20 min; ST-PR-78.1.2 podaje 15 min."
    )


# --- interval, before ----------------------------------------------------------------------------


def antibiotic(fact_id: str, when: datetime) -> Fact:
    return fact(fact_id, "administration", "Podano antybiotyk dożylnie.", stamp(when))


def incision(when: datetime) -> Observation:
    return obs("o-cut", "par.zdarzenie", "nacięcie skóry", when)


@pytest.mark.parametrize(
    ("given", "verdict"),
    [
        ([at(16, 10, 20)], ("departure", 90)),
        ([at(16, 11, 0)], ("within", None)),
        ([at(16, 9, 30), at(16, 11, 10)], ("within", None)),  # the latest one counts
        ([at(16, 9, 0)], ("no_from", None)),  # 170 min before: past the 120 min horizon
        ([], ("no_from", None)),  # no antibiotic at all: a missing act is not "too early"
        ([at(16, 12, 0)], ("from_after", None)),  # after the incision: an order question
    ],
)
def test_interval_before(given, verdict):
    facts = [antibiotic(f"f{i}", moment) for i, moment in enumerate(given)]
    result = check_interval("ST-PR-78.2.3", BEFORE, found(case(facts, [incision(at(16, 11, 50))])))
    code, minutes = verdict
    if code == "departure":
        item = only(result)
        assert (item.anchor_id, item.minutes) == ("o-cut", Minutes(minutes, minutes))
        assert item.evidence.ids == ("f0", "o-cut")
    else:
        assert (result.items, count(result, code)) == ((), 1)


# --- order --------------------------------------------------------------------------------------


def culture(fact_id: str, when: CitedTimeStamp | None) -> Fact:
    return fact(fact_id, "procedure", "Pobrano posiew krwi.", when)


@pytest.mark.parametrize(
    ("first", "key"),
    [
        (stamp(at(16, 2, 0)), "within"),
        (stamp(at(16, 2, 40)), "not_decidable"),  # the same minute: the order is unknown
        (stamp(at(16, 2, 10), "hour"), "not_decidable"),
        (stamp(at(16, 9, 0)), "beyond_horizon"),
        (None, "first_untimed"),
    ],
)
def test_order_without_a_departure(first, key):
    model = case([antibiotic("f1", at(16, 2, 40)), culture("f2", first)])
    result = check_order("ST-PR-78.1.4", ORDER, found(model))
    assert (result.items, count(result, key)) == ((), 1)


def test_order_with_a_missing_end_gives_no_candidate():
    no_first = check_order("ST-PR-78.1.4", ORDER, found(case([antibiotic("f1", at(16, 2, 40))])))
    assert (no_first.items, count(no_first, "no_first")) == ((), 1)
    no_then = check_order("ST-PR-78.1.4", ORDER, found(case([culture("f1", stamp(at(16, 2)))])))
    assert (no_then.items, dict(no_then.counts)) == ((), {"departure": 0})
    untimed_then = case([fact("f1", "administration", "Podano antybiotyk."), culture("f2", None)])
    result = check_order("ST-PR-78.1.4", ORDER, found(untimed_then))
    assert (result.items, count(result, "untimed")) == ((), 1)


def test_order_names_an_untimed_first_as_context_and_never_lets_it_rescue():
    model = case(
        [
            antibiotic("f1", at(16, 2, 40)),
            culture("f2", None),  # could have been earlier: unknowable, so context only
            culture("f3", stamp(at(16, 4, 25))),
        ]
    )
    item = only(check_order("ST-PR-78.1.4", ORDER, found(model)))
    assert isinstance(item, OrderItem)
    assert (item.untimed, item.evidence.fact_ids, item.evidence.context_ids) == (
        1,
        ("f1", "f3", "f2"),
        ("f2",),
    )
    assert statement("ST-PR-78.1.4", ORDER, [item], WARSAW).endswith(
        "\nNie uwzględniono zapisów bez czasu: pobranie posiewu, liczba: 1."
    )


def test_order_a_then_certainly_before_the_first_first_is_a_departure():
    model = case(
        [
            antibiotic("f1", at(16, 2, 40)),
            culture("f2", stamp(at(16, 4, 25))),
            culture("f3", stamp(at(16, 5, 0))),
            antibiotic("f4", at(16, 6, 0)),  # after the first culture: kept
        ]
    )
    result = check_order("ST-PR-78.1.4", ORDER, found(model))
    item = only(result)
    assert isinstance(item, OrderItem)
    assert (item.anchor_id, item.minutes, item.evidence.ids) == (
        "f1",
        Minutes(105, 105),
        ("f1", "f2"),
    )
    assert count(result, "within") == 1
    assert statement("ST-PR-78.1.4", ORDER, [item], WARSAW) == (
        "Czas czynności „podanie antybiotyku” (16.03.2026 02:40) jest wcześniejszy niż czas"
        " czynności „pobranie posiewu” (16.03.2026 04:25); ST-PR-78.1.4 podaje odwrotną"
        " kolejność."
    )


# --- presence ------------------------------------------------------------------------------------


def score(observation_id: str, value: str, when: datetime) -> Observation:
    return obs(observation_id, "par.news2", value, when)


@pytest.mark.parametrize(
    ("calls", "key"),
    [
        ([stamp(at(15, 23, 50))], "within"),
        ([stamp(at(15, 23, 40))], "within"),
        ([stamp(at(15, 23, 10), "hour")], "not_decidable"),
    ],
)
def test_presence_without_a_departure(calls, key):
    facts = [call(f"f{i}", moment) for i, moment in enumerate(calls)]
    result = check_presence(
        "ST-PR-78.1.1", PRESENCE, found(case(facts, [score("o1", "9", at(15, 23, 40))]))
    )
    assert (result.items, count(result, key)) == ((), 1)


def test_presence_absence_names_the_first_later_record_and_the_untimed_ones():
    model = case(
        [
            call("f0", stamp(at(15, 23, 30))),  # before the trigger: no use
            call("f1", stamp(at(16, 0, 30))),
            call("f2", None),
            fact("f3", "escalation_call", "Anestezjologa nie wezwano.", None),  # refused
        ],
        [score("o1", "9", at(15, 23, 40))],
    )
    item = only(check_presence("ST-PR-78.1.1", PRESENCE, found(model)))
    assert isinstance(item, AbsenceItem)
    assert (item.anchor_id, item.window, item.untimed) == ("o1", 15, 1)
    assert item.later is not None
    assert item.later_minutes == Minutes(50, 50)
    assert item.evidence.observation_ids == ("o1",)
    assert item.evidence.fact_ids == ("f1", "f2")
    assert item.evidence.context_ids == ("f2",)
    assert statement("ST-PR-78.1.1", PRESENCE, [item], WARSAW) == "\n".join(
        [
            "W wyodrębnionych faktach nie znaleziono zapisu: powiadomienie o wyniku próby w ciągu"
            " 15 min od: wynik próby 7 lub więcej (15.03.2026 23:40).",
            "Pierwszy późniejszy zapis: powiadomienie o wyniku próby (16.03.2026 00:30), 50 min"
            " od: wynik próby 7 lub więcej.",
            "Nie uwzględniono zapisów bez czasu: powiadomienie o wyniku próby, liczba: 1.",
            "Dotyczy wyodrębnionych faktów, nie samego przebiegu opieki.",
            "Przyjęto 15 min jako „natychmiast”.",
            "Nie sprawdzono: kto powiadomił.",
        ]
    )


FAMILY_EVENTS: dict[str, dict[str, Any]] = {
    "ev.death": {
        "label": "stwierdzenie zgonu",
        "facts": {"kinds": ["death"], "statuses": ["done", "unknown"]},
    },
    "ev.family": {
        "label": "powiadomienie rodziny",
        "facts": {
            "kinds": ["communication_with_family", "death"],
            "statuses": ["done", "unknown"],
            "stems": [["rodzin"], ["powiadom", "poinform"]],
        },
    },
}
FAMILY = entry(
    PresenceEntry,
    kind="presence",
    trigger="ev.death",
    expect="ev.family",
    within_minutes=60,
    limit_from="interpretation",
    limit_word="niezwłocznie",
)
DEATH = "Stwierdzono zgon. Rodzinę powiadomiono."


def family(fact_id: str, when: datetime) -> Fact:
    return fact(fact_id, "communication_with_family", "Poinformowano rodzinę.", stamp(when))


def test_presence_counts_an_expected_record_at_the_triggers_own_minute():
    model = case(
        [
            fact("f1", "death", "Stwierdzono zgon.", stamp(at(16, 3, 40))),
            family("f2", at(16, 3, 40)),
        ]
    )
    result = check_presence("ST-PR-78.7.2", FAMILY, found(model, FAMILY_EVENTS))
    assert (result.items, count(result, "within")) == ((), 1)


def test_presence_never_lets_the_trigger_answer_itself():
    """The death fact that also says "Rodzinę powiadomiono" is not the notification: it is
    named as context, and the later notification at 7:30 is what the statement names."""
    alone = case([fact("f1", "death", DEATH, stamp(at(16, 3, 40)))])
    item = only(check_presence("ST-PR-78.7.2", FAMILY, found(alone, FAMILY_EVENTS)))
    assert isinstance(item, AbsenceItem)
    assert (item.anchor_id, item.later, item.evidence.context_ids) == ("f1", None, ("f1",))
    later = case([fact("f1", "death", DEATH, stamp(at(16, 3, 40))), family("f2", at(16, 7, 30))])
    item = only(check_presence("ST-PR-78.7.2", FAMILY, found(later, FAMILY_EVENTS)))
    assert item.later_minutes == Minutes(230, 230)
    assert item.evidence.fact_ids == ("f1", "f2")


def test_an_interval_end_shared_with_its_start_is_context_not_a_measurement():
    both = fact("f1", "consultation", "Wezwany lekarz zbadał pacjenta.", stamp(at(15, 23, 0)))
    item = only(check_interval("ST-PR-78.1.2", INTERVAL, found(case([both]))))
    assert isinstance(item, AbsenceItem)
    assert item.evidence.context_ids == ("f1",)
    measured = case([both, seen("f2", stamp(at(15, 23, 20)))])
    assert count(check_interval("ST-PR-78.1.2", INTERVAL, found(measured)), "within") == 1


def test_presence_negated_only_is_an_absence():
    model = case(
        [fact("f1", "escalation_call", "Nie wezwano do pacjenta.", stamp(at(15, 23, 45)))],
        [score("o1", "9", at(15, 23, 40))],
    )
    item = only(check_presence("ST-PR-78.1.1", PRESENCE, found(model)))
    assert isinstance(item, AbsenceItem)
    assert item.evidence.ids == ("o1",)


# --- threshold -----------------------------------------------------------------------------------


NIGHT_SHIFT = stamp(at(16, 1, 0))


def staff(fact_id: str, text: str, when: CitedTimeStamp | None = NIGHT_SHIFT, **kw: Any) -> Fact:
    return fact(fact_id, "other", text, when, **kw)


@pytest.mark.parametrize(
    ("facts", "key"),
    [
        ([staff("f1", "Na dyżurze nocnym były 3 osoby.")], "within"),
        ([staff("f1", "Na dyżurze nocnym były dwie osoby.")], "no_number"),
        ([staff("f1", "Na dyżurze nocnym 2 osoby na 30 łóżek.")], "ambiguous_number"),
        (
            [
                staff("f1", "Na dyżurze nocnym były 2 osoby.", links=[("f2", "contradicts")]),
                staff("f2", "Na dyżurze nocnym były 3 osoby."),
            ],
            "not_decidable",
        ),
    ],
)
def test_threshold_without_a_departure(facts, key):
    result = check_threshold(
        "ST-PR-78.1.5", THRESHOLD, found(case(facts)), CaseIndex.of(case(facts))
    )
    assert (result.items, count(result, key)) == ((), 1)


def test_threshold_below_at_least_is_a_departure_and_untimed_facts_are_context():
    """Second rework: design note §4, only timed events count. An untimed fact with a number
    never decides a threshold; it is named as context of the timed one's candidate."""
    untimed = staff("f0", "Na dyżurze nocnym była 1 osoba.", when=None)
    alone = case([untimed])
    result = check_threshold("ST-PR-78.1.5", THRESHOLD, found(alone), CaseIndex.of(alone))
    assert (result.items, count(result, "untimed")) == ((), 1)
    model = case([staff("f1", "Na dyżurze nocnym były 2 osoby."), untimed])
    item = only(check_threshold("ST-PR-78.1.5", THRESHOLD, found(model), CaseIndex.of(model)))
    assert isinstance(item, ThresholdItem)
    assert (item.anchor_id, item.low, item.high, item.untimed) == ("f1", 2, 2, 1)
    assert item.evidence.context_ids == ("f0",)
    assert statement("ST-PR-78.1.5", THRESHOLD, [item], WARSAW) == (
        "Obsada dyżuru nocnego (16.03.2026 01:00): 2; ST-PR-78.1.5 podaje co najmniej 3.\n"
        "Nie uwzględniono zapisów bez czasu: obsada dyżuru nocnego, liczba: 1."
    )


def test_threshold_on_observations_and_on_a_range():
    at_most = entry(
        ThresholdEntry, kind="threshold", subject="ev.saturation", at_least=90, limit_from="clause"
    )
    model = case(
        observations=[
            obs("o1", "par.spo2", "88", at(15, 22)),
            obs("o2", "par.spo2", "95", at(15, 23)),
        ]
    )
    result = check_threshold("ST-PR-78.1.5", at_most, found(model), CaseIndex.of(model))
    item = only(result)
    assert (item.anchor_id, item.low) == ("o1", Decimal(88))
    assert count(result, "within") == 1
    assert statement("ST-PR-78.1.5", at_most, [item], WARSAW) == (
        "Pomiar saturacji (15.03.2026 22:00): 88; ST-PR-78.1.5 podaje co najmniej 90."
    )
    ranged = [
        staff("f1", "Na dyżurze nocnym była 1 osoba.", links=[("f2", "contradicts")]),
        staff("f2", "Na dyżurze nocnym były 2 osoby."),
    ]
    model = case(ranged)
    item = only(check_threshold("ST-PR-78.1.5", THRESHOLD, found(model), CaseIndex.of(model)))
    assert (item.low, item.high) == (1, 2)
    assert "nocnego (16.03.2026 01:00): od 1 do 2;" in statement(
        "ST-PR-78.1.5", THRESHOLD, [item], WARSAW
    )


# --- frequency -----------------------------------------------------------------------------------


def test_frequency_over_the_band_limit_is_a_departure():
    model = case(
        observations=[
            score("o1", "6", at(15, 20, 0)),
            score("o2", "6", at(15, 21, 30)),
            score("o3", "8", at(15, 22, 0)),
            score("o4", "7", at(15, 22, 20)),
            score("o5", "4", at(15, 22, 40)),
        ]
    )
    result = check_frequency("ST-PR-78.1.3", FREQUENCY, CaseIndex.of(model))
    item = only(result)
    assert isinstance(item, FrequencyItem)
    assert (item.anchor_id, item.minutes, item.limit, item.value) == ("o1", Minutes(90, 90), 60, 6)
    assert item.evidence.observation_ids == ("o1", "o2")
    # o2 -> o3 30 min (band 60), o3 -> o4 20, o4 -> o5 20 (band 30): within; o5 in no band.
    assert (count(result, "within"), count(result, "no_band"), count(result, "last_column")) == (
        3,
        1,
        0,
    )
    assert statement("ST-PR-78.1.3", FREQUENCY, [item], WARSAW) == (
        "Między: pomiar: NEWS2 (suma punktów), wartość 6 (15.03.2026 20:00) a: kolejny pomiar"
        " (15.03.2026 21:30) upłynęło 90 min; ST-PR-78.1.3 podaje 60 min."
    )


def test_the_last_column_is_never_judged():
    model = case(observations=[score("o1", "6", at(15, 20)), score("o2", "8", at(15, 22))])
    result = check_frequency("ST-PR-78.1.3", FREQUENCY, CaseIndex.of(model))
    item = only(result)  # 20:00 -> 22:00 is 120 min over 60
    assert item.anchor_id == "o1"
    assert count(result, "last_column") == 1  # 22:00 has no later column at all


def test_a_chart_that_goes_on_without_the_parameter_is_a_departure():
    model = case(
        observations=[
            score("o1", "8", at(15, 22, 0)),
            obs("o2", "par.temp", "37,2", at(15, 22, 20)),  # within 30 min: not enough
            obs("o3", "par.temp", "37,4", at(15, 23, 0)),
            obs("o4", "par.tetno", "88", at(15, 23, 0)),
            obs("o9", "par.temp", "37,0", at(16, 1, 0), source="s01"),  # another chart
        ]
    )
    item = only(check_frequency("ST-PR-78.1.3", FREQUENCY, CaseIndex.of(model)))
    assert isinstance(item, FrequencyItem)
    assert (item.next_at, item.minutes) == (None, None)
    assert item.last_column == When(at(15, 22, 0, UTC), at(15, 22, 0, UTC))
    assert item.evidence.observation_ids == ("o1", "o3", "o4")
    assert statement("ST-PR-78.1.3", FREQUENCY, [item], WARSAW) == (
        "Po: pomiar: NEWS2 (suma punktów), wartość 8 (15.03.2026 22:00), w wyodrębnionych"
        " obserwacjach karty nie znaleziono kolejnego pomiaru w ciągu 30 min; ostatnia kolumna"
        " karty: 15.03.2026 23:00; ST-PR-78.1.3 podaje 30 min."
    )
    within = case(
        observations=[
            score("o1", "8", at(15, 22, 0)),
            obs("o2", "par.temp", "37,2", at(15, 22, 20)),
        ]
    )
    result = check_frequency("ST-PR-78.1.3", FREQUENCY, CaseIndex.of(within))
    assert (result.items, count(result, "last_column")) == ((), 1)


def test_a_blank_or_a_text_is_no_measurement():
    model = case(
        observations=[
            score("o1", "6", at(15, 20)),
            score("o2", "—", at(15, 20, 30)),
            score("o3", "6", at(15, 21, 30)),
        ]
    )
    item = only(check_frequency("ST-PR-78.1.3", FREQUENCY, CaseIndex.of(model)))
    assert item.evidence.observation_ids == ("o1", "o3")


# --- episodes (§4) -----------------------------------------------------------------------------


def test_triggers_within_one_horizon_are_one_episode():
    rounds = [score(f"o{i}", "8", at(15, 20) + timedelta(minutes=30 * i)) for i in range(6)]
    late = score("o9", "8", at(16, 3, 0))  # 7 h after the first: a new episode
    model = case(observations=[*rounds, late])
    result = check_presence("ST-PR-78.1.1", PRESENCE, found(model))
    assert len(result.items) == 7
    merged = episodes(result.items, result.horizon)
    assert [[i.anchor_id for i in e] for e in merged] == [[f"o{i}" for i in range(6)], ["o9"]]
    text = statement("ST-PR-78.1.1", PRESENCE, merged[0], WARSAW)
    assert text.count("nie znaleziono zapisu") == 6
    assert text.count("Dotyczy wyodrębnionych faktów") == 1


def test_untimed_items_are_episodes_of_their_own():
    def untimed(anchor: str) -> GridItem:
        evidence = Evidence(observation_ids=(anchor,))
        return GridItem(anchor, None, evidence, "unsigned", "Karta zleceń lekarskich", "s02")

    assert [[i.anchor_id for i in e] for e in episodes([untimed("x1"), untimed("x0")], 360)] == [
        ["x0"],
        ["x1"],
    ]


def test_a_long_episode_lists_its_first_items_and_counts_the_rest():
    rounds = [score(f"o{i:02}", "8", at(15, 20) + timedelta(minutes=10 * i)) for i in range(15)]
    result = check_presence("ST-PR-78.1.1", PRESENCE, found(case(observations=rounds)))
    (episode,) = episodes(result.items, result.horizon)
    text = statement("ST-PR-78.1.1", PRESENCE, episode, WARSAW)
    assert text.count("nie znaleziono zapisu") == 12
    assert "Pozostałe pozycje tego epizodu: 3." in text


def test_a_statement_keeps_room_for_stage_2_however_long_the_episode():
    padded = {k: {**v, "label": v["label"] + " " + "x" * 180} for k, v in EVENTS.items()}
    rounds = [score(f"o{i:02}", "8", at(15, 20) + timedelta(minutes=20 * i)) for i in range(12)]
    # Each call 16 min after its trigger: outside the 15 min window, named as the later record.
    calls = [call(f"f{i:02}", stamp(at(15, 20, 16) + timedelta(minutes=20 * i))) for i in range(12)]
    model = case([*calls, call("fu", None)], rounds)
    result = check_presence("ST-PR-78.1.1", PRESENCE, found(model, padded))
    (episode,) = episodes(result.items, result.horizon)
    assert len(episode) == 12
    text = statement("ST-PR-78.1.1", PRESENCE, episode, WARSAW)
    assert len(text) <= LONG_CHARS - STAGE_2_RESERVE
    listed = text.count("nie znaleziono zapisu")
    assert 1 <= listed < 12
    assert f"Pozostałe pozycje tego epizodu: {12 - listed}." in text
    assert text.count("Nie uwzględniono zapisów bez czasu") == 1  # once, not per item
    assert text.endswith("Nie sprawdzono: kto powiadomił.")


# --- grid adapters -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def grids() -> tuple[CaseModel, tuple[GridResult, ...]]:
    loaded = load_case(GRID_FIXTURE)
    results = parse_case(loaded)
    model = CaseModel(
        schema_version=1,
        case_id="case-grids",
        sources=source_stamps(loaded),
        observations=observations_of(results),
    )
    return model, results


def grid_entry(finding: str, **fields: Any) -> GridEntry:
    return entry(GridEntry, kind="grid", finding=finding, **fields)


def test_grid_missed_round_rests_on_the_columns_around_it_and_cites_them(grids):
    model, results = grids
    item = only(
        check_grid("ST-PR-78.1.6", grid_entry("missed_round"), results, CaseIndex.of(model))
    )
    g1 = next(r for r in results if r.source_id == "g1")
    (gap,) = [g for g in g1.gaps if g.kind == "missed_round"]
    assert item.anchor_id == gap.id == "g1.mr.f1.202603151800"
    assert item.source_id == "g1"
    assert gap.before is not None
    assert gap.after is not None
    assert item.evidence.observation_ids == (
        *gap.before.observation_ids,
        *gap.after.observation_ids,
    )
    spec = next(s for s in g1.specs if s.index == gap.spec)
    assert item.evidence.citations == (spec.span, gap.before.time.span, gap.after.time.span)
    text = statement("ST-PR-78.1.6", grid_entry("missed_round"), [item], WARSAW)
    assert text == (
        "Karta obserwacji: w wyodrębnionych danych nie znaleziono zapisu rundy należnej na"
        " 15.03.2026 18:00; najbliższe kolumny: 15.03.2026 14:00 i 15.03.2026 22:00."
    )


def test_grid_not_measured_and_order_checks_from_the_parser(grids):
    model, results = grids
    index = CaseIndex.of(model)
    measured = check_grid("ST-PR-78.1.6", grid_entry("not_measured"), results, index)
    assert [i.anchor_id for i in measured.items] == [
        "g1.nm.odd.202603151000",
        "g1.nm.odd.202603151400",
        "g1.nm.ctk.202603160000",
        "g3.nm.tetno.202603141700",
    ]
    # Not scoped to a document: the fever chart's finding reaches the clause too.
    assert measured.by_source == {
        "g1": {"findings": 3, "departure": 3},
        "g3": {"findings": 1, "departure": 1},
    }
    assert [i.source_id for i in measured.items] == ["g1", "g1", "g1", "g3"]
    assert statement("ST-PR-78.1.6", grid_entry("not_measured"), measured.items[:1], WARSAW) == (
        "Karta obserwacji: w wyodrębnionych danych nie znaleziono pomiaru: częstość oddechów"
        " w rundzie należnej na 15.03.2026 10:00."
    )
    missed = check_grid("ST-PR-78.1.6", grid_entry("not_executed"), results, index)
    assert [i.anchor_id for i in missed.items] == [
        "g2.ne.t1r2.202603152200",
        "g2.ne.t1r5.202603160135",
    ]
    assert statement("ST-PR-78.1.6", grid_entry("not_executed"), missed.items[:1], WARSAW) == (
        "Karta zleceń lekarskich: w wyodrębnionych danych nie znaleziono zapisu wykonania dawki"
        " należnej na 15.03.2026 22:00."
    )
    charted = check_grid("ST-PR-78.1.6", grid_entry("not_charted"), results, index)
    assert charted.items == ()


@pytest.mark.parametrize(("limit", "departs"), [(60, True), (150, False)])
def test_grid_verbal_order_over_its_limit(grids, limit, departs):
    model, results = grids
    verbal = grid_entry(
        "verbal_order", within_minutes=limit, limit_from="interpretation", limit_word="niezwłocznie"
    )
    result = check_grid("ST-PR-78.1.7", verbal, results, CaseIndex.of(model))
    if not departs:
        assert (result.items, count(result, "within")) == ((), 1)
        return
    item = only(result)
    assert (item.anchor_id, item.minutes) == ("g2.vo.t1r4.c3", Minutes(150, 150))
    text = statement("ST-PR-78.1.7", verbal, [item], WARSAW)
    assert text == (
        "Karta zleceń lekarskich: zlecenie ustne z 16.03.2026 01:35 zapisano po 150 min;"
        " ST-PR-78.1.7 podaje 60 min.\nPrzyjęto 60 min jako „niezwłocznie”."
    )


def test_grid_document_types_filter_the_findings_and_count_what_they_leave_out(grids):
    model, results = grids
    index = CaseIndex.of(model)
    ward = grid_entry("not_measured", document_types=["doc.karta_obserwacji"])
    result = check_grid("ST-PR-78.1.6", ward, results, index)
    assert [i.source_id for i in result.items] == ["g1", "g1", "g1"]
    assert result.by_source == {
        "g1": {"findings": 3, "departure": 3},
        "g3": {"findings": 1, "filtered_out": 1},
    }
    assert count(result, "filtered_out") == 1
    fever = grid_entry("missed_round", document_types=["doc.karta_goraczkowa"])
    result = check_grid("ST-PR-78.1.6", fever, results, index)
    assert (result.items, result.by_source) == ((), {"g1": {"findings": 1, "filtered_out": 1}})
    orders = grid_entry("not_executed", document_types=["doc.karta_zlecen_lekarskich"])
    assert len(check_grid("ST-PR-78.1.6", orders, results, index).items) == 2


def test_grid_entry_delay_over_its_limit(grids):
    model, results = grids
    delay = grid_entry("entry_delay", within_minutes=60, limit_from="clause")
    result = check_grid("ST-PR-78.1.6", delay, results, CaseIndex.of(model))
    item = only(result)  # g1's delays are 12, 8, 5, 530, 20 and 10 min
    assert (item.anchor_id, item.minutes, item.source_id) == (
        "g1.t1.r8.c4",
        Minutes(530, 530),
        "g1",
    )
    assert count(result, "within") == 5
    assert result.by_source == {"g1": {"findings": 6, "departure": 1}}
    assert "wprowadzono po 530 min; ST-PR-78.1.6 podaje 60 min." in statement(
        "ST-PR-78.1.6", delay, [item], WARSAW
    )


def order_sheet(*checks: OrderCheck, withheld: int = 0) -> tuple[CaseModel, GridResult]:
    cells = [
        obs("s02.t1.r1.c1", "par.zlec_tresc", "Lek A", at(15, 8)),
        obs("s02.t1.r1.c6.e1", "par.zlec_wykonanie", "8:00 [podpis]", at(15, 8)),
        obs("s02.t1.r1.c6.e2", "par.zlec_wykonanie", "nie podano", at(15, 20)),
    ]
    result = GridResult.model_validate(
        {
            "source_id": "s02",
            "convention": "G2",
            "order_checks": checks,
            "withheld": [{"part": "order", "table": 1, "row": 9, "line": 20}] * withheld,
        }
    )
    return case(observations=cells), result


def order_check(kind: str, cell: str = "s02.t1.r1.c6.e1", **fields: Any) -> OrderCheck:
    return OrderCheck(
        id=f"s02.x.{kind}", kind=kind, order_id="s02.t1.r1.c1", observation_ids=(cell,), **fields
    )


@pytest.mark.parametrize(
    ("kind", "line"),
    [
        ("unsigned", "Karta zleceń lekarskich: wpis wykonania bez podpisu (15.03.2026 08:00)."),
        (
            "execution_without_time",
            "Karta zleceń lekarskich: wpis wykonania bez godziny (15.03.2026 08:00).",
        ),
        (
            "executed_outside_window",
            "Karta zleceń lekarskich: wpis wykonania poza okresem zlecenia (15.03.2026 08:00).",
        ),
        (
            "executed_more_than_once",
            "Karta zleceń lekarskich: więcej niż jeden wpis wykonania zlecenia jednorazowego"
            " (15.03.2026 08:00).",
        ),
        (
            "verbal_unsigned",
            "Karta zleceń lekarskich: zlecenie ustne bez podpisu (15.03.2026 08:00).",
        ),
    ],
)
def test_grid_order_checks_rest_on_the_order_and_its_cells(kind, line):
    model, result = order_sheet(
        order_check(kind), order_check("unsigned" if kind != "unsigned" else "not_executed")
    )
    item = only(check_grid("ST-PR-78.1.6", grid_entry(kind), [result], CaseIndex.of(model)))
    assert item.evidence.observation_ids == ("s02.t1.r1.c1", "s02.t1.r1.c6.e1")
    assert statement("ST-PR-78.1.6", grid_entry(kind), [item], WARSAW) == line


def test_grid_recorded_not_given_counts_only_without_a_reason():
    reason = TextSpan(source_id="s02", char_start=3, char_end=8, quote="wymio")
    model, result = order_sheet(
        order_check("recorded_not_given", "s02.t1.r1.c6.e2"),
        OrderCheck(
            id="s02.rn.2",
            kind="recorded_not_given",
            order_id="s02.t1.r1.c1",
            observation_ids=("s02.t1.r1.c6.e1",),
            reason=reason,
        ),
        withheld=2,
    )
    result_ = check_grid(
        "ST-PR-78.1.6", grid_entry("recorded_not_given"), [result], CaseIndex.of(model)
    )
    item = only(result_)
    assert item.anchor_id == "s02.x.recorded_not_given"
    assert (count(result_, "with_reason"), count(result_, "parts_withheld")) == (1, 2)
    assert statement("ST-PR-78.1.6", grid_entry("recorded_not_given"), [item], WARSAW) == (
        "Karta zleceń lekarskich: wpis o niepodaniu dawki bez zapisanego powodu (15.03.2026 20:00)."
    )


def test_grid_verbal_order_without_a_write_up_time_has_no_minutes():
    model, result = order_sheet(order_check("verbal_order"))
    verbal = grid_entry("verbal_order", within_minutes=60, limit_from="clause")
    found_ = check_grid("ST-PR-78.1.7", verbal, [result], CaseIndex.of(model))
    assert (found_.items, count(found_, "no_minutes")) == ((), 1)


def test_grid_withheld_gaps_are_counted_and_entry_delays_synthetic():
    model = case(observations=[obs("s02.t1.r8.c1", "par.wpisano", "15.03.2026 9:00", at(15, 8))])
    result = GridResult.model_validate(
        {
            "source_id": "s02",
            "convention": "G1",
            "gaps_withheld": True,
            "entry_delays": [EntryDelay(observation_id="s02.t1.r8.c1", minutes=60)],
        }
    )
    index = CaseIndex.of(model)
    gaps = check_grid("ST-PR-78.1.6", grid_entry("missed_round"), [result], index)
    assert (gaps.items, count(gaps, "gaps_withheld")) == ((), 1)
    delays = check_grid(
        "ST-PR-78.1.6",
        grid_entry("entry_delay", within_minutes=60, limit_from="clause"),
        [result],
        index,
    )
    assert (delays.items, count(delays, "within")) == ((), 1)  # 60 is not over 60


def test_every_chart_is_a_convention_of_the_vocabulary():
    assert set(CHARTS) == set(vocabularies().grid.conventions)


# --- The whole stage through the gate -----------------------------------------------------------

PROCEDURE = """---
code: ST-PR-78
title: Próba kontroli
clause_id_rule: "<code>.<number>: the clause printed 1.1. has the id ST-PR-78.1.1"
---

# ST-PR-78 Próba kontroli

## 1. Postępowanie

1.1. Po wyniku próby 7 lub więcej pielęgniarka natychmiast powiadamia lekarza.

1.2. Lekarz ocenia pacjenta w ciągu 30 minut od powiadomienia.

1.3. Przy wyniku 5 lub 6 pomiar powtarza się co godzinę, przy 7 lub więcej co 30 minut.

1.4. Posiew pobiera się przed podaniem antybiotyku.

1.5. Na dyżurze nocnym są co najmniej 3 pielęgniarki.

1.6. Kartę obserwacji wypełnia się w każdej rundzie.

1.7. Zlecenie ustne lekarz zapisuje niezwłocznie w karcie zleceń.

## 2. Zakres

2.1. Procedura dotyczy oddziału próbnego.

2.2. Lekarz opisuje rozmowę z rodziną.

2.3. Antybiotyk podaje się w ciągu 60 minut przed nacięciem skóry.

2.4. Klauzula bez typowania.
"""


@pytest.fixture(scope="module")
def procedures() -> list[Procedure]:
    return [parse_procedure(PROCEDURE, "ST-PR-78-proba.md")]


def clause_entries() -> dict[str, dict[str, Any]]:
    return {
        "ST-PR-78.1.1": {
            "kind": "presence",
            "trigger": "ev.score_high",
            "expect": "ev.call",
            "within_minutes": 15,
            "limit_from": "interpretation",
            "limit_word": "natychmiast",
            "not_checked": ["kto powiadomił"],
        },
        "ST-PR-78.1.2": {
            "kind": "interval",
            "from": "ev.call",
            "to": "ev.assessment",
            "within_minutes": 30,
            "limit_from": "clause",
        },
        "ST-PR-78.1.3": {
            "kind": "frequency",
            "parameter_id": "par.news2",
            "bands": [{"min": 5, "max": 6, "within_minutes": 60}, {"min": 7, "within_minutes": 30}],
            "limit_from": "clause",
        },
        "ST-PR-78.1.4": {"kind": "order", "first": "ev.culture", "then": "ev.antibiotic"},
        "ST-PR-78.1.5": {
            "kind": "threshold",
            "subject": "ev.night_staff",
            "at_least": 3,
            "limit_from": "clause",
        },
        "ST-PR-78.1.6": {"kind": "grid", "finding": "missed_round"},
        "ST-PR-78.1.7": {
            "kind": "grid",
            "finding": "verbal_order",
            "within_minutes": 60,
            "limit_from": "interpretation",
            "limit_word": "niezwłocznie",
        },
        "ST-PR-78.2.1": {"kind": "not_checkable"},
        "ST-PR-78.2.2": {"kind": "needs_reading"},
        "ST-PR-78.2.3": {
            "kind": "interval",
            "direction": "before",
            "from": "ev.antibiotic",
            "to": "ev.incision",
            "within_minutes": 60,
            "horizon_minutes": 120,
            "limit_from": "clause",
        },
    }


def typing_bytes(
    procedures: list[Procedure],
    events: dict[str, dict[str, Any]] = EVENTS,
    clauses: dict[str, dict[str, Any]] | None = None,
) -> bytes:
    hashes = {c.id: clause_text_sha256(c) for p in procedures for c in p.clauses}
    entries = clause_entries() if clauses is None else clauses
    data = {
        "typing_format": 1,
        "events": events,
        "clauses": {cid: {"text_sha256": hashes[cid], **e} for cid, e in entries.items()},
    }
    return yaml.safe_dump(data, allow_unicode=True, sort_keys=False).encode("utf-8")


def night() -> CaseModel:
    """One synthetic night that departs from every checked clause of ST-PR-78 once."""
    return case(
        [
            call("f1", stamp(at(15, 22, 40))),
            seen("f2", stamp(at(15, 23, 30))),
            antibiotic("f3", at(16, 10, 20)),
            culture("f4", stamp(at(16, 11, 0))),
            staff("f5", "Na dyżurze nocnym były 2 osoby."),
            fact("f6", "escalation_call", "Lekarza nie wezwano.", None),
        ],
        [
            score("o1", "6", at(15, 20, 0)),
            score("o2", "6", at(15, 21, 30)),
            score("o3", "8", at(15, 22, 0)),
            score("o4", "7", at(15, 22, 20)),
            obs("o5", "par.temp", "37,2", at(15, 23, 0)),
            incision(at(16, 11, 50)),
        ],
    )


def run(
    model: CaseModel,
    procedures: list[Procedure],
    raw: bytes | None = None,
    grids: Sequence[GridResult] = (),
    **kw: Any,
) -> Any:
    typing = parse_typing(raw or typing_bytes(procedures), procedures)
    return propose_candidates(model, typing, procedures, grids, run_id=RUN, zone=WARSAW, **kw)


def test_one_night_gives_one_candidate_per_departing_clause(procedures):
    proposal = run(night(), procedures)
    assert [c.deviation_id for c in proposal.candidates] == [
        "d.ST-PR-78.1.1.o3",
        "d.ST-PR-78.1.2.f1",
        "d.ST-PR-78.1.3.o1",
        "d.ST-PR-78.1.4.f3",
        "d.ST-PR-78.1.5.f5",
        "d.ST-PR-78.2.3.o-cut",
    ]
    report = proposal.report
    assert [(c.clause_id, c.state) for c in report.clauses] == [
        ("ST-PR-78.1.1", "checked"),
        ("ST-PR-78.1.2", "checked"),
        ("ST-PR-78.1.3", "checked"),
        ("ST-PR-78.1.4", "checked"),
        ("ST-PR-78.1.5", "checked"),
        ("ST-PR-78.1.6", "checked"),
        ("ST-PR-78.1.7", "checked"),
        ("ST-PR-78.2.1", "not_checkable"),
        ("ST-PR-78.2.2", "not_read"),
        ("ST-PR-78.2.3", "checked"),
        ("ST-PR-78.2.4", "untyped"),
    ]
    assert report.clause("ST-PR-78.2.4").reason == "no_entry"
    presence = next(c for c in report.candidates if c.clause_id == "ST-PR-78.1.1")
    assert presence.forms == ("absence", "absence")  # the 22:00 and 22:20 triggers, one episode
    assert presence.minutes == ((40, 40), (20, 20))
    assert presence.observation_ids == ("o3", "o4")
    assert presence.fact_ids == ("f1",)
    frequency = next(c for c in report.candidates if c.clause_id == "ST-PR-78.1.3")
    assert frequency.forms == ("frequency", "frequency")  # 20:00 late; 22:20 never followed
    assert frequency.minutes == ((90, 90), None)
    call_event = report.event("ev.call")
    assert (call_event.matched_fact_ids, call_event.refused_fact_ids) == (("f1",), ("f6",))
    assert report.event("ev.night_staff").untimed_ids == ()


def test_every_candidate_is_a_fresh_tool_proposal_entered_through_the_gate(procedures):
    model = night()
    proposal = run(model, procedures)
    assert proposal.model.deviations == (*model.deviations, *proposal.candidates)
    clauses = {c.id for p in procedures for c in p.clauses}
    for candidate in proposal.candidates:
        assert candidate.produced_by == ByTool(component=COMPONENT, run_id=RUN)
        assert candidate.produced_by.component == "candidates-v1"
        assert (candidate.review_state, candidate.reviewed_by, candidate.review_history) == (
            "proposal",
            None,
            (),
        )
        assert candidate.clause_id in clauses
    for name in CaseModel.model_fields:
        if name != "deviations":
            assert getattr(proposal.model, name) == getattr(model, name)


def test_no_code_of_the_package_goes_around_the_gate():
    files = python_files(DEVIATIONS)
    assert len(files) >= 10
    assert leaks(files) == []


def test_a_rerun_gives_the_same_candidates_and_never_a_gate_refusal(procedures):
    first, second = run(night(), procedures), run(night(), procedures)
    assert first.candidates == second.candidates
    assert first.report == second.report
    # The earlier proposals still in the model: each new one is dropped and counted before
    # the gate, which would otherwise refuse the whole run (second rework, item 1).
    again = run(first.model, procedures)
    assert again.candidates == ()
    assert again.model == first.model
    assert [(d.deviation_id, d.code) for d in again.report.dropped] == [
        (c.deviation_id, "repeated_id") for c in first.candidates
    ]


def test_the_statements_of_one_night(procedures):
    statements = {c.clause_id: c.statement for c in run(night(), procedures).candidates}
    assert statements["ST-PR-78.1.2"] == (
        "Między: powiadomienie o wyniku próby (15.03.2026 22:40) a: ocena stanu przy łóżku"
        " (15.03.2026 23:30) upłynęło 50 min; ST-PR-78.1.2 podaje 30 min."
    )
    assert statements["ST-PR-78.2.3"] == (
        "Między: podanie antybiotyku (16.03.2026 10:20) a: nacięcie skóry (16.03.2026 11:50)"
        " upłynęło 90 min; ST-PR-78.2.3 podaje 60 min."
    )
    assert statements["ST-PR-78.1.1"].endswith(
        "Dotyczy wyodrębnionych faktów, nie samego przebiegu opieki.\n"
        "Przyjęto 15 min jako „natychmiast”.\n"
        "Nie sprawdzono: kto powiadomił."
    )


def test_grid_candidates_carry_their_spans_through_the_gate(procedures, grids):
    model, results = grids
    proposal = run(model, procedures, grids=results)
    by_clause = {c.clause_id: c for c in proposal.candidates}
    assert set(by_clause) == {"ST-PR-78.1.6", "ST-PR-78.1.7"}
    assert by_clause["ST-PR-78.1.6"].deviation_id == "d.ST-PR-78.1.6.g1.mr.f1.202603151800"
    assert len(by_clause["ST-PR-78.1.6"].citations) == 3
    assert by_clause["ST-PR-78.1.7"].deviation_id == "d.ST-PR-78.1.7.g2.vo.t1r4.c3"
    assert [s.source_id for s in proposal.report.grid_sources] == ["g1", "g1i", "g2", "g3", "g4"]
    report = proposal.report
    assert report.clause("ST-PR-78.1.6").by_source == {"g1": {"findings": 1, "departure": 1}}
    assert report.clause("ST-PR-78.1.7").by_source == {"g2": {"findings": 1, "departure": 1}}
    assert [c.source_ids for c in report.candidates] == [("g1",), ("g2",)]
    assert report.clause("ST-PR-78.1.2").by_source == {}


def labelled(label: str) -> dict[str, dict[str, Any]]:
    return {**EVENTS, "ev.call": {**EVENTS["ev.call"], "label": label}}


def test_a_role_word_may_stand_in_a_label_for_the_first_run(procedures):
    """A3 rework: a label is written from the clause's text and reviewed with the typing;
    D209 (role words are person words) applies to stage 2's sentence."""
    raw = typing_bytes(procedures, labelled("powiadomienie lekarza dyżurnego"))
    proposal = run(night(), procedures, raw)
    assert proposal.report.role_words_are_person_words is False
    assert proposal.report.clause("ST-PR-78.1.1").state == "checked"
    assert "lekarza dyżurnego" in next(
        c.statement for c in proposal.candidates if c.clause_id == "ST-PR-78.1.2"
    )
    # The switch back: one named argument.
    strict = run(night(), procedures, raw, role_words_are_person_words=True)
    assert strict.report.role_words_are_person_words is True
    assert strict.report.clause("ST-PR-78.1.1").state == "label_refused"
    assert strict.report.clause("ST-PR-78.1.1").refused == (("ev.call", "person"),)
    assert strict.report.clause("ST-PR-78.1.2").state == "label_refused"
    clauses = {c.clause_id for c in strict.candidates}
    assert "ST-PR-78.1.1" not in clauses
    assert "ST-PR-78.1.3" in clauses


@pytest.mark.parametrize(
    "label",
    [
        "powiadomienie lekarza Kowalskiego",
        "powiadomienie lekarza dyżurnego Nowak",
        "wezwanie pielęgniarki A. K.",
        "powiadomienie dr Nowak",
        "powiadomienie pani oddziałowej",
    ],
)
def test_a_label_that_names_a_person_still_refuses_its_clause(procedures, label):
    proposal = run(night(), procedures, typing_bytes(procedures, labelled(label)))
    assert proposal.report.clause("ST-PR-78.1.1").refused == (("ev.call", "person"),)


@pytest.mark.parametrize(
    "label",
    [
        "powiadomienie lekarza dyżurnego",
        "wezwanie anestezjologa dyżurnego do pacjenta",
        "przyjęcie do OAiIT przez lekarza SOR",
        "ocena przez lekarza w NEWS2",
    ],
)
def test_role_words_without_a_name_pass_the_label_screen(label):
    assert label_problems(label) == ()
    assert label_problems(label, role_words_are_person_words=True) == ("person",)


def test_conditions_and_limit_words_are_screened_for_judgement():
    judged = entry(
        PresenceEntry,
        kind="presence",
        trigger="ev.score_high",
        expect="ev.call",
        within_minutes=15,
        limit_from="interpretation",
        limit_word="natychmiast",
        not_checked=["aby zapobiec pogorszeniu", "chyba że lekarz zlecił inaczej"],
    )
    events = {k: Event.model_validate(v) for k, v in EVENTS.items()}
    assert entry_wording(judged, events) == (("not_checked", "judgement"),)


def test_matches_from_stage_2_replace_the_stem_match(procedures):
    model = night()
    tagged = EventMatch("ev.assessment", fact_ids=(), unclear_fact_ids=("f2",))
    proposal = run(model, procedures, matches={"ev.assessment": tagged})
    interval = next(c for c in proposal.report.candidates if c.clause_id == "ST-PR-78.1.2")
    assert interval.forms == ("absence",)
    assert interval.context_ids == ("f2",)  # unclear: named, never satisfies the window
    assert proposal.report.event("ev.assessment").unclear_fact_ids == ("f2",)


def test_inputs_that_do_not_belong_together_are_refused(procedures):
    typing = parse_typing(typing_bytes(procedures), procedures)
    changed = PROCEDURE.replace("2.1. Procedura dotyczy", "2.1. Procedura obejmuje")
    other = [parse_procedure(changed, "ST-PR-78-proba.md")]
    with pytest.raises(ChecksInputError) as caught:
        propose_candidates(night(), typing, other, (), run_id=RUN, zone=WARSAW)
    assert str(caught.value) == "candidates-v1: typing_mismatch (ST-PR-78.2.1)"
    stray = GridResult(source_id="s99", convention="G1")
    with pytest.raises(ChecksInputError) as caught:
        propose_candidates(night(), typing, procedures, [stray], run_id=RUN, zone=WARSAW)
    assert (caught.value.code, caught.value.item) == ("grid_drift", "s99")
    drift = GridResult.model_validate(
        {
            "source_id": "s02",
            "convention": "G1",
            "entry_delays": [{"observation_id": "s02.zz", "minutes": 5}],
        }
    )
    with pytest.raises(ChecksInputError) as caught:
        propose_candidates(night(), typing, procedures, [drift], run_id=RUN, zone=WARSAW)
    assert caught.value.code == "grid_drift"
    with pytest.raises(ChecksInputError) as caught:
        run(night(), procedures, matches={"ev.call": EventMatch("ev.call", fact_ids=("f99",))})
    assert (caught.value.code, caught.value.item) == ("unknown_match", "ev.call")


def test_candidate_ids_come_from_content():
    assert deviation_id("ST-PR-01.5.2", "f.s23.009") == "d.ST-PR-01.5.2.f.s23.009"
    long = "s" * 60
    hashed = deviation_id("ST-PR-01.5.2", long)
    assert hashed.startswith("dh.ST-PR-01.5.2.")
    assert len(hashed) == len("dh.ST-PR-01.5.2.") + 16
    assert deviation_id("ST-PR-01.5.2", long) == hashed
    # The hashed form never equals a plain id, even of an anchor named like its digest.
    digest = hashed.removeprefix("dh.ST-PR-01.5.2.")
    assert deviation_id("ST-PR-01.5.2", f"h{digest}") != hashed
    assert deviation_id("ST-PR-01.5.2", digest) != hashed


def test_the_report_is_plain_json(procedures):
    record = run(night(), procedures).report.to_record()
    text = json.dumps(record, ensure_ascii=False)
    assert json.loads(text) == record
    assert record["component"] == "candidates-v1"
    assert record["run_id"] == RUN


# --- Invariants (§10) --------------------------------------------------------------------------


def statement_names() -> list[str]:
    """The vocabulary's words a statement can print: charts and the names of the parameters
    a frequency band or a not-measured gap can name."""
    grid = vocabularies().grid
    names = [p.name_pl for p in grid.parameters if p.role == "measurement" or p.value == "liczba"]
    return [*CHARTS.values(), *names, *(c.name_pl for c in grid.row_classes)]


@pytest.mark.parametrize("text", [*TEMPLATES, *statement_names()])
def test_templates_and_names_hold_no_identity_judgement_or_person_word(text):
    assert wording_problems(text) == ()


def test_the_typing_labels_of_these_tests_are_clean():
    for event in EVENTS.values():
        assert wording_problems(event["label"]) == (), event["label"]


def test_the_typing_labels_of_the_repository_are_clean():
    """§10 invariant 2 over the real typing, once step A2 has written it."""
    path = PROCEDURES / "clause-typing.yaml"
    if not path.exists():
        pytest.skip("no clause-typing.yaml yet (step A2)")
    typing = load_typing(path, load_procedures(PROCEDURES))
    bad = {
        eid: label_problems(e.label) for eid, e in typing.events.items() if label_problems(e.label)
    }
    assert bad == {}


@pytest.mark.parametrize(
    "word",
    [
        "unikalny",
        "unikniecie",
        "zapobiec",
        "przyczyna",
        "wina",
        "zaniedbanie",
        "błąd",
        "błędu",
        "powinien",
        "należało",
        "dopiero",
        "spóźniony",
    ],
)
def test_each_judgement_stem_is_caught(word):
    assert wording_problems(f"Zapis: {word}.") == ("judgement",)


def test_judgement_phrase_and_person_words():
    assert wording_problems("Podano za późno.") == ("judgement",)
    for text in (
        "Pan Kowalski",
        "pani",
        "dr",
        "lekarza",
        "pielęgniarki",
        "anestezjologa",
        "osoba bliska",
        "Rzecznik",
        "diagnosty",
        "zespołu",
    ):
        assert wording_problems(text) == ("person",), text
    for text in (
        "pielęgniarstwo",
        "diagnostyka",
        "badanie patomorfologiczne",
        "osobno",
        "konsultacja specjalistyczna",
        "pracownia RTG",
        "radykalny",
        "panel",
        "przełożono zabieg",
        "ocena lekarska",
    ):
        assert wording_problems(text) == (), text


def test_every_role_of_the_vocabulary_is_a_person_word():
    patterns = ROLE_PATTERNS["pl"]
    missed = [
        role.id
        for role in vocabularies().role_id.items
        if not any(p.match(w) for w in words(role.name_pl) for p in patterns)
    ]
    assert missed == []


def test_a_canary_marker_reaches_no_statement_report_or_log(procedures, caplog):
    marker = "HM-CANARY-3f0c2a9e-5b7d-4c1e-8a2f-6d9e0b1c2a3d"
    word = "ZZFAKTZZ"
    base = night()
    # V13 refuses a marker in a statement: planted past the schema, as a leak would arrive.
    planted = call("f1", stamp(at(15, 22, 40))).model_copy(
        update={"statement": f"Powiadomiono {marker} o wyniku próby {word}."}
    )
    cell = obs("o-cut", "par.zdarzenie", f"nacięcie skóry {marker}", at(16, 11, 50))
    model = case(
        [planted, *base.facts[1:]],
        [*(o for o in base.observations if o.observation_id != "o-cut"), cell],
    )
    caplog.set_level(logging.DEBUG)
    proposal = run(model, procedures)
    assert {"d.ST-PR-78.1.2.f1", "d.ST-PR-78.2.3.o-cut"} <= {
        c.deviation_id for c in proposal.candidates
    }
    texts = [c.statement for c in proposal.candidates]
    texts += [json.dumps(proposal.report.to_record(), ensure_ascii=False), repr(proposal.report)]
    texts += [record.getMessage() for record in caplog.records]
    for text in texts:
        assert marker not in text
        assert word not in text
    assert not [r for r in caplog.records if r.name.startswith("hugin.deviations")]
