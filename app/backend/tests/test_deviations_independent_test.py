"""Package 1.7, step A3, second rework: the findings of the independent test of the checks
(``.ai/logs/poc/night-2026-12-13/02-a3-checks-test.md``).

One test per repaired defect, written to fail before its repair; a brute-force oracle that
compares every kind with its own reading of the rule "a departure counts only if it holds at
the reading most favourable to the care given"; and one targeted test per mutant the tester
saw survive. Every case model is synthetic and built here; the grid fixture ``case-grids`` is
the style sheet's worked examples. Helpers come from ``tests/test_deviations_checks.py``.
"""

import itertools
import random
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import pytest

from hugin.case import (
    ByTool,
    CaseModel,
    CitedTimeStamp,
    Observation,
    TextSpan,
    add_candidates,
    load_case,
    propose_candidate,
    source_stamps,
)
from hugin.deviations import CaseIndex, StatementError, load_typing, statements
from hugin.deviations.checks import (
    AbsenceItem,
    ClauseResult,
    FrequencyItem,
    IntervalItem,
    OrderItem,
    check_frequency,
    check_interval,
    check_order,
    check_presence,
    check_threshold,
    episodes,
)
from hugin.deviations.events import Occurrence, Occurrences, match_event, statement_numbers
from hugin.deviations.grid_adapters import check_grid
from hugin.deviations.statements import entry_wording, label_problems, statement
from hugin.deviations.times import When, when_of
from hugin.deviations.typing_format import (
    Event,
    IntervalEntry,
    OrderEntry,
    PresenceEntry,
    ThresholdEntry,
)
from hugin.deviations.wording import wording_problems
from hugin.grid import GridResult, MissedRound, observations_of, parse_case
from hugin.grid.result import NotCharted
from hugin.retrieval import Procedure, load_procedures, parse_procedure
from tests.test_deviations_checks import (
    BEFORE,
    CET,
    EVENTS,
    FREQUENCY,
    GRID_FIXTURE,
    INTERVAL,
    ORDER,
    PRESENCE,
    PROCEDURE,
    PROCEDURES,
    TRIGGERED,
    WARSAW,
    antibiotic,
    at,
    call,
    case,
    count,
    culture,
    entry,
    fact,
    found,
    grid_entry,
    incision,
    match,
    night,
    obs,
    only,
    run,
    score,
    seen,
    staff,
    stamp,
)

pytestmark = pytest.mark.unit

CEST = timezone(timedelta(hours=2))
PARSER = ByTool(component="grid-parser-v1")


@pytest.fixture(scope="module")
def procedures() -> list[Procedure]:
    return [parse_procedure(PROCEDURE, "ST-PR-78-proba.md")]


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


def observed(
    observation_id: str,
    parameter_id: str,
    value: str,
    time: CitedTimeStamp,
    source: str = "s02",
) -> Observation:
    """An observation with a time of any precision (``obs`` gives whole minutes)."""
    return Observation(
        observation_id=observation_id,
        cell=TextSpan(source_id=source, char_start=0, char_end=len(value), quote=value),
        time=time,
        parameter="p",
        parameter_id=parameter_id,
        value=value,
        produced_by=PARSER,
    )


# --- 1 (high): identical evidence never makes the gate refuse ----------------------------------


def test_missed_rounds_between_the_same_columns_more_than_a_horizon_apart_are_one_candidate(
    procedures, grids
):
    """The tester's input: g1's one missed round and a copy due 7 hours later between the same
    two columns. Before the repair the gate refused the run with ``repeated_pair``."""
    model, results = grids
    g1 = next(r for r in results if r.source_id == "g1")
    (gap,) = [g for g in g1.gaps if isinstance(g, MissedRound)]
    later = gap.model_copy(
        update={"id": "g1.mr.f1.202603160100", "due": gap.due + timedelta(hours=7)}
    )
    widened = g1.model_copy(update={"gaps": (*g1.gaps, later)})
    rounds = tuple(widened if r.source_id == "g1" else r for r in results)
    proposal = run(model, procedures, grids=rounds)
    (missed,) = [c for c in proposal.candidates if c.clause_id == "ST-PR-78.1.6"]
    assert missed.deviation_id == "d.ST-PR-78.1.6.g1.mr.f1.202603151800"
    assert missed.statement.count("nie znaleziono zapisu rundy należnej na") == 2
    assert "16.03.2026 01:00" in missed.statement
    reported = next(c for c in proposal.report.candidates if c.clause_id == "ST-PR-78.1.6")
    assert reported.forms == ("missed_round", "missed_round")
    assert proposal.report.dropped == ()


def test_a_pair_the_case_model_holds_already_is_dropped_and_counted_not_refused(procedures):
    first = run(night(), procedures)
    held = first.candidates[0]
    twin = propose_candidate(
        deviation_id="d.other",
        clause_id=held.clause_id,
        statement="Zapis osoby.",
        produced_by=ByTool(component="candidates-v1", run_id="earlier"),
        fact_ids=held.fact_ids,
        observation_ids=held.observation_ids,
    )
    clauses = frozenset(c.id for p in procedures for c in p.clauses)
    holding = add_candidates(night(), [twin], clauses=clauses)
    again = run(holding, procedures)
    assert held.deviation_id not in {c.deviation_id for c in again.candidates}
    assert [(d.deviation_id, d.code) for d in again.report.dropped] == [
        (held.deviation_id, "repeated_pair")
    ]
    assert len(again.candidates) == len(first.candidates) - 1


# --- 2 (medium): a from that only possibly follows the trigger anchors nothing ----------------


def test_a_from_that_only_possibly_follows_the_trigger_is_not_decidable():
    """The tester's input: NEWS2 at 10:30, a call known to the hour (10:00 to 10:59), an
    assessment at 11:31, limit 30. In the reading where the call came at 10:10, no call
    follows the score, so nothing departs."""
    model = case(
        [call("f1", stamp(at(16, 10, 30), "hour")), seen("f2", stamp(at(16, 11, 31)))],
        [obs("o1", "par.news2", "6", at(16, 10, 30))],
    )
    result = check_interval("ST-PR-78.1.3", TRIGGERED, found(model))
    assert (result.items, count(result, "not_decidable")) == ((), 1)
    certain = case(
        [call("f1", stamp(at(16, 10, 40))), seen("f2", stamp(at(16, 11, 31)))],
        [obs("o1", "par.news2", "6", at(16, 10, 30))],
    )
    assert only(check_interval("ST-PR-78.1.3", TRIGGERED, found(certain))).anchor_id == "f1"


# --- 3, 4 (medium): frequency --------------------------------------------------------------------


def test_an_overlapping_coarse_measurement_may_be_the_next_one():
    """The tester's input: 5 at 10:00, 5 in a column known to the hour (10:00 to 10:59), 5 at
    12:00, limit 60. At 10:30 for the hour column the gap is 30 minutes."""
    model = case(
        observations=[
            obs("o1", "par.news2", "5", at(16, 10, 0)),
            observed("o2", "par.news2", "5", stamp(at(16, 10, 0), "hour")),
            obs("o3", "par.news2", "5", at(16, 12, 0)),
        ]
    )
    result = check_frequency("ST-PR-78.1.3", FREQUENCY, CaseIndex.of(model))
    assert "o1" not in {i.anchor_id for i in result.items}
    assert count(result, "not_decidable") >= 1


def test_a_measurement_without_a_usable_time_is_named_and_the_claim_is_about_the_record():
    model = case(
        observations=[
            obs("o1", "par.news2", "7", at(15, 22, 0)),
            observed("o2", "par.news2", "7", stamp(None, approximate=True)),
            obs("o3", "par.temp", "37,2", at(15, 23, 0)),
        ]
    )
    result = check_frequency("ST-PR-78.1.3", FREQUENCY, CaseIndex.of(model))
    item = only(result)
    assert isinstance(item, FrequencyItem)
    assert (item.next_at, item.untimed) == (None, 1)
    assert item.evidence.context_ids == ("o2",)
    assert "o2" in item.evidence.observation_ids
    text = statement("ST-PR-78.1.3", FREQUENCY, [item], WARSAW)
    assert "w wyodrębnionych obserwacjach karty nie znaleziono kolejnego pomiaru" in text
    assert "karta nie zawiera" not in text
    assert text.endswith(
        "\nNie uwzględniono zapisów bez czasu: pomiar: NEWS2 (suma punktów), liczba: 1."
    )


# --- 6 (medium): a clock change in a statement ---------------------------------------------------


def test_the_autumn_change_labels_each_time():
    """25.10.2026: 02:50 summer time, then 02:40 winter time, 50 minutes later. Without the
    labels the statement read as a reversed order."""
    model = case(
        [call("f1", stamp(at(25, 2, 50, CEST, 10))), seen("f2", stamp(at(25, 2, 40, CET, 10)))]
    )
    tight = entry(
        IntervalEntry,
        kind="interval",
        **{"from": "ev.call"},
        to="ev.assessment",
        within_minutes=15,
        limit_from="clause",
    )
    item = only(check_interval("ST-PR-78.1.2", tight, found(model)))
    assert item.minutes.low == 50
    assert statement("ST-PR-78.1.2", tight, [item], WARSAW) == (
        "Między: powiadomienie o wyniku próby (25.10.2026 02:50, czas letni) a: ocena stanu"
        " przy łóżku (25.10.2026 02:40, czas zimowy) upłynęło 50 min; ST-PR-78.1.2 podaje 15 min."
    )


def test_times_on_one_side_of_a_change_carry_no_label():
    model = case(
        [call("f1", stamp(at(25, 4, 0, CET, 10))), seen("f2", stamp(at(25, 5, 0, CET, 10)))]
    )
    item = only(check_interval("ST-PR-78.1.2", INTERVAL, found(model)))
    assert "czas" not in statement("ST-PR-78.1.2", INTERVAL, [item], WARSAW).split("upłynęło")[0]


# --- 7 (medium): a name in a label, in both settings --------------------------------------------


@pytest.mark.parametrize(
    "label",
    [
        "powiadomienie Kowalskiego",
        "wezwanie Jana Kowalskiego",
        "zbadał Kowalski",
        "powiadomienie lekarza ŻÓŁTEGO",
        "powiadomienie lekarza dyżurnego oddziału Nowak",  # beyond two words after the role
        "KOWALSKI zbadał pacjenta",
        "wezwanie pielęgniarki A. K.",
    ],
)
@pytest.mark.parametrize("strict", [False, True])
def test_a_name_like_word_is_refused_in_both_settings(label, strict):
    assert "person" in label_problems(label, role_words_are_person_words=strict)


@pytest.mark.parametrize(
    "label",
    ["ocena w skali NEWS2", "przyjęcie do OAiIT", "wezwanie do SOR", "Ocena w skali Glasgow"],
)
def test_allowed_terms_and_a_capitalised_first_word_pass(label):
    assert label_problems(label) == ()


# --- 8 (low): negation forms ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "outcome"),
    [
        ("Z powodu braku powiadomienia o wyniku.", "refused"),
        ("Brakuje powiadomienia o wyniku.", "refused"),
        ("Żadnego powiadomienia o wyniku.", "refused"),
        ("Nigdy nie wezwano do pacjenta.", "refused"),
        ("Powiadomienie o wyniku nie zostało wykonane.", "refused"),
        ("Wezwanie do pacjenta nie nastąpiło.", "refused"),
        ("Powiadomienie o wyniku nie było konieczne.", "refused"),  # the stated limit
        # Kept: the negation in another clause, or not one the guard can see.
        ("Powiadomiono o wyniku, nie zostało to odnotowane w karcie.", "match"),
        ("Wezwano do pacjenta; nie było poprawy.", "match"),
        ("Odmówiono wezwania do pacjenta.", "match"),
        ("Powiadomienie o wyniku nie dotarło.", "match"),  # nie + a verb outside the list
        ("Powiadomienie o wyniku wykonano, a potem kolejne nie zostało wykonane.", "match"),
    ],
)
def test_inflected_and_following_negations(text, outcome):
    got = match(case([fact("f1", "escalation_call", text, stamp(at(15, 22)))]), "ev.call")
    assert (got.fact_ids, got.refused_fact_ids) == {
        "match": (("f1",), ()),
        "refused": ((), ("f1",)),
    }[outcome]


# --- 9 (low): wording -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label",
    [
        "opóźnienie podania",
        "zbyt późne wezwanie",
        "niedopatrzenie w karcie",
        "zaniechanie oceny",
        "spóźnione wezwanie",
        "przeoczenie wyniku",
    ],
)
def test_the_label_judgement_list_is_extended(label):
    assert label_problems(label) == ("judgement",)


def test_an_entry_delay_with_an_unknown_column_time():
    model = case(
        observations=[observed("s02.w1", "par.wpisano", "x", stamp(None, approximate=True))]
    )
    result = GridResult.model_validate(
        {
            "source_id": "s02",
            "convention": "G1",
            "entry_delays": [{"observation_id": "s02.w1", "minutes": 70}],
        }
    )
    delay = grid_entry("entry_delay", within_minutes=60, limit_from="clause")
    item = only(check_grid("ST-PR-78.1.6", delay, [result], CaseIndex.of(model)))
    assert statement("ST-PR-78.1.6", delay, [item], WARSAW) == (
        "Karta obserwacji: wpis do kolumny o nieustalonym czasie wprowadzono po 70 min;"
        " ST-PR-78.1.6 podaje 60 min."
    )


# --- 10 (low): numbers and ids --------------------------------------------------------------


def test_statement_numbers_keep_a_minus_sign():
    assert statement_numbers("Bilans: -1 l.") == (Decimal(-1),)
    assert statement_numbers("Temperatura 37-38 stopni.") == (Decimal(37), Decimal(38))
    model = case([staff("f1", "Na dyżurze nocnym było -1 osób.")])
    at_most = entry(
        ThresholdEntry, kind="threshold", subject="ev.night_staff", at_most=0, limit_from="clause"
    )
    result = check_threshold("ST-PR-78.1.5", at_most, found(model), CaseIndex.of(model))
    assert (result.items, count(result, "within")) == ((), 1)


# --- The brute-force oracle (item 2) -----------------------------------------------------------
#
# Each timed occurrence may lie at any minute of its range. The oracle reads the rule of each
# kind with exact times and tries the ends and the middle of every range together; the code
# may propose a candidate only when every such reading departs.

type Reading = dict[str, int]
MINUTE = 60


def _minutes(moment: datetime) -> int:
    return int(moment.timestamp()) // MINUTE


def _points(when: When) -> list[int]:
    lo, hi = _minutes(when.lo), _minutes(when.hi)
    return sorted({lo, hi, (lo + hi) // 2})


def _readings(occurrences: Sequence[Occurrence]) -> list[Reading]:
    keys = [o.anchor_id for o in occurrences]
    spans = [_points(o.when) for o in occurrences if o.when is not None]
    return [dict(zip(keys, chosen, strict=True)) for chosen in itertools.product(*spans)]


def _apart(one: Occurrence, other: Occurrence) -> bool:
    return not set(one.ids) & set(other.ids)


def _first_after(
    reading: Reading, start: Occurrence, ends: Sequence[Occurrence], horizon: int
) -> int | None:
    at = reading[start.anchor_id]
    times = [
        reading[e.anchor_id]
        for e in ends
        if _apart(e, start) and at <= reading[e.anchor_id] <= at + horizon
    ]
    return min(times, default=None)


HORIZON = 120  # the oracle's entries look two hours ahead, so that times pass the horizon


def _interval_departs(reading: Reading, start: Occurrence, tos: Sequence[Occurrence]) -> bool:
    end = _first_after(reading, start, tos, HORIZON)
    return end is None or end - reading[start.anchor_id] > 30


def oracle_interval(found: dict[str, Occurrences], reading: Reading, trigger: bool) -> bool:
    froms, tos = found["ev.call"].timed, found["ev.assessment"].timed
    if trigger:
        (opening,) = found["ev.score_mid"].timed
        at = reading[opening.anchor_id]
        after = [f for f in froms if _apart(f, opening) and at <= reading[f.anchor_id] <= at + 360]
    else:
        after = list(froms)
    if not after:
        return False
    start = min(after, key=lambda f: (reading[f.anchor_id], f.anchor_id))
    return _interval_departs(reading, start, tos)


def oracle_before(found: dict[str, Occurrences], reading: Reading) -> bool:
    (end,) = found["ev.incision"].timed
    at = reading[end.anchor_id]
    earlier = [
        f
        for f in found["ev.antibiotic"].timed
        if _apart(f, end) and at - HORIZON <= reading[f.anchor_id] <= at
    ]
    if not earlier:
        return False
    return at - max(reading[f.anchor_id] for f in earlier) > 60


def oracle_order(found: dict[str, Occurrences], reading: Reading) -> bool:
    (then,) = found["ev.antibiotic"].timed
    firsts = [f for f in found["ev.culture"].timed if _apart(f, then)]
    if not firsts:
        return False
    first = min(reading[f.anchor_id] for f in firsts)
    return reading[then.anchor_id] < first <= reading[then.anchor_id] + HORIZON


def oracle_presence(found: dict[str, Occurrences], reading: Reading) -> bool:
    (trigger,) = found["ev.score_high"].timed
    at = reading[trigger.anchor_id]
    return not any(
        _apart(e, trigger) and at <= reading[e.anchor_id] <= at + 15 for e in found["ev.call"].timed
    )


def oracle_frequency(model: CaseModel, reading: Reading, anchor: str) -> bool:
    times = {
        o.observation_id: reading[o.observation_id]
        for o in model.observations
        if o.observation_id in reading
    }
    this = next(o for o in model.observations if o.observation_id == anchor)
    at = times[anchor]
    limit = 60 if Decimal(this.value) <= 6 else 30
    later = [
        times[o.observation_id]
        for o in model.observations
        if o.parameter_id == "par.news2"
        and o.observation_id != anchor
        and o.observation_id in times
        and times[o.observation_id] > at
    ]
    if later:
        return min(later) - at > limit
    chart = [
        times[o.observation_id]
        for o in model.observations
        if o.cell.source_id == this.cell.source_id and o.observation_id in times
    ]
    return max(chart) - at > limit


def _when(rng: random.Random, base: datetime) -> CitedTimeStamp:
    """A minute, or an hour (a coarse column or entry)."""
    moment = base + timedelta(minutes=rng.randrange(0, 300))
    return stamp(moment, "hour") if rng.random() < 0.3 else stamp(moment)


def _facts(
    rng: random.Random, prefix: str, make: Callable[..., Any], most: int, base: datetime
) -> list[Any]:
    """Up to ``most`` facts; some come as a contradicting pair, which gives a range."""
    facts: list[Any] = []
    for n in range(rng.randrange(0, most + 1)):
        if rng.random() < 0.2:
            other = f"{prefix}{n}b"
            facts.append(
                make(
                    f"{prefix}{n}",
                    stamp(base + timedelta(minutes=rng.randrange(0, 300))),
                    links=[(other, "contradicts")],
                )
            )
            facts.append(make(other, stamp(base + timedelta(minutes=rng.randrange(0, 300)))))
        else:
            facts.append(make(f"{prefix}{n}", _when(rng, base)))
    return facts


BASE = datetime(2026, 3, 15, 20, 0, tzinfo=CET)
SHORT_AFTER = entry(
    IntervalEntry,
    kind="interval",
    **{"from": "ev.call"},
    to="ev.assessment",
    within_minutes=30,
    horizon_minutes=120,
    limit_from="clause",
)
SHORT_TRIGGERED = entry(
    IntervalEntry,
    kind="interval",
    trigger="ev.score_mid",
    **{"from": "ev.call"},
    to="ev.assessment",
    within_minutes=30,
    horizon_minutes=120,
    limit_from="clause",
)
SHORT_ORDER = entry(
    OrderEntry, kind="order", first="ev.culture", then="ev.antibiotic", horizon_minutes=120
)
SHORT_PRESENCE = entry(
    PresenceEntry,
    kind="presence",
    trigger="ev.score_high",
    expect="ev.call",
    within_minutes=15,
    horizon_minutes=120,
    limit_from="clause",
)
SHORT_BEFORE = entry(
    IntervalEntry,
    kind="interval",
    direction="before",
    **{"from": "ev.antibiotic"},
    to="ev.incision",
    within_minutes=60,
    horizon_minutes=120,
    limit_from="clause",
)


def _antibiotic(fact_id: str, when: CitedTimeStamp, **kw: Any) -> Any:
    return fact(fact_id, "administration", "Podano antybiotyk.", when, **kw)


def _culture(fact_id: str, when: CitedTimeStamp, **kw: Any) -> Any:
    return fact(fact_id, "procedure", "Pobrano posiew.", when, **kw)


def _cases(
    kind: str, rng: random.Random
) -> tuple[CaseModel, Callable[[dict[str, Occurrences], Reading], bool], ClauseResult]:
    if kind in ("interval", "interval_trigger"):
        facts = _facts(rng, "c", call, 3, BASE) + _facts(rng, "s", seen, 2, BASE)
        observations = []
        if kind == "interval_trigger":
            observations = [observed("o1", "par.news2", "6", _when(rng, BASE))]
        model = case(facts, observations)
        trig = kind == "interval_trigger"
        result = check_interval("x", SHORT_TRIGGERED if trig else SHORT_AFTER, found(model))
        return model, lambda f, r: oracle_interval(f, r, trig), result
    if kind == "before":
        model = case(
            _facts(rng, "a", _antibiotic, 3, BASE),
            [observed("o1", "par.zdarzenie", "nacięcie skóry", _when(rng, BASE))],
        )
        return model, oracle_before, check_interval("x", SHORT_BEFORE, found(model))
    if kind == "order":
        model = case([_antibiotic("n1", _when(rng, BASE)), *_facts(rng, "k", _culture, 3, BASE)])
        return model, oracle_order, check_order("x", SHORT_ORDER, found(model))
    model = case(
        _facts(rng, "c", call, 3, BASE), [observed("o1", "par.news2", "9", _when(rng, BASE))]
    )
    return model, oracle_presence, check_presence("x", SHORT_PRESENCE, found(model))


@pytest.mark.parametrize("kind", ["interval", "interval_trigger", "before", "order", "presence"])
def test_no_candidate_unless_every_reading_departs(kind):
    rng = random.Random(f"a3-oracle-{kind}")  # noqa: S311 (seeded test data, no secret)
    proposed = 0
    for _ in range(600):
        model, oracle, result = _cases(kind, rng)
        if not result.items:
            continue
        proposed += 1
        occ = found(model)
        timed = [o for event in occ.values() for o in event.timed]
        for reading in _readings(timed):
            assert oracle(occ, reading), (kind, reading)
    assert proposed > 20  # the oracle saw departures, not only empty results


def test_no_frequency_candidate_unless_every_reading_departs():
    rng = random.Random("a3-oracle-frequency")  # noqa: S311 (seeded test data, no secret)
    proposed = 0
    for _ in range(600):
        observations = []
        for n in range(rng.randrange(2, 5)):
            source = "s02" if rng.random() < 0.7 else "s01"
            value = rng.choice(["5", "6", "7", "8"])
            observations.append(observed(f"o{n}", "par.news2", value, _when(rng, BASE), source))
        if rng.random() < 0.5:
            observations.append(observed("t9", "par.temp", "37,0", _when(rng, BASE)))
        model = case(observations=observations)
        result = check_frequency("x", FREQUENCY, CaseIndex.of(model))
        timed = []
        for o in model.observations:
            when = when_of(o.time)
            if when is not None:
                timed.append(Occurrence("x", o.observation_id, (), (o.observation_id,), when))
        for item in result.items:
            proposed += 1
            for reading in _readings(timed):
                assert oracle_frequency(model, reading, item.anchor_id), (item.anchor_id, reading)
    assert proposed > 20


# --- 11: the surviving mutants -------------------------------------------------------------------


def test_m12_before_pairs_the_nearest_earlier_from():
    model = case(
        [antibiotic("f1", at(16, 10, 0)), antibiotic("f2", at(16, 11, 10))],
        [incision(at(16, 11, 50))],
    )
    result = check_interval("ST-PR-78.2.3", BEFORE, found(model))
    assert (result.items, count(result, "within")) == ((), 1)  # 40 min, not 110


def test_m13_a_to_exactly_one_horizon_away_is_found():
    model = case([call("f1", stamp(at(15, 10, 0))), seen("f2", stamp(at(15, 16, 0)))])
    item = only(check_interval("ST-PR-78.1.2", INTERVAL, found(model)))
    assert isinstance(item, IntervalItem)
    assert item.minutes.low == 360


def test_m14_an_item_exactly_one_horizon_after_the_first_joins_its_episode():
    model = case(observations=[score("o1", "9", at(15, 10, 0)), score("o2", "9", at(15, 16, 0))])
    result = check_presence("ST-PR-78.1.1", PRESENCE, found(model))
    assert [[i.anchor_id for i in e] for e in episodes(result.items, result.horizon)] == [
        ["o1", "o2"]
    ]


def test_m16_a_measurement_in_the_same_minute_is_not_the_next_one():
    model = case(
        observations=[
            obs("o1", "par.news2", "6", at(15, 20, 0)),
            obs("o2", "par.news2", "6", at(15, 20, 0), source="s01"),
            obs("o3", "par.news2", "6", at(15, 21, 30)),
        ]
    )
    result = check_frequency("ST-PR-78.1.3", FREQUENCY, CaseIndex.of(model))
    assert {i.anchor_id for i in result.items} == {"o1", "o2"}


def test_n15_a_coarse_measurement_is_judged_from_its_last_minute():
    model = case(
        observations=[
            observed("o1", "par.news2", "6", stamp(at(15, 20, 0), "hour")),
            obs("o2", "par.news2", "6", at(15, 21, 30)),
        ]
    )
    result = check_frequency("ST-PR-78.1.3", FREQUENCY, CaseIndex.of(model))
    # From 20:59 at the latest to 21:30 is 31 minutes, within 60 at that reading.
    assert result.items == ()
    assert count(result, "not_decidable") == 1


@pytest.mark.parametrize(("end", "departs"), [(at(15, 22, 30), False), (at(15, 22, 31), True)])
def test_m17_the_last_column_limit_is_exact(end, departs):
    model = case(observations=[score("o1", "8", at(15, 22, 0)), obs("t1", "par.temp", "37", end)])
    result = check_frequency("ST-PR-78.1.3", FREQUENCY, CaseIndex.of(model))
    assert bool(result.items) is departs
    assert count(result, "last_column") == (0 if departs else 1)


TWIN_EVENTS = {
    **EVENTS,
    "ev.alarm": {
        "label": "zgłoszenie alarmu",
        "facts": {"kinds": ["escalation_call"], "statuses": ["done"], "stems": [["wezwa"]]},
    },
}


def test_m37a_a_triggered_from_never_shares_a_fact_with_its_trigger():
    """One fact matches the trigger and the ``from``: it cannot open its own interval."""
    triggered = entry(
        IntervalEntry,
        kind="interval",
        trigger="ev.alarm",
        **{"from": "ev.call"},
        to="ev.assessment",
        within_minutes=30,
        limit_from="clause",
    )
    model = case([fact("f1", "escalation_call", "Wezwano do pacjenta.", stamp(at(15, 22, 0)))])
    result = check_interval("x", triggered, found(model, TWIN_EVENTS))
    assert (result.items, count(result, "no_from")) == ((), 1)


def test_m45_the_from_must_certainly_follow_the_trigger():
    test_a_from_that_only_possibly_follows_the_trigger_is_not_decidable()


def test_m46_the_possible_window_reaches_from_the_triggers_last_minute():
    model = case(
        [call("f1", stamp(at(16, 11, 10)))],
        [observed("o1", "par.news2", "9", stamp(at(16, 10, 0), "hour"))],
    )
    result = check_presence("ST-PR-78.1.1", PRESENCE, found(model))
    # A score at 10:59 at the latest, a call at 11:10: within 15 minutes at that reading.
    assert (result.items, count(result, "not_decidable")) == ((), 1)


def test_m47_n09_a_first_shared_with_its_then_is_a_match_without_a_usable_time():
    both = {
        **EVENTS,
        "ev.culture": {
            **EVENTS["ev.culture"],
            "facts": {
                "kinds": ["administration", "procedure"],
                "statuses": ["done"],
                "stems": [["podan"]],
            },
        },
    }
    shared = case([fact("f1", "administration", "Podano antybiotyk.", stamp(at(16, 2, 40)))])
    result = check_order("x", ORDER, found(shared, both))
    assert (result.items, count(result, "first_untimed")) == ((), 1)
    # N09: with a distinct later first, the shared one is set aside and the later decides.
    later = case(
        [
            fact("f1", "administration", "Podano antybiotyk.", stamp(at(16, 2, 40))),
            fact("f2", "procedure", "Podano do pobrania posiew.", stamp(at(16, 4, 25))),
        ]
    )
    item = only(check_order("x", ORDER, found(later, both)))
    assert isinstance(item, OrderItem)
    assert (item.anchor_id, item.minutes.low) == ("f1", 105)


def test_m48_n31_a_finding_with_no_observation_gives_no_candidate():
    gap = MissedRound(
        id="s02.mr.f1.202603151800",
        subtype="no_column",
        spec=1,
        parameter_ids=("par.temp",),
        due=at(15, 18),
        window_start=at(15, 18),
        window_end=at(15, 22),
        before=None,
        after=None,
    )
    charted = NotCharted(id="s02.nc.temp", spec=1, parameter_id="par.temp")
    result = GridResult(source_id="s02", convention="G1", gaps=(gap, charted))
    index = CaseIndex.of(case())
    for finding in ("missed_round", "not_charted"):
        found_ = check_grid("x", grid_entry(finding), [result], index)
        assert (found_.items, count(found_, "no_evidence")) == ((), 1)
        assert found_.by_source == {"s02": {"findings": 1, "departure": 0}}


@pytest.mark.parametrize(("value", "departs"), [("3", False), ("4", True)])
def test_n01_at_most_is_broken_only_above_it(value, departs):
    at_most = entry(
        ThresholdEntry, kind="threshold", subject="ev.night_staff", at_most=3, limit_from="clause"
    )
    model = case([staff("f1", f"Na dyżurze nocnym były {value} osoby.")])
    result = check_threshold("x", at_most, found(model), CaseIndex.of(model))
    assert bool(result.items) is departs


def test_n02_a_from_exactly_one_horizon_after_the_trigger_is_taken():
    model = case([call("f1", stamp(at(16, 4, 0)))], [obs("o1", "par.news2", "6", at(15, 22, 0))])
    result = check_interval("x", TRIGGERED, found(model))
    assert [i.anchor_id for i in result.items] == ["f1"]  # an absence after the 4:00 call


@pytest.mark.parametrize(
    ("given", "key"), [(at(16, 9, 50), "departure"), (at(16, 11, 50), "within")]
)
def test_n04_n05_before_takes_a_from_at_the_horizon_and_at_the_same_minute(given, key):
    model = case([antibiotic("f1", given)], [incision(at(16, 11, 50))])
    result = check_interval("x", BEFORE, found(model))
    assert count(result, key) == 1


def test_n08_a_first_exactly_one_horizon_after_the_then_departs():
    model = case([antibiotic("f1", at(16, 2, 40)), culture("f2", stamp(at(16, 8, 40)))])
    item = only(check_order("x", ORDER, found(model)))
    assert item.minutes.low == 360


def test_n10_the_later_record_may_lie_exactly_one_horizon_after_the_trigger():
    model = case([call("f1", stamp(at(16, 5, 40)))], [score("o1", "9", at(15, 23, 40))])
    item = only(check_presence("x", PRESENCE, found(model)))
    assert isinstance(item, AbsenceItem)
    assert item.later is not None


def test_n11_an_expected_record_at_the_window_end_is_within():
    model = case([call("f1", stamp(at(15, 23, 55)))], [score("o1", "9", at(15, 23, 40))])
    result = check_presence("x", PRESENCE, found(model))
    assert (result.items, count(result, "within")) == ((), 1)


def test_n20_a_decomposed_statement_matches_as_its_composed_form():
    decomposed = "Na dyz" + chr(0x0307) + "urze nocnym były 2 osoby."  # ż as z and a dot above
    model = case([staff("f1", decomposed)])
    assert match(model, "ev.night_staff").fact_ids == ("f1",)


def test_n23_the_wording_screen_reads_v13_itself():
    assert wording_problems("wpis ${pesel}") == ("identity",)
    assert wording_problems("x HM-CANARY-1234") == ("identity",)
    assert wording_problems("12345678901") == ("identity",)


def test_n30_a_statement_that_gets_a_judgement_word_stops_the_run(procedures, monkeypatch):
    monkeypatch.setattr(
        statements,
        "INTERVAL",
        statements.INTERVAL.replace("upłynęło", "zaniedbano przez"),
    )
    with pytest.raises(StatementError) as caught:
        run(night(), procedures)
    assert caught.value.codes == ("judgement",)


def test_n26_a_fact_with_no_status_counts_as_unknown():
    unknown_only = {
        **EVENTS,
        "ev.call": {
            **EVENTS["ev.call"],
            "facts": {**EVENTS["ev.call"]["facts"], "statuses": ["unknown"]},
        },
    }
    model = case([call("f1", stamp(at(15, 22)), status=None), call("f2", stamp(at(15, 22)))])
    index = CaseIndex.of(model)
    got = match_event(index, "ev.call", Event.model_validate(unknown_only["ev.call"]))
    assert got.fact_ids == ("f1",)


def test_n41_before_counts_an_untimed_to():
    untimed = observed("o-cut", "par.zdarzenie", "nacięcie skóry", stamp(None, approximate=True))
    result = check_interval("x", BEFORE, found(case([antibiotic("f1", at(16, 10))], [untimed])))
    assert count(result, "untimed") == 1


def test_n43_a_grouped_number_reads_whole():
    assert statement_numbers("Podano 1 000 ml.") == (Decimal(1000),)


def test_the_typing_still_passes_the_static_screens():
    typing = load_typing(PROCEDURES / "clause-typing.yaml", load_procedures(PROCEDURES))
    assert {
        e: label_problems(v.label) for e, v in typing.events.items() if label_problems(v.label)
    } == {}
    assert {
        c: w for c, entry_ in typing.entries.items() if (w := entry_wording(entry_, typing.events))
    } == {}
