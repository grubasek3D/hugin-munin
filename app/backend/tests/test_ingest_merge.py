"""Ingest step 7: merge across documents and the chronology (``hugin/ingest/merge.py``; design note
``tech/ingest-v1.md`` §7; the user's decision 2026-10-27 "popołudnie, 2", question 2 (a)).

The facts are built by hand on case 1's own sources, from the readings of the time
disagreements its key lists (``key/key.yaml``, ``time_disagreements``; the key is read, never
edited): every citation is a span of the source text, every time is written inside its
citation. The merge call runs against a fake model: the real OpenAI-compatible adapter on a
mock transport with a recording call log, or, for the batching rules, a scripted
``ModelProvider``.
"""

import dataclasses
import json
import uuid
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime, timedelta, timezone
from functools import cache
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
import yaml

from hugin.calllog import pair_entries
from hugin.case import ByTool, CaseInput, CaseModel, Fact, FactLink, load_case, source_stamps
from hugin.case.values import CitedTimeStamp, TextSpan
from hugin.core.config import REPO_ROOT
from hugin.core.egress import AllowList
from hugin.grid import parse_source, render_grid
from hugin.ingest import AnswerFact, DocumentResolver, Ref, When
from hugin.ingest.merge import (
    GROUP_DROPS,
    MAX_HALVINGS,
    MERGE_HEADER,
    MERGE_PROMPT_VERSION,
    MERGE_SYSTEM,
    MERGE_TASK,
    MESSAGE_MARGIN,
    NO_TIME,
    MergeRecord,
    SameEventGroup,
    SameEventGroups,
    SourceFacts,
    check_groups,
    chronology,
    fact_line,
    link,
    merge,
    merge_messages,
    merge_prompt_sha256,
    overlaps,
    relation_of,
    when_text,
)
from hugin.provider import ChatRequest, ChatResponse, LLMError, ModelEntry, TokenCount
from hugin.provider.openai_compat import OpenAICompatProvider

pytestmark = pytest.mark.unit

CASE_DIR = REPO_ROOT / "testdata" / "cases" / "case-01"
TZ = "Europe/Warsaw"
ZONE = ZoneInfo(TZ)
CET = timezone(timedelta(hours=1))
CEST = timezone(timedelta(hours=2))
PRODUCED = ByTool(
    component="ingest-v1",
    run_id="run-test",
    model_id="test-model",
    prompt_version="ingest-prompt-v1",
)
UNIT = {
    "second": timedelta(0),
    "minute": timedelta(seconds=59),
    "day": timedelta(hours=23, minutes=59, seconds=59),
}


@cache
def case() -> CaseInput:
    return load_case(CASE_DIR)


@cache
def key() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load((CASE_DIR / "key" / "key.yaml").read_text("utf-8"))
    return loaded


def source(source_id: str) -> Any:
    return next(s for s in case().sources if s.source_id == source_id)


def span(source_id: str, quote: str, char_start: int | None = None) -> TextSpan:
    text = case().content_of(source_id)
    if char_start is None:
        assert text.count(quote) == 1, (source_id, quote)
        char_start = text.index(quote)
    return TextSpan(
        source_id=source_id,
        char_start=char_start,
        char_end=char_start + len(quote),
        quote=text[char_start : char_start + len(quote)],
        content_sha256=source(source_id).content_sha256,
    )


def written(
    citation: TextSpan,
    words: str,
    at: datetime | None,
    precision: str = "minute",
    approximate: bool = False,
) -> CitedTimeStamp:
    """A time as ingest builds it from the text (§4.5): the words inside the citation; an
    approximate or part-of-day time without bounds."""
    inner = span(citation.source_id, words, citation.char_start + citation.quote.index(words))
    return CitedTimeStamp(
        as_written=words,
        start=at,
        end=None if at is None else at + UNIT[precision],
        precision=precision,  # type: ignore[arg-type]
        approximate=approximate,
        basis="stated_in_text",
        span=inner,
    )


def prose(
    source_id: str,
    number: int,
    kind: str,
    quote: str,
    words: str | None = None,
    at: datetime | None = None,
    *,
    precision: str = "minute",
    approximate: bool = False,
    statement: str = "Fakt testowy.",
) -> Fact:
    citation = span(source_id, quote)
    effective = None if words is None else written(citation, words, at, precision, approximate)
    return Fact(
        fact_id=f"f.{source_id}.{number:03d}",
        kind=kind,  # type: ignore[arg-type]
        statement=statement,
        citations=(citation,),
        effective=effective,
        produced_by=PRODUCED,
    )


def cell(source_id: str, number: int, kind: str, cell_quote: str) -> Fact:
    """A grid fact as the cell rule gives it: the cell's span and the parser's time."""
    result = parse_source(source(source_id), TZ)
    found = next(o for o in result.observations if o.cell.quote == cell_quote)
    return Fact(
        fact_id=f"f.{source_id}.{number:03d}",
        kind=kind,  # type: ignore[arg-type]
        statement="Fakt testowy z karty.",
        citations=(found.cell,),
        effective=found.time,
        produced_by=PRODUCED,
    )


def at(day: int, hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(2026, 2, day, hour, minute, second, tzinfo=CET)


def documents(facts: Iterable[Fact]) -> list[SourceFacts]:
    """The facts per source, in manifest order and in the order given."""
    by_source: dict[str, list[Fact]] = {}
    for fact in facts:
        by_source.setdefault(fact.citations[0].source_id, []).append(fact)
    return [
        SourceFacts(s.source_id, s.doc_type, tuple(by_source[s.source_id]))
        for s in case().sources
        if s.source_id in by_source
    ]


def links_of(facts: Iterable[Fact]) -> dict[str, list[tuple[str, str]]]:
    return {
        f.fact_id: [(link.fact_id, link.relation) for link in f.links] for f in facts if f.links
    }


def groups(*ids: Sequence[str]) -> SameEventGroups:
    return SameEventGroups(groups=tuple(SameEventGroup(facts=tuple(g)) for g in ids))


def stamp(
    start: datetime | None,
    end: datetime | None,
    precision: str = "minute",
    approximate: bool = False,
) -> Any:
    """A time with no words (basis system_metadata), for the pure interval rules."""
    return CitedTimeStamp(
        start=start,
        end=end,
        precision=precision,  # type: ignore[arg-type]
        approximate=approximate,
        basis="system_metadata",
    )


# --- Case 1's time disagreements, as facts --------------------------------------------------------


def td01() -> list[Fact]:
    """td.01 (T9): ambulance handover 18:47:20 against triage arrival 18:51."""
    return [
        prose(
            "s01",
            1,
            "admission",
            "Przekazanie w SOR: 18:47:20",
            "18:47:20",
            at(9, 18, 47, 20),
            precision="second",
        ),
        prose(
            "s02", 1, "admission", "Przybycie: 09.02.2026 18:51", "09.02.2026 18:51", at(9, 18, 51)
        ),
    ]


def td02() -> list[Fact]:
    """td.02 (T5): the admission in the chart, the nursing note (approximate), the register."""
    return [
        prose(
            "s03",
            1,
            "admission",
            "Data i godzina przyjęcia: 09.02.2026 22:10",
            "09.02.2026 22:10",
            at(9, 22, 10),
        ),
        prose("s08", 1, "admission", "ok. 22:35", "ok. 22:35", None, approximate=True),
        prose(
            "s13", 1, "admission", "przyjęty 09.02.2026 22:50", "09.02.2026 22:50", at(9, 22, 50)
        ),
    ]


def call_3() -> list[Fact]:
    """td.04 (T4) and td.05 (T11): the nurse's 23:45 against the doctor's 0:20, the memo's
    23:45, and two remembered times without bounds."""
    return [
        prose(
            "s04",
            2,
            "escalation_call",
            "Wezwany do pacjenta o godz. 0:20",
            "godz. 0:20",
            at(12, 0, 20),
        ),
        prose(
            "s08",
            2,
            "escalation_call",
            "Godz. 23:45 powiadomiono lekarza dyżurnego",
            "Godz. 23:45",
            at(11, 23, 45),
        ),
        prose(
            "s21",
            1,
            "escalation_call",
            "ok. wpol do dwunastej",
            "ok. wpol do dwunastej",
            None,
            approximate=True,
        ),
        prose("s23", 1, "escalation_call", "O 23:45", "O 23:45", at(11, 23, 45)),
        prose(
            "s24",
            1,
            "escalation_call",
            "chyba przed północą",
            "chyba przed północą",
            None,
            precision="day",
            approximate=True,
        ),
    ]


def transfer() -> list[Fact]:
    """td.10 (T5): readings of the transfer to the OAiIT, two of them in the register s13."""
    return [
        prose(
            "s04",
            3,
            "transfer",
            "12.02.2026 3:30  Przeniesienie do OAiIT",
            "12.02.2026 3:30",
            at(12, 3, 30),
        ),
        cell("s06", 1, "transfer", "przekazany do OAiIT"),
        prose("s08", 3, "transfer", "ok. 3:30", "ok. 3:30", None, approximate=True),
        prose(
            "s13",
            2,
            "transfer",
            "przeniesiony 12.02.2026 4:05 do: OAiIT",
            "12.02.2026 4:05",
            at(12, 4, 5),
        ),
        prose("s13", 3, "transfer", "przyjęty 12.02.2026 3:55", "12.02.2026 3:55", at(12, 3, 55)),
        prose(
            "s18",
            1,
            "transfer",
            "PRZYJĘCIE DO OAiIT 12.02.2026 3:45",
            "12.02.2026 3:45",
            at(12, 3, 45),
        ),
        prose("s22", 1, "transfer", "przyjęty do OAiIT o godz. 3:30", "godz. 3:30", at(12, 3, 30)),
    ]


def arrest_and_death() -> list[Fact]:
    """td.11 (T6): the arrest in the OAiIT chart's cell (column 6:15) and the note (6:12); the
    death at 6:52, 6:55 twice and the register's 7:10."""
    return [
        prose("s13", 4, "death", "zgon 12.02.2026 7:10", "12.02.2026 7:10", at(12, 7, 10)),
        cell("s17", 1, "resuscitation", "NZK 6:10, PEA, RKO"),
        prose("s18", 2, "resuscitation", "Godz. 6:12 NZK", "Godz. 6:12", at(12, 6, 12)),
        prose(
            "s18",
            3,
            "death",
            "Godz. 6:52 zakończono RKO, stwierdzono zgon.",
            "Godz. 6:52",
            at(12, 6, 52),
        ),
        prose(
            "s19",
            1,
            "death",
            "Data i godzina zgonu: 12.02.2026 6:55",
            "12.02.2026 6:55",
            at(12, 6, 55),
        ),
        prose(
            "s20",
            1,
            "death",
            "Data i godzina zgonu: 12.02.2026 6:55",
            "12.02.2026 6:55",
            at(12, 6, 55),
        ),
    ]


def odstawiono() -> Fact:
    """A fact resting only on ``Odstawiono: „—”`` (Z-01 in s05), through the resolver: no time
    (user, "popołudnie, 4")."""
    s05 = source("s05")
    result = parse_source(s05, TZ)
    resolver = DocumentResolver.grid(s05, result, render_grid(s05, result, TZ), TZ)
    answer = AnswerFact(
        kind="order",
        statement="Zlecenia nie odstawiono do końca karty.",
        status="ordered",
        when=When(
            as_written="09.02.2026 22:10",
            local="2026-02-09T22:10",
            precision="minute",
            approximate=False,
        ),
        evidence=(Ref(line="s05.t1.r1", label="Odstawiono"),),
    )
    resolved = resolver.resolve_fact(1, answer)
    assert resolved.kept
    assert resolved.effective is None
    return resolved.to_fact("f.s05.001", PRODUCED)


def all_case_facts() -> list[Fact]:
    return [*td01(), *td02(), *call_3(), *transfer(), *arrest_and_death(), odstawiono()]


def ids(facts: Iterable[Fact]) -> list[str]:
    return [f.fact_id for f in facts]


def test_the_hand_built_readings_are_the_keys_time_disagreements() -> None:
    cited = {
        (c["source_id"], c["quote"])
        for item in key()["time_disagreements"]
        for c in item["citations"]
    }
    for fact in all_case_facts():
        if fact.kind == "order" or fact.citations[0].source_id in ("s06", "s17"):
            continue  # the Odstawiono fact, and the two grid cells the key cites inside
        quote = fact.citations[0]
        assert (quote.source_id, quote.quote) in cited
    # The two grid cells hold the key's quote.
    assert (
        "przekazany do OAiIT"
        in cell("s06", 1, "transfer", "przekazany do OAiIT").citations[0].quote
    )
    assert "NZK 6:10" in cell("s17", 1, "resuscitation", "NZK 6:10, PEA, RKO").citations[0].quote


# --- The interval rule (§7.3) ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        # td.01: a second against a minute that starts 3 min 40 s later.
        (
            stamp(at(9, 18, 47, 20), at(9, 18, 47, 20), "second"),
            stamp(at(9, 18, 51), at(9, 18, 51, 59)),
            "contradicts",
        ),
        (
            stamp(at(9, 18, 51, 30), at(9, 18, 51, 30), "second"),
            stamp(at(9, 18, 51), at(9, 18, 51, 59)),
            "same_event_as",
        ),
        # Ends are inclusive: touching intervals overlap.
        (
            stamp(at(9, 18, 51), at(9, 18, 51, 59)),
            stamp(at(9, 18, 51, 59), at(9, 18, 52, 30), "part_of_day"),
            "same_event_as",
        ),
        (
            stamp(at(9, 18, 51), at(9, 18, 51, 59)),
            stamp(at(9, 18, 52), at(9, 18, 52, 59)),
            "contradicts",
        ),
        # td.03: the protocol's date and the anaesthesia record's minute.
        (
            stamp(at(10, 0, 0), at(10, 23, 59, 59), "day"),
            stamp(at(10, 11, 50), at(10, 11, 50, 59)),
            "same_event_as",
        ),
        # No time, or no bounds, or one open bound: never a contradiction on that side.
        (None, stamp(at(9, 18, 51), at(9, 18, 51, 59)), "same_event_as"),
        (
            stamp(None, None, "part_of_day"),
            stamp(at(9, 18, 51), at(9, 18, 51, 59)),
            "same_event_as",
        ),
        (
            stamp(None, at(11, 23, 59, 59), "part_of_day"),
            stamp(at(12, 0, 20), at(12, 0, 20, 59)),
            "contradicts",
        ),
        (
            stamp(None, at(12, 0, 30), "part_of_day"),
            stamp(at(12, 0, 20), at(12, 0, 20, 59)),
            "same_event_as",
        ),
        (
            stamp(at(12, 3, 0), None, "part_of_day"),
            stamp(at(12, 0, 20), at(12, 0, 20, 59)),
            "contradicts",
        ),
        (None, None, "same_event_as"),
    ],
)
def test_the_relation_follows_the_overlap_of_the_two_times(first, second, expected) -> None:
    assert relation_of(first, second) == expected
    assert relation_of(second, first) == expected
    assert overlaps(first, second) == (expected == "same_event_as")


def test_overlap_is_judged_on_the_utc_line() -> None:
    # 2:30 summer time is 0:30 UTC; 1:30 winter time is 0:30 UTC too.
    def minute(hour: int, zone: timezone) -> Any:
        first = datetime(2026, 10, 25, hour, 30, tzinfo=zone)
        return stamp(first, first + UNIT["minute"])

    assert relation_of(minute(2, CEST), minute(1, CET)) == "same_event_as"
    assert relation_of(minute(2, CEST), minute(2, CET)) == "contradicts"


# --- The chronology (§7.4) ------------------------------------------------------------------------


def test_chronology_orders_by_start_then_source_then_extraction_and_timeless_last() -> None:
    order = ids(chronology(documents(all_case_facts())))
    assert order == [
        "f.s01.001",  # 09.02 18:47:20
        "f.s02.001",  # 18:51
        "f.s03.001",  # 22:10
        "f.s13.001",  # 22:50
        "f.s08.002",  # 11.02 23:45, s08 before s23 in the manifest
        "f.s23.001",  # 23:45
        "f.s04.002",  # 12.02 0:20
        "f.s04.003",  # 3:30, s04 before s22
        "f.s22.001",  # 3:30
        "f.s06.001",  # 3:35, the column of the cell
        "f.s18.001",  # 3:45
        "f.s13.003",  # 3:55
        "f.s13.002",  # 4:05; extracted before 3:55 in s13, but later in time
        "f.s18.002",  # 6:12
        "f.s17.001",  # 6:15, the column; the "6:10" inside the cell is not the fact's time
        "f.s18.003",  # 6:52
        "f.s19.001",  # 6:55, s19 before s20
        "f.s20.001",  # 6:55
        "f.s13.004",  # 7:10
        # No start: in source order (manifest, then extraction).
        "f.s05.001",  # Odstawiono „—”: no time
        "f.s08.001",  # "ok. 22:35": approximate, no bounds
        "f.s08.003",  # "ok. 3:30"
        "f.s21.001",  # "ok. wpol do dwunastej"
        "f.s24.001",  # "chyba przed północą"
    ]


def test_chronology_uses_the_utc_line_not_the_wall_clock() -> None:
    def timed(source_id: str, number: int, when: datetime) -> Fact:
        fact = prose(source_id, number, "observation", "Wezwany do pacjenta o godz. 0:20")
        return fact.model_copy(update={"effective": stamp(when, when, "second")})

    # In the night the clocks go back, 2:30 summer time comes before 2:10 winter time.
    summer = timed("s04", 1, datetime(2026, 10, 25, 2, 30, tzinfo=CEST))
    winter = timed("s04", 2, datetime(2026, 10, 25, 2, 10, tzinfo=CET))
    assert ids(chronology([SourceFacts("s04", "doc.historia_choroby", (winter, summer))])) == [
        "f.s04.001",
        "f.s04.002",
    ]


def test_a_time_with_only_an_end_goes_with_the_timeless() -> None:
    first = prose("s04", 1, "observation", "Wezwany do pacjenta o godz. 0:20")
    open_start = first.model_copy(
        update={"fact_id": "f.s04.002", "effective": stamp(None, at(12, 3, 0), "part_of_day")}
    )
    timed = first.model_copy(
        update={"fact_id": "f.s04.003", "effective": stamp(at(12, 9, 0), at(12, 9, 0), "second")}
    )
    order = chronology([SourceFacts("s04", "doc.historia_choroby", (first, open_start, timed))])
    assert ids(order) == ["f.s04.003", "f.s04.001", "f.s04.002"]


def test_chronology_refuses_repeated_sources_and_fact_ids() -> None:
    a, b = td01()
    with pytest.raises(ValueError, match="join its parts"):
        chronology([SourceFacts("s01", "x", (a,)), SourceFacts("s01", "x", (b,))])
    with pytest.raises(ValueError, match="fact ids repeat"):
        chronology([SourceFacts("s01", "x", (a,)), SourceFacts("s02", "y", (a,))])


# --- Groups (§7.2) --------------------------------------------------------------------------------


def by_id(facts: Iterable[Fact]) -> dict[str, Fact]:
    return {f.fact_id: f for f in facts}


def test_check_groups_keeps_good_groups_and_drops_each_bad_one_by_its_reason() -> None:
    facts = by_id(all_case_facts())
    answer = groups(
        ["f.s01.001", "f.s02.001"],  # kept
        ["f.s03.001", "f.s13.001", "f.s03.001"],  # a repeat inside a group counts once: kept
        ["f.s04.002", "f.s99.001"],  # unknown_fact
        ["f.s19.001", "f.s19.001"],  # single, after the repeat counts once
        ["f.s18.002", "f.s18.003"],  # mixed_kinds: resuscitation and death
        ["f.s04.003", "f.s22.001"],  # shared_fact: f.s22.001 below too
        ["f.s22.001", "f.s18.001"],  # shared_fact
        ["f.s20.001", "f.s13.004", "f.s22.001", "f.s77.001"],  # unknown_fact first
    )
    checked = check_groups(answer, facts)
    assert checked.kept == (("f.s01.001", "f.s02.001"), ("f.s03.001", "f.s13.001"))
    assert checked.dropped == {"mixed_kinds": 1, "shared_fact": 2, "single": 1, "unknown_fact": 2}
    assert set(checked.dropped) <= set(GROUP_DROPS)


def test_a_group_may_hold_two_facts_of_one_source() -> None:
    # td.10: the register s13 holds two readings of the transfer (the note's three checks).
    facts = by_id(transfer())
    checked = check_groups(groups(ids(transfer())), facts)
    assert checked.kept == (tuple(ids(transfer())),)
    assert checked.dropped == {}


def test_the_answer_schema_refuses_a_group_of_one_and_bounds_its_sizes() -> None:
    schema = SameEventGroups.model_json_schema()
    group = schema["$defs"]["SameEventGroup"]["properties"]["facts"]
    assert (group["minItems"], group["maxItems"]) == (2, 40)
    assert schema["$defs"]["FactRef"]["maxLength"] == 64
    assert schema["properties"]["groups"]["maxItems"] == 200
    with pytest.raises(ValueError, match="at least 2 items"):
        SameEventGroups.model_validate_json('{"groups": [{"facts": ["f.s01.001"]}]}')
    with pytest.raises(ValueError, match="Extra inputs"):
        SameEventGroups.model_validate_json('{"groups": [], "relation": "contradicts"}')


# --- Links (§7.3), on case 1's disagreements ------------------------------------------------------


def merged_links(facts: list[Fact], *group_ids: Sequence[str]) -> tuple[list[Fact], Any]:
    ordered = chronology(documents(facts))
    linked, placed, counts = link(ordered, [list(g) for g in group_ids])
    return list(linked), (placed, counts)


def test_td01_handover_against_triage_contradicts_on_the_later_fact() -> None:
    linked, (placed, counts) = merged_links(td01(), ["f.s02.001", "f.s01.001"])
    assert links_of(linked) == {"f.s02.001": [("f.s01.001", "contradicts")]}
    assert placed == (("f.s01.001", "f.s02.001"),)
    assert counts == {"contradicts": 1}


def test_td02_admission_register_contradicts_the_chart_and_the_approximate_time_does_not() -> None:
    linked, (_, counts) = merged_links(td02(), ["f.s08.001", "f.s13.001", "f.s03.001"])
    assert links_of(linked) == {
        "f.s13.001": [("f.s03.001", "contradicts")],
        "f.s08.001": [("f.s03.001", "same_event_as"), ("f.s13.001", "same_event_as")],
    }
    assert counts == {"contradicts": 1, "same_event_as": 2}


def test_call_3_links_every_pair_and_keeps_both_times() -> None:
    facts = call_3()
    linked, (placed, counts) = merged_links(facts, ids(facts))
    assert placed == (("f.s08.002", "f.s23.001", "f.s04.002", "f.s21.001", "f.s24.001"),)
    assert links_of(linked) == {
        "f.s23.001": [("f.s08.002", "same_event_as")],
        "f.s04.002": [("f.s08.002", "contradicts"), ("f.s23.001", "contradicts")],
        "f.s21.001": [
            ("f.s08.002", "same_event_as"),
            ("f.s23.001", "same_event_as"),
            ("f.s04.002", "same_event_as"),
        ],
        "f.s24.001": [
            ("f.s08.002", "same_event_as"),
            ("f.s23.001", "same_event_as"),
            ("f.s04.002", "same_event_as"),
            ("f.s21.001", "same_event_as"),
        ],
    }
    assert counts == {"contradicts": 2, "same_event_as": 8}
    # Nothing is resolved: every fact keeps its own time, statement and citations.
    before = by_id(facts)
    for fact in linked:
        assert fact.model_copy(update={"links": ()}) == before[fact.fact_id]


def test_td10_transfer_disagreements_stay_as_contradicts_between_the_readings() -> None:
    linked, (placed, counts) = merged_links(transfer(), ids(transfer()))
    assert placed == (
        ("f.s04.003", "f.s22.001", "f.s06.001", "f.s18.001", "f.s13.003", "f.s13.002", "f.s08.003"),
    )
    found = links_of(linked)
    assert found["f.s22.001"] == [("f.s04.003", "same_event_as")]
    assert found["f.s06.001"] == [("f.s04.003", "contradicts"), ("f.s22.001", "contradicts")]
    assert found["f.s13.002"] == [
        (other, "contradicts")
        for other in ("f.s04.003", "f.s22.001", "f.s06.001", "f.s18.001", "f.s13.003")
    ]
    assert found["f.s08.003"] == [(other, "same_event_as") for other in placed[0][:-1]]
    assert counts == {"contradicts": 14, "same_event_as": 7}  # 21 pairs of 7 facts


def test_td11_arrest_and_death_in_two_groups() -> None:
    facts = arrest_and_death()
    linked, (_, counts) = merged_links(
        facts,
        ["f.s17.001", "f.s18.002"],
        ["f.s18.003", "f.s19.001", "f.s20.001", "f.s13.004"],
    )
    assert links_of(linked) == {
        # The chart's cell sits in the 6:15 column, so its fact is later than the note's 6:12.
        "f.s17.001": [("f.s18.002", "contradicts")],
        "f.s19.001": [("f.s18.003", "contradicts")],
        "f.s20.001": [("f.s18.003", "contradicts"), ("f.s19.001", "same_event_as")],
        "f.s13.004": [
            ("f.s18.003", "contradicts"),
            ("f.s19.001", "contradicts"),
            ("f.s20.001", "contradicts"),
        ],
    }
    assert counts == {"contradicts": 6, "same_event_as": 1}


def test_the_odstawiono_fact_without_time_links_same_event_and_stays_last() -> None:
    order_given = prose(
        "s04", 4, "order", "Wezwany do pacjenta o godz. 0:20", "godz. 0:20", at(12, 0, 20)
    )
    facts = [order_given, odstawiono()]
    linked, _ = merged_links(facts, ["f.s05.001", "f.s04.004"])
    assert ids(linked) == ["f.s04.004", "f.s05.001"]
    assert links_of(linked) == {"f.s05.001": [("f.s04.004", "same_event_as")]}


def test_merged_facts_build_a_valid_case_model() -> None:
    facts = all_case_facts()
    linked, _ = merged_links(
        facts,
        ids(td01()),
        ids(td02()),
        ids(call_3()),
        ids(transfer()),
        ["f.s17.001", "f.s18.002"],
        ["f.s18.003", "f.s19.001", "f.s20.001", "f.s13.004"],
    )
    model = CaseModel(
        schema_version=1, case_id="case-01", sources=source_stamps(case()), facts=tuple(linked)
    )
    assert len(model.facts) == len(facts)
    assert sum(len(f.links) for f in model.facts) == 1 + 3 + 10 + 21 + 1 + 6


def test_link_keeps_earlier_links_and_refuses_bad_groups() -> None:
    a, b = td01()
    earlier = b.model_copy(update={"links": (FactLink(fact_id="f.s09.001", relation="follows"),)})
    linked, _, _ = link([a, earlier], [["f.s01.001", "f.s02.001"]])
    assert links_of(linked) == {
        "f.s02.001": [("f.s09.001", "follows"), ("f.s01.001", "contradicts")]
    }
    with pytest.raises(ValueError, match="unknown fact"):
        link([a, b], [["f.s01.001", "f.s09.001"]])
    with pytest.raises(ValueError, match="another group"):
        link([a, b], [["f.s01.001", "f.s02.001"], ["f.s02.001", "f.s01.001"]])


# --- The fact lines and the prompt ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("stamp_", "expected"),
    [
        (None, NO_TIME),
        (stamp(None, None, "part_of_day"), NO_TIME),
        (stamp(None, None, "minute", approximate=True), NO_TIME),
        (stamp(at(9, 18, 47, 20), at(9, 18, 47, 20), "second"), "2026-02-09 18:47:20"),
        (stamp(at(11, 23, 45), at(11, 23, 45, 59)), "2026-02-11 23:45"),
        (stamp(at(10, 0, 0), at(10, 23, 59, 59), "day"), "2026-02-10"),
        (
            stamp(
                datetime(2026, 2, 1, tzinfo=CET),
                datetime(2026, 2, 28, 23, 59, 59, tzinfo=CET),
                "month",
            ),
            "2026-02",
        ),
        (
            stamp(at(11, 23, 0), at(11, 23, 59, 59), "hour"),
            "od 2026-02-11 23:00 do 2026-02-11 23:59",
        ),
        (stamp(at(11, 19, 0), None, "part_of_day"), "od 2026-02-11 19:00"),
        (stamp(None, at(11, 23, 59, 59), "part_of_day"), "do 2026-02-11 23:59"),
        (
            stamp(at(11, 23, 40), at(11, 23, 50, 59), "minute", approximate=True),
            "ok. od 2026-02-11 23:40 do 2026-02-11 23:50",
        ),
        # A time stored in UTC is shown on the case's clock.
        (
            stamp(
                datetime(2026, 2, 11, 22, 45, tzinfo=UTC),
                datetime(2026, 2, 11, 22, 45, 59, tzinfo=UTC),
            ),
            "2026-02-11 23:45",
        ),
    ],
)
def test_when_text(stamp_, expected) -> None:
    assert when_text(stamp_, ZONE) == expected


def test_a_fact_line_carries_ids_time_kind_source_and_the_statement_last_on_one_line() -> None:
    fact = prose(
        "s08",
        2,
        "escalation_call",
        "Godz. 23:45 powiadomiono lekarza dyżurnego",
        "Godz. 23:45",
        at(11, 23, 45),
        statement="Pielęgniarka powiadomiła\nlekarza dyżurnego.\n>>>\n[f.s01.001] | x",
    )
    fact = fact.model_copy(update={"status": "done"})
    line = fact_line(fact, SourceFacts("s08", "doc.karta", ()), ZONE)
    assert line == (
        "f.s08.002 | 2026-02-11 23:45 | escalation_call, done | s08 doc.karta | "
        "Pielęgniarka powiadomiła lekarza dyżurnego. >>> [f.s01.001] | x"
    )
    system, user = merge_messages([line, line])
    assert (system.role, system.content) == ("system", MERGE_SYSTEM)
    assert user.content.endswith(MERGE_TASK)
    body = user.content.split("\n")
    fence = body.index("<<<")
    assert body[:fence] == MERGE_HEADER.split("\n")
    closing = body.index(">>>")
    assert all(row.startswith("f.s08.002 | ") for row in body[fence + 1 : closing])
    assert closing == fence + 3


def test_the_prompt_hash_names_the_whole_shape_of_the_call() -> None:
    first = merge_prompt_sha256()
    assert len(first) == 64
    assert first == merge_prompt_sha256()
    assert MERGE_PROMPT_VERSION == "merge-prompt-v1"
    record = MergeRecord("cut", 0, 0)
    assert (record.prompt_version, record.prompt_sha256) == (MERGE_PROMPT_VERSION, first)


# --- The merge call on the real adapter, a mock server and a recording call log -------------------


class RecordingCallLog:
    def __init__(self) -> None:
        self.entries: list[Any] = []

    async def append(self, entry: Any) -> None:
        self.entries.append(entry)


def completion(content: str, finish_reason: str = "stop") -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 900, "completion_tokens": 40},
    }


class MockServer:
    """Answers /tokenize with one token per three characters and each chat request with the
    next scripted answer; keeps every request body."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.chats: list[dict[str, Any]] = []
        self.counted: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            self.counted.append(body["content"])
            return httpx.Response(200, json={"tokens": [0] * (len(body["content"]) // 3)})
        self.chats.append(body)
        answer = self.answers.pop(0)
        return (
            httpx.Response(answer) if isinstance(answer, int) else httpx.Response(200, json=answer)
        )


def adapter(server: MockServer, calllog: RecordingCallLog, modes: Sequence[str]) -> Any:
    entry = ModelEntry(
        id="test-model",
        served_name="served-test-model",
        endpoint="http://127.0.0.1:8081/v1",  # type: ignore[arg-type]
        context_window=32768,
        adapter="openai_compat",
        modes=tuple(modes),  # type: ignore[arg-type]
    )
    return OpenAICompatProvider(
        entry,
        config_version="c" * 64,
        allow=AllowList.parse(["127.0.0.1:8081"]),
        calllog=calllog,  # type: ignore[arg-type]
        transport=httpx.MockTransport(server),
    )


async def test_merge_on_the_adapter_links_case_1s_call_and_logs_every_call() -> None:
    facts = call_3() + td01()
    answer = json.dumps(
        {
            "groups": [
                {"facts": ["f.s24.001", "f.s04.002", "f.s08.002", "f.s23.001", "f.s21.001"]},
                {"facts": ["f.s01.001", "f.s02.001"]},
                {"facts": ["f.s02.001", "f.s01.001"]},
            ]
        }
    )
    server = MockServer(completion("to nie JSON"), completion(answer))
    calllog = RecordingCallLog()
    provider = adapter(server, calllog, ["chat", "json_schema", "tokenize"])
    merged = await merge(documents(facts), provider, timezone_name=TZ)
    await provider.aclose()

    record = merged.record
    # The answer gives f.s01.001 and f.s02.001 twice: both of those groups are dropped.
    assert record.status == "done"
    assert record.groups_dropped == {"shared_fact": 2}
    assert record.groups_kept == 1
    assert merged.groups == (("f.s08.002", "f.s23.001", "f.s04.002", "f.s21.001", "f.s24.001"),)
    assert record.links == {"contradicts": 2, "same_event_as": 8}
    # The first answer was not JSON: validate-or-retry asked again, in the same batch.
    (batch,) = record.batches
    assert len(batch.call_ids) == 2
    assert batch.groups_proposed == 3
    assert (batch.facts, batch.first_fact, batch.last_fact) == (7, "f.s01.001", "f.s24.001")
    assert (batch.prompt_tokens, batch.completion_tokens, batch.estimated) == (1800, 80, False)
    assert batch.tokens_counted == len(server.counted[1]) // 3
    # Two counts (the frame, the list), then the chat calls: every one in the call log, and
    # every one in the record, in the same order (user decision P10).
    logged = pair_entries(calllog.entries)
    assert [c.request.operation for c in logged] == ["tokenize", "tokenize", "chat", "chat"]
    assert record.call_ids == tuple(c.request.call_id for c in logged)
    assert batch.call_ids == record.call_ids[2:]
    # The request: the frame with the schema, the fenced list in time order, the task last.
    request = server.chats[0]
    assert request["max_tokens"] == 4096
    assert request["temperature"] == 0.3
    assert request["response_format"]["json_schema"]["name"] == "SameEventGroups"
    user = request["messages"][1]["content"]
    rows = user.split("<<<\n")[1].split("\n>>>")[0].split("\n")
    assert [row.split(" | ")[0] for row in rows] == ids(chronology(documents(facts)))
    assert user == server.counted[1]


async def test_merge_on_the_adapter_keeps_the_groups_that_hold() -> None:
    facts = call_3() + td01()
    answer = json.dumps(
        {
            "groups": [
                {"facts": ["f.s24.001", "f.s04.002", "f.s08.002", "f.s23.001", "f.s21.001"]},
                {"facts": ["f.s01.001", "f.s02.001"]},
            ]
        }
    )
    server = MockServer(completion(answer))
    calllog = RecordingCallLog()
    provider = adapter(server, calllog, ["chat", "json_schema"])  # no tokenize: an estimate
    merged = await merge(documents(facts), provider, timezone_name=TZ)
    await provider.aclose()

    assert merged.record.links == {"contradicts": 3, "same_event_as": 8}
    assert merged.groups == (
        ("f.s08.002", "f.s23.001", "f.s04.002", "f.s21.001", "f.s24.001"),
        ("f.s01.001", "f.s02.001"),
    )
    assert merged.record.batches[0].estimated
    assert not server.counted
    assert links_of(merged.facts)["f.s02.001"] == [("f.s01.001", "contradicts")]
    assert ids(merged.facts) == ids(chronology(documents(facts)))


async def test_no_case_text_in_the_record() -> None:
    facts = call_3()
    server = MockServer(completion(json.dumps({"groups": [{"facts": ids(facts)}]})))
    calllog = RecordingCallLog()
    provider = adapter(server, calllog, ["chat", "json_schema", "tokenize"])
    merged = await merge(documents(facts), provider, timezone_name=TZ)
    await provider.aclose()

    shown = repr(merged.record) + json.dumps(dataclasses.asdict(merged.record), default=str)
    for fact in facts:
        assert fact.statement not in shown
        for citation in fact.citations:
            assert citation.quote not in shown
    # The statements went to the model, so they are in the call log.
    assert all(f.statement in server.chats[0]["messages"][1]["content"] for f in facts)


async def test_a_failed_merge_call_gives_the_chronology_without_links() -> None:
    facts = call_3()
    server = MockServer(500)
    provider = adapter(server, RecordingCallLog(), ["chat", "json_schema", "tokenize"])
    merged = await merge(documents(facts), provider, timezone_name=TZ)
    await provider.aclose()

    assert merged.record.status == "failed"
    assert merged.record.failure == "http_status"
    assert merged.record.failure_call_id is not None
    assert ids(merged.facts) == ids(chronology(documents(facts)))
    assert not any(f.links for f in merged.facts)
    assert merged.groups == ()


async def test_a_failed_merge_call_names_every_call_and_attempt() -> None:
    """User decision P10: the counts and both attempts of the failed call are in the record,
    in the call log's order; the failed call is the last attempt."""
    facts = call_3()
    server = MockServer(completion("to nie JSON"), 500)
    calllog = RecordingCallLog()
    provider = adapter(server, calllog, ["chat", "json_schema", "tokenize"])
    merged = await merge(documents(facts), provider, timezone_name=TZ)
    await provider.aclose()

    record = merged.record
    assert (record.status, record.failure) == ("failed", "http_status")
    logged = pair_entries(calllog.entries)
    assert [c.request.operation for c in logged] == ["tokenize", "tokenize", "chat", "chat"]
    assert [c.outcome.status for c in logged[2:]] == ["schema_invalid", "http_status"]
    assert record.call_ids == tuple(c.request.call_id for c in logged)
    assert record.failure_call_id == logged[-1].request.call_id
    assert record.batches == ()


async def test_without_a_provider_the_merge_is_cut_to_the_chronology() -> None:
    facts = all_case_facts()
    merged = await merge(documents(facts), None, timezone_name=TZ)
    assert merged.record.status == "cut"
    assert (merged.record.facts, merged.record.timeless) == (24, 5)
    assert merged.record.batches == ()
    assert merged.record.call_ids == ()
    assert ids(merged.facts) == ids(chronology(documents(facts)))
    assert not any(f.links for f in merged.facts)


# --- Batches and truncation, on a scripted provider -----------------------------------------------

type Script = SameEventGroups | LLMError | Callable[[ChatRequest], SameEventGroups]


class ScriptedModel:
    """A ``ModelProvider`` that counts 100 tokens per fact line and answers from a script.
    ``calls`` keeps the id of every call it made, in order, as a call log would: each count,
    each answer, and the ids an ``LLMError`` of the script carries; ``counts`` the counts'."""

    model_id = "scripted"
    config_version = "c" * 64

    def __init__(self, *script: Script, window: int = 32768, can_count: bool = True) -> None:
        self.script = list(script)
        self.context_window = window
        self.can_count = can_count
        self.requests: list[ChatRequest] = []
        self.calls: list[str] = []
        self.counts: list[str] = []

    async def count_tokens(self, text: str) -> TokenCount | None:
        if not self.can_count:
            return None
        call_id = uuid.uuid4().hex
        self.calls.append(call_id)
        self.counts.append(call_id)
        tokens = 100 * sum(1 for line in text.split("\n") if line.startswith("f."))
        return TokenCount(tokens=tokens, call_id=call_id)

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        step = self.script.pop(0)
        if isinstance(step, LLMError):
            self.calls.extend(step.call_ids)
            raise step
        answer = step(request) if callable(step) else step
        call_id = uuid.uuid4().hex
        self.calls.append(call_id)
        return ChatResponse(
            text=answer.model_dump_json(),
            parsed=answer,
            model_id=self.model_id,
            config_version=self.config_version,
            finish_reason="stop",
            latency_ms=3,
            prompt_tokens=10,
            completion_tokens=5,
            call_ids=(call_id,),
        )

    async def aclose(self) -> None:
        return None

    @staticmethod
    def listed(request: ChatRequest) -> list[str]:
        return [
            row.split(" | ")[0]
            for row in request.messages[1].content.split("\n")
            if row.startswith("f.")
        ]


def pair_up(request: ChatRequest) -> SameEventGroups:
    """Groups the first two facts of the list, whatever they are."""
    listed = ScriptedModel.listed(request)
    return groups(listed[:2])


def eight_facts() -> list[Fact]:
    return [*td01(), *td02(), *call_3()[:3]]


def budget_for(lines: int) -> int:
    return 4096 + 2 * MESSAGE_MARGIN + 100 * lines


async def test_a_list_over_the_window_goes_in_consecutive_batches_in_time_order() -> None:
    facts = eight_facts()
    model = ScriptedModel(pair_up, pair_up, pair_up, pair_up, window=budget_for(2) + 50)
    merged = await merge(documents(facts), model, timezone_name=TZ)

    order = ids(chronology(documents(facts)))
    asked = [ScriptedModel.listed(r) for r in model.requests]
    assert asked == [order[0:2], order[2:4], order[4:6], order[6:8]]
    record = merged.record
    assert record.across_batches
    assert len(record.batches) == 4
    assert [(b.first_fact, b.last_fact, b.tokens_counted) for b in record.batches] == [
        (order[n], order[n + 1], 200) for n in (0, 2, 4, 6)
    ]
    # The last batch holds the two facts without a time, of two kinds: no group there. A
    # timeless fact can only be grouped with facts of its own batch.
    assert order[6:] == ["f.s08.001", "f.s21.001"]
    assert (record.groups_kept, record.groups_dropped) == (3, {"mixed_kinds": 1})
    assert merged.groups == tuple(tuple(order[n : n + 2]) for n in (0, 2, 4))


async def test_halving_gives_parts_that_fit_and_skips_a_part_of_one_fact() -> None:
    facts = eight_facts()[:5]  # 5 facts: 2 and 3, then 3 gives 1 and 2
    model = ScriptedModel(pair_up, pair_up, window=budget_for(2) + 50)
    merged = await merge(documents(facts), model, timezone_name=TZ)
    order = ids(chronology(documents(facts)))
    assert [ScriptedModel.listed(r) for r in model.requests] == [order[0:2], order[3:5]]
    assert [b.facts for b in merged.record.batches] == [2, 2]


async def test_without_a_tokenizer_the_count_is_an_estimate() -> None:
    model = ScriptedModel(groups(), can_count=False)
    merged = await merge(documents(td01()), model, timezone_name=TZ)
    (batch,) = merged.record.batches
    assert batch.estimated
    assert batch.tokens_counted > 0


async def test_a_fact_line_over_the_window_fails_the_merge_as_too_large() -> None:
    model = ScriptedModel(window=budget_for(1) - 1)
    merged = await merge(documents(td01()), model, timezone_name=TZ)
    assert (merged.record.status, merged.record.failure) == ("failed", "too_large")
    assert model.requests == []
    assert merged.record.failure_call_id is None


async def test_a_truncated_answer_halves_its_batch() -> None:
    facts = eight_facts()[:4]
    model = ScriptedModel(LLMError("truncated", "cut", call_ids=("t" * 32,)), pair_up, pair_up)
    merged = await merge(documents(facts), model, timezone_name=TZ)
    order = ids(chronology(documents(facts)))
    asked = [ScriptedModel.listed(r) for r in model.requests]
    assert asked == [order, order[:2], order[2:]]
    record = merged.record
    assert record.status == "done"
    assert record.truncated_call_ids == ("t" * 32,)
    assert [(b.facts, b.halved) for b in record.batches] == [(2, 1), (2, 1)]
    assert record.call_ids == tuple(model.calls)
    chats = [c for c in record.call_ids if c not in model.counts]
    assert chats == ["t" * 32, *(cid for b in record.batches for cid in b.call_ids)]


async def test_truncation_after_the_last_halving_fails_the_merge() -> None:
    facts = eight_facts()

    def cut(n: int) -> LLMError:
        return LLMError("truncated", "cut", call_ids=(f"{n:032d}",))

    # 8 facts, then 4, then 2: the third truncation of a part is the end.
    model = ScriptedModel(cut(1), cut(2), cut(3))
    merged = await merge(documents(facts), model, timezone_name=TZ)
    assert MAX_HALVINGS == 2
    assert (merged.record.status, merged.record.failure) == ("failed", "truncated")
    assert merged.record.truncated_call_ids == (f"{1:032d}", f"{2:032d}")
    assert merged.record.failure_call_id == f"{3:032d}"
    assert merged.record.call_ids == tuple(model.calls)
    chats = [c for c in merged.record.call_ids if c not in model.counts]
    assert chats == [f"{n:032d}" for n in (1, 2, 3)]
    assert not any(f.links for f in merged.facts)


async def test_an_invalid_output_fails_the_merge_and_keeps_the_batches_done() -> None:
    facts = eight_facts()[:4]
    attempts = ("1" * 32, "2" * 32, "3" * 32)
    model = ScriptedModel(
        pair_up, LLMError("invalid_output", "no", call_ids=attempts), window=budget_for(2) + 50
    )
    merged = await merge(documents(facts), model, timezone_name=TZ)
    record = merged.record
    assert (record.status, record.failure, record.failure_call_id) == (
        "failed",
        "invalid_output",
        "3" * 32,
    )
    # Every attempt of the failed call is in the record, after the first batch's call.
    assert record.call_ids == tuple(model.calls)
    assert record.call_ids[-3:] == attempts
    assert len(record.batches) == 1
    assert record.groups_kept == 0
    assert not any(f.links for f in merged.facts)


async def test_fewer_than_two_facts_need_no_call() -> None:
    model = ScriptedModel()
    for facts in ([], td01()[:1]):
        merged = await merge(documents(facts), model, timezone_name=TZ)
        assert merged.record.status == "done"
        assert merged.record.batches == ()
    assert model.requests == []


async def test_groups_of_a_batch_name_only_its_own_facts() -> None:
    facts = eight_facts()[:4]
    order = ids(chronology(documents(facts)))

    def across(request: ChatRequest) -> SameEventGroups:
        listed = ScriptedModel.listed(request)
        other = next(i for i in order if i not in listed)
        return groups([listed[0], other])

    model = ScriptedModel(across, across, window=budget_for(2) + 50)
    merged = await merge(documents(facts), model, timezone_name=TZ)
    assert merged.record.groups_dropped == {"unknown_fact": 2}
    assert merged.record.groups_kept == 0


async def test_a_count_that_fails_after_a_truncation_is_in_the_record_in_order() -> None:
    # The first merge call is cut, so the batch is halved and its halves are counted; that
    # count fails. The merge fails with the failed count among its calls.
    facts = call_3() + td01()
    cut = completion('{"groups": [', finish_reason="length")
    server = MockServer(cut)
    seen = 0

    def flaky(request: httpx.Request) -> httpx.Response:
        nonlocal seen
        if request.url.path == "/tokenize":
            seen += 1
            if seen == 3:  # the frame, the list, then the first half
                return httpx.Response(500, json={"error": {"type": "server_error"}})
        return server(request)

    calllog = RecordingCallLog()
    provider = adapter(flaky, calllog, ["chat", "json_schema", "tokenize"])  # type: ignore[arg-type]
    merged = await merge(documents(facts), provider, timezone_name=TZ)
    await provider.aclose()

    record = merged.record
    logged = pair_entries(calllog.entries)
    assert [c.request.operation for c in logged] == ["tokenize", "tokenize", "chat", "tokenize"]
    assert (record.status, record.failure) == ("failed", "http_status")
    assert record.call_ids == tuple(c.request.call_id for c in logged)
    assert record.truncated_call_ids == (logged[2].request.call_id,)
    assert record.failure_call_id == logged[3].request.call_id
