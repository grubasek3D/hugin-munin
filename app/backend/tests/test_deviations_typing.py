"""Package 1.7, step A1: the clause-typing format, its loader and its review table.

Every typing here is synthetic and types a synthetic procedure (``ST-PR-77``), never the real
corpus: the real typing is drafted later from the procedures alone, and must not inherit a
choice from these tests. The real corpus is only read, to show that a YAML file beside it
changes nothing the indexes see (D119).
"""

import copy
import hashlib
import logging
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml
from pydantic import ValidationError

from hugin.case.model import FactKind, FactStatus
from hugin.case.vocabularies import doc_type_ids, grid_parameter_ids
from hugin.deviations import (
    FACT_KINDS,
    FACT_STATUSES,
    GRID_FINDINGS,
    TYPING_FILENAME,
    ClauseTyping,
    FrequencyEntry,
    GridEntry,
    IntervalEntry,
    NeedsReadingEntry,
    NotCheckableEntry,
    OrderEntry,
    PresenceEntry,
    Refusal,
    ThresholdEntry,
    TypingError,
    clause_text_sha256,
    load_typing,
    parse_typing,
    render_review_table,
)
from hugin.deviations.typing_format import (
    CLAUSE_KINDS,
    MAX_MINUTES,
    ClauseEntry,
    Event,
    TypingFile,
    grid_document_types,
)
from hugin.deviations.typing_loader import (
    MAX_CLAUSES,
    MAX_EVENTS,
    MAX_FILE_BYTES,
    clause_minutes,
)
from hugin.grid.result import MissedRound, NotCharted, NoticeCode, NotMeasured, OrderCheckKind
from hugin.retrieval import Procedure, WhitespaceCounter, load_procedures, parse_procedure

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
PROCEDURES = REPO_ROOT / "testdata" / "procedures"
FIXTURES = Path(__file__).parent / "fixtures" / "deviations"
MARK = "ZZTEKSTKLAUZULIZZ"  # stands for clause or file text that must never reach a message

PROCEDURE = f"""---
code: ST-PR-77
title: Próba typowania
clause_id_rule: "<code>.<number>: the clause printed 1.1. has the id ST-PR-77.1.1"
---

# ST-PR-77 Próba typowania

## 1. Postępowanie

1.1. Po wyniku próby 7 lub więcej pielęgniarka natychmiast powiadamia lekarza.

1.2. Lekarz ocenia pacjenta w ciągu 30 minut od powiadomienia.

1.3. Przy wyniku 5 lub 6 pomiar powtarza się co godzinę, przy 7 co 30 minut, przy 4 co 4 godziny.

1.4. Posiew pobiera się przed podaniem antybiotyku.

1.5. Na dyżurze nocnym są co najmniej 3 pielęgniarki.

1.6. Kartę obserwacji wypełnia się w każdej rundzie.

1.7. Zlecenie ustne lekarz zapisuje niezwłocznie | w karcie zleceń.

## 2. Zakres

2.1. Procedura dotyczy oddziału próbnego {MARK}.

2.2. Lekarz opisuje rozmowę z rodziną.

2.3. Antybiotyk podaje się w ciągu 60 minut przed nacięciem skóry.
"""

EVENTS: dict[str, Any] = {
    "ev.score_7_plus": {
        "label": "wynik próby 7 lub więcej",
        "observations": {"parameter_id": "par.news2", "min": 7},
    },
    "ev.call_doctor": {
        "label": "powiadomienie lekarza",
        "facts": {
            "kinds": ["escalation_call", "consultation"],
            "statuses": ["done", "unknown"],
            "stems": [["lekarz"], ["powiadom", "wezwa"]],
        },
    },
    "ev.doctor_assessment": {
        "label": "ocena lekarska",
        "facts": {"kinds": ["consultation"], "statuses": ["done"]},
    },
    "ev.culture": {
        "label": "pobranie posiewu",
        "facts": {"kinds": ["procedure", "order"], "statuses": ["done"], "stems": [["posiew"]]},
    },
    "ev.antibiotic": {
        "label": "podanie antybiotyku",
        "facts": {"kinds": ["administration"], "statuses": ["done"], "stems": [["antybiot"]]},
    },
    "ev.night_nurses": {
        "label": "liczba pielęgniarek na dyżurze nocnym",
        "facts": {"kinds": ["other"], "statuses": ["done", "unknown"], "stems": [["pielęgniar"]]},
    },
    "ev.incision": {
        "label": "nacięcie skóry",
        "observations": {"parameter_id": "par.zdarzenie", "stems": [["nacię"]]},
    },
}


def clauses() -> dict[str, Any]:
    return {
        "ST-PR-77.1.1": {
            "kind": "presence",
            "trigger": "ev.score_7_plus",
            "expect": "ev.call_doctor",
            "within_minutes": 15,
            "limit_from": "interpretation",
            "limit_word": "natychmiast",
            "not_checked": ["kto powiadomił"],
        },
        "ST-PR-77.1.2": {
            "kind": "interval",
            "from": "ev.call_doctor",
            "to": "ev.doctor_assessment",
            "within_minutes": 30,
            "limit_from": "clause",
        },
        "ST-PR-77.1.3": {
            "kind": "frequency",
            "parameter_id": "par.news2",
            "bands": [{"min": 5, "max": 6, "within_minutes": 60}],
            "limit_from": "clause",
        },
        "ST-PR-77.1.4": {"kind": "order", "first": "ev.culture", "then": "ev.antibiotic"},
        "ST-PR-77.1.5": {
            "kind": "threshold",
            "subject": "ev.night_nurses",
            "at_least": 3,
            "limit_from": "clause",
        },
        "ST-PR-77.1.6": {"kind": "grid", "finding": "missed_round"},
        "ST-PR-77.1.7": {
            "kind": "grid",
            "finding": "verbal_order",
            "within_minutes": 60,
            "limit_from": "interpretation",
            "limit_word": "niezwłocznie",
        },
        "ST-PR-77.2.1": {"kind": "not_checkable"},
        "ST-PR-77.2.2": {"kind": "needs_reading"},
        "ST-PR-77.2.3": {
            "kind": "interval",
            "direction": "before",
            "from": "ev.antibiotic",
            "to": "ev.incision",
            "within_minutes": 60,
            "horizon_minutes": 120,
            "limit_from": "clause",
        },
    }


@pytest.fixture(scope="module")
def procedures(tmp_path_factory: pytest.TempPathFactory) -> list[Procedure]:
    directory = tmp_path_factory.mktemp("procedures")
    (directory / "ST-PR-77-proba.md").write_text(PROCEDURE, encoding="utf-8")
    return load_procedures(directory)


@pytest.fixture(scope="module")
def hashes(procedures: list[Procedure]) -> dict[str, str]:
    return {c.id: clause_text_sha256(c) for p in procedures for c in p.clauses}


def typing_dict(hashes: dict[str, str]) -> dict[str, Any]:
    entries = clauses()
    return {
        "typing_format": 1,
        "events": copy.deepcopy(EVENTS),
        "clauses": {cid: {"text_sha256": hashes[cid], **entry} for cid, entry in entries.items()},
    }


def dump(data: object) -> bytes:
    return yaml.safe_dump(data, allow_unicode=True, sort_keys=False).encode("utf-8")


def refused(raw: bytes, procedures: list[Procedure]) -> tuple[Refusal, ...]:
    with pytest.raises(TypingError) as caught:
        parse_typing(raw, procedures)
    return caught.value.refusals


def mutated(hashes: dict[str, str], change: Callable[[dict[str, Any]], object]) -> bytes:
    data = typing_dict(hashes)
    change(data)
    return dump(data)


# --- What loads ---------------------------------------------------------------------------


def test_every_kind_loads_in_corpus_order(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    raw = dump(typing_dict(hashes))
    typing = parse_typing(raw, procedures)
    assert typing.clause_ids == tuple(hashes)
    assert tuple(typing.entries) == tuple(hashes)
    assert dict(typing.untyped) == {}
    assert typing.typing_sha256 == hashlib.sha256(raw).hexdigest()
    kinds = {cid: type(entry) for cid, entry in typing.entries.items()}
    assert kinds == {
        "ST-PR-77.1.1": PresenceEntry,
        "ST-PR-77.1.2": IntervalEntry,
        "ST-PR-77.1.3": FrequencyEntry,
        "ST-PR-77.1.4": OrderEntry,
        "ST-PR-77.1.5": ThresholdEntry,
        "ST-PR-77.1.6": GridEntry,
        "ST-PR-77.1.7": GridEntry,
        "ST-PR-77.2.1": NotCheckableEntry,
        "ST-PR-77.2.2": NeedsReadingEntry,
        "ST-PR-77.2.3": IntervalEntry,
    }
    interval = typing.entries["ST-PR-77.1.2"]
    assert isinstance(interval, IntervalEntry)
    assert (interval.direction, interval.from_, interval.to) == (
        "after",
        "ev.call_doctor",
        "ev.doctor_assessment",
    )
    assert interval.event_refs() == (("from", "ev.call_doctor"), ("to", "ev.doctor_assessment"))
    assert set(typing.events) == set(EVENTS)
    with pytest.raises(TypeError):
        typing.entries["ST-PR-77.1.2"] = interval  # type: ignore[index]


def test_clause_hash_is_over_the_text_the_parser_returns(procedures: list[Procedure]) -> None:
    clause = procedures[0].clauses[0]
    assert clause.text.startswith("1.1. ")
    assert clause.text == procedures[0].text[clause.char_start : clause.char_end]
    expected = hashlib.sha256(clause.text.encode("utf-8")).hexdigest()
    assert clause_text_sha256(clause) == expected
    assert clause_text_sha256(clause) != hashlib.sha256(clause.body.encode("utf-8")).hexdigest()


def test_file_hash_is_over_the_bytes(procedures: list[Procedure], hashes: dict[str, str]) -> None:
    raw = dump(typing_dict(hashes))
    first = parse_typing(raw, procedures)
    second = parse_typing(b"# a comment\n" + raw, procedures)
    assert first.typing_sha256 != second.typing_sha256
    assert dict(first.entries) == dict(second.entries)


def test_untyped_clauses_are_returned_with_a_reason(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    def change(data: dict[str, Any]) -> None:
        del data["clauses"]["ST-PR-77.2.2"]
        # Stale: the hash of another text. Its limit word is not looked for in the new text.
        data["clauses"]["ST-PR-77.1.1"]["text_sha256"] = hashes["ST-PR-77.1.2"]
        data["clauses"]["ST-PR-77.1.1"]["limit_word"] = "nigdzie"

    typing = parse_typing(mutated(hashes, change), procedures)
    assert dict(typing.untyped) == {"ST-PR-77.1.1": "stale_hash", "ST-PR-77.2.2": "no_entry"}
    assert set(typing.entries) == set(hashes) - {"ST-PR-77.1.1", "ST-PR-77.2.2"}
    assert typing.clause_ids == tuple(hashes)


def test_a_typing_with_no_events_and_no_clauses_leaves_all_untyped(
    procedures: list[Procedure],
) -> None:
    typing = parse_typing(b"typing_format: 1\nclauses: {}\n", procedures)
    assert set(typing.untyped.values()) == {"no_entry"}
    assert len(typing.untyped) == 10


# --- Refusals: references -------------------------------------------------------------------


def test_unknown_clause_id(procedures: list[Procedure], hashes: dict[str, str]) -> None:
    def change(data: dict[str, Any]) -> None:
        data["clauses"]["ST-PR-77.9.9"] = {"text_sha256": "0" * 64, "kind": "needs_reading"}

    assert refused(mutated(hashes, change), procedures) == (
        Refusal("unknown_clause", clause_id="ST-PR-77.9.9"),
    )


def test_every_unresolved_event_is_named(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    def change(data: dict[str, Any]) -> None:
        del data["events"]["ev.call_doctor"]

    assert refused(mutated(hashes, change), procedures) == (
        Refusal("unknown_event", clause_id="ST-PR-77.1.1", field="expect"),
        Refusal("unknown_event", clause_id="ST-PR-77.1.2", field="from"),
    )


def test_limit_word_must_stand_in_its_clause(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    def change(data: dict[str, Any]) -> None:
        data["clauses"]["ST-PR-77.1.1"]["limit_word"] = "niezwłocznie"
        data["clauses"]["ST-PR-77.1.7"]["limit_word"] = "NIEZWŁOCZNIE"  # folded, so it stands

    assert refused(mutated(hashes, change), procedures) == (
        Refusal("limit_word_not_in_clause", clause_id="ST-PR-77.1.1", field="limit_word"),
    )


# --- Refusals: fields per kind ----------------------------------------------------------------


def _drop(cid: str, field: str) -> Callable[[dict[str, Any]], object]:
    return lambda data: data["clauses"][cid].pop(field)


def _set(cid: str, field: str, value: object) -> Callable[[dict[str, Any]], object]:
    return lambda data: data["clauses"][cid].__setitem__(field, value)


FIELD_CASES = [
    # missing
    ("ST-PR-77.1.1", _drop("ST-PR-77.1.1", "expect"), "missing_field", "expect"),
    ("ST-PR-77.1.2", _drop("ST-PR-77.1.2", "from"), "missing_field", "from"),
    ("ST-PR-77.1.2", _drop("ST-PR-77.1.2", "limit_from"), "missing_field", "limit_from"),
    ("ST-PR-77.1.1", _drop("ST-PR-77.1.1", "limit_word"), "missing_field", "limit_word"),
    ("ST-PR-77.1.3", _drop("ST-PR-77.1.3", "bands"), "missing_field", "bands"),
    ("ST-PR-77.1.4", _drop("ST-PR-77.1.4", "then"), "missing_field", "then"),
    ("ST-PR-77.1.5", _drop("ST-PR-77.1.5", "at_least"), "missing_field", "at_least/at_most"),
    ("ST-PR-77.1.7", _drop("ST-PR-77.1.7", "within_minutes"), "missing_field", "within_minutes"),
    ("ST-PR-77.2.1", _drop("ST-PR-77.2.1", "text_sha256"), "missing_field", "text_sha256"),
    ("ST-PR-77.2.2", _drop("ST-PR-77.2.2", "kind"), "missing_field", "kind"),
    # surplus
    ("ST-PR-77.2.2", _set("ST-PR-77.2.2", "trigger", "ev.call_doctor"), "surplus_field", "trigger"),
    ("ST-PR-77.2.1", _set("ST-PR-77.2.1", "not_checked", ["x"]), "surplus_field", "not_checked"),
    ("ST-PR-77.1.4", _set("ST-PR-77.1.4", "within_minutes", 5), "surplus_field", "within_minutes"),
    ("ST-PR-77.1.4", _set("ST-PR-77.1.4", "limit_from", "clause"), "surplus_field", "limit_from"),
    (
        "ST-PR-77.1.5",
        _set("ST-PR-77.1.5", "horizon_minutes", 60),
        "surplus_field",
        "horizon_minutes",
    ),
    ("ST-PR-77.1.6", _set("ST-PR-77.1.6", "within_minutes", 30), "surplus_field", "within_minutes"),
    ("ST-PR-77.1.6", _set("ST-PR-77.1.6", "limit_from", "clause"), "surplus_field", "limit_from"),
    ("ST-PR-77.1.2", _set("ST-PR-77.1.2", "limit_word", "ciągu"), "surplus_field", "limit_word"),
    ("ST-PR-77.2.3", _set("ST-PR-77.2.3", "trigger", "ev.culture"), "surplus_field", "trigger"),
    ("ST-PR-77.1.1", _set("ST-PR-77.1.1", "withn_minutes", 5), "surplus_field", "withn_minutes"),
]


@pytest.mark.parametrize(("cid", "change", "code", "field"), FIELD_CASES)
def test_missing_or_surplus_field_for_the_kind(
    procedures: list[Procedure],
    hashes: dict[str, str],
    cid: str,
    change: Callable[[dict[str, Any]], object],
    code: str,
    field: str,
) -> None:
    assert refused(mutated(hashes, change), procedures) == (
        Refusal(code, clause_id=cid, field=field),  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("minutes", [0, -15])
@pytest.mark.parametrize(
    ("cid", "field"),
    [
        ("ST-PR-77.1.1", "within_minutes"),
        ("ST-PR-77.1.2", "within_minutes"),
        ("ST-PR-77.1.7", "within_minutes"),
        ("ST-PR-77.2.3", "horizon_minutes"),
    ],
)
def test_non_positive_limits(
    procedures: list[Procedure], hashes: dict[str, str], minutes: int, cid: str, field: str
) -> None:
    raw = mutated(hashes, _set(cid, field, minutes))
    assert refused(raw, procedures) == (Refusal("non_positive_limit", clause_id=cid, field=field),)


def test_non_positive_band_limit(procedures: list[Procedure], hashes: dict[str, str]) -> None:
    def change(data: dict[str, Any]) -> None:
        data["clauses"]["ST-PR-77.1.3"]["bands"][0]["within_minutes"] = 0

    assert refused(mutated(hashes, change), procedures) == (
        Refusal("non_positive_limit", clause_id="ST-PR-77.1.3", field="bands.0.within_minutes"),
    )


@pytest.mark.parametrize("value", ["15", True, 15.0, None])
def test_minutes_are_whole_numbers(
    procedures: list[Procedure], hashes: dict[str, str], value: object
) -> None:
    raw = mutated(hashes, _set("ST-PR-77.1.2", "within_minutes", value))
    assert refused(raw, procedures) == (
        Refusal("bad_value", clause_id="ST-PR-77.1.2", field="within_minutes"),
    )


def test_horizon_is_never_shorter_than_the_limit(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    def change(data: dict[str, Any]) -> None:
        data["clauses"]["ST-PR-77.1.2"]["horizon_minutes"] = 20  # limit 30
        data["clauses"]["ST-PR-77.1.1"]["within_minutes"] = 400  # default horizon 360
        data["clauses"]["ST-PR-77.1.3"]["bands"].append({"min": 0, "max": 4, "within_minutes": 720})

    field = "horizon_minutes"
    assert refused(mutated(hashes, change), procedures) == (
        Refusal("horizon_below_limit", clause_id="ST-PR-77.1.1", field=field),
        Refusal("horizon_below_limit", clause_id="ST-PR-77.1.2", field=field),
        Refusal("horizon_below_limit", clause_id="ST-PR-77.1.3", field=field),
    )


# --- Refusals: the allowed sets ---------------------------------------------------------------


def _event(event_id: str, *path: str | int, value: object) -> Callable[[dict[str, Any]], object]:
    def change(data: dict[str, Any]) -> None:
        target = data["events"][event_id]
        for part in path[:-1]:
            target = target[part]
        target[path[-1]] = value

    return change


SET_CASES = [
    (_event("ev.call_doctor", "facts", "kinds", value=["escalation"]), "unknown_fact_kind",
     "ev.call_doctor", "facts.kinds.0"),
    (_event("ev.call_doctor", "facts", "statuses", value=["done", "given"]), "unknown_status",
     "ev.call_doctor", "facts.statuses.1"),
    (_event("ev.call_doctor", "facts", "statuses", value=["not_done"]), "status_not_done",
     "ev.call_doctor", "facts.statuses.0"),
    (_event("ev.score_7_plus", "observations", "parameter_id", value="par.news3"),
     "unknown_parameter", "ev.score_7_plus", "observations.parameter_id"),
]  # fmt: skip


@pytest.mark.parametrize(("change", "code", "event_id", "field"), SET_CASES)
def test_unknown_values_of_the_case_models_sets(
    procedures: list[Procedure],
    hashes: dict[str, str],
    change: Callable[[dict[str, Any]], object],
    code: str,
    event_id: str,
    field: str,
) -> None:
    assert refused(mutated(hashes, change), procedures) == (
        Refusal(code, event_id=event_id, field=field),  # type: ignore[arg-type]
    )


def test_unknown_parameter_and_finding_in_a_clause(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    def change(data: dict[str, Any]) -> None:
        data["clauses"]["ST-PR-77.1.3"]["parameter_id"] = "par.news3"
        data["clauses"]["ST-PR-77.1.6"]["finding"] = "late_round"

    assert refused(mutated(hashes, change), procedures) == (
        Refusal("unknown_parameter", clause_id="ST-PR-77.1.3", field="parameter_id"),
        Refusal("unknown_finding", clause_id="ST-PR-77.1.6", field="finding"),
    )


def test_allowed_sets_are_taken_from_the_code() -> None:
    assert frozenset(get_args(FactKind.__value__)) == FACT_KINDS
    assert frozenset(get_args(FactStatus.__value__)) == FACT_STATUSES
    gap_kinds = {cls.model_fields["kind"].default for cls in (MissedRound, NotMeasured, NotCharted)}
    order_kinds = set(get_args(OrderCheckKind.__value__))
    assert set(GRID_FINDINGS) == gap_kinds | order_kinds | {"entry_delay"}
    assert "entry_delay" in get_args(NoticeCode.__value__)
    union = get_args(get_args(ClauseEntry.__value__)[0])
    assert {cls.model_fields["kind"].annotation.__args__[0] for cls in union} == CLAUSE_KINDS
    assert "par.news2" in grid_parameter_ids()


@pytest.mark.parametrize("finding", sorted(GRID_FINDINGS))
def test_every_parser_finding_is_accepted(
    procedures: list[Procedure], hashes: dict[str, str], finding: str
) -> None:
    cid = "ST-PR-77.2.3"  # its clause states 60 minutes

    def change(data: dict[str, Any]) -> None:
        entry: dict[str, object] = {
            "text_sha256": hashes[cid],
            "kind": "grid",
            "finding": finding,
        }
        if finding in ("entry_delay", "verbal_order"):
            entry |= {"within_minutes": 60, "limit_from": "clause"}
        data["clauses"][cid] = entry

    typing = parse_typing(mutated(hashes, change), procedures)
    assert isinstance(typing.entries[cid], GridEntry)


# --- Refusals: selectors, bands, stems -------------------------------------------------------


SELECTOR_CASES = [
    (_event("ev.doctor_assessment", "observations", value={"parameter_id": "par.news2"}),
     "bad_selector", "ev.doctor_assessment", None),
    (lambda d: d["events"]["ev.doctor_assessment"].pop("facts"), "bad_selector",
     "ev.doctor_assessment", None),
    (_event("ev.score_7_plus", "observations", "stems", value=[["wysok"]]), "bad_selector",
     "ev.score_7_plus", "observations"),
    (_event("ev.incision", "observations", value={"parameter_id": "par.zdarzenie", "min": 1}),
     "band_not_numeric", "ev.incision", "observations.parameter_id"),
    (_event("ev.score_7_plus", "observations", "max", value=3), "bad_band", "ev.score_7_plus",
     "observations"),
    (_event("ev.call_doctor", "facts", "stems", value=[["Lekarz"]]), "bad_stem",
     "ev.call_doctor", "facts.stems.0.0"),
    (_event("ev.call_doctor", "facts", "stems", value=[["lekarz dyżurny"]]), "bad_stem",
     "ev.call_doctor", "facts.stems.0.0"),
    (_event("ev.call_doctor", "facts", "stems", value=[["lek."]]), "bad_stem",
     "ev.call_doctor", "facts.stems.0.0"),
    (_event("ev.call_doctor", "facts", "stems", value=[[]]), "bad_value", "ev.call_doctor",
     "facts.stems.0"),
    (_event("ev.call_doctor", "facts", "kinds", value=["consultation", "consultation"]),
     "duplicate_item", "ev.call_doctor", "facts.kinds"),
    # A1 test, 2026-12-13: the group-level duplicate had no test.
    (_event("ev.call_doctor", "facts", "stems", value=[["lekarz"], ["lekarz"]]),
     "duplicate_item", "ev.call_doctor", "facts.stems"),
    # The Polish alphabet only: a Cyrillic a (U+0430), fullwidth letters, a zero-width space, ü.
    (_event("ev.call_doctor", "facts", "stems", value=[["lek\u0430rz"]]), "bad_stem",
     "ev.call_doctor", "facts.stems.0.0"),
    (_event("ev.call_doctor", "facts", "stems", value=[["\uff4c\uff45\uff4b"]]), "bad_stem",
     "ev.call_doctor", "facts.stems.0.0"),
    (_event("ev.call_doctor", "facts", "stems", value=[["lek\u200barz"]]), "bad_stem",
     "ev.call_doctor", "facts.stems.0.0"),
    (_event("ev.call_doctor", "facts", "stems", value=[["müller"]]), "bad_stem",
     "ev.call_doctor", "facts.stems.0.0"),
    (_event("ev.call_doctor", "facts", "kinds", value=[]), "bad_value", "ev.call_doctor",
     "facts.kinds"),
    (_event("ev.call_doctor", "label", value="${pesel}"), "bad_value", "ev.call_doctor",
     "label"),
    (_event("ev.call_doctor", "colour", value="red"), "surplus_field", "ev.call_doctor",
     "colour"),
]  # fmt: skip


@pytest.mark.parametrize(("change", "code", "event_id", "field"), SELECTOR_CASES)
def test_selector_refusals(
    procedures: list[Procedure],
    hashes: dict[str, str],
    change: Callable[[dict[str, Any]], object],
    code: str,
    event_id: str,
    field: str | None,
) -> None:
    assert refused(mutated(hashes, change), procedures) == (
        Refusal(code, event_id=event_id, field=field),  # type: ignore[arg-type]
    )


def test_frequency_bands(procedures: list[Procedure], hashes: dict[str, str]) -> None:
    def overlap(data: dict[str, Any]) -> None:
        data["clauses"]["ST-PR-77.1.3"]["bands"].append({"min": 6, "within_minutes": 30})

    def on_text(data: dict[str, Any]) -> None:
        data["clauses"]["ST-PR-77.1.3"]["parameter_id"] = "par.uwagi"

    def upside_down(data: dict[str, Any]) -> None:
        data["clauses"]["ST-PR-77.1.3"]["bands"][0] = {"min": 6, "max": 5, "within_minutes": 60}

    cid = "ST-PR-77.1.3"
    assert refused(mutated(hashes, overlap), procedures) == (
        Refusal("bands_overlap", clause_id=cid, field="bands"),
    )
    assert refused(mutated(hashes, on_text), procedures) == (
        Refusal("band_not_numeric", clause_id=cid, field="parameter_id"),
    )
    assert refused(mutated(hashes, upside_down), procedures) == (
        Refusal("bad_band", clause_id=cid, field="bands.0"),
    )

    def adjacent(data: dict[str, Any]) -> None:
        data["clauses"][cid]["bands"].append({"min": 7, "within_minutes": 30})
        data["clauses"][cid]["bands"].append({"max": 4.5, "within_minutes": 240})

    assert len(parse_typing(mutated(hashes, adjacent), procedures).entries) == 10


def test_threshold_bounds(procedures: list[Procedure], hashes: dict[str, str]) -> None:
    raw = mutated(hashes, _set("ST-PR-77.1.5", "at_most", 2))
    assert refused(raw, procedures) == (Refusal("bad_band", clause_id="ST-PR-77.1.5"),)
    raw = mutated(hashes, _set("ST-PR-77.1.5", "at_least", float("nan")))
    assert refused(raw, procedures) == (
        Refusal("bad_value", clause_id="ST-PR-77.1.5", field="at_least"),
    )


# --- Refusals: the file ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "refusal"),
    [
        (b"typing_format: 1\nclauses: {}\n\xff", Refusal("not_yaml")),
        (b"\xef\xbb\xbftyping_format: 1\nclauses: {}\n", Refusal("not_yaml")),
        (b"typing_format: [1\n", Refusal("not_yaml")),
        (b"- typing_format: 1\n", Refusal("not_yaml")),
        (b"", Refusal("not_yaml")),
        (b"typing_format: 2\nclauses: {}\n", Refusal("unknown_format", field="typing_format")),
        # The integer 1 only (A1 test, 2026-12-13).
        (b"typing_format: true\nclauses: {}\n",
         Refusal("unknown_format", field="typing_format")),
        (b"typing_format: 1.0\nclauses: {}\n",
         Refusal("unknown_format", field="typing_format")),
        (b"typing_format: '1'\nclauses: {}\n",
         Refusal("unknown_format", field="typing_format")),
        (b"clauses: {}\n", Refusal("missing_field", field="typing_format")),
        (b"typing_format: 1\n", Refusal("missing_field", field="clauses")),
        (b"typing_format: 1\nclauses: {}\nnotes: x\n", Refusal("surplus_field", field="notes")),
        (b"typing_format: 1\ntyping_format: 1\nclauses: {}\n",
         Refusal("duplicate_key", field="typing_format")),
        (b"typing_format: 1\nclauses: {}\nevents: {ev.a: {label: a, facts: "
         b"{kinds: [other], statuses: [done]}}, ev.a: {label: b, facts: "
         b"{kinds: [other], statuses: [done]}}}\n",
         Refusal("duplicate_key", event_id="ev.a")),
        (b"typing_format: 1\nclauses: {ST-PR-77.2.1: {kind: x}, ST-PR-77.2.1: {kind: y}}\n",
         Refusal("duplicate_key", clause_id="ST-PR-77.2.1")),
        (b"typing_format: 1\nclauses: {ST-PR-77.2.1: needs_reading}\n",
         Refusal("bad_value", clause_id="ST-PR-77.2.1")),
    ],
)  # fmt: skip
def test_file_refusals(procedures: list[Procedure], raw: bytes, refusal: Refusal) -> None:
    assert refused(raw, procedures) == (refusal,)


def test_unknown_kind_and_bad_ids(procedures: list[Procedure], hashes: dict[str, str]) -> None:
    def change(data: dict[str, Any]) -> None:
        data["clauses"]["ST-PR-77.2.1"]["kind"] = "sequence"
        data["clauses"]["ST-PR-77.2.2"]["text_sha256"] = "ABC"
        data["clauses"]["st-pr-77.2.2"] = {"kind": "needs_reading"}
        data["events"]["Ev.Bad"] = data["events"].pop("ev.culture")

    refusals = refused(mutated(hashes, change), procedures)
    assert set(refusals) == {
        Refusal("unknown_kind", clause_id="ST-PR-77.2.1"),
        Refusal("bad_value", clause_id="ST-PR-77.2.2", field="text_sha256"),
        Refusal("bad_id"),  # the keys, not of an id's form, are not named
        Refusal("missing_field", field="text_sha256"),  # nor in the entry's own refusals
    }


def test_load_typing_reads_the_file(
    procedures: list[Procedure], hashes: dict[str, str], tmp_path: Path
) -> None:
    path = tmp_path / TYPING_FILENAME
    with pytest.raises(TypingError) as caught:
        load_typing(path, procedures)
    assert caught.value.refusals == (Refusal("not_readable"),)
    with pytest.raises(TypingError) as caught:
        load_typing(tmp_path, procedures)
    assert caught.value.refusals == (Refusal("not_readable"),)
    raw = dump(typing_dict(hashes))
    path.write_bytes(raw)
    assert load_typing(path, procedures) == parse_typing(raw, procedures)


# --- No text in a refusal -----------------------------------------------------------------------


def test_refusals_name_ids_and_codes_never_text(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    def change(data: dict[str, Any]) -> None:
        data["events"]["ev.call_doctor"]["label"] = f"${{{MARK}}}"
        data["events"]["ev.call_doctor"]["facts"]["kinds"] = [MARK]
        data["events"]["ev.call_doctor"]["facts"]["stems"] = [[MARK]]
        data["events"]["ev.doctor_assessment"][MARK] = 1
        data["events"][MARK] = {"label": "x"}
        data["clauses"]["ST-PR-77.2.1"]["kind"] = MARK
        data["clauses"][f"ST-PR-77.1.1 {MARK}"] = {"kind": "needs_reading"}
        data["clauses"]["ST-PR-77.1.2"]["within_minutes"] = MARK

    with pytest.raises(TypingError) as caught:
        parse_typing(mutated(hashes, change), procedures)
    error = caught.value
    assert len(error.refusals) >= 7
    for text in (str(error), repr(error), *map(str, error.refusals), *map(repr, error.refusals)):
        assert MARK not in text
        assert MARK.lower() not in text
    assert error.__suppress_context__
    assert error.__cause__ is None


def test_references_round_never_quotes_the_clause(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    # ST-PR-77.2.1 holds MARK in its text; refusing it must not quote it.
    def change(data: dict[str, Any]) -> None:
        data["clauses"]["ST-PR-77.2.1"] = {
            "text_sha256": hashes["ST-PR-77.2.1"],
            "kind": "grid",
            "finding": "entry_delay",
            "within_minutes": 30,
            "limit_from": "interpretation",
            "limit_word": "zaraz",
        }

    with pytest.raises(TypingError) as caught:
        parse_typing(mutated(hashes, change), procedures)
    assert str(caught.value) == (
        "clause typing refused, 1 problem(s): clause ST-PR-77.2.1: limit_word_not_in_clause"
        " (limit_word)"
    )


def test_message_is_capped_but_every_refusal_is_kept() -> None:
    refusals = [Refusal("unknown_clause", clause_id=f"ST-PR-77.1.{n}") for n in range(1, 51)]
    error = TypingError(refusals)
    assert len(error.refusals) == 50
    assert str(error).endswith("; and 10 more")


# --- The review table ---------------------------------------------------------------------------


def test_review_table(procedures: list[Procedure], hashes: dict[str, str]) -> None:
    def change(data: dict[str, Any]) -> None:
        del data["clauses"]["ST-PR-77.2.2"]

    typing = parse_typing(mutated(hashes, change), procedures)
    table = render_review_table(typing, procedures)
    golden = (FIXTURES / "review-table.md").read_text(encoding="utf-8")
    assert table == golden.replace("@TYPING_SHA256@", typing.typing_sha256)
    assert (
        render_review_table(parse_typing(mutated(hashes, change), procedures), procedures) == table
    )


def test_review_table_shows_bands_and_horizons(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    def change(data: dict[str, Any]) -> None:
        bands = data["clauses"]["ST-PR-77.1.3"]["bands"]
        bands += [{"min": 7, "within_minutes": 30}, {"max": 4.5, "within_minutes": 240}]
        data["clauses"]["ST-PR-77.1.5"]["at_most"] = 8
        data["clauses"]["ST-PR-77.1.4"]["horizon_minutes"] = 90
        data["clauses"]["ST-PR-77.1.1"]["text_sha256"] = "0" * 64
        data["events"]["ev.any_spo2"] = {
            "label": "pomiar",
            "observations": {"parameter_id": "par.spo2"},
        }

    table = render_review_table(parse_typing(mutated(hashes, change), procedures), procedures)
    assert "| 5 to 6: 60 min; &gt;= 7: 30 min; &lt;= 4.5: 240 min | clause |" in table
    assert "| at least 3; at most 8 | clause |" in table
    assert (
        "then: ev.antibiotic (podanie antybiotyku) | first: \\[posiew\\]; then: \\[antybiot\\]"
        " | horizon 90 min |"
    ) in table
    assert "| untyped: stale_hash |" in table
    assert "untyped 1 (no entry 0, stale hash 1)" in table
    assert "| observations: par.spo2 — saturacja (pulsoksymetria); any value |" in table


def test_review_table_refuses_another_corpus(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    typing = parse_typing(dump(typing_dict(hashes)), procedures)
    reworded = parse_procedure(PROCEDURE.replace("co godzinę", "co dwie godziny"), "ST-PR-77-p.md")
    with pytest.raises(ValueError, match=r"^ST-PR-77\.1\.3: the clause text changed"):
        render_review_table(typing, [reworded])
    longer = parse_procedure(PROCEDURE + "\n2.4. Nowa klauzula.\n", "ST-PR-77-p.md")
    with pytest.raises(ValueError, match="another corpus"):
        render_review_table(typing, [longer])


def test_review_table_escapes_markdown_and_html_and_shows_stems_and_a_note_column(
    hashes: dict[str, str],
) -> None:
    text = (
        "Tekst z *gwiazdką*, `kodem`, [linkiem](http://x), _podkreśleniem_, ~~a~~ i"
        " <b>znacznikiem</b> & co."
    )
    raw = PROCEDURE.replace("2.2. Lekarz opisuje rozmowę z rodziną.", f"2.2. {text}")
    procedures = [parse_procedure(raw, "ST-PR-77-proba.md")]
    data = typing_dict(hashes)
    del data["clauses"]["ST-PR-77.2.2"]
    data["clauses"]["ST-PR-77.1.6"]["document_types"] = ["doc.karta_obserwacji"]
    table = render_review_table(parse_typing(dump(data), procedures), procedures)
    row = next(line for line in table.splitlines() if line.startswith("| ST-PR-77.2.2 |"))
    assert row == (
        "| ST-PR-77.2.2 | 2.2. Tekst z \\*gwiazdką\\*, \\`kodem\\`, \\[linkiem\\](http://x),"
        " \\_podkreśleniem\\_, \\~\\~a\\~\\~ i &lt;b&gt;znacznikiem&lt;/b&gt; &amp; co."
        " | untyped: no_entry |  |  |  |  |  |  |"
    )
    head = next(line for line in table.splitlines() if line.startswith("| Clause |"))
    assert head.endswith("| Stems | Limit | limit_from | not_checked | Reviewer's note |")
    assert "| grid: missed_round; documents: doc.karta_obserwacji |" in table
    assert (
        "| from: [lekarz] + [powiadom \\| wezwa]; to: no stems |".replace("[", "\\[").replace(
            "]", "\\]"
        )
        in table
    )


def test_nothing_is_logged(
    procedures: list[Procedure], hashes: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    typing = parse_typing(dump(typing_dict(hashes)), procedures)
    render_review_table(typing, procedures)
    with pytest.raises(TypingError):
        parse_typing(mutated(hashes, _set("ST-PR-77.1.2", "kind", "x")), procedures)
    assert caplog.records == []


# --- D119: a typing beside the procedures changes nothing the indexes see ---------------------


def test_a_yaml_beside_the_procedures_changes_nothing(tmp_path: Path) -> None:
    from hugin.retrieval.index import VARIANTS, chunk_corpus, corpus_sha256  # noqa: PLC0415

    corpus = tmp_path / "procedures"
    # The real directory holds the real typing since step A2; the copy starts without it, so
    # the comparison below with the real directory also covers that file (D119).
    shutil.copytree(PROCEDURES, corpus, ignore=shutil.ignore_patterns(TYPING_FILENAME))
    assert not (corpus / TYPING_FILENAME).exists()
    assert (PROCEDURES / TYPING_FILENAME).is_file()

    def seen() -> tuple[list[Procedure], str, list[list[object]]]:
        procs = load_procedures(corpus)
        chunks = [
            chunk_corpus(procs, variant, WhitespaceCounter(), max_input_tokens=None)
            for variant in VARIANTS
        ]
        return procs, corpus_sha256(procs), chunks  # type: ignore[return-value]

    before = seen()
    clause = before[0][0].clauses[0]
    typing = {
        "typing_format": 1,
        "clauses": {
            clause.id: {"text_sha256": clause_text_sha256(clause), "kind": "needs_reading"}
        },
    }
    (corpus / TYPING_FILENAME).write_bytes(dump(typing))
    after = seen()
    assert after == before
    assert before[0] == load_procedures(PROCEDURES)
    loaded = load_typing(corpus / TYPING_FILENAME, after[0])
    assert isinstance(loaded, ClauseTyping)
    assert list(loaded.entries) == [clause.id]
    assert len(loaded.untyped) == 124


# --- Rework before the first run (A3 rework, 2026-12-13; the A1 test's findings) ---------------


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (_set("ST-PR-77.1.2", "within_minutes", 20_161), "within_minutes"),
        (_set("ST-PR-77.1.4", "horizon_minutes", 20_161), "horizon_minutes"),
        (
            lambda d: d["clauses"]["ST-PR-77.1.3"]["bands"][0].__setitem__("within_minutes", 10**9),
            "bands.0.within_minutes",
        ),
    ],
)
def test_minutes_are_bounded_at_fourteen_days(
    procedures: list[Procedure],
    hashes: dict[str, str],
    change: Callable[[dict[str, Any]], object],
    field: str,
) -> None:
    refusals = refused(mutated(hashes, change), procedures)
    # A limit over the bound is also over the default horizon: both are named.
    assert ("minutes_too_large", field) in {(r.code, r.field) for r in refusals}
    longest = mutated(
        hashes,
        lambda d: d["clauses"]["ST-PR-77.1.4"].__setitem__("horizon_minutes", MAX_MINUTES),
    )
    assert parse_typing(longest, procedures).entries["ST-PR-77.1.4"].horizon_minutes == MAX_MINUTES


def test_a_file_over_the_size_bound_is_refused_unread(
    procedures: list[Procedure], tmp_path: Path
) -> None:
    raw = b"typing_format: 1\nclauses: {}\n#" + b"x" * MAX_FILE_BYTES
    assert refused(raw, procedures) == (Refusal("file_too_large"),)
    path = tmp_path / TYPING_FILENAME
    path.write_bytes(raw)
    with pytest.raises(TypingError) as caught:
        load_typing(path, procedures)
    assert caught.value.refusals == (Refusal("file_too_large"),)


def test_event_and_clause_counts_are_bounded(procedures: list[Procedure]) -> None:
    event = {"label": "x", "facts": {"kinds": ["other"], "statuses": ["done"]}}
    events = {f"ev.e{n}": event for n in range(MAX_EVENTS + 1)}
    assert refused(dump({"typing_format": 1, "events": events, "clauses": {}}), procedures) == (
        Refusal("too_many_events"),
    )
    clauses = {f"ST-PR-77.9.{n}": {"kind": "needs_reading"} for n in range(1, MAX_CLAUSES + 2)}
    assert refused(dump({"typing_format": 1, "clauses": clauses}), procedures) == (
        Refusal("too_many_clauses"),
    )


def test_an_oversized_integer_is_a_typing_error_without_its_digits(
    procedures: list[Procedure],
) -> None:
    raw = b"typing_format: 1\nclauses: {ST-PR-77.2.1: {within_minutes: 1" + b"7" * 5_000 + b"}}\n"
    with pytest.raises(TypingError) as caught:
        parse_typing(raw, procedures)
    assert caught.value.refusals == (Refusal("number_too_large"),)
    assert "777" not in str(caught.value)


@pytest.mark.parametrize(
    ("cid", "change", "field"),
    [
        ("ST-PR-77.1.2", _set("ST-PR-77.1.2", "to", "ev.call_doctor"), "to"),
        ("ST-PR-77.1.4", _set("ST-PR-77.1.4", "then", "ev.culture"), "then"),
        ("ST-PR-77.1.1", _set("ST-PR-77.1.1", "expect", "ev.score_7_plus"), "expect"),
    ],
)
def test_an_entry_names_two_different_events(
    procedures: list[Procedure],
    hashes: dict[str, str],
    cid: str,
    change: Callable[[dict[str, Any]], object],
    field: str,
) -> None:
    assert refused(mutated(hashes, change), procedures) == (
        Refusal("same_event", clause_id=cid, field=field),
    )


@pytest.mark.parametrize(
    ("word", "stands"),
    [("natychmiast", True), ("natych", False), ("Natychmiast", True), ("powiadamia lekarza", True)],
)
def test_the_limit_word_stands_as_whole_words(
    procedures: list[Procedure], hashes: dict[str, str], word: str, stands: bool
) -> None:
    raw = mutated(hashes, _set("ST-PR-77.1.1", "limit_word", word))
    if stands:
        assert parse_typing(raw, procedures).entries["ST-PR-77.1.1"].interpretation_word() == word
    else:
        assert refused(raw, procedures) == (
            Refusal("limit_word_not_in_clause", clause_id="ST-PR-77.1.1", field="limit_word"),
        )


@pytest.mark.parametrize(
    "raw",
    [
        b"typing_format: [1\n",  # a YAML error, which can quote the file
        b"typing_format: 1\ntyping_format: 1\nclauses: {}\n",
        b"typing_format: 1\nclauses: {ST-PR-77.2.1: {kind: interval, within_minutes: x}}\n",
        b"typing_format: 1\nclauses: {ST-PR-77.2.1: {within_minutes: " + b"9" * 50 + b"}}\n",
        b"\xff",
    ],
)
def test_a_typing_error_holds_no_other_exception(procedures: list[Procedure], raw: bytes) -> None:
    with pytest.raises(TypingError) as caught:
        parse_typing(raw, procedures)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


def test_a_typing_error_from_the_file_system_holds_no_other_exception(
    procedures: list[Procedure], tmp_path: Path
) -> None:
    with pytest.raises(TypingError) as caught:
        load_typing(tmp_path, procedures)  # a directory
    assert caught.value.refusals == (Refusal("not_readable"),)
    assert (caught.value.__cause__, caught.value.__context__) == (None, None)


def test_the_repr_of_a_loaded_typing_shows_ids_only(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    word = MARK.lower()

    def change(data: dict[str, Any]) -> None:
        data["events"]["ev.call_doctor"]["label"] = f"etykieta {MARK}"
        data["events"]["ev.call_doctor"]["facts"]["stems"] = [[word]]
        data["events"]["ev.incision"]["observations"]["stems"] = [[word]]
        data["clauses"]["ST-PR-77.2.1"] = {
            "text_sha256": hashes["ST-PR-77.2.1"],
            "kind": "grid",
            "finding": "entry_delay",
            "within_minutes": 30,
            "limit_from": "interpretation",
            "limit_word": MARK,  # the clause's text holds it as a whole word
            "not_checked": [f"warunek {MARK}"],
        }
        data["clauses"]["ST-PR-77.1.2"]["not_checked"] = [f"warunek {MARK}"]

    typing = parse_typing(mutated(hashes, change), procedures)
    shown = [repr(typing), *map(repr, typing.entries.values()), *map(repr, typing.events.values())]
    for text in shown:
        assert MARK not in text
        assert word not in text
    assert "ST-PR-77.2.1" in repr(typing)
    assert "ev.call_doctor" in repr(typing)


def test_a_stale_entry_is_set_aside_unvalidated(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    def change(data: dict[str, Any]) -> None:
        # The hash of another text, a dangling event, a missing limit and an unknown field:
        # none of it is read, because the entry describes a text that no longer exists.
        data["clauses"]["ST-PR-77.1.2"] = {
            "text_sha256": hashes["ST-PR-77.1.1"],
            "kind": "interval",
            "from": "ev.gone",
            "colour": "red",
        }

    typing = parse_typing(mutated(hashes, change), procedures)
    assert dict(typing.untyped) == {"ST-PR-77.1.2": "stale_hash"}
    assert "ST-PR-77.1.2" not in typing.entries

    def malformed(data: dict[str, Any]) -> None:
        data["clauses"]["ST-PR-77.1.2"]["text_sha256"] = "not a hash"

    assert refused(mutated(hashes, malformed), procedures) == (
        Refusal("bad_value", clause_id="ST-PR-77.1.2", field="text_sha256"),
    )


def test_an_entry_for_a_clause_the_corpus_lacks_is_refused_not_dropped(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    """A removed clause and a mistyped id look the same; the file is refused, not trimmed."""

    def change(data: dict[str, Any]) -> None:
        data["clauses"]["ST-PR-77.1.9"] = data["clauses"]["ST-PR-77.1.2"]

    assert Refusal("unknown_clause", clause_id="ST-PR-77.1.9") in refused(
        mutated(hashes, change), procedures
    )


def test_grid_document_types_are_grid_documents_of_the_vocabulary(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    def documents(value: object) -> Callable[[dict[str, Any]], object]:
        return _set("ST-PR-77.1.6", "document_types", value)

    typing = parse_typing(
        mutated(hashes, documents(["doc.karta_obserwacji", "doc.karta_goraczkowa"])), procedures
    )
    entry = typing.entries["ST-PR-77.1.6"]
    assert isinstance(entry, GridEntry)
    assert entry.document_types == ("doc.karta_obserwacji", "doc.karta_goraczkowa")
    assert (
        parse_typing(dump(typing_dict(hashes)), procedures).entries["ST-PR-77.1.6"].document_types
        is None
    )  # type: ignore[union-attr]
    not_grid = next(d for d in sorted(doc_type_ids()) if d not in grid_document_types())
    cid = "ST-PR-77.1.6"
    for value, code, field in [
        (["doc.karta_snu"], "unknown_document", "document_types.0"),
        ([not_grid], "not_a_grid_document", "document_types.0"),
        ([], "bad_value", "document_types"),
        (["doc.karta_obserwacji"] * 2, "duplicate_item", "document_types"),
    ]:
        assert refused(mutated(hashes, documents(value)), procedures) == (
            Refusal(code, clause_id=cid, field=field),  # type: ignore[arg-type]
        ), value


def test_the_models_hide_their_input_in_errors_also_without_the_loader() -> None:
    """The loader asks pydantic for errors without input; the models also hide it, so an error
    raised by a model directly (not through ``parse_typing``) holds no file value either."""
    with pytest.raises(ValidationError) as caught:
        Event.model_validate({"label": MARK, "facts": {"kinds": [MARK], "statuses": [MARK]}})
    assert MARK not in str(caught.value)
    assert MARK not in repr(caught.value)
    for model in (Event, TypingFile, GridEntry, IntervalEntry):
        assert model.model_config.get("hide_input_in_errors") is True


# --- Limits from the clause (T6 of the threat-model review) ----------------------------------

CLAUSE_ONLY = {"ST-PR-77.1.2", "ST-PR-77.1.3", "ST-PR-77.2.3"}  # clause 1.3 types "co godzinę"


@pytest.mark.parametrize(
    ("text", "minutes"),
    [
        ("w ciągu 30 minut od powiadomienia", {30}),
        ("w ciągu 1 godziny", {60}),
        ("przez pierwsze 4 godziny", {240}),
        ("nie dłużej niż 2 godzin", {120}),
        ("co godzinę", {60}),
        ("Co Godzinę", {60}),
        ("co minutę nie, co 5 minuty tak", {5}),
        ("pół godziny", {30}),
        ("w ciągu półtorej godziny", {90}),
        ("półtorej godziny", {90}),
        ("kwadrans", {15}),
        ("w ciągu doby", {1440}),
        ("co dobę", {1440}),
        ("1,5 godziny", {90}),
        ("0,5 godziny", {30}),
        ("10 minut", {10}),
        ("(30 minut)", {30}),
        ("co godzinę przez pierwsze 4 godziny, a następnie co 4 godziny", {60, 240}),
        ("co najmniej co godzinę, a przy 7 co 30 minut", {60, 30}),
        ("w ciągu\u00a030\u202f\u00a0minut", {30}),
    ],
)
def test_clause_minutes_reads_what_it_knows(text: str, minutes: set[int]) -> None:
    assert clause_minutes(text) == minutes


@pytest.mark.parametrize(
    "text",
    [
        # no unit, or not a unit it knows
        "numer 333",
        "wynik NEWS2 5-6",
        "w ciągu 30",
        "30 minutowy odstęp",
        "30minut",
        "godzina podania",
        "Godzinę podania odnotowuje się",
        "po 3 tygodniach",
        "po 2 godzinie",
        "5 minucie",
        "",
        # numbers in words, bare day words
        "dwadzieścia pięć minut",
        "co dwadzieścia cztery godziny",
        "sto dwadzieścia minut",
        "dwie godziny",
        "piętnaście minut",
        "jedną godzinę",
        "2 doby",
        "dwie doby",
        "w pierwszej dobie",
        "w ciągu pół doby",
        # a part of a larger number, a fraction, a range
        "1 500 minut",
        "1 000 minut",
        "1/2 godziny",
        "1,5 minuty",
        "2,5 minuty",
        "15\u201330 minut",
        "15\u201430 minut",
        "15-30 minut",
        "15 \u2212 30 minut",
        "od 5 do 10 minut",
        # sums, and a number after a time word
        "dwie i pół godziny",
        "godzinę i pół",
        "2 godziny 30 minut",
        "2 godziny i 30 minut",
        "2 godzin 30",
        "do godziny 15 minut 20",
        "o godzinie 8 minut 5",
        "NEWS2 5 godziny",
    ],
)
def test_clause_minutes_gives_nothing_for_wording_it_does_not_fully_read(text: str) -> None:
    assert clause_minutes(text) == set()


def _clause_limit(cid: str, minutes: int) -> Callable[[dict[str, Any]], object]:
    return lambda data: data["clauses"][cid].__setitem__("within_minutes", minutes)


def test_a_limit_from_the_clause_must_stand_in_the_clause(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    # 1.2 says 30 minut, 2.3 says 60 minut; 1.3 says "co godzinę" (60).
    def change(data: dict[str, Any]) -> None:
        _clause_limit("ST-PR-77.1.2", 31)(data)
        _clause_limit("ST-PR-77.2.3", 120)(data)  # the horizon is 120: it stays a horizon
        data["clauses"]["ST-PR-77.1.3"]["bands"][0]["within_minutes"] = 59

    assert refused(mutated(hashes, change), procedures) == (
        Refusal("limit_not_in_clause", clause_id="ST-PR-77.1.2", field="within_minutes"),
        Refusal("limit_not_in_clause", clause_id="ST-PR-77.1.3", field="bands.0.within_minutes"),
        Refusal("limit_not_in_clause", clause_id="ST-PR-77.2.3", field="within_minutes"),
    )


def test_one_wrong_band_in_a_frequency_is_refused_and_named(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    def band(minutes: int) -> Callable[[dict[str, Any]], object]:
        def change(data: dict[str, Any]) -> None:
            data["clauses"]["ST-PR-77.1.3"]["bands"] = [
                {"min": 5, "max": 6, "within_minutes": 60},
                {"min": 7, "within_minutes": minutes},
            ]

        return change

    # The second band wants a quantity the clause states: 30 stands, 45 does not.
    assert parse_typing(mutated(hashes, band(30)), procedures)
    assert refused(mutated(hashes, band(45)), procedures) == (
        Refusal("limit_not_in_clause", clause_id="ST-PR-77.1.3", field="bands.1.within_minutes"),
    )


def test_presence_and_grid_limits_from_the_clause_are_checked(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    def presence(minutes: int) -> Callable[[dict[str, Any]], object]:
        def change(data: dict[str, Any]) -> None:
            data["clauses"]["ST-PR-77.1.2"] = {
                "text_sha256": hashes["ST-PR-77.1.2"],
                "kind": "presence",
                "trigger": "ev.call_doctor",
                "expect": "ev.doctor_assessment",
                "within_minutes": minutes,
                "limit_from": "clause",
            }

        return change

    def grid(minutes: int) -> Callable[[dict[str, Any]], object]:
        def change(data: dict[str, Any]) -> None:
            data["clauses"]["ST-PR-77.2.3"] = {
                "text_sha256": hashes["ST-PR-77.2.3"],
                "kind": "grid",
                "finding": "entry_delay",
                "within_minutes": minutes,
                "limit_from": "clause",
            }

        return change

    for make, cid, good, bad in (
        (presence, "ST-PR-77.1.2", 30, 29),
        (grid, "ST-PR-77.2.3", 60, 61),
    ):
        entry = parse_typing(mutated(hashes, make(good)), procedures).entries[cid]
        assert entry.clause_limits() == (("within_minutes", good),)
        assert refused(mutated(hashes, make(bad)), procedures) == (
            Refusal("limit_not_in_clause", clause_id=cid, field="within_minutes"),
        )


def test_every_kind_says_which_limits_come_from_the_clause(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    typing = parse_typing(dump(typing_dict(hashes)), procedures)
    assert {cid: e.clause_limits() for cid, e in typing.entries.items() if e.clause_limits()} == {
        "ST-PR-77.1.2": (("within_minutes", 30),),
        "ST-PR-77.1.3": (("bands.0.within_minutes", 60),),
        "ST-PR-77.2.3": (("within_minutes", 60),),
    }
    # An interpreted limit, a threshold, an order and a grid with no limit give none.
    for cid in ("ST-PR-77.1.1", "ST-PR-77.1.4", "ST-PR-77.1.5", "ST-PR-77.1.6", "ST-PR-77.1.7"):
        assert typing.entries[cid].clause_limits() == ()


def test_an_interpreted_limit_and_a_horizon_are_not_checked_against_the_clause(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    def change(data: dict[str, Any]) -> None:
        # 1.1.1 and 1.1.7 hold limits no clause states; the word, not the number, is checked.
        _clause_limit("ST-PR-77.1.1", 17)(data)
        _clause_limit("ST-PR-77.1.7", 61)(data)
        data["clauses"]["ST-PR-77.2.3"]["horizon_minutes"] = 977

    assert parse_typing(mutated(hashes, change), procedures)


def test_a_stale_entry_is_not_checked_for_its_limit(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    def change(data: dict[str, Any]) -> None:
        data["clauses"]["ST-PR-77.1.2"]["text_sha256"] = hashes["ST-PR-77.1.1"]
        _clause_limit("ST-PR-77.1.2", 31)(data)

    typing = parse_typing(mutated(hashes, change), procedures)
    assert typing.untyped["ST-PR-77.1.2"] == "stale_hash"


def test_the_limit_refusal_holds_no_value_and_no_clause_text(
    procedures: list[Procedure], hashes: dict[str, str]
) -> None:
    def change(data: dict[str, Any]) -> None:
        data["clauses"]["ST-PR-77.2.3"]["within_minutes"] = 4321
        data["clauses"]["ST-PR-77.2.3"]["horizon_minutes"] = 5000
        data["clauses"]["ST-PR-77.2.1"] = {
            "text_sha256": hashes["ST-PR-77.2.1"],
            "kind": "grid",
            "finding": "entry_delay",
            "within_minutes": 4322,
            "limit_from": "clause",  # the clause holds MARK and no quantity
        }

    with pytest.raises(TypingError) as caught:
        parse_typing(mutated(hashes, change), procedures)
    text = str(caught.value) + repr(caught.value.refusals) + repr(caught.value.args)
    assert str(caught.value) == (
        "clause typing refused, 2 problem(s): clause ST-PR-77.2.1: limit_not_in_clause"
        " (within_minutes); clause ST-PR-77.2.3: limit_not_in_clause (within_minutes)"
    )
    assert "4321" not in text
    assert "4322" not in text
    assert MARK not in text
