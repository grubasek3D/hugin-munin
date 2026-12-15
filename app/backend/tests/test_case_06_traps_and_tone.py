"""Case 6: the traps clear exactly as the key says, the record keeps its thin voice, no audit
trail stands among the sources (D121), and the cases before it are untouched.

A trap is what a careful reader might take for a deviation. The key says why it is none and
names the clauses it seems to break. These tests check that the clauses exist (D119), that the
limits a trap quotes are the limits the clause prints, that every procedure clause a trap
mentions by number exists, that its facts exist, and that the quote that clears it stands in
a source. The numbers of the documents themselves are in
``test_case_06_documents_meet_the_clauses.py``; here the traps' own sentences are pinned to them.
"""
# ruff: noqa: PT018

import re
from collections import Counter

import pytest
import yaml

from hugin.case import CaseInput, load_case
from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

CASES = REPO_ROOT / "testdata" / "cases"
CASE = CASES / "case-06"
PROCEDURES = REPO_ROOT / "testdata" / "procedures"
CLAUSE = re.compile(r"^(\d+(?:\.\d+)+)\.\s")
MENTION = re.compile(r"(ST-(?:PR|RO)-\d\d) pkt (\d+\.\d+)")


@pytest.fixture(scope="module")
def case() -> CaseInput:
    return load_case(CASE)


@pytest.fixture(scope="module")
def key() -> dict:
    return yaml.safe_load((CASE / "key" / "key.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def clauses() -> dict[str, str]:
    """Every clause of the procedures: id to printed text."""
    found = {}
    for path in sorted(PROCEDURES.glob("ST-*.md")):
        front, body = path.read_text(encoding="utf-8")[4:].split("\n---\n", 1)
        code = yaml.safe_load(front)["code"]
        for paragraph in re.split(r"\n\s*\n", body):
            if m := CLAUSE.match(paragraph.strip()):
                found[f"{code}.{m.group(1)}"] = paragraph.strip()
    return found


# ---------------------------------------------------------------------------------------
# the key says none, and the traps hold


def test_the_key_names_no_deviation_and_no_defect_and_only_two_stricter_readings(key):
    assert key["profile"] == "no_deviation"
    assert key["deviations"] == []
    assert key["defects"] == []
    assert [e["clause_id"] for e in key["acceptable_extra"]] == ["ST-PR-09.3.1", "ST-PR-08.3.5"]
    assert not [f for f in key["facts"] if f.get("status") in {"late", "missing", "deviation"}]
    assert all(rate["planted"] == 0 for rate in key["defect_rates"])


def test_every_clause_the_key_names_exists(key, clauses):
    named = set()
    for fact in key["facts"]:
        named |= set(fact.get("clause_refs") or [])
    for trap in key["traps"]:
        named |= set(trap["seems_to_break"])
    for extra in key["acceptable_extra"]:
        named.add(extra["clause_id"])
    for td in key["time_disagreements"]:
        if td.get("clause_ref"):
            named.add(td["clause_ref"])
    assert len(named) >= 60
    assert sorted(named - clauses.keys()) == []


def test_every_clause_a_trap_mentions_by_number_exists_and_is_in_its_list_or_its_sentence(
    key, clauses
):
    for trap in key["traps"]:
        for code, number in MENTION.findall(trap["why_not"]):
            assert f"{code}.{number}" in clauses, (trap["id"], code, number)


def test_the_facts_a_trap_names_exist_and_the_traps_with_no_clause_are_the_four_the_brief_expects(
    key,
):
    fact_ids = {f["id"] for f in key["facts"]}
    for trap in key["traps"]:
        assert set(trap["facts"]) <= fact_ids, trap["id"]
        assert trap["why_not"].strip(), trap["id"]
        assert trap["citations"], trap["id"]
    free = {t["id"] for t in key["traps"] if not t["seems_to_break"]}
    assert free == {"trap.01", "trap.02", "trap.15", "trap.20"}


@pytest.mark.parametrize(
    ("trap_id", "said", "clause_id", "printed"),
    [
        ("trap.03", "limit 30", "ST-PR-01.5.2", "30 minut"),
        ("trap.04", "limit 15", "ST-PR-01.5.4", "15 minut"),
        ("trap.06", "limit 1 hour", "ST-PR-03.3.2", "1 godziny"),
        ("trap.07", "1 hour", "ST-PR-04.3.2", "1 godziny"),
        ("trap.08", "limit 2 hours", "ST-PR-07.2.2", "2 godzin"),
        ("trap.08", "at least every hour", "ST-PR-07.3.2", "co godzinę"),
        ("trap.09", "limit 1 hour", "ST-PR-05.4.3", "1 godziny"),
        ("trap.10", "within the hour", "ST-PR-01.4.5", "1 godziny"),
        ("trap.18", "3 working days", "ST-PR-08.4.3", "3 dni roboczych"),
        ("trap.24", "within 30 minutes", "ST-PR-05.3.3", "30 minut"),
        ("trap.14", "13 minutes before the incision", "ST-PR-06.3.2", "60 minut"),
    ],
)
def test_a_limit_a_trap_quotes_is_the_one_its_clause_prints(
    key, clauses, trap_id, said, clause_id, printed
):
    trap = next(t for t in key["traps"] if t["id"] == trap_id)
    assert said in trap["why_not"], (trap_id, said)
    assert printed in clauses[clause_id], (clause_id, printed)


def test_the_times_a_trap_gives_are_the_times_of_the_sources(case, key):
    """Each figure a trap prints, recomputed here from the documents."""

    def at(source: str, pattern: str) -> int:
        (found,) = re.findall(pattern, case.content_of(source))
        h, m = found.split(":")
        return int(h) * 60 + int(m)

    why = {t["id"]: t["why_not"] for t in key["traps"]}
    assert at("s02", r"Powiadomiony przez pielęgniarkę o (\d+:\d\d)") == 18 * 60 + 5
    assert (
        at("s02", r"przy pacjentce od (18:25)") - (18 * 60 + 5) == 20
        and "20 minutes" in why["trap.03"]
    )
    assert (
        at("s02", r"przy pacjentce od (0:15)") - at("s02", r"Wezwany przez pielęgniarkę o (0:05)")
        == 10
    )
    assert "10 minutes, limit 15" in why["trap.04"]
    assert (
        at("s05", r"(1:45) Telefon z OAiIT")
        - at("s08", r"Zakwalifikowano do leczenia w OAiIT \((0:58)\)")
        == 47
    )
    assert "47 minutes after the qualification" in why["trap.06"]
    assert at("s02", r"(2:35)\nPrzyjął") - at("s05", r"(1:50) Pacjentka przekazana") == 45
    assert "2:35 (45 minutes)" in why["trap.07"]
    assert at("s02", r"(2:50)  Powiadomienie") - 58 == 112 and "1 h 52 min" in why["trap.08"]
    assert (
        at("s02", r"wpisane do karty zleceń o (0:55)") - at("s02", r"ustne przy pacjentce o (0:20)")
        == 35
    )
    assert "35 minutes later" in why["trap.09"]
    assert (
        at("s11", r"Rozpoczęcie: (10:48)") - at("s10", r"Antybiotyk: cefazolina 2 g i\.v\. (10:35)")
        == 13
    )
    assert "13 minutes before the incision" in why["trap.14"]
    assert at("s08", r"Godzina badania: (0:48)") - at("s02", r"O (0:10) prośba") == 38


# ---------------------------------------------------------------------------------------
# tone (plan §1.2: a defensive voice only in staff statements and interview notes)

DEFENSIVE = re.compile(
    r"(?i)zgodnie z (?:procedur|ST-|wytyczn)|wszystko,? co (?:można|należało)|w pełni|bez zarzutu"
    r"|nie ponosi|zrobiliśmy|uważam|moim zdaniem|niezwłocznie wykonano|należycie|prawidłowo"
    r"|bez opóźnień|nie było możliwości|nie miałem|nie mogłem|nie można było"
)


def test_the_medical_record_has_thin_entries_not_a_defensive_voice(case):
    for source in case.sources:
        if source.source_kind == "record":
            text = case.content_of(source.source_id)
            assert DEFENSIVE.findall(text) == [], source.source_id
            assert "ST-PR" not in text and "ST-RO" not in text, source.source_id


def test_the_defensive_voice_is_there_in_the_interview_note_only(case):
    note = case.content_of("s17")
    assert len(DEFENSIVE.findall(note)) >= 1
    assert "zrobiliśmy w oddziale wszystko, co można było zrobić" in note
    for source in ("s15", "s16"):
        assert DEFENSIVE.findall(case.content_of(source)) == [], source


def test_the_entries_of_the_record_are_thin(case):
    """A longest physician entry is a few hundred words at most; none is a narrative of
    justification."""
    longest = 0
    for source in ("s02", "s12", "s13"):
        for entry in re.split(
            r"^(?=\d\d\.\d\d\.\d{4} \d{1,2}:\d\d  )", case.content_of(source), flags=re.M
        )[1:]:
            longest = max(longest, len(entry.split()))
    assert longest < 420


# ---------------------------------------------------------------------------------------
# D121: no audit-trail source, and a changed value stands only as the printout shows it


def test_no_audit_trail_stands_among_the_sources(case):
    manifest = yaml.safe_load((CASE / "manifest.yaml").read_text(encoding="utf-8"))
    kinds = Counter(s["source_kind"] for s in manifest["sources"])
    assert set(kinds) == {"record", "correspondence", "interview_note"}
    assert kinds == {"record": 14, "correspondence": 2, "interview_note": 1}
    for entry in manifest["sources"]:
        label = f"{entry['source_id']} {entry.get('title', '')} {entry.get('path', '')}".lower()
        assert not re.search(
            r"audit|dziennik zmian|log systemu|rejestr zmian|ślad rewizyjn", label
        ), label
    names = sorted(p.name for p in (CASE / "sources").iterdir())
    assert len(names) == 17 and not [n for n in names if re.search(r"audit|log", n)]
    # the one electronic change is the printout's own line, with the earlier value
    printed = re.findall(
        r"\[zmieniono:[^\]]*\]", "".join(case.content_of(s.source_id) for s in case.sources)
    )
    assert printed == ["[zmieniono: 3 — data: 10.09.2026 21:15; osoba: piel. ${piel_4}]"]


# ---------------------------------------------------------------------------------------
# the cases before it are untouched


@pytest.mark.parametrize("name", ["case-01", "case-02", "case-03"])
def test_the_earlier_cases_still_load_with_the_hashes_their_manifests_hold(name):
    """V5: a source edited after its hash was written is refused by the loader, so a case that
    loads is a case whose sources are the ones its manifest hashed."""
    assert load_case(CASES / name).case_id == name


def test_case_6_does_not_hold_a_copy_of_another_cases_source_or_text(case):
    for other in ("case-01", "case-02", "case-03"):
        theirs = {p.read_text(encoding="utf-8") for p in (CASES / other / "sources").glob("*.txt")}
        mine = {case.content_of(s.source_id) for s in case.sources if s.source_kind == "record"}
        assert not (theirs & mine), other
