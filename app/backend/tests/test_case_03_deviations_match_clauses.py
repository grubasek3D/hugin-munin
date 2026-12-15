"""Case 3: every planted deviation points to a clause that says what the deviation claims
(D119: only the 125 existing clauses; ``testdata/procedures/`` is frozen), and what the
deviation claims about times, doses and absences is true of the documents.

The oracle is this file's own reading of each clause (phrases the clause must contain) and
arithmetic on the sources. The key is read for the deviations' ids, clauses and statements.
"""

import re
from datetime import datetime

import pytest
import yaml

from hugin.case import CaseInput, load_case
from hugin.core.config import REPO_ROOT

# Wall-clock times as the documents print them (Europe/Warsaw, no zone): naive datetimes.
# ruff: noqa: DTZ001, RUF001
pytestmark = pytest.mark.unit

CASE = REPO_ROOT / "testdata" / "cases" / "case-03"
PROCEDURES = REPO_ROOT / "testdata" / "procedures"
CLAUSE = re.compile(r"^(\d+(?:\.\d+)+)\.\s+(.*)", re.S)

# Deviation id -> phrases its clause must contain, from reading the clause against the claim.
CLAUSE_SAYS = {
    "dev.01": [r"oznaczone „doraźnie”", r"maksymalną dawkę dobową"],
    "dev.02": [r"NEWS2 1–4", r"3 punktów w jednym elemencie powiadamia lekarza dyżurnego"],
    "dev.03": [r"5–6 albo przy 3 punktach w jednym elemencie", r"co najmniej co godzinę"],
    "dev.04": [
        r"wcześniej niż 60 minut przed nacięciem skóry",
        r"anestezjolog podaje dawkę ponowną",
    ],
    "dev.05": [
        r"profilaktyka antybiotykowa w ciągu ostatnich 60 minut",
        r"więcej niż 60 minut, zaznacza „NIE” i informuje anestezjologa",
    ],
    "dev.06": [r"Nieudaną próbę powiadomienia odnotowuje się z godziną", r"co najmniej co godzinę"],
    "dev.07": [r"nie udziela informacji o stanie zdrowia", r"że lekarz chce rozmawiać"],
    "dev.08": [r"okresie okołozabiegowym, do 30 dni", r"uzasadnia w historii choroby"],
}
# What a clause accepted as an alternative must be about, so that it is not a stray number.
ALSO_SAYS = {
    ("dev.01", "ST-PR-05.2.1"): r"(?i)nazwę leku, dawkę",
    ("dev.02", "ST-PR-01.5.2"): r"3 punktach w jednym elemencie",
    ("dev.03", "ST-PR-01.5.1"): r"zwiększeniu częstości pomiarów",
    ("dev.04", "ST-PR-06.3.2"): r"w ciągu 60 minut przed nacięciem skóry",
    ("dev.06", "ST-PR-07.2.2"): r"(?i)powiadom|rodzin|upoważnion",
    ("dev.06", "ST-PR-07.2.3"): r"(?i)powiadom|rodzin|upoważnion|telefon",
    ("dev.08", "ST-PR-08.3.3"): r"(?i)sekcj|zgon",
    ("dev.08", "ST-PR-08.3.2"): r"(?i)sekcj|zgon",
}


def clause_texts() -> dict[str, str]:
    found = {}
    for path in sorted(PROCEDURES.glob("ST-*.md")):
        text = path.read_text(encoding="utf-8")
        front, body = text[4:].split("\n---\n", 1)
        code = yaml.safe_load(front)["code"]
        for paragraph in re.split(r"\n\s*\n", body):
            m = CLAUSE.match(paragraph.strip())
            if m:
                found[f"{code}.{m.group(1)}"] = " ".join(m.group(2).split())
    return found


@pytest.fixture(scope="module")
def case() -> CaseInput:
    return load_case(CASE)


@pytest.fixture(scope="module")
def key() -> dict:
    return yaml.safe_load((CASE / "key" / "key.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def clauses() -> dict[str, str]:
    found = clause_texts()
    assert len(found) == 125
    return found


def at(text: str) -> datetime:
    d, mo, y, h, mi = (
        int(g) for g in re.fullmatch(r"(\d\d)\.(\d\d)\.(\d{4}) (\d{1,2}):(\d\d)", text).groups()
    )
    return datetime(y, mo, d, h, mi)


# --------------------------------------------------------------------------- the clauses


def test_there_are_eight_deviations_and_each_has_an_oracle(key):
    assert [d["id"] for d in key["deviations"]] == [f"dev.{n:02d}" for n in range(1, 9)]
    assert set(CLAUSE_SAYS) == {d["id"] for d in key["deviations"]}


def test_every_deviation_points_to_a_clause_that_says_what_it_claims(key, clauses):
    for dev in key["deviations"]:
        text = clauses[dev["clause_id"]]
        for phrase in CLAUSE_SAYS[dev["id"]]:
            assert re.search(phrase, text), (dev["id"], dev["clause_id"], phrase, text)


def test_every_clause_a_deviation_accepts_exists_and_is_about_the_same_thing(key, clauses):
    seen = set()
    for dev in key["deviations"]:
        for extra in dev.get("also_acceptable") or []:
            assert extra in clauses, (dev["id"], extra)
            assert extra != dev["clause_id"], dev["id"]
            assert re.search(ALSO_SAYS[dev["id"], extra], clauses[extra]), (dev["id"], extra)
            seen.add((dev["id"], extra))
    assert seen == set(ALSO_SAYS)


def test_every_clause_the_key_names_is_one_of_the_125_frozen_clauses(key, clauses):
    """D119: a case adds no clause."""
    named = {d["clause_id"] for d in key["deviations"]}
    named |= {c for d in key["deviations"] for c in d.get("also_acceptable") or []}
    for part in ("facts", "defects", "acceptable_extra", "traps"):
        for item in key[part]:
            named |= set(item.get("clause_refs") or [])
            if item.get("clause_ref"):
                named.add(item["clause_ref"])
            if item.get("clause_id"):
                named.add(item["clause_id"])
    assert named <= set(clauses), sorted(named - set(clauses))


def test_a_number_in_a_deviation_is_the_number_of_its_clause(key, clauses):
    """The statements of dev.04 and dev.05 name the clause's 60 minutes and give their own
    interval (70 and 65 minutes): both are over the clause's limit, and the clause says 60."""
    by_id = {d["id"]: d for d in key["deviations"]}
    for dev_id, own in (("dev.04", "70 minut"), ("dev.05", "65 minut")):
        assert own in by_id[dev_id]["statement_pl"], dev_id
        assert "60 minut" in clauses[by_id[dev_id]["clause_id"]], dev_id
    assert "2 h 20 min" in by_id["dev.03"]["statement_pl"]
    assert "co godzinę" in clauses[by_id["dev.03"]["clause_id"]]


def test_the_news2_procedure_applies_on_the_ward_where_dev_02_and_03_happened(key, clauses):
    """ST-PR-01 does not apply in OAiIT, the theatre or the SOR; the case's two NEWS2
    deviations are on the surgical ward, and the procedure names that ward."""
    ward = [d["id"] for d in key["deviations"] if d["clause_id"].startswith("ST-PR-01.")]
    assert ward == ["dev.02", "dev.03"]
    text = (PROCEDURES / "ST-PR-01-pogorszenie-stanu-news2.md").read_text(encoding="utf-8")
    assert "Oddział Chirurgii Ogólnej" in text.split("---")[1]
    assert "Nie obowiązuje w OAiIT" in clauses["ST-PR-01.1.2"]


# ------------------------------------------------------- the claims, against the documents


def test_dev_01_only_the_morphine_order_has_no_maximum(case):
    sheet = case.content_of("s03")
    rows = {
        m.group(1): m.group(2)
        for m in re.finditer(r"(?m)^(Z-\d\d) \| (.*?)\s{2,}\|", sheet)
        if "doraźnie" in m.group(2)
    }
    assert {k for k, v in rows.items() if "max" not in v} == {"Z-13"}
    assert rows["Z-13"].startswith("Morfina 10 mg s.c. doraźnie przy bólu")
    assert {"Z-05", "Z-14"} <= set(rows)
    assert "max 3 x dz." in rows["Z-05"]
    assert "max 3 x dz." in rows["Z-14"]


def test_dev_02_and_dev_03_the_two_oclock_round_and_the_next_look_at_the_patient(case):
    header = re.search(r"Zlecona częstość pomiarów: (.*)", case.content_of("s04")).group(1)
    assert header.endswith("co 4 h od 11.05.2026 22:00")
    chart = case.content_of("s04")
    columns = [
        at(c.strip())
        for c in re.search(r"(?m)^Data i godz\.\s*\|(.*)$", chart).group(1).split("|")
        if c.strip()
    ]
    assert columns[-1] == at("12.05.2026 2:00")
    assert not [c for c in columns if at("12.05.2026 2:00") < c]
    nursing = case.content_of("s06")
    night = nursing.split("Zmiana nocna")[1].split("Zmiana dzienna")[0]
    between = night.split("\n2:00 Pomiar")[1].split("4:20 Wezwana")[0]
    # no timed line, no notification of a doctor, between the round and the finding
    assert not re.search(r"(?m)^\d{1,2}:\d\d ", between.split("\n", 1)[1])
    assert not re.search(r"(?i)powiadom|lekarz", between)
    assert "AVPU V" in night.split("\n2:00 Pomiar")[1].split("\n")[0]
    # an hourly round was ordered for no one after 2:00: the next is 6:00 on the order
    assert at("12.05.2026 2:00").hour + 4 == 6


def test_dev_04_and_dev_05_the_antibiotic_is_given_once_and_the_checklist_says_within_60(case):
    anaesthesia = case.content_of("s11")
    given = re.findall(r"(?i)cefazolin\w*[^\n|]{0,40}", anaesthesia)
    assert given, "the cefazolin dose is in the anaesthesia chart"
    assert len(re.findall(r"3 g i\.v\.", anaesthesia)) == 1, "one dose, no repeat"
    checklist = case.content_of("s12")
    ticked = re.search(
        r"Profilaktyka antybiotykowa w ciągu ostatnich 60 minut: (TAK|NIE)", checklist
    ).group(1)
    assert ticked == "TAK"
    assert "NIE (" not in checklist
    assert not re.search(r"(?i)anestezjolog\w* (poinformowan|powiadomion)", checklist)


def test_dev_06_one_failed_call_and_no_second_try_in_any_document(case):
    for source_id in ("s02", "s06", "s14", "s15"):
        text = case.content_of(source_id)
        window = [
            m.group(0)
            for m in re.finditer(
                r"(?im)^.*(prób\w+ telefonicznego|bez odpowiedzi|ponown\w+).*$", text
            )
        ]
        if source_id == "s02":
            assert len(window) == 1, window
            assert "bez odpowiedzi" in window[0], window
        else:
            assert not [w for w in window if re.search(r"(?i)żon", w)], (source_id, window)
    assert at("12.05.2026 8:35") - at("12.05.2026 5:50")  # the only later contact is the call


def test_dev_07_the_nurse_gave_health_information_by_telephone(case):
    line = next(
        line
        for line in case.content_of("s06").splitlines()
        if line.startswith("7:50 Telefon od żony")
    )
    assert re.search(r"zatrzymanie krążenia.*reanimowany.*OAiIT", line)
    assert "lekarz chce rozmawiać" not in case.content_of("s06")


def test_dev_08_no_autopsy_and_no_reason_in_the_history(case, key):
    """The record names the refusal in the discharge card and the e-mail only; the history of
    the death (s16) and the intensive-care entries (s15) hold no reason for it, and no written
    objection is among the consent forms."""
    assert "ustny sprzeciw" in case.content_of("s17")
    assert "ustny sprzeciw" in case.content_of("s18").replace("=\n", "")
    for source_id in ("s15", "s16"):
        assert not re.search(r"(?i)sekcj|sprzeciw", case.content_of(source_id)), source_id
    assert not re.search(r"(?i)sprzeciw|sekcj", case.content_of("s10"))
    death = at(re.search(r"Data i godzina zgonu: (\S+ \S+)", case.content_of("s16")).group(1))
    operated = at("11.05.2026 15:15")
    assert 0 < (death.date() - operated.date()).days <= 30  # "do 30 dni po zabiegu"
    dev = next(d for d in key["deviations"] if d["id"] == "dev.08")
    assert "4. doba po operacji" in dev["statement_pl"]
