"""Case 2: every planted deviation points to a clause that says what the deviation claims
(D119: only the 125 existing clauses; ``testdata/procedures/`` is frozen), and what the
deviation claims about times and quantities is true of the documents.

The oracle is this file's own reading of each clause (a phrase the clause must contain),
plus arithmetic on the times and numbers in the sources: the delays, the volumes, the
working days. The key is read for the deviations' ids, clauses and statements only.
"""

import re
from datetime import date, datetime, timedelta
from email import message_from_string, policy
from email.utils import parsedate_to_datetime
from itertools import pairwise

import pytest
import yaml

from hugin.case import CaseInput, load_case
from hugin.core.config import REPO_ROOT

# Wall-clock times as the documents print them (Europe/Warsaw, no zone): naive datetimes.
# ruff: noqa: DTZ001, PT018, RUF001
pytestmark = pytest.mark.unit

CASE = REPO_ROOT / "testdata" / "cases" / "case-02"
PROCEDURES = REPO_ROOT / "testdata" / "procedures"
CLAUSE = re.compile(r"^(\d+(?:\.\d+)+)\.\s+(.*)", re.S)

# Deviation id -> phrases (regular expressions) that its clause must contain, written from
# reading the clause text against what the deviation claims.
CLAUSE_SAYS = {
    "dev.01": [
        r"nie rzadziej jednak niż co 4 godziny",
        r"48 godzinach",
        r"przyjęciu w trybie nagłym",
    ],
    "dev.02": [r"niezwłocznie, nie później niż w ciągu 1 godziny", r"po zakończeniu dyżuru"],
    "dev.03": [
        r"Niepokój pielęgniarki albo rodziny",
        r"wystarczającym powodem powiadomienia lekarza",
    ],
    "dev.04": [r"NEWS2 5–6", r"w ciągu 30 minut od powiadomienia"],
    "dev.05": [r"dokonuje wpisu w historii choroby", r"z godziną oceny"],
    "dev.06": [
        r"przez telefon",
        r"z godziną i nazwiskiem lekarza",
        r"potwierdza je wpisem do karty zleceń",
    ],
    "dev.07": [
        r"nie może przybyć",
        r"wskazuje lekarza",
        r"pielęgniarka wzywa anestezjologa dyżurnego",
    ],
    "dev.08": [r"co najmniej co godzinę", r"co najmniej co 30 minut", r"5–6", r"7 lub więcej"],
    "dev.09": [
        r"antybiotyk zlecony w trybie pilnym",
        r"apteczki OAiIT",
        r"nie może opóźnić pierwszej dawki",
    ],
    "dev.10": [r"hipotensji", r"4 mmol/l", r"30 ml/kg", r"pierwszych 3 godzin"],
    "dev.11": [r"mleczanów", r"powyżej 2 mmol/l", r"w ciągu 2–4 godzin"],
    "dev.12": [r"blok\w* operacyjn", r"przewidywany czas przybycia", r"zapisuje te ustalenia"],
    "dev.13": [
        r"stanowiska nie można uzyskać w ciągu 1 godziny",
        r"przekazanie pacjenta do innego szpitala",
    ],
    "dev.14": [
        r"kontrolującą ognisko zakażenia",
        r"nieprzekraczania 12 godzin od czasu rozpoznania",
    ],
    "dev.15": [r"W nocy", r"nie odkłada jednak powiadomienia do rana", r"zagraża życiu"],
    "dev.16": [
        r"w okresie okołozabiegowym",
        r"48 godzin od przeniesienia do OAiIT",
        r"3 dni robocz",
    ],
}
# Numbers the deviation's statement and its clause must agree on.
SHARED_NUMBERS = {
    "dev.04": "30 minut",
    "dev.08": "30 minut",
    "dev.10": "30 ml/kg",
    "dev.16": "3 dni robocz",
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


def test_there_are_sixteen_deviations_and_each_has_an_oracle(key):
    assert [d["id"] for d in key["deviations"]] == [f"dev.{n:02d}" for n in range(1, 17)]
    assert set(CLAUSE_SAYS) == {d["id"] for d in key["deviations"]}


def test_every_deviation_points_to_a_clause_that_says_what_it_claims(key, clauses):
    for dev in key["deviations"]:
        text = clauses[dev["clause_id"]]
        for phrase in CLAUSE_SAYS[dev["id"]]:
            assert re.search(phrase, text), (dev["id"], dev["clause_id"], phrase, text)


def test_every_clause_a_deviation_accepts_exists_and_is_not_the_main_one(key, clauses):
    for dev in key["deviations"]:
        for extra in dev.get("also_acceptable") or []:
            assert extra in clauses, (dev["id"], extra)
            assert extra != dev["clause_id"], dev["id"]


def test_the_clauses_are_the_procedures_as_they_were_not_new_ones(key, clauses):
    """D119: a case adds no clause. The 125 clauses of the frozen set are exactly the ones
    the four retrieval indexes were built from; every clause the key names is among them."""
    named = {d["clause_id"] for d in key["deviations"]}
    named |= {c for d in key["deviations"] for c in d.get("also_acceptable") or []}
    named |= {c for f in key["facts"] for c in f.get("clause_refs") or []}
    assert named <= set(clauses)
    assert len(clauses) == 125


def test_a_number_in_a_deviation_is_the_number_of_its_clause(key, clauses):
    by_id = {d["id"]: d for d in key["deviations"]}
    for dev_id, number in SHARED_NUMBERS.items():
        assert number in by_id[dev_id]["statement_pl"].replace(" ", " "), dev_id
        assert number in clauses[by_id[dev_id]["clause_id"]], dev_id


def test_the_news2_procedure_applies_on_the_ward_where_its_deviations_happened(key, clauses):
    """ST-PR-01 (1.2) does not apply in OAiIT, the theatre or the SOR: its seven deviations
    here all happen on the internal-medicine ward, and the procedure names that ward."""
    ward = [d for d in key["deviations"] if d["clause_id"].startswith("ST-PR-01.")]
    assert [d["id"] for d in ward] == [
        "dev.01",
        "dev.02",
        "dev.03",
        "dev.04",
        "dev.05",
        "dev.07",
        "dev.08",
    ]
    text = (PROCEDURES / "ST-PR-01-pogorszenie-stanu-news2.md").read_text(encoding="utf-8")
    assert "applies_to: [Oddział Chirurgii Ogólnej, Oddział Chorób Wewnętrznych]" in text
    assert "Nie obowiązuje w OAiIT" in clauses["ST-PR-01.1.2"]
    assert all(
        not re.search(r"OAiIT|w SOR", d["statement_pl"]) or d["id"] == "dev.07" for d in ward
    )


# ------------------------------------------------------- the claims, against the documents


def nursing_day(case: CaseInput, day: date) -> list[tuple[datetime, str]]:
    """The timed lines of the nursing record (s06) that fall on ``day``: a night shift
    ("Zmiana nocna 06/07.03.2026") runs past midnight, so its lines before noon belong to the
    second date."""
    out, first, night = [], None, False
    for line in case.content_of("s06").splitlines():
        head = re.match(r"Zmiana (nocna|dzienna) (\d\d)(?:/\d\d)?\.(\d\d)\.(\d{4})", line)
        if head:
            night = head.group(1) == "nocna"
            first = datetime(int(head.group(4)), int(head.group(3)), int(head.group(2)))
            continue
        timed = re.match(r"(\d{1,2}):(\d\d) (.*)", line)
        if timed and first:
            h, mi = int(timed.group(1)), int(timed.group(2))
            when = first.replace(hour=h, minute=mi) + timedelta(days=1 if night and h < 12 else 0)
            if when.date() == day:
                out.append((when, timed.group(3)))
    return out


def test_dev_04_the_doctor_came_five_hours_after_the_call(case):
    lines = {line: w for w, line in nursing_day(case, date(2026, 3, 8))}
    called = next(
        w for line, w in lines.items() if line.startswith("Powiadomiono telefonicznie lekarza")
    )
    seen = next(
        w for line, w in lines.items() if line.startswith("Pacjentka oceniona przez lekarza")
    )
    again = next(w for line, w in lines.items() if line.startswith("Ponownie powiadomiono"))
    assert (called, again, seen) == (
        at("08.03.2026 10:40"),
        at("08.03.2026 14:15"),
        at("08.03.2026 15:20"),
    )
    assert seen - called > timedelta(minutes=30)


def test_dev_07_the_doctor_came_two_hours_after_the_call_and_no_anaesthetist_was_called(case):
    night = [(w, line) for w, line in nursing_day(case, date(2026, 3, 8)) if w.hour >= 22]
    night += [
        (w, line) for w, line in nursing_day(case, date(2026, 3, 9)) if w < at("09.03.2026 0:21")
    ]
    called = next(
        w for w, line in night if line.startswith("Powiadomiono lekarza dyżurnego (CTK 92/54")
    )
    came = next(w for w, line in night if line.startswith("Lekarz dyżurny przy pacjentce"))
    assert (called, came) == (at("08.03.2026 22:20"), at("09.03.2026 0:20"))
    assert came - called > timedelta(minutes=15)
    between = [line for w, line in night if called <= w < came]
    assert not any("anestezjolog" in line.lower() for line in between)


def test_dev_03_the_sons_concern_is_charted_and_no_call_follows(case):
    day = nursing_day(case, date(2026, 3, 7))
    concern = next(w for w, line in day if line.startswith("Syn zaniepokojony"))
    assert concern == at("07.03.2026 17:00")
    after = [line for w, line in day if w >= concern]
    assert not any(
        re.search(r"(?i)powiadomiono|poinformowan\w+ lekarza|lekarz dyżurny poinformowany", text)
        for text in after
    )


def test_dev_06_the_telephone_order_has_no_name_and_is_not_in_the_order_sheet(case):
    line = next(
        line for w, line in nursing_day(case, date(2026, 3, 8)) if "zlecił telefonicznie" in line
    )
    assert "tramadol 50 mg" in line and "${lekarz" not in line
    assert "tramadol" not in case.content_of("s03")


def test_dev_09_meropenem_was_ordered_at_0_35_and_given_at_2_55(case):
    orders = case.content_of("s03")
    assert "Z-17 | Meropenem 1 g i.v. co 8 h, pierwsza dawka natychmiast" in orders
    assert "09.03.2026 0:35 lek. ${lekarz_dyz_3}" in orders
    night = nursing_day(case, date(2026, 3, 9))
    pickup = next(line for _, line in night if "z apteczki OAiIT" in line)
    assert "Meropenem" in pickup and "2:55 Podano meropenem 1 g i.v." in pickup
    shock = at("09.03.2026 0:20")
    assert at("09.03.2026 2:55") - shock == timedelta(hours=2, minutes=35)


def test_dev_10_the_fluid_given_in_three_hours_is_under_thirty_ml_per_kilogram(case):
    weight = int(re.search(r"Masa ciała (\d+) kg", case.content_of("s02")).group(1))
    assert weight == 96 and "Masa ciała 96 kg" in case.content_of("s06")
    window = [
        (w, line)
        for w, line in nursing_day(case, date(2026, 3, 9))
        if at("09.03.2026 0:20") <= w < at("09.03.2026 3:20")
    ]
    given = 0
    for _, line in window:
        for volume in re.findall(r"(?:NaCl 0,9%|PWE) (\d+) ml i\.v\.(?! 125)", line):
            given += int(volume)
    assert given == 1500
    assert 30 * weight == 2880 > given


def test_dev_11_lactate_is_not_repeated_within_four_hours(case):
    """The lactate 4,8 of 0:40 has no repeat in the laboratory sheets; the next value in the
    record is the OAiIT admission gasometry at 16:40."""
    lab = case.content_of("s07")
    sheets = lab.split("SPRAWOZDANIE Z BADANIA")[1:]
    draws = [
        at(re.search(r"Pobrano: (\S+ \S+)", sheet).group(1))
        for sheet in sheets
        if "Mleczany" in sheet and re.search(r"Pobrano: ", sheet)
    ]
    assert draws == [at("06.03.2026 20:20"), at("09.03.2026 0:40")]
    assert "mleczany 6,2 mmol/l (16:40)" in case.content_of("s14")
    assert at("09.03.2026 16:40") - at("09.03.2026 0:40") == timedelta(hours=16)


def test_dev_12_and_13_the_anaesthetist_consult_and_the_wait_for_a_bed(case):
    consult = case.content_of("s09").split("KONSULTACJA ANESTEZJOLOGICZNA")[1]
    asked = at(re.search(r"Prośba o konsultację: (\S+ \S+)", consult).group(1))
    seen = at(re.search(r"Data i godzina badania: (\S+ \S+)", consult).group(1))
    assert seen - asked == timedelta(hours=2, minutes=50)
    assert "W OAiIT brak wolnego stanowiska (6/6)." in consult
    assert not re.search(r"(?i)przewidywan\w+ czas|orientacyjn\w+ czas", consult)
    admitted = at(
        re.search(
            r"(\d\d\.\d\d\.\d{4} \d{1,2}:\d\d)  Przyjęcie do OAiIT", case.content_of("s14")
        ).group(1)
    )
    assert admitted - seen == timedelta(hours=12, minutes=40)
    for source in ("s02", "s06", "s09", "s14"):
        assert not re.search(
            r"(?i)inn\w+ szpital|przekazan\w+ do szpitala", case.content_of(source)
        ), source


def test_dev_14_the_source_control_began_nearly_fourteen_hours_after_the_shock(case):
    register = case.content_of("s13")
    start = at("09.03.2026 " + re.search(r"Rozpoczęcie zabiegu: (\d{1,2}:\d\d)", register).group(1))
    anaesthesia = case.content_of("s11")
    assert "cięcie skóry" in anaesthesia and "09.03.2026 14:10" in anaesthesia
    shock = at("09.03.2026 0:20")
    assert start - shock > timedelta(hours=12)
    assert at("09.03.2026 14:10") - shock == timedelta(hours=13, minutes=50)
    planned = re.findall(r"(?m)^\d\. (\d{1,2}:\d\d) - (\d{1,2}:\d\d)  zabieg planowy", register)
    assert len(planned) == 2


def test_dev_15_the_son_is_told_in_the_morning_and_not_in_the_night(case):
    night = [
        line
        for day in (date(2026, 3, 8), date(2026, 3, 9))
        for w, line in nursing_day(case, day)
        if at("08.03.2026 20:00") <= w < at("09.03.2026 9:00")
    ]
    assert not [line for line in night if re.search(r"(?i)\bsyn", line)]
    call = next(
        line for w, line in nursing_day(case, date(2026, 3, 9)) if w == at("09.03.2026 9:15")
    )
    assert "rozmawiał telefonicznie z synem" in call
    assert "Przez całą noc miałem telefon przy sobie" in case.content_of("s20")


def test_dev_16_the_death_was_reported_on_the_sixth_working_day(case):
    death = at(re.search(r"Data i godzina zgonu: (\S+ \S+)", case.content_of("s15")).group(1))
    raw = case.content_of("s18")
    sent = parsedate_to_datetime(message_from_string(raw, policy=policy.default)["Date"]).replace(
        tzinfo=None
    )
    assert death.date() == date(2026, 3, 10)
    days, day = 0, death.date()
    while day < sent.date():
        day += timedelta(days=1)
        if day.weekday() < 5:
            days += 1
    assert days == 6
    assert days > 3  # ST-PR-08 4.3: three working days
    assert "zmarłej w OAiIT 10.03.2026" in raw.replace("=\n", "")


def test_the_intervals_after_news2_nine_are_the_ones_dev_08_gives(case, key):
    """From the chart's columns: after NEWS2 6 at 10:00 the next columns come at 4, 4, 4
    hours; after NEWS2 9 at 22:00 they come after 70, 70 and 40 minutes, then hourly. The
    statement of dev.08 lists the spacings after the 4-hour ones; every spacing it gives must
    be the chart's, in order, and it must not skip one the chart has."""
    text = case.content_of("s04")
    heads = re.findall(r"(?m)^Data i godz\.\s*\|(.*)$", text)
    columns = sorted(at(c.strip()) for head in heads for c in head.split("|") if c.strip())
    start = columns.index(at("08.03.2026 10:00"))
    stretch = columns[start : columns.index(at("09.03.2026 1:00")) + 1]
    gaps = [int((b - a).total_seconds() // 60) for a, b in pairwise(stretch)]
    assert gaps == [240, 240, 240, 70, 70, 40]
    statement = next(d for d in key["deviations"] if d["id"] == "dev.08")["statement_pl"]
    given = re.search(r"odstępy (.*)\.$", statement).group(1)
    stated = [
        int(n) * (60 if unit == "h" else 1) for n, unit in re.findall(r"(\d+) (h|min)\b", given)
    ]
    # "4 h, 4 h, 4 h, potem 70 min i 1 h": the chart has 70, 70 and 40 before the hourly ones
    assert stated[: len(gaps)] == gaps, (given, gaps)


def test_the_intervals_between_events_the_key_states_in_hours_are_the_documents(case, key):
    """Two statements of the key give an interval in hours and minutes: the doctor's visit
    4 h 40 min after the first notification, the autopsy 41 h 48 min after the death."""
    facts = {f["id"]: f["statement_pl"] for f in key["facts"]}
    assert any("4 h 40 min po pierwszym powiadomieniu" in s for s in facts.values())
    assert any("41 h 48 min po zgonie" in s for s in facts.values())
    death = at(re.search(r"Data i godzina zgonu: (\S+ \S+)", case.content_of("s15")).group(1))
    autopsy = at(re.search(r"Data i godzina sekcji: (\S+ \S+)", case.content_of("s17")).group(1))
    assert autopsy - death == timedelta(hours=41, minutes=48)
    assert at("08.03.2026 15:20") - at("08.03.2026 10:40") == timedelta(hours=4, minutes=40)
