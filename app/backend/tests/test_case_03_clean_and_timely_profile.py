"""Case 3 (``testdata/cases/case-03``) is the profile "clean and timely" (plan 1.1, decided
2026-10-26 evening): entries close to the events, every day covered, signatures present, few
documentation defects, findable from the documents alone and measurably cleaner than cases 1
and 2. The deviations are in care, not in the paperwork, and nothing in the documents
contradicts the times of the key.

Every expectation is computed from the case's sources (or the grid parser's observations),
never copied from ``key/``; the key is read where a test says so. The tone rule is pinned too:
a defensive voice only in staff statements and interview notes; thin, factual entries in the
medical record. Offline, like all case checks (D118).
"""

import re
from datetime import date, datetime, timedelta
from itertools import pairwise

import pytest
import yaml

from hugin.case import CaseInput, load_case
from hugin.core.config import REPO_ROOT
from hugin.grid import GridResult, parse_case

# Wall-clock times as the documents print them (Europe/Warsaw, no zone): naive datetimes.
# ruff: noqa: DTZ001, PT018
pytestmark = pytest.mark.unit

CASES = REPO_ROOT / "testdata" / "cases"
CASE = CASES / "case-03"
RECORDS = [f"s{n:02d}" for n in range(1, 18)]
STATEMENTS = ["s19", "s20"]  # the staff memo and the interview note
STAMP = re.compile(r"(\d\d)\.(\d\d)\.(\d{4}) (\d{1,2}):(\d\d)")
HEADING = re.compile(r"(\d\d\.\d\d\.\d{4} \d{1,2}:\d\d)  (\S.*)$")


def stamp(text: str) -> datetime:
    m = STAMP.fullmatch(text.strip())
    assert m, text
    d, mo, y, h, mi = (int(g) for g in m.groups())
    return datetime(y, mo, d, h, mi)


def load(case_id: str) -> CaseInput:
    return load_case(CASES / case_id)


@pytest.fixture(scope="module")
def case() -> CaseInput:
    return load("case-03")


@pytest.fixture(scope="module")
def grids(case) -> dict[str, GridResult]:
    return {result.source_id: result for result in parse_case(case)}


@pytest.fixture(scope="module")
def key() -> dict:
    return yaml.safe_load((CASE / "key" / "key.yaml").read_text(encoding="utf-8"))


def physician_entries(text: str) -> list[tuple[datetime, str, datetime | None]]:
    """(the time in the heading, the heading, the approval time or None) of every entry: a
    heading starts with a stamp and two spaces; the approval is the "Zatwierdził: ..., <stamp>"
    line that closes the entry."""
    entries = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = HEADING.match(line)
        if not m:
            continue
        approved = None
        for nxt in lines[i + 1 :]:
            if HEADING.match(nxt) or nxt.startswith("-----"):
                break
            if nxt.startswith("Zatwierdził:"):
                approved = stamp(nxt.rsplit(",", 1)[1])
                break
        entries.append((stamp(m.group(1)), m.group(2), approved))
    return entries


def nursing_lines(text: str) -> list[tuple[datetime, str]]:
    """Timed lines of the nursing record with their full time (a night shift runs past
    midnight, so its lines before noon belong to the second date)."""
    out, first, night = [], None, False
    for line in text.splitlines():
        head = re.match(r"Zmiana (nocna|dzienna) (\d\d)(?:/\d\d)?\.(\d\d)\.(\d{4})", line)
        if head:
            night = head.group(1) == "nocna"
            first = datetime(int(head.group(4)), int(head.group(3)), int(head.group(2)))
            continue
        timed = re.match(r"(\d{1,2}):(\d\d) (.*)", line)
        if timed and first:
            h, mi = int(timed.group(1)), int(timed.group(2))
            when = first.replace(hour=h, minute=mi)
            out.append((when + timedelta(days=1) if night and h < 12 else when, timed.group(3)))
    return out


# --------------------------------------------------------- timely, every day, signed


def test_every_physician_entry_has_one_approval_close_to_its_time(case):
    entries = {s: physician_entries(case.content_of(s)) for s in ("s02", "s15")}
    assert (len(entries["s02"]), len(entries["s15"])) == (5, 9)
    for source_id, found in entries.items():
        assert [h for h, _, _ in found] == sorted(h for h, _, _ in found), source_id
        for head, title, approved in found:
            assert approved is not None, (source_id, title)
            assert timedelta(0) <= approved - head <= timedelta(hours=1), (source_id, title)
        text = case.content_of(source_id)
        assert text.count("Zatwierdził:") == len(found), source_id


def test_every_record_source_with_an_approval_line_has_a_licence_and_a_time_after_the_event(
    case,
):
    """Every "Zatwierdził" line names a role and a licence placeholder; a document's
    approval is not earlier than the last time its body gives, and for the one-event documents
    within an hour or two of it."""
    for source in case.sources:
        text = case.content_of(source.source_id)
        for line in text.splitlines():
            if line.startswith("Zatwierdził:"):
                assert re.search(
                    r"PWZ \$\{pwz_[a-z0-9_]+\}, \d\d\.\d\d\.\d{4} \d{1,2}:\d\d$", line
                ), (
                    source.source_id,
                    line,
                )
    protocol = case.content_of("s13")
    end = stamp(
        "11.05.2026 " + re.search(r"zakończenia operacji: (\d{1,2}:\d\d)", protocol).group(1)
    )
    approved = stamp(re.search(r"Zatwierdził:.*, (\S+ \S+)$", protocol, re.M).group(1))
    assert timedelta(0) < approved - end <= timedelta(hours=1)
    death = stamp(re.search(r"Data i godzina zgonu: (\S+ \S+)", case.content_of("s16")).group(1))
    for source_id in ("s16", "s17"):
        approved = stamp(
            re.search(r"Zatwierdził:.*, (\S+ \S+)$", case.content_of(source_id), re.M).group(1)
        )
        assert timedelta(0) < approved - death <= timedelta(hours=2), source_id


def test_every_paper_form_is_signed(case):
    """The transcribed paper forms carry a signature mark on every signing line."""
    for source_id in ("s10", "s12", "s19"):
        text = case.content_of(source_id)
        assert "[podpis" in text, source_id
    text = case.content_of("s10")
    assert text.count("[podpis pacjenta]") == 3
    assert text.count("] [podpis]") + text.count("[podpis]") >= 3
    checklist = case.content_of("s12")
    assert checklist.count("Potwierdziła: ${piel_anest_1} [podpis]") == 3
    for role in ("Operator", "Anestezjolog", "Koordynator karty"):
        assert re.search(rf"(?m)^{role}: .*\[podpis\]$", checklist), role


def test_every_day_of_the_stay_is_covered_by_every_kind_of_record(case):
    days = {date(2026, 5, d) for d in range(11, 16)}
    physician = {
        h.date() for s in ("s02", "s15") for h, _, _ in physician_entries(case.content_of(s))
    }
    assert physician == days
    ward_nursing = {w.date() for w, _ in nursing_lines(case.content_of("s06"))}
    assert ward_nursing == {date(2026, 5, 11), date(2026, 5, 12)}
    # the ward stay is 11.05 10:45 to 12.05 4:50 (8:00 for the belongings); no hour is silent
    # for long: the longest stretch between two timed lines of the nursing record
    times = sorted(w for w, _ in nursing_lines(case.content_of("s06")))
    # the patient is in the theatre from 13:55 to 17:55 and off the ward after 4:50
    theatre = datetime(2026, 5, 11, 13, 55)
    gaps = [b - a for a, b in pairwise(times) if a != theatre and a < datetime(2026, 5, 12, 4, 50)]
    assert max(gaps) <= timedelta(hours=2, minutes=20)
    # every shift of the nursing record closes with a signed, timed report
    text = case.content_of("s06")
    assert text.count("RAPORT PIELĘGNIARSKI") == text.count("Zmiana ") == 3
    assert (
        len(
            re.findall(r"(?m)^Wpisała: piel\. \$\{piel_\d\}, \d\d\.\d\d\.\d{4} \d{1,2}:\d\d$", text)
        )
        == 3
    )
    # the laboratory, imaging and consultation documents carry a time for each item
    for source_id in ("s07", "s08", "s09"):
        assert STAMP.search(case.content_of(source_id)), source_id


def test_the_observation_chart_has_no_missing_round_and_every_column_is_signed(case, grids):
    result = grids["s04"]
    assert result.gaps == ()
    assert not result.gaps_withheld
    assert result.errors == ()
    columns = sorted(
        {o.time.start.replace(tzinfo=None) for o in result.observations if o.parameter == "temp."}
    )
    assert len(columns) == 8
    signed = [o for o in result.observations if o.parameter == "Podpis"]
    assert len(signed) == 8
    assert all(re.fullmatch(r"piel\. \$\{piel_\d\}", o.value) for o in signed)
    # entered 5 to 10 minutes after the round, never before it
    delays = [
        stamp(o.value) - o.time.start.replace(tzinfo=None)
        for o in result.observations
        if o.parameter == "Wpisano"
    ]
    assert len(delays) == 8
    assert all(timedelta(minutes=5) <= d <= timedelta(minutes=10) for d in delays)


def test_the_observation_rounds_follow_the_ordered_frequency(case, grids):
    """The header of s04: every 4 h from 11:20 to 13:50, hourly 18:00 to 22:00, every 4 h from
    22:00. Each ordered round is a column; nothing is due that is not there."""
    columns = sorted(
        {
            o.time.start.replace(tzinfo=None)
            for o in grids["s04"].observations
            if o.parameter == "temp."
        }
    )
    expected = [
        datetime(2026, 5, 11, 10, 50),  # on admission
        datetime(2026, 5, 11, 13, 40),  # before the operation
        *(datetime(2026, 5, 11, h, 0) for h in range(18, 23)),
        datetime(2026, 5, 12, 2, 0),
    ]
    assert columns == expected
    due = [datetime(2026, 5, 11, h, 0) for h in range(18, 23)] + [datetime(2026, 5, 12, 2, 0)]
    assert all(d in columns for d in due)


def news2_score(v: dict[str, str]) -> int:
    """NEWS2 scale 1 (Royal College of Physicians, 2017), the one ST-PR-01 names."""
    num = lambda s: float(s.split()[0].replace(",", "."))  # noqa: E731
    resp, spo2, pulse = num(v["odd."]), num(v["SpO2"]), num(v["tętno"])
    sbp, temp = float(v["CTK"].split("/")[0]), num(v["temp."])
    score = 0
    score += 3 if resp <= 8 or resp >= 25 else 2 if resp >= 21 else 1 if resp <= 11 else 0
    score += 3 if spo2 <= 91 else 2 if spo2 <= 93 else 1 if spo2 <= 95 else 0
    score += 2 if float(v["O2"]) > 0 else 0
    score += 3 if sbp <= 90 or sbp >= 220 else 2 if sbp <= 100 else 1 if sbp <= 110 else 0
    score += (
        3
        if pulse <= 40 or pulse >= 131
        else 2
        if pulse >= 111
        else 1
        if pulse >= 91 or pulse <= 50
        else 0
    )
    score += 0 if v["AVPU"] == "A" else 3
    score += (
        3
        if temp <= 35.0 or temp >= 39.1
        else 2
        if temp >= 38.1
        else 1
        if temp <= 36.0 or temp >= 38.1
        else 0
    )
    return score


def test_every_news2_of_the_chart_is_the_score_of_its_own_measurements(grids):
    """Computed from the seven measured elements of each column, not read from the row: a
    clean chart holds no wrong score (the deviation is the missed notification at 3 points in
    one element, not an arithmetic error)."""
    by_time: dict[datetime, dict[str, str]] = {}
    for o in grids["s04"].observations:
        by_time.setdefault(o.time.start.replace(tzinfo=None), {})[o.parameter] = o.value
    assert len(by_time) == 8
    scores = {}
    for when, values in by_time.items():
        scores[when] = news2_score(values)
        assert str(scores[when]) == values["NEWS2"], (when, values)
    two = datetime(2026, 5, 12, 2, 0)
    assert by_time[two]["AVPU"] == "V" and scores[two] == 4
    # the one column whose single element scores 3 is the 2:00 one
    assert [w for w, v in by_time.items() if v["AVPU"] != "A"] == [two]
    assert max(scores.values()) == 4


def test_nursing_values_agree_with_the_observation_chart(case, grids):
    """Every temperature, pulse, blood pressure, respiratory rate and NEWS2 value the
    nursing record quotes with a time is the chart column's value at that time (or the column
    up to an hour before it)."""
    chart = {}
    for o in grids["s04"].observations:
        chart[o.time.start.replace(tzinfo=None), o.parameter] = o.value
    checks = [
        (r"[Tt]emp\. (\d\d,\d)", "temp."),
        (r"tętno (\d+) ud", "tętno"),
        (r"CTK (\d+/\d+)", "CTK"),
        (r"odd\. (\d+)", "odd."),
        (r"NEWS2 (\d+)", "NEWS2"),
    ]
    compared = 0
    for when, line in nursing_lines(case.content_of("s06")):
        for pattern, parameter in checks:
            found = re.search(pattern, line)
            if not found:
                continue
            candidates = [
                (when - t0, v)
                for (t0, p), v in chart.items()
                if p == parameter and timedelta(0) <= when - t0 <= timedelta(hours=1)
            ]
            if not candidates:
                continue
            compared += 1
            assert min(candidates)[1].split()[0] == found.group(1), (when, parameter, line)
    assert compared >= 20


def test_cases_1_and_2_are_measurably_less_clean_than_case_3():
    """The profile against its siblings, by figures computed from the text and the grid
    parser: missing rounds, the longest chart-entry delay, entries approved more than an hour
    late or never. Case 3 is lowest, and the figures are printed in the assertion messages."""
    figures = {}
    for case_id in ("case-01", "case-02", "case-03"):
        loaded = load(case_id)
        parsed = parse_case(loaded)
        delays = [d.minutes for r in parsed for d in r.entry_delays]
        late = never = 0
        for s in loaded.sources:
            if s.source_kind != "record":
                continue
            for head, _, approved in physician_entries(loaded.content_of(s.source_id)):
                if approved is None:
                    never += 1
                elif approved - head > timedelta(hours=1):
                    late += 1
        figures[case_id] = {
            "missing_rounds": sum(len(r.gaps) for r in parsed),
            "longest_entry_delay_min": max(delays),
            "late_hour_entries": sum(1 for m in delays if m > 60),
            "late_approvals": late,
            "never_approved": never,
        }
    clean = figures["case-03"]
    assert clean == {
        "missing_rounds": 0,
        "longest_entry_delay_min": 10,
        "late_hour_entries": 0,
        "late_approvals": 0,
        "never_approved": 0,
    }
    for other in ("case-01", "case-02"):
        for name, value in figures[other].items():
            assert value >= clean[name], (other, name, figures)
        assert figures[other]["missing_rounds"] > 0, (other, figures)
        assert figures[other]["longest_entry_delay_min"] > 60, (other, figures)
        assert figures[other]["late_approvals"] + figures[other]["never_approved"] > 0, figures


def test_the_key_plants_few_documentation_defects_and_names_each_one(key, case):
    """Two defects (one reader-found absence, one missing line in an anaesthesia chart), well
    under the other cases' counts; each is in the source it names."""
    defects = key["defects"]
    assert [d["id"] for d in defects] == ["dft.01", "dft.02"]
    for d in defects:
        assert d["source"] in {s.source_id for s in case.sources}
    others = {
        c: len(
            yaml.safe_load((CASES / c / "key" / "key.yaml").read_text(encoding="utf-8")).get(
                "defects"
            )
            or []
        )
        for c in ("case-01", "case-02")
    }
    assert all(n > len(defects) for n in others.values()), others


# ------------------------------------------------------------------- the times in the text


def test_every_clock_of_a_done_fact_stands_in_one_of_its_sources(case, key):
    """The key's time of every fact that is done or ordered, exact to the minute and not
    approximate, is written in at least one of the fact's sources as H:MM or HH:MM."""
    texts = {s.source_id: case.content_of(s.source_id) for s in case.sources}
    missing = []
    checked = 0
    for fact in key["facts"]:
        eff = fact.get("effective")
        if not eff or eff["precision"] != "minute" or eff.get("approximate"):
            continue
        if fact.get("status") not in ("done", "ordered"):
            continue
        checked += 1
        start = eff["start"]
        pattern = re.compile(rf"(?<!\d)0?{start.hour}:{start.minute:02d}(?!\d)")
        if not any(pattern.search(texts[s]) for s in fact["sources"]):
            missing.append((fact["id"], f"{start.hour}:{start.minute:02d}"))
    assert checked >= 20
    assert missing == []


def test_the_events_every_document_shares_have_one_time_in_all_of_them(case):
    """The arrest, the return of circulation, the decision for OAiIT, the transfer and the
    death: the same clock in every source that gives it."""
    pairs = {
        "arrest 4:25": (
            [
                ("s02", r"RKO od (\d:\d\d)"),
                ("s14", r"(\d:\d\d) brak tętna"),
                ("s06", r"Zespół resuscytacyjny przy pacjencie; (\d:\d\d) zatrzymanie"),
            ],
            "4:25",
        ),
        "return 4:33": (
            [
                ("s02", r"(\d:\d\d) powrót spontanicznego"),
                ("s06", r"(\d:\d\d) Powrót krążenia"),
                ("s14", r"(\d:\d\d) powrót spontanicznego krążenia"),
                ("s15", r"powrocie krążenia o (\d:\d\d)"),
            ],
            "4:33",
        ),
        "decision 4:40": (
            [
                ("s02", r"OAiIT \((\d:\d\d)\)"),
                ("s14", r"(\d:\d\d) zakwalifikowany"),
                ("s15", r"Kwalifikacja do OAiIT: (\d:\d\d)"),
            ],
            "4:40",
        ),
        "transfer 4:50": (
            [
                ("s02", r"przeniesiony do OAiIT o (\d:\d\d)"),
                ("s06", r"(\d:\d\d) Pacjent przewieziony"),
                ("s14", r"(\d:\d\d) transport do OAiIT"),
            ],
            "4:50",
        ),
        "death 13:12": (
            [
                ("s15", r"zgon stwierdzono o (\d\d:\d\d)"),
                ("s16", r"Data i godzina zgonu: \S+ (\d\d:\d\d)"),
                ("s17", r"Data i godzina zgonu: \S+ (\d\d:\d\d)"),
            ],
            "13:12",
        ),
    }
    for label, (readings, expected) in pairs.items():
        for source_id, pattern in readings:
            found = re.findall(pattern, case.content_of(source_id))
            assert found == [expected], (label, source_id, found)


def test_the_days_the_texts_name_are_the_weekdays_of_their_dates(case):
    assert date(2026, 5, 11).weekday() == 0  # the admission is a Monday
    header = re.search(r"(?m)^Date: (\w{3}), (\d\d) (\w{3}) 2026", case.content_of("s18"))
    assert header.group(1) == "Fri" and date(2026, 5, int(header.group(2))).weekday() == 4
    for source in case.sources:
        text = case.content_of(source.source_id)
        assert not re.search(
            r"(?i)\bw (poniedziałek|wtorek|środę|czwartek|piątek|sobotę|niedzielę)\b", text
        ), source.source_id


def test_every_print_stamp_is_after_everything_the_documents_describe(case):
    prints = {}
    for source in case.sources:
        m = re.search(
            r"Wydruk z systemu TESTHIS dnia (\S+ \d{1,2}:\d\d)", case.content_of(source.source_id)
        )
        if m:
            prints[source.source_id] = stamp(m.group(1))
    assert len(prints) >= 12
    assert all(
        p > datetime(2026, 5, 22, 12, 10) for p in prints.values()
    )  # after the interview note
    assert min(prints.values()) >= datetime(2026, 5, 26, 9, 0)


# ------------------------------------------------------------------------------ the tone

# A voice that defends the writer: an oath or a plea, a claim of being right, of overload, of
# what the procedure or the orders allowed.
DEFENSIVE = re.compile(
    r"(?i)podkreślam|oświadczam, że (?!zostałem)|uważam|robiłe?m wszystko|nie mogłam|nie mogłem"
    r"|w mojej mocy|zgodnie z (?:obowiązującą )?procedurą|zgodnie ze zleceniami"
    r"|trzy pielęgniarki na|nie ponoszę|byłem sam|nie było zlecenia"
)
FIRST_PERSON_PAST = re.compile(r"(?i)\b(?!oddzia|dzia|wydzia|udzia|materia)\w{3,}(?:łem|łam)\b")


def test_the_staff_memo_speaks_defensively(case):
    text = case.content_of("s19")
    assert re.search(r"Oświadczam, że w dniu", text)
    assert re.search(r"Uważam, że postępowałam zgodnie ze zleceniami", text)
    assert re.search(r"nie było zlecenia lekarskiego", text)
    assert re.search(r"trzy pielęgniarki na 29 pacjentów", text)
    assert DEFENSIVE.search(text)


def test_the_interview_note_has_the_interviewees_deflections_and_the_interviewers_neutral_lines(
    case,
):
    text = case.content_of("s20")
    for phrase in (
        "nie dopisywałem jej",
        "był zajęty",
        "Nikt mnie w nocy nie informował o pogorszeniu",
        "Lekarzowi dyżurnemu przekazałem, że zabieg przebiegł bez powikłań",
    ):
        assert phrase in text, phrase
    # the interviewer's own lines (the "Ustalenia" and the header) are neutral
    findings = text.split("Ustalenia do weryfikacji:")[1]
    assert not DEFENSIVE.search(findings)
    assert not FIRST_PERSON_PAST.findall(findings)


@pytest.mark.parametrize("source_id", [s for s in RECORDS if s != "s10"])
def test_the_medical_record_has_no_defensive_voice_and_no_first_person(case, source_id):
    text = case.content_of(source_id)
    assert DEFENSIVE.findall(text) == [], source_id
    assert FIRST_PERSON_PAST.findall(text) == [], source_id
    assert not re.search(r"(?i)\b(proszę|moim zdaniem|zgodnie z procedurą|oświadczam)\b", text), (
        source_id
    )


def test_the_consent_forms_are_the_patients_declarations_and_nothing_defends_the_hospital(case):
    text = case.content_of("s10")
    first_person = FIRST_PERSON_PAST.findall(text)
    assert {w.lower() for w in first_person} <= {"zostałem", "miałem", "otrzymałem"}, first_person
    assert re.findall(r"(?m)^Oświadczam, że zostałem poinformowany", text)
    assert DEFENSIVE.findall(text) == []


def test_the_staff_email_is_factual_and_gives_no_excuse(case):
    text = case.content_of("s18")
    assert DEFENSIVE.findall(text) == []
    assert not FIRST_PERSON_PAST.findall(text)


def test_the_medical_record_gives_no_explanation_of_the_care_it_records(case):
    """The care deviations are not argued in the record: no sentence in it says that a
    missing max dose, a missed call or a missing autopsy was reasonable."""
    for source_id in RECORDS:
        text = case.content_of(source_id)
        assert not re.search(
            r"(?i)dawk\w+ maksymaln\w+ nie|nie było potrzeby|nie było możliwości"
            r"|z powodu braku (?:czasu|personelu)",
            text,
        ), source_id


# ----------------------------------------------------------------------- no audit trail


def test_there_is_no_audit_trail_source(case):
    """D121: the HIS audit-trail export is not a source of case 3."""
    manifest = (CASE / "manifest.yaml").read_text(encoding="utf-8")
    assert "slad_audytowy" not in manifest
    for source in case.sources:
        assert "audyt" not in (source.title_as_written or "").lower(), source.source_id
        assert "audyt" not in source.doc_type.lower(), source.source_id
    pattern = re.compile(
        r"(?i)ślad audytowy|audit.?trail|log audytowy|dziennik zmian|historia modyfikacji"
    )
    assert [s.source_id for s in case.sources if pattern.search(case.content_of(s.source_id))] == []
    assert len(case.sources) == 20


def test_the_documents_write_dates_as_dd_mm_yyyy_and_never_as_iso(case):
    """Style sheet 1.2: DD.MM.RRRR, hours without a leading zero, no ISO 8601 inside a
    document; the e-mail's RFC 822 "Date:" header is the one exception."""
    for source in case.sources:
        text = case.content_of(source.source_id)
        if source.source_id == "s18":
            text = re.sub(r"(?m)^Date: .*$", "", text)
        assert not re.search(r"\d{4}-\d\d-\d\d", text), source.source_id
        assert not re.search(r"(?<![\d.])0\d:\d\d", text), source.source_id


def test_cases_1_and_2_and_the_procedures_are_untouched_by_case_3():
    """Case 3 is a sibling directory only: the manifests of cases 1 and 2 list no source of
    case 3, and each case's own hashes still match its files."""
    from hugin.case.text import sha256_text  # noqa: PLC0415

    for case_id in ("case-01", "case-02", "case-03"):
        loaded = load(case_id)
        assert loaded.case_id == case_id
        for s in loaded.sources:
            assert sha256_text(loaded.content_of(s.source_id)) == s.content_sha256
    assert len(load("case-01").sources) == 26
    assert len(load("case-02").sources) == 22  # s22, the audit trail (D131)


# ------------------------------------------------------------ what the key's statements say


def test_every_clock_and_dose_a_key_statement_gives_stands_in_a_source_of_its_item(case, key):
    """A statement's "H:MM" and its mg, ml, g, mmol/l and mmHg quantities are found in the
    sources the item cites. The only clocks that are not in a source are the ones the
    statements say are computed or absent: the rounds never done and the 6:00 round the order
    would have set (dev.03), and the skeleton's time of the waiver (dft.01, "the documents
    give the date only"), and the morphine total of 25 mg, a sum of three doses (dev.01, f.039)."""
    texts = {s.source_id: case.content_of(s.source_id) for s in case.sources}
    allowed = {
        ("dev.03", "3:00"),
        ("dev.03", "4:00"),
        ("dev.03", "6:00"),
        ("dft.01", "14:20"),
        ("dev.01", "25 mg"),
        ("f.039", "25 mg"),
    }
    missing = []
    for part in ("facts", "deviations", "defects", "traps", "time_disagreements"):
        for item in key[part]:
            statement = item.get("statement_pl") or item.get("what") or item.get("where") or ""
            sources = set(item.get("sources") or []) | {c["source_id"] for c in item["citations"]}
            blob = " ".join(texts[s] for s in sources)
            for m in re.finditer(r"(?<![\d.])(\d{1,2}:\d\d)(?!\d)", statement):
                if not re.search(rf"(?<!\d){m.group(1)}(?!\d)", blob):
                    missing.append((item["id"], m.group(1)))
            for m in re.finditer(r"(?<![\d.:,])(\d+(?:,\d+)?) ?(mg|ml|g|mmol/l|mmHg)\b", statement):
                if not re.search(rf"(?<![\d,]){re.escape(m.group(1))} ?{m.group(2)}\b", blob):
                    missing.append((item["id"], m.group(0)))
    assert set(missing) <= allowed, missing


def test_an_acceptable_extra_that_is_also_a_deviations_clause_names_that_deviation(key):
    """The key lists a clause both as one a deviation accepts and as an extra departure only
    when the extra's note says which deviation it belongs to (otherwise a scorer could not
    tell a hit from a neutral match)."""
    accepted = {
        c: d["id"]
        for d in key["deviations"]
        for c in [d["clause_id"], *(d.get("also_acceptable") or [])]
    }
    overlapping = [a for a in key["acceptable_extra"] if a["clause_id"] in accepted]
    assert overlapping
    for extra in overlapping:
        assert accepted[extra["clause_id"]] in extra["note"], extra["clause_id"]
