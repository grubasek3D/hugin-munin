"""Case 2 (``testdata/cases/case-02``) is the profile "late and gappy" (plan 1.1, decided
2026-10-26 evening): its planted lateness and gaps must be findable from the documents
alone, and nothing in the documents may contradict the times of the key.

Every expectation below is computed from the case's sources (or, for the grids, from the
grid parser's observations), never copied from ``key/``. The key is read only where a test
says so: to take its fact times and compare them to the text. The tone rule is pinned too:
a defensive voice only in staff statements and interview notes, thin entries (not a
defensive voice) in the medical record. Offline, like all case checks (D118).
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

CASE = REPO_ROOT / "testdata" / "cases" / "case-02"
# s01-s17 and s22, the extract of the HIS audit trail (D131): no voice of any person
RECORDS = [*(f"s{n:02d}" for n in range(1, 18)), "s22"]
STATEMENTS = ["s19", "s21"]  # the staff memo and the interview note: the only defensive voices
STAMP = re.compile(r"(\d\d)\.(\d\d)\.(\d{4}) (\d{1,2}):(\d\d)")


def stamp(text: str) -> datetime:
    m = STAMP.fullmatch(text.strip())
    assert m, text
    d, mo, y, h, mi = (int(g) for g in m.groups())
    return datetime(y, mo, d, h, mi)


@pytest.fixture(scope="module")
def case() -> CaseInput:
    return load_case(CASE)


@pytest.fixture(scope="module")
def grids(case) -> dict[str, GridResult]:
    return {result.source_id: result for result in parse_case(case)}


@pytest.fixture(scope="module")
def key() -> dict:
    return yaml.safe_load((CASE / "key" / "key.yaml").read_text(encoding="utf-8"))


def physician_entries(text: str) -> list[tuple[datetime, str, datetime | None]]:
    """(the time in the heading, the heading, the approval time or None) of every entry of
    the medical history, read from the text: a heading is a line that starts with a stamp and
    two spaces; the approval is the "Zatwierdził: ..., <stamp>" line that closes the entry."""
    entries = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"(\d\d\.\d\d\.\d{4} \d{1,2}:\d\d)  (\S.*)$", line)
        if not m:
            continue
        approved = None
        for nxt in lines[i + 1 :]:
            if re.match(r"\d\d\.\d\d\.\d{4} \d{1,2}:\d\d  \S", nxt) or nxt.startswith("-----"):
                break
            if nxt.startswith("Zatwierdził:"):
                approved = stamp(nxt.rsplit(",", 1)[1])
                break
        entries.append((stamp(m.group(1)), m.group(2), approved))
    return entries


def nursing_lines(text: str) -> list[tuple[datetime, str]]:
    """The timed lines of the nursing record with their full time: a night shift
    ("Zmiana nocna 06/07.03.2026") runs past midnight, so its lines before noon belong to the
    second date."""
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


# ---------------------------------------------------------------------------- the gaps


def test_the_medical_history_has_no_entry_on_the_admission_day_and_none_on_sunday(case):
    """Dated by the heading: admission 06.03 22:40 (the day of admission has no entry; the
    first one comes 11.5 h later) and nothing dated 08.03 - while orders written by physicians
    on both days (the order sheet) and a bedside visit on 08.03 (the nursing record) show
    that the doctors were there."""
    text = case.content_of("s02")
    admitted = stamp(re.search(r"Data i godzina przyjęcia: (\S+ \S+)", text).group(1))
    assert admitted == datetime(2026, 3, 6, 22, 40)
    entries = physician_entries(text)
    assert [h for h, _, _ in entries] == sorted(h for h, _, _ in entries)
    dates = {h.date() for h, _, _ in entries}
    assert date(2026, 3, 6) not in dates
    assert date(2026, 3, 8) not in dates
    assert entries[0][0] - admitted >= timedelta(hours=11)
    orders = case.content_of("s03")
    assert "06.03.2026 23:50 lek. ${lekarz_dyz_1}" in orders
    assert "08.03.2026 15:35 lek. ${lekarz_dyz_3}" in orders
    nursing = nursing_lines(case.content_of("s06"))
    assert any(
        when == datetime(2026, 3, 8, 15, 20) and "oceniona przez lekarza" in line
        for when, line in nursing
    )


def test_two_days_pass_between_two_physician_entries(case):
    entries = physician_entries(case.content_of("s02"))
    gaps = [b[0] - a[0] for a, b in pairwise(entries)]
    assert max(gaps) >= timedelta(hours=36)


def test_physician_entries_are_approved_late_or_not_at_all(case):
    entries = physician_entries(case.content_of("s02"))
    death = stamp(re.search(r"Data i godzina zgonu: (\S+ \S+)", case.content_of("s15")).group(1))
    delays = [(a - h, h, a) for h, _, a in entries if a is not None]
    assert max(d for d, _, _ in delays) >= timedelta(hours=48)
    # the night entry is approved after the patient died (td.03's pattern, found by text)
    assert any(h < death < a for _, h, a in delays)
    assert any(a is None for _, _, a in entries), "an entry with no approval line"
    # and the first entry (the admission examination) is approved hours after its time
    first = entries[0]
    assert first[2] - first[0] >= timedelta(hours=4)


def test_a_physician_entry_can_be_as_thin_as_two_words(case):
    text = case.content_of("s02")
    lines = text.splitlines()
    thin = [
        lines[i + 1]
        for i, line in enumerate(lines[:-2])
        if re.match(r"\d\d\.\d\d\.\d{4} \d{1,2}:\d\d  \S", line)
        and lines[i + 2].strip() == ""
        and len(lines[i + 1].split()) <= 3
    ]
    assert thin, "a thin entry (the case's own words: 'Bez poprawy.')"


def test_the_operative_protocol_is_approved_after_the_death(case):
    approved = stamp(
        re.search(
            r"Zatwierdził:.*, (\d\d\.\d\d\.\d{4} \d{1,2}:\d\d)$", case.content_of("s12"), re.M
        ).group(1)
    )
    death = stamp(re.search(r"Data i godzina zgonu: (\S+ \S+)", case.content_of("s15")).group(1))
    operated = stamp("09.03.2026 15:20")
    assert (approved.date() - operated.date()).days >= 2
    assert approved > death


def test_no_laboratory_sheet_for_the_ordered_morning_tests_of_sunday(case):
    """s03 orders morning tests for 08.03 (Z-13, no execution entry); s07 has no sheet taken
    that day."""
    assert "Na rano 08.03" in case.content_of("s03")
    taken = [
        stamp(m)
        for m in re.findall(
            r"(?:Pobrano|Data i godzina pobrania): (\S+ \S+)", case.content_of("s07")
        )
    ]
    assert len(taken) == 5
    assert date(2026, 3, 8) not in {t.date() for t in taken}


def test_the_nursing_record_shows_a_hospital_that_is_late_on_its_orders(case):
    """Two orders are carried out late and found only in the nursing record: the first dose of
    clindamycin and of meropenem (Z-17, ordered 0:35) are given at 2:55 on 09.03."""
    nursing = nursing_lines(case.content_of("s06"))
    given = [
        w.replace(hour=int(m.group(1)), minute=int(m.group(2)))
        for w, line in nursing
        if w.date() == date(2026, 3, 9)
        for m in re.finditer(r"(\d{1,2}):(\d\d) Podano meropenem", line)
    ]
    assert given[0] == datetime(2026, 3, 9, 2, 55)
    ordered = stamp("09.03.2026 0:35")
    assert "09.03.2026 0:35 lek. ${lekarz_dyz_3}" in case.content_of("s03")
    assert given[0] - ordered >= timedelta(hours=2)


# ------------------------------------------------------------- the observation chart (s04)


def test_chart_columns_are_typed_in_after_the_round_and_some_hours_after(grids):
    """From the parser's observations: the "Wpisano" time of every column against the time of
    the column. No entry precedes its measurement; at least four are typed an hour or more late
    and one six hours or more."""
    result = grids["s04"]
    delays = {}
    for o in result.observations:
        if o.parameter == "Wpisano":
            delays[o.time.start.replace(tzinfo=None)] = stamp(o.value) - o.time.start.replace(
                tzinfo=None
            )
    assert len(delays) == 26
    assert min(delays.values()) >= timedelta(0)
    assert sum(1 for d in delays.values() if d > timedelta(hours=1)) >= 4
    assert max(delays.values()) >= timedelta(hours=6)


def test_chart_rounds_missing_against_the_ordered_frequency_are_found_from_the_columns(case, grids):
    """Independent of the parser's own gap rule: the ordered frequency is read from the
    header line (every 4 h until 09.03 1:00, then every hour), and the columns present are
    compared with the rounds due."""
    text = case.content_of("s04")
    order = re.search(
        r"Zlecona częstość pomiarów: .* co 4 h od (\S+ \S+) do (\S+ \S+); .* co 1 h od", text
    )
    start4, end4 = stamp(order.group(1)), stamp(order.group(2))
    columns = sorted(
        {
            o.time.start.replace(tzinfo=None)
            for o in grids["s04"].observations
            if o.parameter == "temp."
        }
    )
    last = columns[-1]
    due = []
    t = start4
    while t < end4:
        due.append(t)
        t += timedelta(hours=4)
    t = end4
    while t <= last:
        due.append(t)
        t += timedelta(hours=1)
    # a column up to 30 minutes after the due time counts as that round, a little late
    missing = [
        d for d in due if not any(timedelta(0) <= c - d <= timedelta(minutes=30) for c in columns)
    ]
    assert missing == [
        datetime(2026, 3, 7, 14, 0),
        datetime(2026, 3, 8, 2, 0),
        datetime(2026, 3, 9, 7, 0),
    ]


def test_the_wide_grids_hold_an_unsigned_and_a_struck_entry_to_find(case, grids):
    """s03: a signed dose that was not given (found only through the nursing record) and an
    entry with no signature are in the order sheet's cells, as text."""
    text = case.content_of("s03")
    assert "16:05 piel. ${piel_4}" in text
    assert re.search(r"(?m)\| ?2:10 ", text) or "2:10" in text
    assert any("skreślono" in o.cell.quote for o in grids["s11"].observations)


# ------------------------------------------------------------------- the times in the text


def test_every_clock_of_a_done_fact_stands_in_one_of_its_sources(case, key):
    """The key's time of every fact that is done or ordered, exact to the minute and not
    approximate, is written in at least one of the fact's sources as H:MM or HH:MM."""
    texts = {s.source_id: case.content_of(s.source_id) for s in case.sources}
    missing = []
    for fact in key["facts"]:
        eff = fact.get("effective")
        if not eff or eff["precision"] != "minute" or eff.get("approximate"):
            continue
        if fact.get("status") not in ("done", "ordered"):
            continue
        start = eff["start"]
        pattern = re.compile(rf"(?<!\d)0?{start.hour}:{start.minute:02d}(?!\d)")
        if not any(pattern.search(texts[s]) for s in fact["sources"]):
            missing.append((fact["id"], f"{start.hour}:{start.minute:02d}"))
    assert missing == []


def test_nursing_record_values_agree_with_the_observation_chart(case, grids):
    """Every temperature, pulse, blood pressure, respiratory rate and NEWS2 value the nursing
    record (s06) and the staff memo (s19) quote with a time is the value of the chart column at
    that time, or of the column up to an hour before it (a notification quotes the round)."""
    chart = {}
    for o in grids["s04"].observations:
        chart[o.time.start.replace(tzinfo=None), o.parameter] = o.value
    checks = [
        (r"Temp\. (\d\d,\d)", "temp."),
        (r"tętno (\d+)", "tętno"),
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
                continue  # taken outside a chart column (after the chart's last column)
            compared += 1
            assert min(candidates)[1] == found.group(1), (when, parameter, line)
    assert compared >= 25
    memo = case.content_of("s19")
    ten, fourteen = datetime(2026, 3, 8, 10), datetime(2026, 3, 8, 14)
    assert f"Temperatura wynosiła {chart[ten, 'temp.'].replace(' *C', '')} *C" in memo
    assert (
        f"tętno {chart[ten, 'tętno']} ud./min., CTK {chart[ten, 'CTK']} mmHg, "
        f"wynik NEWS2 {chart[ten, 'NEWS2']}" in memo
    )
    assert f"temperatura {chart[fourteen, 'temp.']} *C" in memo
    assert chart[fourteen, "NEWS2"] == "6"


def test_the_admission_laboratory_values_quoted_in_the_history_are_the_sheets_values(case):
    labs = case.content_of("s07")
    sheets = {
        stamp(taken.group(1)): part
        for part in labs.split("SPRAWOZDANIE Z BADANIA")[1:]
        if (taken := re.search(r"Pobrano: (\S+ \S+)", part))
    }
    history = case.content_of("s02")
    pairs = [
        (stamp("06.03.2026 20:20"), "Badania laboratoryjne w SOR"),
        (stamp("07.03.2026 5:50"), "Badania 07.03.2026"),
    ]
    for taken, heading in pairs:
        start = history.index(heading)
        ends = [
            history.find(mark, start + 1) for mark in ("\nBadania 07.03.2026", "\nW SOR podano")
        ]
        block = history[start : min(e for e in ends if e > 0)]
        assert len(block) > 100
        for name, value in re.findall(
            r"\b(WBC|Hb|PLT|CRP|Kreatynina|Mocznik|Na|K|Glukoza|Mleczany|mleczany) (\d+(?:,\d+)?)",
            block,
        ):
            assert re.search(rf"(?i)^{name} {re.escape(value)}\b", sheets[taken], re.M), (
                taken,
                name,
                value,
            )


def test_the_weekdays_the_texts_name_are_the_weekdays_of_their_dates(case):
    def weekday(d: int, m: int) -> int:
        return date(2026, m, d).weekday()

    complaint = case.content_of("s20")
    assert weekday(3, 3) == 1 and "we wtorek 3 marca" in complaint
    assert weekday(7, 3) == 5 and "W sobotę przyjechałem" in complaint
    assert weekday(8, 3) == 6 and "W niedzielę dzwoniłem" in complaint
    assert weekday(9, 3) == 0 and "w poniedziałek około dziewiątej" in complaint
    assert weekday(10, 3) == 1 and "We wtorek lekarz z intensywnej terapii" in complaint
    interview = case.content_of("s21")
    assert weekday(11, 3) == 2 and "w środę rano" in interview
    assert "w poniedziałek i wtorek miałem wolne" in interview
    header = re.search(r"(?m)^Date: (\w{3}), (\d\d) (\w{3}) 2026", case.content_of("s18"))
    assert header.group(1) == "Wed" and weekday(int(header.group(2)), 3) == 2


# ------------------------------------------------------------------------------ the tone

# A voice that defends the writer: first-person oath or plea, a claim of overload, "all that
# was in my power".
DEFENSIVE = re.compile(
    r"(?i)podkreślam|oświadczam|robiłe?m wszystko|robiłam wszystko|nie mogłam|nie mogłem"
    r"|nawał pracy|w mojej mocy|jedynym internistą|byłem sam|byłyśmy|nie ponoszę"
    r"|w tych warunkach było możliwe"
)
FIRST_PERSON_PAST = re.compile(r"(?i)\b(?!oddzia|dzia|wydzia|udzia|materia)\w{3,}(?:łem|łam)\b")


@pytest.mark.parametrize("source_id", STATEMENTS)
def test_the_staff_statements_speak_defensively(case, source_id):
    assert DEFENSIVE.search(case.content_of(source_id)), source_id


@pytest.mark.parametrize("source_id", RECORDS)
def test_the_medical_record_has_no_defensive_voice_and_no_first_person(case, source_id):
    text = case.content_of(source_id)
    assert DEFENSIVE.findall(text) == [], source_id
    assert FIRST_PERSON_PAST.findall(text) == [], source_id
    assert not re.search(r"(?i)\b(proszę|uważam|moim zdaniem|zgodnie z procedurą)\b", text), (
        source_id
    )


def test_the_staff_email_is_factual_and_gives_no_excuse(case):
    """The key says so (assumption a.04: "the e-mail (s18) is factual") and the user's rule is
    a defensive tone only in staff statements and interview notes; the e-mail is
    correspondence. It carries one excuse for the late report ("Powodem był nawał pracy w
    oddziale"), which the writing plan allows but the rule and a.04 do not."""
    text = case.content_of("s18")
    assert DEFENSIVE.findall(text) == []


def test_the_telephone_order_of_sunday_is_in_no_physician_document(case):
    """Planted as an absence: the order of 08.03 10:40 is in the nursing record and the staff
    memo only; no physician document has a word of it."""
    for source_id in ("s02", "s03", "s08", "s09", "s12", "s14", "s15", "s16", "s17"):
        text = case.content_of(source_id)
        assert "tramadol" not in text.lower(), source_id
        assert "10:40" not in text, source_id
    assert "tramadol" in case.content_of("s06")
    assert "tramadol" in case.content_of("s19")


def test_the_family_complaint_is_not_a_staff_voice(case):
    text = case.content_of("s20")
    assert not DEFENSIVE.search(text)
    assert not re.search(r"(?i)robiłam wszystko|w mojej mocy", text)


# ------------------------------------------------------------------- the audit trail (s22)


def audit_rows(text: str) -> list[tuple[datetime, str, str, str, str]]:
    """The event rows of the audit-trail extract: (time, role, user, record, event), read from
    the ";"-separated lines that start with a stamp."""
    rows = []
    for line in text.splitlines():
        fields = line.split(";")
        if len(fields) == 5 and STAMP.fullmatch(fields[0]):
            rows.append((stamp(fields[0]), *fields[1:]))
    return rows


def test_the_audit_trail_is_one_source_s22(case):
    """D131 (step C2g, which replaced D121's "no audit trail"): the HIS audit-trail export is
    one source, s22, a short machine extract of eleven events in time order whose users are
    the case's placeholders."""
    trails = [s for s in case.sources if s.doc_type == "src.slad_audytowy_his_i_laboratorium"]
    assert [(s.source_id, s.source_kind, s.rendering) for s in trails] == [
        ("s22", "record", "native_text")
    ]
    assert len(case.sources) == 22
    text = case.content_of("s22")
    assert 15 <= len(text.splitlines()) <= 25
    rows = audit_rows(text)
    assert len(rows) == 11
    assert f"Liczba zdarzeń w wyciągu: {len(rows)}" in text
    assert [r[0] for r in rows] == sorted(r[0] for r in rows)
    assert all(re.fullmatch(r"\$\{[a-z0-9_]+\}", user) for _, _, user, _, _ in rows)


def test_the_audit_trail_agrees_with_the_record_to_the_minute(case, grids):
    """Every time s22 logs is one the record holds, or lies where the record puts it: the
    chart's "Wpisano" row and signatures, the order sheet's clindamycin entry, the laboratory
    and imaging sheets, the history's approval lines, the death and the discharge card."""
    rows = audit_rows(case.content_of("s22"))
    chart = {
        (o.time.start.replace(tzinfo=None), o.parameter): o.value
        for o in grids["s04"].observations
        if o.parameter in ("Wpisano", "Podpis")
    }
    columns = [r for r in rows if r[3].startswith("Karta obserwacji, kolumna ")]
    assert len(columns) == 3
    for when, _, user, record, event in columns:
        column = stamp(record.removeprefix("Karta obserwacji, kolumna "))
        assert stamp(chart[column, "Wpisano"]) == when, record
        signed = chart[column, "Podpis"]
        assert signed in ("—", f"piel. {user}"), record
        assert (signed == "—") == (event == "zapis wartości, bez podpisu"), record

    # the clindamycin dose of 08.03 16:00: keyed as given at 16:05, its only event
    (dose,) = [r for r in rows if "Z-14" in r[3]]
    clock = f"{dose[0].hour}:{dose[0].minute:02d}"
    assert dose[0] == datetime(2026, 3, 8, 16, 5)
    assert f"{clock} piel. {dose[2]}" in case.content_of("s03")
    assert dose[4].endswith(f"godzina podania {clock}")
    assert "zmieniono" not in case.content_of("s03")  # the printout shows no change either
    assert "Dawki nie podałam." in case.content_of("s19")

    # the duty entry headed 0:20: first saved after the death, approved as s02 prints
    entry = "Historia choroby, wpis 09.03.2026 0:20"
    created, approved = [r for r in rows if r[3].startswith(entry)]
    assert created[4].startswith("utworzenie wpisu") and approved[4] == "zatwierdzenie wpisu"
    heads = {head: when for head, _, when in physician_entries(case.content_of("s02"))}
    assert heads[datetime(2026, 3, 9, 0, 20)] == approved[0]
    death = stamp(re.search(r"Data i godzina zgonu: (\S+ \S+)", case.content_of("s15")).group(1))
    assert death < created[0] < approved[0]
    assert "Wpis z nocy zatwierdziłem w środę rano" in case.content_of("s21")

    # the gas: registered by the laboratory between its sampling and its analysis, never ordered
    sheets = case.content_of("s07").split("SPRAWOZDANIE Z BADANIA")
    (gas,) = [r for r in rows if "gazometria" in r[3]]
    assert "Gazometria krwi żylnej" in sheets[3]
    taken = stamp(re.search(r"Pobrano: (\S+ \S+)", sheets[3]).group(1))
    done = stamp(re.search(r"Wykonano: (\S+ \S+)", sheets[3]).group(1))
    assert taken < gas[0] < done
    assert "gazometri" not in case.content_of("s03").lower()

    # the CK result of 07.03: authorised as s07 says, first opened before the admission part
    # is approved, and that part never names the CK
    authorised, opened = [r for r in rows if r[3].endswith("glukoza, CK)")]
    assert "CK 1840 U/l" in sheets[2]
    authorised_at = re.search(r"Autoryzował: .*, (\S+ \S+)$", sheets[2], re.M).group(1)
    assert stamp(authorised_at) == authorised[0]
    admission = physician_entries(case.content_of("s02"))[0]
    assert authorised[0] < opened[0] < admission[2]
    assert "CK" not in case.content_of("s02")

    # the Doppler report: written when s08 says, first opened by a physician after the death,
    # before the discharge card was approved
    written, first = [r for r in rows if r[3].startswith("Opis badania: USG Doppler")]
    assert written[0] == stamp(re.search(r"Data opisu: (\S+ \S+)", case.content_of("s08")).group(1))
    card = re.search(r"Zatwierdził:.*, (\S+ \S+)$", case.content_of("s16"), re.M).group(1)
    assert death < first[0] < stamp(card)


def test_the_documents_write_dates_as_dd_mm_yyyy_and_never_as_iso(case):
    """Style sheet 1.2: DD.MM.RRRR, hours without a leading zero, no ISO 8601 inside a
    document (ISO belongs in the key and the manifest). The e-mail's "Date:" header is the
    RFC 822 one and is the one exception."""
    for source in case.sources:
        text = case.content_of(source.source_id)
        if source.source_id == "s18":
            text = re.sub(r"(?m)^Date: .*$", "", text)
        assert not re.search(r"\d{4}-\d\d-\d\d", text), source.source_id
        assert not re.search(r"(?<![\d.])0\d:\d\d", text), source.source_id
