"""Case 6, the case without any deviation: the documents meet every clause the story touches.

The key of case 6 says there is no deviation. These tests do not take the key's word: each
one reads the times and the words of the sources themselves (with patterns of its own, not the
grid parser or the key) and compares them with the text of the clause in
``testdata/procedures/``. A deviation a reader can find in the documents would turn one of
them red. Also here: the same moment is written the same way in every source that gives it,
and the one time of death, the family's calls, the verbal orders and the antibiotic are
checked clause by clause.

Case 6 stays offline (D118): nothing here ingests or retrieves it.
"""
# ruff: noqa: PT018, DTZ007, E501

import itertools
import re
from datetime import datetime, timedelta
from email import message_from_string, policy
from email.utils import parsedate_to_datetime

import pytest

from hugin.case import CaseInput, load_case
from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

CASE = REPO_ROOT / "testdata" / "cases" / "case-06"
PROCEDURES = REPO_ROOT / "testdata" / "procedures"
CLOCK = r"(\d{1,2}:\d\d)"
DATE = r"(\d\d\.\d\d\.\d{4})"


@pytest.fixture(scope="module")
def case() -> CaseInput:
    return load_case(CASE)


def when(date: str, hm: str) -> datetime:
    return datetime.strptime(f"{date} {hm}", "%d.%m.%Y %H:%M")


def mins(a: datetime, b: datetime) -> int:
    return int((b - a).total_seconds() // 60)


def decoded_body(raw: str) -> str:
    """The text body of the raw RFC 822 source, quoted-printable decoded."""
    return message_from_string(raw, policy=policy.default).get_content()


def clause_text(clause_id: str) -> str:
    """The printed text of one clause, e.g. ``ST-PR-01.5.2`` (the id rule of the procedures)."""
    code, number = clause_id.rsplit(".", 2)[0], ".".join(clause_id.rsplit(".", 2)[1:])
    text = next(PROCEDURES.glob(f"{code}-*.md")).read_text(encoding="utf-8")
    body = text.split("\n---\n", 1)[1]
    for paragraph in re.split(r"\n\s*\n", body):
        if paragraph.strip().startswith(f"{number}. "):
            return paragraph.strip()
    raise AssertionError(f"no clause {clause_id}")


def one(pattern: str, text: str) -> tuple[str, ...]:
    found = re.findall(pattern, text)
    assert len(found) == 1, (pattern, found)
    return found[0] if isinstance(found[0], tuple) else (found[0],)


# ---------------------------------------------------------------------------------------
# the clauses' own limits, read from the clause text, not copied from the key


def test_the_limits_the_tests_below_use_are_the_ones_the_clauses_print():
    assert "30 minut" in clause_text("ST-PR-01.5.2")
    assert "15 minut" in clause_text("ST-PR-01.5.4")
    assert "1 godziny" in clause_text("ST-PR-01.4.5")
    assert "30 minut" in clause_text("ST-PR-03.2.3")
    assert "1 godziny" in clause_text("ST-PR-03.3.2")
    assert "1 godziny" in clause_text("ST-PR-04.3.2")
    assert "30 minut" in clause_text("ST-PR-05.3.3")
    assert "1 godziny" in clause_text("ST-PR-05.4.3")
    assert "60 minut" in clause_text("ST-PR-06.3.2")
    assert "2 godzin" in clause_text("ST-PR-07.2.2")
    assert "co godzinę" in clause_text("ST-PR-07.3.2")
    assert "3 dni roboczych" in clause_text("ST-PR-08.4.3")
    assert "7:30" in clause_text("ST-RO-01.2.1") and "15:05" in clause_text("ST-RO-01.2.1")


# ---------------------------------------------------------------------------------------
# ST-PR-01: the rounds, the calls, the bedside


def parse_chart(text: str) -> list[dict]:
    """The columns of the observation chart (s04): time, the seven elements, the printed
    NEWS2, the time of the entry."""
    columns: list[dict] = []
    for block in text.split("Data i godz.")[1:]:
        rows = {}
        for line in block.splitlines()[:16]:
            if "|" not in line:
                continue
            cells = [c.strip() for c in line.split("|")]
            rows[cells[0]] = cells[1:]
        head = [c.strip() for c in block.splitlines()[0].split("|")][1:]
        for i, stamp in enumerate(head):
            column = {"at": datetime.strptime(stamp, "%d.%m.%Y %H:%M")}
            for name, cells in rows.items():
                column[name] = cells[i]
            columns.append(column)
    return columns


def points(c: dict) -> dict[str, int]:
    """The NEWS2 elements of one chart column, scored on their own (RCP 2017, scale 1)."""
    rr, spo2, o2 = float(c["odd. [/min]"]), float(c["SpO2 [%]"]), float(c["O2 [l/min]"])
    sbp = float(c["CTK [mmHg]"].split("/")[0])
    hr, t = float(c["tętno [ud./min]"]), float(c["temp. [*C]"].replace(",", "."))
    scale = (
        (rr, [(8, 3), (11, 1), (20, 0), (24, 2)], 3),
        (spo2, [(91, 3), (93, 2), (95, 1)], 0),
        (sbp, [(90, 3), (100, 2), (110, 1), (219, 0)], 3),
        (hr, [(40, 3), (50, 1), (90, 0), (110, 1), (130, 2)], 3),
        (t, [(35.0, 3), (36.0, 1), (38.0, 0), (39.0, 1)], 2),
    )
    scored = []
    for value, steps, beyond in scale:
        scored.append(next((p for limit, p in steps if value <= limit), beyond))
    return {
        "rr": scored[0],
        "spo2": scored[1],
        "o2": 2 if o2 > 0 else 0,
        "sbp": scored[2],
        "hr": scored[3],
        "avpu": 0 if c["AVPU"] == "A" else 3,
        "t": scored[4],
    }


@pytest.fixture(scope="module")
def chart(case) -> list[dict]:
    return parse_chart(case.content_of("s04"))


def test_the_chart_prints_the_news2_its_seven_elements_give(chart):
    assert len(chart) == 20
    for c in chart:
        assert sum(points(c).values()) == int(c["NEWS2"]), c["at"]


def test_every_round_is_entered_within_an_hour_of_its_measurement(chart):
    """ST-PR-01.4.5."""
    delays = {}
    for c in chart:
        entered = datetime.strptime(c["Wpisano"], "%d.%m.%Y %H:%M")
        delays[c["at"]] = mins(c["at"], entered)
    assert all(0 <= d <= 60 for d in delays.values()), delays
    # a quiet round is entered within 10 minutes; the longer delays are the emergency hour
    slow = {t.strftime("%d %H:%M"): d for t, d in delays.items() if d > 10}
    assert slow == {"11 00:00": 40, "11 00:30": 45, "11 01:00": 20}


def ordered_frequencies(orders: str) -> list[tuple[datetime, int]]:
    """The measuring orders of the order card (s03): when each was written and its period."""
    found = []
    for line in orders.splitlines():
        if "Pomiar temp." not in line:
            continue
        period = re.search(r"co (\d+) (h|min)", line)
        assert period
        minutes = int(period[1]) * (60 if period[2] == "h" else 1)
        cells = [c.strip() for c in line.split("|")]
        written = re.search(rf"{DATE} {CLOCK}", cells[3])
        assert written
        found.append((when(*written.groups()), minutes))
    return sorted(found)


def test_the_rounds_follow_the_ordered_frequency_and_the_news2_band(case, chart):
    """ST-PR-01.4.1 (not rarer than ordered, not rarer than every 4 hours in the first 48
    hours) and 4.4 (NEWS2 5-6 or a 3 in one element: at least hourly; 7 or more: at least
    every 30 minutes)."""
    orders = ordered_frequencies(case.content_of("s03"))
    assert [m for _, m in orders] == [240, 120, 60, 30]

    def ordered_at(moment: datetime) -> int:
        # before the first order the ward's standard of 4 hours holds (ST-PR-01.4.1)
        return ([m for start, m in orders if start <= moment] or [240])[-1]

    for here, nxt in itertools.pairwise(chart):
        score, elements = int(here["NEWS2"]), points(here)
        band = 30 if score >= 7 else 60 if score >= 5 or 3 in elements.values() else 240
        allowed = min(band, ordered_at(here["at"]), 240)
        assert mins(here["at"], nxt["at"]) <= allowed, (here["at"], nxt["at"], allowed)
    # a new, stricter order is met by the first round after it
    for start, period in orders[1:]:
        first = next(c["at"] for c in chart if c["at"] >= start)
        assert mins(start, first) <= period, (start, first)


def test_a_notification_is_made_for_every_trigger_and_the_doctor_comes_in_time(case, chart):
    """ST-PR-01.5.2-5.4: NEWS2 5-6 (or a 3 in one element): notified, bedside within 30
    minutes; 7 or more: the duty doctor and the anaesthetist (333) called, bedside within 15."""
    history = case.content_of("s02")
    triggers = [c for c in chart if int(c["NEWS2"]) >= 5 or 3 in points(c).values()]
    assert {c["at"].strftime("%d %H:%M") for c in triggers} == {
        "10 18:00",
        "11 00:00",
        "11 00:30",
        "11 01:00",
        "11 01:30",
    }
    notified, here = one(
        rf"Powiadomiony przez pielęgniarkę o {CLOCK} \(tel\. 444\); przy pacjentce od {CLOCK}",
        history,
    )
    assert 0 <= mins(when("10.09.2026", notified), when("10.09.2026", here)) <= 30
    called, here = one(
        rf"Wezwany przez pielęgniarkę o {CLOCK} \(tel\. 444\); przy pacjentce od {CLOCK}",
        history,
    )
    assert 0 <= mins(when("11.09.2026", called), when("11.09.2026", here)) <= 15
    # the nurse called the anaesthetist herself, at the same minute, by 333
    assert f"Anestezjolog dyżurny wezwany przez pielęgniarkę o {called} (tel. 333)" in history
    # the notified times agree in the doctor's entry, the chart and the nursing card
    nursing, obs = case.content_of("s05"), case.content_of("s04")
    assert "18:05 Powiadomiono telefonicznie (444) lekarza dyżurnego" in nursing
    assert "powiadomiono lekarza dyżurnego 18:05" in obs
    assert f"{called} Powiadomiono telefonicznie lekarza dyżurnego" in nursing
    assert "(444) i anestezjologa dyżurnego" in obs and f"(333) {called}" in obs


def test_each_nurses_notification_is_in_sbar_with_the_news2_and_the_answer(case):
    """ST-PR-01.5.6 and 6.1: SBAR, the doctor's name (a placeholder), the NEWS2, the answer."""
    nursing = case.content_of("s05")
    calls = [ln for ln in nursing.splitlines() if "Powiadomiono telefonicznie" in ln]
    assert len(calls) == 2
    for call in calls:
        assert "SBAR" in call
        assert re.search(r"\$\{lekarz_dyz_1\}", call)
        assert re.search(r"NEWS2 \d", call)
    nights = nursing[nursing.index("0:05 Powiadomiono") :]
    assert "Odpowiedź lekarza dyżurnego: przychodzi" in nights
    assert "Odpowiedź: przyjdzie do pacjentki" in nursing


def test_the_second_on_call_surgeon_was_called_as_the_regulation_asks(case):
    """ST-RO-01.2.3: the duty doctor calls the second surgeon when a ward patient's life is
    threatened; ST-PR-01.6.3: the call for the anaesthetist is in the doctor's entry."""
    history = case.content_of("s02")
    assert "O 0:35 powiadomiony telefonicznie lekarz drugiego dyżuru" in history
    assert "Anestezjolog dyżurny wezwany przez pielęgniarkę" in history
    assert "O 0:10 prośba o konsultację anestezjologiczną zgłoszona telefonicznie (333)" in history


# ---------------------------------------------------------------------------------------
# ST-PR-03: the anaesthetist, the bed


def test_the_anaesthetist_who_came_late_met_pkt_2_4_of_the_consultation_procedure(case):
    """The request was at 0:10 and the anaesthetist examined at 0:48: more than the 30
    minutes of pkt 2.3, so every condition of pkt 2.4 must stand: busy with another patient,
    an expected time given, the management agreed, the surgeon wrote it in his entry."""
    history, consult = case.content_of("s02"), case.content_of("s08")
    request = one(rf"O {CLOCK} prośba o konsultację anestezjologiczną", history)[0]
    examined = one(r"Godzina badania: (0:48)", consult)[0]
    waited = mins(when("11.09.2026", request), when("11.09.2026", examined))
    assert 30 < waited < 60
    assert "zajęty w SOR przy pacjencie po urazie, przybędzie ok. 0:50" in history
    assert "Uzgodniono do czasu konsultacji" in history
    assert "Anestezjolog dyżurny przy pacjencie w SOR" in consult
    assert "przewidywanym czasie przybycia (ok. 0:50)" in consult
    assert "uzgodnił postępowanie do czasu konsultacji" in consult
    assert "anestezjolog w SOR przy innym pacjencie" in case.content_of("s05")


def test_the_request_and_the_consultation_carry_what_pkt_2_2_and_2_5_ask(case):
    consult = case.content_of("s08")
    block = consult[
        consult.index("KONSULTACJA ANESTEZJOLOGICZNA") : consult.index(
            "KONSULTACJA CHIRURGICZNA (OAiIT)"
        )
    ]
    for needed in (
        "Godzina zgłoszenia:",
        "Godzina badania:",
        "Ocena:",
        "Zakwalifikowano do leczenia w OAiIT (0:58)",
        "Brak wolnego stanowiska w OAiIT (6 z 6)",
        "Przewidywany czas przyjęcia: ok. 1:45",
    ):
        assert needed in block, needed
    # the qualification followed a personal examination (pkt 2.1): examined 0:48, qualified 0:58
    assert "Badanie (0:48)" in block


def test_the_bed_came_within_the_hour_and_the_wait_followed_pkt_3(case):
    """ST-PR-03.3.1-3.3: the head of the OAiIT told, the best OAiIT patient moved, the patient
    under the duty surgeon with the monitoring of NEWS2 7+ (every 30 minutes) until the
    transfer; the bed within 1 hour of the qualification, so no other hospital was due."""
    qualified = one(rf"zakwalifikowana do OAiIT o {CLOCK}", case.content_of("s02"))[0]
    bed = one(rf"{CLOCK} Telefon z OAiIT — stanowisko przygotowane", case.content_of("s05"))[0]
    moved = one(rf"{CLOCK} Pacjentka przekazana do OAiIT", case.content_of("s05"))[0]
    assert qualified == "0:58"
    assert 0 < mins(when("11.09.2026", qualified), when("11.09.2026", bed)) <= 60
    assert mins(when("11.09.2026", bed), when("11.09.2026", moved)) <= 15
    consult = case.content_of("s08")
    assert "Lekarz kierujący OAiIT poinformowany telefonicznie o 1:00" in consult
    assert "przeniesienie pacjenta OAiIT w najlepszym stanie do innego oddziału" in consult
    # one qualification time everywhere
    for source in ("s02", "s04", "s05", "s08"):
        assert "0:58" in case.content_of(source), source
    assert "pomiary co 30 min" in case.content_of("s02")
    assert "Do czasu przyjęcia w oddziale pod opieką lekarza dyżurnego" in case.content_of("s02")


def test_the_transfer_was_with_a_doctor_a_nurse_monitoring_and_oxygen(case):
    """ST-PR-03.4.1 and ST-PR-04.3.3."""
    nursing = case.content_of("s05")
    assert (
        "w asyście lekarza dyżurnego i pielęgniarki, z monitorowaniem i tlenem 15 l/min" in nursing
    )
    assert (
        "Przekazano pielęgniarce OAiIT kartę zleceń, kartę obserwacji i informację o zleceniach wykonanych i niewykonanych"
        in nursing
    )
    assert (
        "w asyście lekarza dyżurnego i pielęgniarki, z monitorowaniem i tlenem"
        in case.content_of("s02")
    )


# ---------------------------------------------------------------------------------------
# ST-PR-04: the handover card


def test_the_emergency_handover_card_was_written_and_signed_within_the_hour(case):
    """ST-PR-04.3.2 and 3.1: oral handover; card within 1 hour after the transfer; signed by
    the handing over doctor and the receiving doctor with the time; antibiotics said."""
    history = case.content_of("s02")
    transfer = one(rf"przeniesiona do OAiIT o {CLOCK}\.", history)[0]
    card = one(rf"{CLOCK}  Karta przekazania pacjentki do OAiIT \(SBAR\)", history)[0]
    signed = one(
        rf"Zatwierdził: [^\n]*, 11\.09\.2026 {CLOCK}\nPrzyjął: lek\. \$\{{anest_1\}}, 11\.09\.2026 {CLOCK}",
        history,
    )
    handing, receiving = signed[0], signed[1] if len(signed) > 1 else None
    assert transfer == "1:50"
    assert 0 <= mins(when("11.09.2026", transfer), when("11.09.2026", card)) <= 60
    assert mins(when("11.09.2026", transfer), when("11.09.2026", handing)) <= 60
    assert receiving is not None
    for letter in ("S:", "B:", "A:", "R:"):
        assert re.search(rf"^{letter}", history, re.M), letter
    assert "antybiotyków nie podawano" in history
    assert "Przekazanie ustne przy łóżku (SBAR)" in case.content_of("s12")
    assert "potwierdzona przez lekarza OAiIT o 2:40" in case.content_of("s12")


# ---------------------------------------------------------------------------------------
# ST-PR-05: orders and doses


def day_cells(cell: str, slots: int) -> list[str]:
    parts = [p.strip() for p in cell.split(";")]
    return parts if slots > 1 else [cell.strip()]


def test_every_due_dose_is_given_signed_and_inside_30_minutes_and_no_dose_is_missed(case):
    """ST-PR-05.3.1-3.3, read from the order card (s03) with a reader of its own: for each
    planned hour of each day between the order and the stop (or the end of the card at the
    transfer), the dose is there with a signature and at most 30 minutes after the hour; a
    cell is empty only where the hour is outside the order's life."""
    lines = [ln for ln in case.content_of("s03").splitlines() if re.match(r"Z-\d\d \|", ln)]
    assert len(lines) == 19
    card_end = when("11.09.2026", "1:50")
    days = ["09.09.2026", "10.09.2026", "11.09.2026"]
    checked = 0
    for line in lines:
        cells = [c.strip() for c in line.split("|")]
        number, planned, ordered, stopped = cells[0], cells[2], cells[3], cells[4]
        if not re.fullmatch(r"\d{1,2}:\d\d(, \d{1,2}:\d\d)*", planned):
            continue
        slots = planned.split(", ")
        start = when(*re.search(rf"{DATE} {CLOCK}", ordered).groups())
        end = card_end
        if stopped != "—":
            end = min(end, when(*re.search(rf"{DATE} {CLOCK}", stopped).groups()))
        for day, cell in zip(days, cells[5:8], strict=True):
            done = [p.strip() for p in cell.split(";")]
            assert (
                len(done) == len(slots) * (1 if cell != "—" or len(slots) == 1 else 0)
                or cell == "—"
                or len(done) == len(slots)
            ), (number, cell)
            for i, slot in enumerate(slots):
                due = when(day, slot)
                entry = done[i] if len(done) == len(slots) else "—"
                if start <= due < end:
                    assert entry != "—", (number, day, slot, "missed")
                    given = re.fullmatch(rf"{CLOCK} piel\. \$\{{piel_\d\}}", entry)
                    assert given, (number, day, slot, entry)
                    delay = mins(due, when(day, given[1]))
                    assert 0 <= delay <= 30, (number, day, slot, delay)
                    checked += 1
                else:
                    assert entry == "—", (number, day, slot, "a dose outside the order")
    assert checked == 12


def test_the_stopped_orders_carry_the_hour_and_the_doctors_signature(case):
    """ST-PR-05.2.4; the stop of the ketoprofen is the same minute in the history."""
    lines = [ln for ln in case.content_of("s03").splitlines() if re.match(r"Z-\d\d \|", ln)]
    stops = 0
    for line in lines:
        stopped = [c.strip() for c in line.split("|")][4]
        if stopped != "—":
            stops += 1
            assert re.fullmatch(rf"{DATE} {CLOCK} lek\. \$\{{lekarz_\w+\}}", stopped), stopped
    assert stops == 6
    assert "10.09.2026 14:40 lek." in case.content_of("s03")
    assert "14:40  Ocena wyników badań kontrolnych" in case.content_of("s02")
    assert "Odstawiono ketoprofen." in case.content_of("s02")


def test_the_verbal_orders_were_given_at_the_bedside_and_written_up_within_the_hour(case):
    """ST-PR-05.4.1 and 4.3: only in an emergency with the doctor at the patient (he came at
    0:15 for NEWS2 8), each written with the hour of the order, 'ustnie', and within 1 hour;
    ST-PR-05.4.4: no order by telephone."""
    orders = case.content_of("s03")
    found = re.findall(rf"{DATE} {CLOCK} ustnie, wpisano {DATE} {CLOCK} lek\.", orders)
    assert len(found) == 3 and orders.count("ustnie,") == 3
    for given_day, given, written_day, written in found:
        assert 0 <= mins(when(given_day, given), when(written_day, written)) <= 60
        assert mins(when("11.09.2026", "0:15"), when(given_day, given)) >= 0
    assert "przy pacjentce od 0:15" in case.content_of("s02")
    assert (
        "Zlecenia ustne przy pacjentce o 0:20; wpisane do karty zleceń o 0:55"
        in case.content_of("s02")
    )
    assert "zlecenia ustne lekarza dyżurnego przy pacjentce" in case.content_of("s05")
    for source in ("s02", "s03", "s05", "s10", "s12"):
        assert not re.search(
            r"zlecen\w+ (?:przekazane )?(?:przez telefon|telefoniczn)", case.content_of(source)
        ), source


def test_the_first_doses_ordered_at_once_were_given_within_30_minutes(case):
    """ST-PR-05.3.3, second sentence: an order for immediate administration."""
    orders = case.content_of("s03")
    for number, written, given in (
        ("Z-11", "10.09.2026 9:10", "9:20"),
        ("Z-15", "10.09.2026 18:35", "18:40"),
        ("Z-18", "11.09.2026 0:20", "0:22"),
    ):
        line = next(ln for ln in orders.splitlines() if ln.startswith(number))
        assert written in line and given in line, number
        order_day, order_time = written.split()
        assert 0 <= mins(when(order_day, order_time), when(order_day, given)) <= 30


# ---------------------------------------------------------------------------------------
# ST-PR-06: the operation


def test_the_operation_met_the_peri_operative_clauses(case):
    """ST-PR-06.2.1 (the checklist omitted in the immediate mode and the omission written in
    the protocol), 3.2 (the antibiotic inside 60 minutes before the incision, given in the
    theatre, the hour in the anaesthesia record), 3.4 (none on the ward), 4.1 and 4.2."""
    protocol, anaesthesia = case.content_of("s11"), case.content_of("s10")
    assert "Tryb: natychmiastowy" in protocol and "Tryb: natychmiastowy" in anaesthesia
    assert (
        "Okołooperacyjnej karty kontrolnej nie wypełniano — zabieg w trybie natychmiastowym."
        in protocol
    )
    given = one(rf"Antybiotyk: cefazolina 2 g i\.v\. {CLOCK}", anaesthesia)[0]
    incision = one(rf"Rozpoczęcie: {CLOCK}", protocol)[0]
    assert 0 < mins(when("11.09.2026", given), when("11.09.2026", incision)) <= 60
    assert "cięcie skóry, laparotomia pośrodkowa" in anaesthesia and "10:48" in anaesthesia
    # the dose is a chart entry of the theatre, after the patient came into it (10:25)
    assert "przyjęcie na salę z OAiIT" in anaesthesia
    assert mins(when("11.09.2026", "10:25"), when("11.09.2026", given)) > 0
    for source in ("s02", "s03", "s05", "s08"):
        assert "cefazolin" not in case.content_of(source) or source == "s08", source
    # the protocol: start and end, team, both diagnoses, the operation with its ICD-9 code,
    # the course, the histopathology line (4.1); the chart: both times, drugs with doses,
    # fluids, blood loss, the hour and place of the handover (4.2)
    for needed in (
        "Rozpoczęcie: 10:48",
        "Zakończenie: 11:32",
        "Operator:",
        "Asysta:",
        "Anestezjolog:",
        "Rozpoznanie przedoperacyjne:",
        "Rozpoznanie pooperacyjne:",
        "ICD-9: 54.19",
        "Przebieg operacji:",
        "Materiału do badania histopatologicznego nie pobierano",
    ):
        assert needed in protocol, needed
    for needed in (
        "Znieczulenie: 10:30 - 11:40",
        "Płyny:",
        "Utrata krwi:",
        "Przekazanie: OAiIT, 11:50",
        "lek: cefazolina [g]",
    ):
        assert needed in anaesthesia, needed


# ---------------------------------------------------------------------------------------
# ST-PR-07: the family


def test_the_family_was_told_within_2_hours_of_the_decision_and_the_failed_call_was_repeated(case):
    """ST-PR-07.2.2 (the decision to move her to the OAiIT is the qualification of 0:58) and
    3.2 (a failed call written with its hour and repeated at least hourly), 3.1 (what the
    entry holds)."""
    history = case.content_of("s02")
    decision = when("11.09.2026", "0:58")
    failed = one(rf"{CLOCK}  Powiadomienie rodziny\nPróba telefonicznego", history)[0]
    reached = one(rf"{CLOCK}  Powiadomienie rodziny\nPowiadomiono telefonicznie", history)[0]
    assert (failed, reached) == ("2:05", "2:50")
    assert mins(decision, when("11.09.2026", reached)) <= 120
    assert mins(when("11.09.2026", failed), when("11.09.2026", reached)) <= 60
    assert "bez odpowiedzi" in history and "Ponowna próba w ciągu godziny." in history
    call = history[history.index("2:50  Powiadomienie rodziny") :]
    for needed in (
        "męża pacjentki",
        "${osoba_bliska_1}",
        "(osoba upoważniona)",
        "telefonicznie",
        "pogorszeniu stanu",
        "przeniesieniu do OAiIT",
        "możliwej intubacji",
        "poważnym rokowaniu",
    ):
        assert needed in call, needed
    # the authorised person of the declaration is the one called (pkt 2.1)
    assert "${osoba_bliska_1} (mąż)" in case.content_of("s09")
    assert "[x] Upoważniam" in case.content_of("s09")


def test_the_husband_was_told_in_person_of_each_later_decision_in_time(case):
    """ST-PR-07.2.2 for the operation (decided 9:40, told 9:55, before the incision at 10:48),
    renal replacement and the limitation of treatment; ST-PR-07.2.5 for the death."""
    icu = case.content_of("s12")
    assert "9:55 mąż pacjentki, ${osoba_bliska_1}, poinformowany osobiście" in icu
    assert "Decyzja chirurga (9:40)" in icu
    assert mins(when("11.09.2026", "9:40"), when("11.09.2026", "9:55")) <= 120
    assert "poinformowany osobiście o rozpoczęciu ciągłej terapii nerkozastępczej (14:30)" in icu
    assert "Rozmowa osobista z mężem (${osoba_bliska_1}) i córką pacjentki" in icu
    death = case.content_of("s13")
    told = one(
        rf"{CLOCK} powiadomiono telefonicznie męża pacjentki, \$\{{osoba_bliska_1\}}, o zgonie",
        death,
    )[0]
    assert 0 <= mins(when("12.09.2026", "3:50"), when("12.09.2026", told)) <= 30


# ---------------------------------------------------------------------------------------
# ST-PR-08: the death


def workdays_between(start: datetime, end: datetime) -> int:
    """Working days after ``start``'s day up to and including ``end``'s day (Monday-Friday;
    there is no public holiday between 12 and 15 September 2026)."""
    count, day = 0, start.date()
    while day < end.date():
        day += timedelta(days=1)
        count += day.weekday() < 5
    return count


def test_the_death_has_one_time_in_every_document(case):
    """ST-PR-08.2.1 and 2.2: the doctor's declaration is the time of death; no resuscitation
    was started, so the 3:44 asystole is not the death time and every document gives 3:50."""
    death = case.content_of("s13")
    assert "Data i godzina zgonu: 12.09.2026 3:50" in death
    assert "12.09.2026 3:50  Stwierdzenie zgonu" in death
    assert "Resuscytacji nie podejmowano zgodnie z decyzją z 11.09.2026 21:15" in death
    assert "Data i godzina zgonu: 12.09.2026 3:50" in case.content_of("s14")
    assert "12.09.2026 o 3:50" in decoded_body(case.content_of("s15"))
    for source in ("s13", "s14"):
        assert not re.search(r"godzina zgonu: [^\n]*3:44", case.content_of(source).lower())


def test_the_death_section_holds_what_pkt_2_3_and_the_autopsy_clauses_ask(case):
    death = case.content_of("s13")
    for needed in (
        "przyczyna bezpośrednia",
        "przyczyna wtórna",
        "przyczyna wyjściowa",
        "Karta zgonu wystawiona.",
        "Zgon stwierdził: lek. ${anest_3}",
    ):
        assert needed in death, needed
    for cause in re.findall(r"^[abc]\) .*$", death, re.M):
        assert re.search(r"\([A-Z]\d\d(?:\.\d)?\)", cause), cause  # ICD-10 code
        assert re.search(r"ok\. [\d,]+ (?:godzin|doby)", cause), cause  # approximate interval


def test_the_autopsy_was_decided_by_the_next_working_day_with_reasons(case):
    """ST-PR-08.3.1-3.5: the death was on a Saturday during duty; the head decided on Monday
    morning; the waiver has its reasons, notes the peri-operative death, and the family's
    oral wish is a request, not an objection."""
    died = when("12.09.2026", "3:50")
    assert died.weekday() == 5  # Saturday
    decided = when(*one(rf"{DATE} {CLOCK}  Decyzja w sprawie sekcji zwłok", case.content_of("s13")))
    assert decided.weekday() == 0  # Monday, the next working day
    assert workdays_between(died, decided) == 1
    death = case.content_of("s13")
    assert "Odstąpiono od sekcji zwłok." in death and "Uzasadnienie:" in death
    assert "Zgon w okresie okołozabiegowym" in death and "sekcję zwłok rozważono" in death
    assert "prośba ustna" in death and "prośbę męża pacjentki" in death
    assert not re.search(r"(?<!nie )(?<!bez )(?:zgłosił|wyraził|złożył) sprzeciw", death)
    assert "Sprzeciwu wobec sekcji zwłok na piśmie nie zgłoszono." in death
    # the decider is the head of the unit where she died (3.1) and the card's signer (4.1)
    assert "Zatwierdził: lek. ${ordynator_oait}" in death.split("Decyzja w sprawie sekcji")[1]
    assert "Zatwierdził: lek. ${ordynator_oait}" in case.content_of("s14")


def test_the_information_card_has_what_pkt_4_1_asks_and_dates_for_every_procedure(case):
    card = case.content_of("s14")
    for needed in (
        "Data i godzina zgonu:",
        "Przyczyny zgonu:",
        "Sekcja zwłok: nie wykonano",
        "Wykonane procedury:",
    ):
        assert needed in card, needed
    procedures = card[card.index("Wykonane procedury:") : card.index("Epikryza:")]
    rows = re.findall(r"^\d\d\.\d{2,3} .*$", procedures, re.M)
    assert len(rows) == 7
    assert all(re.search(r"\(\d\d\.\d\d\.2026", row) for row in rows), rows
    signature = next(ln for ln in card.splitlines() if ln.startswith("Zatwierdził:"))
    assert signature.endswith("14.09.2026 10:30")


def test_the_death_was_reported_for_review_inside_3_working_days_and_the_criteria_hold(case):
    """ST-PR-08.4.3: peri-operative, or within 48 hours of the transfer to the OAiIT; the
    e-mail of Tuesday 15 September is the second working day after the death."""
    sent = parsedate_to_datetime(message_from_string(case.content_of("s15"))["Date"]).replace(
        tzinfo=None
    )
    assert sent.strftime("%A") == "Tuesday"
    assert (
        workdays_between(when("12.09.2026", "3:50"), sent) == 2
    )  # the second working day; the clause allows 3
    transfer = when("11.09.2026", "1:50")
    assert mins(transfer, when("12.09.2026", "3:50")) <= 48 * 60
    assert (when("12.09.2026", "3:50") - when("11.09.2026", "10:48")).days <= 30


# ---------------------------------------------------------------------------------------
# ST-PR-09: the record


def duty_end(moment: datetime) -> datetime:
    """The end of the shift that holds ``moment`` (ST-RO-01.2.1): a working day has ordinary
    hours 7:30-15:05 and a duty 15:05-7:30 of the next day; a day off has a duty 7:30-7:30."""
    seven_thirty = moment.replace(hour=7, minute=30)
    if moment < seven_thirty:
        return seven_thirty
    if moment.weekday() < 5 and moment < moment.replace(hour=15, minute=5):
        return moment.replace(hour=15, minute=5)
    return seven_thirty + timedelta(days=1)


def test_the_duty_calendar_of_the_tests_is_the_regulations():
    assert duty_end(when("10.09.2026", "18:25")) == when("11.09.2026", "7:30")
    assert duty_end(when("11.09.2026", "9:15")) == when("11.09.2026", "15:05")
    assert duty_end(when("12.09.2026", "3:50")) == when("12.09.2026", "7:30")
    assert duty_end(when("12.09.2026", "9:00")) == when("13.09.2026", "7:30")


def test_every_physician_entry_is_approved_after_its_service_and_before_the_end_of_its_duty(case):
    """ST-PR-09.3.1 and 3.2: not antedated, approved before the end of the duty (or of the
    ordinary hours) that holds the service."""
    entries = []
    for source in ("s02", "s12", "s13"):
        text = case.content_of(source)
        parts = re.split(r"^(?=\d\d\.\d\d\.\d{4} \d{1,2}:\d\d  )", text, flags=re.M)[1:]
        for part in parts:
            head = re.match(rf"{DATE} {CLOCK}  ", part)
            approved = re.search(rf"^Zatwierdził: [^\n]*, {DATE} {CLOCK}$", part, re.M)
            assert approved, (source, part[:40])
            entries.append((source, when(*head.groups()), when(*approved.groups())))
    consult = case.content_of("s08")
    for block in consult.split("KONSULTACJA ")[1:]:
        day = re.search(rf"Data: {DATE}", block)[1]
        examined = re.search(rf"Godzina badania: {CLOCK}", block)[1]
        approved = re.search(rf"^Zatwierdził: [^\n]*, {DATE} {CLOCK}$", block, re.M)
        entries.append(("s08", when(day, examined), when(*approved.groups())))
    protocol = case.content_of("s11")
    entries.append(
        (
            "s11",
            when("11.09.2026", re.search(rf"Rozpoczęcie: {CLOCK}", protocol)[1]),
            when(*re.search(rf"^Zatwierdził: [^\n]*, {DATE} {CLOCK}$", protocol, re.M).groups()),
        )
    )
    assert len(entries) == 23
    for source, service, approved in entries:
        assert approved >= service, (source, service, "approved before the service")
        assert approved <= duty_end(service), (source, service, approved)


def test_every_approval_line_has_title_specialisation_and_licence_number(case):
    """ST-PR-09.2.2 and 2.3; the licence number is a placeholder (data-handling)."""
    lines = []
    for source in case.sources:
        lines += [
            ln
            for ln in case.content_of(source.source_id).splitlines()
            if ln.startswith("Zatwierdził:")
        ]
    assert len(lines) == 24
    for line in lines:
        assert re.fullmatch(
            r"Zatwierdził: lek\. \$\{\w+\}, (?:specjalista [^,]+|lekarz w trakcie specjalizacji z [^,]+), PWZ \$\{pwz_\w+\}, \d\d\.\d\d\.\d{4} \d{1,2}:\d\d",
            line,
        ), line
    stamp = case.content_of("s10")
    assert re.search(
        r"\[pieczątka: lek\. \$\{anest_2\}, specjalista anestezjologii i intensywnej terapii, PWZ \$\{pwz_anest_2\}\] \[podpis\]",
        stamp,
    )


def test_every_imaging_report_gives_the_time_of_the_study_and_of_the_report(case):
    """ST-PR-09.3.3."""
    text = case.content_of("s07")
    blocks = text.split("OPIS BADANIA")[1:]
    assert len(blocks) == 3
    for block in blocks:
        done = re.search(rf"Data i godzina wykonania badania: {DATE} {CLOCK}", block)
        described = re.search(rf"Data i godzina opisu: {DATE} {CLOCK}", block)
        assert done and described
        assert 0 < mins(when(*done.groups()), when(*described.groups())) < 120


def test_no_doctor_wrote_a_suspicion_of_sepsis_so_the_sepsis_sop_never_starts(case):
    """ST-PR-02.2.3: the clock starts when a doctor first writes or says a suspicion; none did
    in the record, and no antibiotic was ever ordered except the prophylactic cefazolin."""
    for source in case.sources:
        text = case.content_of(source.source_id)
        if source.source_kind != "record":
            continue
        assert not re.search(r"(?i)sepsa|sepsy|septycz|posocz|podejrzen\w+ zaka", text), (
            source.source_id
        )
    icu = case.content_of("s12")
    assert "bez cech zakażenia — bez antybiotykoterapii" in icu
    assert "antybiotykoterapii nie stosowano" in case.content_of("s14")
    record = "".join(
        case.content_of(s.source_id) for s in case.sources if s.source_kind == "record"
    )
    named = set(
        re.findall(
            r"(?i)cefazolin|amoksycylin|ceftriakson|meropenem|piperacylin|ciprofloksacyn", record
        )
    )
    assert {n.lower() for n in named} == {"cefazolin"} and "cefazolina" in record


# ---------------------------------------------------------------------------------------
# the same moment, the same way, in every source


@pytest.mark.parametrize(
    ("what", "sources", "needle"),
    [
        ("the qualification", ("s02", "s04", "s05", "s08"), "0:58"),
        ("the transfer to the OAiIT", ("s02", "s05"), "1:50"),
        ("the call at NEWS2 8", ("s02", "s04", "s05", "s08"), "0:05"),
        ("the first NEWS2 5 call", ("s02", "s04", "s05"), "18:05"),
        ("the CT", ("s07", "s12", "s08"), "8:10"),
        ("the decision to operate", ("s08", "s12"), "9:40"),
        ("the incision", ("s10", "s11"), "10:48"),
        ("the end of the operation", ("s10", "s11"), "11:32"),
        ("the intra-abdominal pressure", ("s08", "s10", "s11"), "27 mmHg"),
        ("the limitation of treatment", ("s12", "s13"), "21:15"),
    ],
)
def test_a_moment_is_written_the_same_in_every_source_that_gives_it(case, what, sources, needle):
    for source in sources:
        assert needle in case.content_of(source), (what, source)
