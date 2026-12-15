"""Case 6: how each grid source is framed around its tables. The cells come only from
key/grid-tables.yaml; every frame line is written here (step C6a renders the three grid
sources itself, so the part-B writer never types a grid). Used by render_grids.py.
"""

from layout import RULE, footer, page_head, table

PATIENT = "Pacjent: ${pacjent_nazwisko} ${pacjent_imie}     PESEL: ${pesel}"
UNIT = "Oddział Chirurgii Ogólnej"
PRINTOUT_DAY = "21.09.2026"
TRANSCRIPTION = "[Transkrypcja karty papierowej]"


def _grid(sec: dict, heads: list[str], label: str) -> list[str]:
    rows_of = {lab: dict(zip(sec["columns"], map(str, vals))) for lab, vals in sec["rows"].items()}
    return table([[label, *heads]] + [[lab] + [rows_of[lab][h] for h in heads] for lab in rows_of])


def s03(gt: dict, plan: dict) -> list[str]:
    g2 = gt["s03_karta_zlecen"]
    hdr = g2["header"]
    rows = [hdr] + [[o["nr"], o["zlecenie"], o["godz_podania"], o["zlecono"], o["odstawiono"]]
                    + [o["days"][d] for d in hdr[5:]] for o in g2["orders"]]
    return [page_head("Strona 1 z 1"), UNIT, "KARTA ZLECEŃ LEKARSKICH", PATIENT, RULE,
            f"Okres karty: {g2['okres_karty']}", "", *table(rows), RULE,
            footer(plan["s03"]["printout_minute"], PRINTOUT_DAY)]


def s04(gt: dict, plan: dict) -> list[str]:
    g1 = gt["s04_karta_obserwacji"]
    cells = {c["head"]: c["cells"] for c in g1["columns"]}
    pages = len(g1["tables"])
    lines = [page_head(f"Strona 1 z {pages}"), UNIT, "KARTA OBSERWACJI", PATIENT, RULE,
             f"Okres karty: {g1['okres_karty']}",
             f"Zlecona częstość pomiarów: {g1['zlecona_czestosc_pomiarow']}", ""]
    for k, t in enumerate(g1["tables"]):
        if k:
            lines += ["", page_head(f"Strona {k + 1} z {pages}")]
        rows = [["Data i godz.", *t["columns"]]]
        rows += [[lab] + [cells[h][lab] for h in t["columns"]] for lab in g1["row_labels"]]
        lines += table(rows)
    return [*lines, RULE, footer(plan["s04"]["printout_minute"], PRINTOUT_DAY)]


# The anaesthesia record's text lines (style sheet 3.6.1, items 1 and 7). They are part of
# the record, not of the grid, and the key quotes some of them. The stamp on the last line
# gives the specialisation (ST-PR-09 pkt 2.3): case 6 plants no documentation defect.
S10_HEAD = [
    "KARTA PRZEBIEGU ZNIECZULENIA",
    TRANSCRIPTION,
    PATIENT,
    "Oddział kierujący: Oddział Anestezjologii i Intensywnej Terapii (OAiIT)     Blok Operacyjny, sala 1",
    "Data: 11.09.2026     Tryb: natychmiastowy",
    "Rozpoznanie: Zespół ciasnoty wewnątrzbrzusznej w przebiegu ciężkiego ostrego zapalenia trzustki.",
    "Planowany zabieg: laparotomia odbarczająca",
    "ASA: V E     Masa ciała: 92 kg     Wzrost: 164 cm",
    "Stan przed znieczuleniem: zaintubowana 11.09.2026 o 3:20 w OAiIT, wentylowana mechanicznie, w sedacji; "
    "noradrenalina 0,45 mcg/kg/min; ciśnienie śródbrzuszne 27 mmHg (9:00); bezmocz od 6:00.",
    "Rodzaj znieczulenia: ogólne dotchawicze (kontynuacja wentylacji z OAiIT); podtrzymanie propofolem i fentanylem",
    "Monitorowanie: EKG, SpO2, ciśnienie tętnicze metodą bezpośrednią, EtCO2, diureza",
    "Anestezjolog: lek. ${anest_2}     Pielęgniarka anestezjologiczna: ${piel_anest_1}",
    "Antybiotyk: cefazolina 2 g i.v. 10:35",
    "",
    "PRZEBIEG",
]
S10_TAIL = [
    "",
    "Płyny: PWE 500 ml (10:30), PWE 500 ml (11:00); RAZEM 1000 ml",
    "Utrata krwi: ok. 100 ml",
    "Diureza: 10 ml",
    "Płyn z jamy otrzewnej: ok. 2800 ml, krwisty (ewakuowany przez operatora)",
    "Znieczulenie: 10:30 - 11:40",
    "Przekazanie: OAiIT, 11:50 — pacjentka zaintubowana, wentylowana mechanicznie (FiO2 0,7, PEEP 12 cmH2O), "
    "noradrenalina 0,5 mcg/kg/min.",
    "Podpis: [pieczątka: lek. ${anest_2}, specjalista anestezjologii i intensywnej terapii, PWZ ${pwz_anest_2}] "
    "[podpis]",
]


def s10(gt: dict, plan: dict) -> list[str]:
    g4 = gt["s10_karta_przebiegu_znieczulenia"]
    body = []
    for k, t in enumerate(g4["tables"]):
        if k:
            body += ["", "PRZEBIEG (cd.)"]
        body += _grid(g4, t["columns"], "Data i godz.")
    return [*S10_HEAD, *body, *S10_TAIL]


# source id -> frame function; the file name comes from the manifest.
FRAMES = {"s03": s03, "s04": s04, "s10": s10}
