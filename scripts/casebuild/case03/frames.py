"""Case 3: how each grid source is framed around its tables. The cells come only from
key/grid-tables.yaml; every frame line is written here (step C3a rendered the four grid
sources itself, so the part-B writers never type a grid). Used by render_grids.py.
"""

from layout import RULE, footer, page_head, table

PATIENT = "Pacjent: ${pacjent_nazwisko} ${pacjent_imie}     PESEL: ${pesel}"
UNIT = "Oddział Chirurgii Ogólnej"
PRINTOUT_DAY = "26.05.2026"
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


def s05(gt: dict, plan: dict) -> list[str]:
    g3 = gt["s05_karta_goraczkowa"]
    return ["KARTA GORĄCZKOWA", TRANSCRIPTION, PATIENT, f"{UNIT}, s. 6/1",
            f"Okres karty: {g3['okres_karty']}",
            f"Zlecona częstość pomiarów: {g3['zlecona_czestosc_pomiarow']}", "",
            *_grid(g3, g3["columns"], "Data i pora")]


# The anaesthesia record's text lines (style sheet 3.6.1, items 1 and 7). They are part of
# the record, not of the grid, and the key quotes some of them. The stamp on the last line
# gives no specialisation: that is the planted defect dft.02 (def.brak_specjalizacji).
S11_HEAD = [
    "KARTA PRZEBIEGU ZNIECZULENIA",
    TRANSCRIPTION,
    PATIENT,
    "Oddział kierujący: Oddział Chirurgii Ogólnej     Blok Operacyjny, sala 2",
    "Data: 11.05.2026     Tryb: pilny",
    "Rozpoznanie: Uwięźnięta przepuklina pępkowa z niedrożnością jelita cienkiego.",
    "Planowany zabieg: operacja przepukliny pępkowej, ewentualnie resekcja jelita cienkiego",
    "ASA: III E     Masa ciała: 128 kg     Wzrost: 176 cm     BMI: 41,3",
    "Drogi oddechowe: Mallampati III, obwód szyi 47 cm, obturacyjny bezdech senny (CPAP w domu); "
    "przewidywana trudna intubacja",
    "Premedykacja: nie stosowano",
    "Rodzaj znieczulenia: ogólne dotchawicze, szybka indukcja (RSI); podtrzymanie sewofluranem",
    "Monitorowanie: EKG, SpO2, NIBP, EtCO2",
    "Anestezjolog: lek. ${anest_1}     Pielęgniarka anestezjologiczna: ${piel_anest_1}",
    "Antybiotyk: cefazolina 3 g i.v. 14:05",
    "",
    "PRZEBIEG",
]
S11_TAIL = [
    "",
    "Płyny: PWE 500 ml (14:00), PWE 500 ml (15:15); RAZEM 1000 ml",
    "Utrata krwi: ok. 50 ml",
    "Diureza: 200 ml (cewnik Foleya)",
    "Znieczulenie: 14:15 - 16:35",
    "Trudna intubacja: laryngoskopia bezpośrednia, Cormack-Lehane III, intubacja nieudana; "
    "spadek SpO2 do 86% (14:20); intubacja videolaryngoskopem za drugą próbą (14:25).",
    "Sala pooperacyjna 16:40 - 17:50, piel. ${piel_pooper_1}: tlen 3 l/min przez maskę; "
    "17:00 morfina 5 mg i.v. (ból 7/10); SpO2 93-95%; Aldrete 9 pkt (17:45).",
    "Przekazanie: Oddział Chirurgii Ogólnej, 17:50 — pacjent przytomny, wydolny oddechowo "
    "przy tlenie 3 l/min, SpO2 94%.",
    "Zalecenia: ciągłe monitorowanie SpO2 przez noc; CPAP w nocy (aparat własny pacjenta); "
    "opioidy w najmniejszych skutecznych dawkach; pozycja półsiedząca.",
    "Podpis: [pieczątka: lek. ${anest_1}, PWZ ${pwz_anest_1}] [podpis]",
]


def s11(gt: dict, plan: dict) -> list[str]:
    g4 = gt["s11_karta_przebiegu_znieczulenia"]
    body = []
    for k, t in enumerate(g4["tables"]):
        if k:
            body += ["", "PRZEBIEG (cd.)"]
        body += _grid(g4, t["columns"], "Data i godz.")
    return [*S11_HEAD, *body, *S11_TAIL]


# source id -> frame function; the file name comes from the manifest.
FRAMES = {"s03": s03, "s04": s04, "s05": s05, "s11": s11}
