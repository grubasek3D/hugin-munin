"""Case 2: how each grid source is framed around its tables. The cells come only from
key/grid-tables.yaml; every frame line is written here (step C2a rendered the four grid
sources itself, so the part-B writers never type a grid). Used by render_grids.py.
"""

from layout import RULE, footer, page_head, table

PATIENT = "Pacjent: ${pacjent_nazwisko} ${pacjent_imie}     PESEL: ${pesel}"
UNIT = "Oddział Chorób Wewnętrznych"
PRINTOUT_DAY = "25.03.2026"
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
    return ["KARTA GORĄCZKOWA", TRANSCRIPTION, PATIENT, f"{UNIT}, s. 4/1",
            f"Okres karty: {g3['okres_karty']}",
            f"Zlecona częstość pomiarów: {g3['zlecona_czestosc_pomiarow']}", "",
            *_grid(g3, g3["columns"], "Data i pora")]


# The anaesthesia record's text lines (style sheet 3.6.1, items 1 and 7). They are part of
# the record, not of the grid, and the key quotes some of them.
S11_HEAD = [
    "KARTA PRZEBIEGU ZNIECZULENIA",
    TRANSCRIPTION,
    PATIENT,
    "Oddział kierujący: Oddział Chorób Wewnętrznych     Blok Operacyjny, sala 1",
    "Data: 09.03.2026     Tryb: pilny",
    "Rozpoznanie: Martwicze zapalenie powięzi podudzia lewego. Wstrząs septyczny.",
    "Planowany zabieg: nacięcie i wycięcie tkanek martwiczych podudzia lewego, fasciotomia",
    "ASA: IV E     Masa ciała: 96 kg     Wzrost: 160 cm",
    "Drogi oddechowe: Mallampati II, bez przewidywanych trudności; dieta ścisła od 0:35",
    "Premedykacja: nie stosowano",
    "Rodzaj znieczulenia: ogólne dotchawicze, szybka indukcja",
    "Monitorowanie: EKG, SpO2, NIBP, EtCO2; kaniula tętnicza w tętnicy promieniowej lewej od 14:00",
    "Anestezjolog: lek. ${anest_2}     Pielęgniarka anestezjologiczna: ${piel_anest_1}",
    "Antybiotyk: w leczeniu meropenem (ostatnia dawka 11:05) i klindamycyna (ostatnia dawka 8:10), na sali nie podawano",
    "",
    "PRZEBIEG",
]
S11_TAIL = [
    "",
    "Płyny: PWE 500 ml (13:40), PWE 500 ml (14:25), PWE 500 ml (15:10); RAZEM 1500 ml",
    "Utrata krwi: ok. 300 ml",
    "Diureza: 40 ml (cewnik Foleya)",
    "Znieczulenie: 13:50 - 15:40",
    "Przekazanie: sala pooperacyjna, 15:45 — pacjentka zaintubowana, wentylowana mechanicznie, "
    "noradrenalina 0,3 mcg/kg/min; oczekuje na stanowisko w OAiIT",
    "Podpis: lek. ${anest_2} [podpis]",
]


def s11(gt: dict, plan: dict) -> list[str]:
    g4 = gt["s11_karta_przebiegu_znieczulenia"]
    body = []
    for k, t in enumerate(g4["tables"]):
        if k:
            body += ["PRZEBIEG (cd.)"]
        body += _grid(g4, t["columns"], "Data i godz.")
    return [*S11_HEAD, *body, *S11_TAIL]


# source id -> frame function; the file name comes from the manifest.
FRAMES = {"s03": s03, "s04": s04, "s05": s05, "s11": s11}
