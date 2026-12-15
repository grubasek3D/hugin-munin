"""Case 2: the four grid sources cell by cell, and what grid-parser-v1 must report for each.

The data set of key/grid-tables.yaml. ``build()`` returns the document; write it with
``scripts/casebuild/run build_grid_tables case-02`` and render the sources from it with
``scripts/casebuild/run render_grids case-02``. To change a value, edit it here and run both,
then the hashes and citations (see ../README.md).

Written on 2026-11-14 (step C2a) on the pattern of ../case01/grid_data.py. The computations
are the shared ones of ../gridcalc.py; what is new for case 2 is computed here: the
unsigned entries of the order sheet, and the illegible cell of the temperature chart.
"""

from gridcalc import D, dt, due_rounds, fmt, longest_intervals, news2, num

# The comment block written at the top of key/grid-tables.yaml.
HEADER = """\
# Case 2: the four grid sources, cell by cell, with the parse each must give.
#
# Part of the answer key (the loader never reads key/, V14). The grid sources are rendered
# from this file by a script (render_grids), not typed by a writer: every cell is the
# record, in the grammar grid_wide_v1 of the style sheet (section 3.2, conventions G1-G4).
# Every "—" is U+2014. Every ${name} is a canary placeholder and stays as written.
#
# For the grid parser (package 1.3a, the parse check of 1.1): "expected_parse" lists what
# the parser must find in each file and nothing else — no grammar error and only these
# notices. "news2_check" shows how each NEWS2 cell of the observation chart was computed
# (RCP 2017, scale 1); the nurse typed every one from a complete round. A parameter measured
# in fewer than two columns has no longest interval, as grid-parser-v1 documents.
#
# GENERATED: do not edit by hand. The data set is scripts/casebuild/case02/grid_data.py;
# rewrite this file with "scripts/casebuild/run build_grid_tables case-02" and render the
# grid sources from it with "scripts/casebuild/run render_grids case-02" (README there).
# Written on 2026-11-14 in step C2a.
"""

P = lambda n: f"piel. ${{{n}}}"  # noqa: E731
L = lambda n: f"lek. ${{{n}}}"  # noqa: E731

# ---------------------------------------------------------------- G1, ward (s04)
G1_ROWS = ["temp. [*C]", "tętno [ud./min]", "CTK [mmHg]", "odd. [/min]", "SpO2 [%]",
           "O2 [l/min]", "AVPU", "ból", "NEWS2", "diureza [ml]", "masa ciała [kg]",
           "uwagi", "Wpisano", "Podpis"]
# head, temp, hr, ctk, odd, spo2, o2, avpu, bol, diur, masa, uwagi, wpisano, podpis
G1 = [
 ("06.03.2026 23:40", "38,3", "108", "112/66", "20", "95", "0", "A", "8", D, "96", "przyjęta z SOR, podudzie lewe zaczerwienione, obrzęknięte, bolesne", "07.03.2026 6:45", P("piel_1")),
 ("07.03.2026 2:00",  "38,6", "104", "110/64", "20", "95", "0", "A", "8", D, D, "nie śpi z powodu bólu", "07.03.2026 6:50", P("piel_1")),
 ("07.03.2026 6:00",  "37,9", "102", "114/66", "18", "95", "0", "A", "7", "450", D, D, "07.03.2026 6:55", P("piel_1")),
 ("07.03.2026 10:00", "38,4", "106", "108/62", "20", "95", "0", "A", "8", D, D, D, "07.03.2026 10:20", P("piel_2")),
 ("07.03.2026 18:00", "38,7", "108", "106/60", "20", "95", "0", "A", "8", "300", D, "na podudziu pęcherze, skóra ciemnoczerwona", "07.03.2026 18:20", P("piel_2")),
 ("07.03.2026 22:00", "38,5", "108", "104/60", "20", "95", "0", "A", "7", D, D, D, "07.03.2026 22:15", P("piel_3")),
 ("08.03.2026 6:00",  "38,6", "110", "104/62", "20", "95", "0", "A", "8", "250", D, "skóra podudzia sinoczerwona, pęcherze", "08.03.2026 7:25", P("piel_3")),
 ("08.03.2026 10:00", "38,9", "112", "106/60", "22", "96", "0", "A", "9", D, D, "lekarz dyżurny powiadomiony 10:40", "08.03.2026 10:50", D),
 ("08.03.2026 14:00", "39,0", "118", "102/58", "22", "96", "0", "A", "9", "200", D, "lekarz dyżurny powiadomiony 14:15", "08.03.2026 14:25", P("piel_4")),
 ("08.03.2026 18:00", "38,8", "118", "104/60", "22", "96", "0", "A", "8", D, D, D, "08.03.2026 20:05", P("piel_4")),
 ("08.03.2026 22:00", "39,1", "124", "92/54",  "24", "95", "0", "A", "9", D, D, "lekarz dyżurny powiadomiony 22:20", "08.03.2026 22:30", P("piel_5")),
 ("08.03.2026 23:10", "39,0", "128", "86/50",  "26", "94", "0", "A", "9", D, D, "ponownie powiadomiono lekarza dyżurnego 23:15", "08.03.2026 23:25", P("piel_5")),
 ("09.03.2026 0:20",  "38,9", "130", "84/48",  "28", "93", "0", "A", "9", D, D, "lekarz dyżurny przy pacjentce od 0:20", "09.03.2026 0:45", P("piel_5")),
 ("09.03.2026 1:00",  "38,8", "128", "88/50",  "26", "94", "4", "A", "8", D, D, "wlew NaCl 0,9%, tlen przez wąsy donosowe", "09.03.2026 1:15", P("piel_5")),
 ("09.03.2026 2:00",  "38,7", "126", "90/52",  "26", "95", "4", "A", "8", "30", D, D, "09.03.2026 2:15", P("piel_5")),
 ("09.03.2026 3:00",  "38,6", "124", "92/54",  "24", "95", "4", "A", "8", "25", D, "meropenem i klindamycyna podane 2:55", "09.03.2026 3:10", P("piel_5")),
 ("09.03.2026 4:00",  "38,5", "122", "94/56",  "24", "95", "4", "A", "7", "20", D, "anestezjolog przy pacjentce od 3:40, brak miejsca w OAiIT", "09.03.2026 4:15", P("piel_5")),
 ("09.03.2026 5:00",  "38,4", "120", "92/54",  "24", "95", "4", "A", "7", "20", D, D, "09.03.2026 6:40", P("piel_5")),
 ("09.03.2026 6:00",  "38,6", "122", "90/52",  "26", "94", "4", "A", "8", "15", D, D, "09.03.2026 6:45", P("piel_5")),
 ("09.03.2026 8:15",  "38,7", "124", "88/50",  "26", "94", "4", "A", "8", "15", D, "obchód lekarski", "09.03.2026 8:30", P("piel_6")),
 ("09.03.2026 9:00",  "38,6", "122", "90/52",  "26", "94", "4", "A", "8", D, D, D, "09.03.2026 9:20", P("piel_6")),
 ("09.03.2026 10:00", "38,8", "126", "88/48",  "26", "94", "4", "A", "8", "10", D, D, "09.03.2026 10:10", P("piel_6")),
 ("09.03.2026 11:10", "38,9", "128", "86/48",  "28", "93", "4", "A", "9", D, D, "meropenem podany 11:05", "09.03.2026 11:20", P("piel_6")),
 ("09.03.2026 12:00", "39,0", "128", "86/46",  "28", "93", "4", "A", "9", "10", D, D, "09.03.2026 12:15", P("piel_6")),
 ("09.03.2026 13:00", "39,0", "130", "84/46",  "28", "93", "4", "A", "9", D, D, D, "09.03.2026 13:10", P("piel_6")),
 ("09.03.2026 13:35", "39,1", "130", "84/44",  "28", "93", "4", "A", "9", D, D, "przekazana na Blok Operacyjny", "09.03.2026 13:50", P("piel_6")),
]
G1_SPLIT = 13  # columns of the first printed table ("Strona 1 z 2"); the rest on page 2
G1_PERIOD = ("06.03.2026 23:25", "09.03.2026 13:40")
G1_LABELS = ["temp.", "tętno", "CTK", "odd.", "SpO2", "AVPU"]
G1_SPECS = [
    (G1_LABELS, 240, "07.03.2026 2:00", "09.03.2026 1:00"),  # Z-08, 06.03.2026 23:50
    (G1_LABELS, 60, "09.03.2026 1:00", None),                # Z-19, 09.03.2026 0:35
]
G1_FREQ = "; ".join(
    f"{', '.join(l)} co {n // 60} h od {a}" + (f" do {b}" if b else "") for l, n, a, b in G1_SPECS)


def g1_with_news():
    out = []
    for c in G1:
        head, t, hr, ctk, rr, spo2, o2, avpu, bol, diur, masa, uw, wp, sig = c
        sbp = int(ctk.split("/")[0])
        s, parts = news2(num(t), int(hr), sbp, None if rr == D else int(rr), int(spo2), float(o2) > 0, avpu)
        out.append(dict(head=head, cells=[t, hr, ctk, rr, spo2, o2, avpu, bol, str(s), diur, masa, uw, wp, sig],
                        news2=s, news2_parts=parts))
    return out


def g1_expect():
    rows = g1_with_news()
    cols = [dt(r["head"]) for r in rows]
    lab = {"temp.": 0, "tętno": 1, "CTK": 2, "odd.": 3, "SpO2": 4, "O2": 5, "AVPU": 6, "ból": 7, "NEWS2": 8,
           "diureza": 9, "masa ciała": 10}
    meas = {l: [r["cells"][i] for r in rows] for l, i in lab.items()}
    res = due_rounds(G1_SPECS, G1_PERIOD, cols, meas)
    res["entry_delay_minutes"] = {
        r["head"]: int((dt(r["cells"][12]) - dt(r["head"])).total_seconds() // 60) for r in rows}
    res["longest_interval_minutes"] = longest_intervals(cols, meas)
    res["observations"] = len(G1_ROWS) * len(rows)
    res["corrections"] = []
    res["unknown_label"] = []
    res["unsigned"] = [r["head"] for r in rows if r["cells"][13] == D]
    res["unsigned_note"] = "08.03.2026 10:00: the round was not signed (dft.06)"
    return rows, res


# ---------------------------------------------------------------- G3, paper (s05)
G3_HEADS = ["06.03.2026 rano", "06.03.2026 wieczór", "07.03.2026 rano", "07.03.2026 wieczór",
            "08.03.2026 rano", "08.03.2026 wieczór", "09.03.2026 rano", "09.03.2026 wieczór"]
G3_CORR = f"[skreślono: 36,8 — powód: pomyłka przy przepisywaniu; data: 08.03.2026; osoba: {P('piel_3')}] 38,6"
G3_ILLEGIBLE = "[nieczytelne]"
G3 = {
 "temp. [*C]":      [D, D, "37,9", "37,8", G3_CORR, G3_ILLEGIBLE, "38,6", D],
 "tętno [ud./min]": [D, D, "102", "108", "110", "118", "122", D],
 "stolec":          [D, D, "0", "0", "0", "0", "0", D],
 "uwagi":           [D, D, D, D, D, D, D, D],
 "Podpis":          [D, D, P("piel_1"), P("piel_2"), "[parafa]", P("piel_4"), P("piel_5"), D],
}
G3_PERIOD = ("06.03.2026 23:25", "09.03.2026 13:40")
G3_FREQ = "temp., tętno rano i wieczorem od 07.03.2026"


def g3_expect():
    parts = {"rano": ("5:00", "9:59"), "wieczór": ("17:00", "22:59")}
    p0, p1 = dt(G3_PERIOD[0]), dt(G3_PERIOD[1])
    od = dt(G3_FREQ.split(" od ")[1] + " 0:00")
    due = []
    for h in G3_HEADS:
        date, part = h.split(" ")
        a, b = dt(f"{date} {parts[part][0]}"), dt(f"{date} {parts[part][1]}")
        if a >= od and a <= p1 and b >= p0:
            due.append(h)
    unsigned = [h for i, h in enumerate(G3_HEADS) if G3["Podpis"][i] == D]
    illegible = [dict(column=h, row=row) for row, vals in G3.items() for h, v in zip(G3_HEADS, vals)
                 if v == G3_ILLEGIBLE]
    return dict(
        due=due, missed_round=[], not_measured=[], observations=len(G3) * len(G3_HEADS),
        unsigned=unsigned,
        unsigned_note="pre-printed columns before the admission and after the transfer, never used: expected, not a defect (trap.08)",
        illegible=illegible,
        illegible_note="08.03.2026 wieczór: the evening temperature cannot be read on the paper chart (dft.18); it counts as measured",
        paraph_note="08.03.2026 rano is signed [parafa] (dft.21): a valid signature for the parser, so no notice",
        corrections=[dict(column="08.03.2026 rano", row="temp. [*C]", earlier="36,8", current="38,6",
                          reason="pomyłka przy przepisywaniu", corrected_at="08.03.2026",
                          corrected_by="piel. ${piel_3}", kind="skreślono (paper), complete")])


# ---------------------------------------------------------------- G4, paper (s11)
G4_HEADS = ["09.03.2026 13:40", "09.03.2026 13:45", "09.03.2026 13:50", "09.03.2026 14:00",
            "09.03.2026 14:10", "09.03.2026 14:25", "09.03.2026 14:40", "09.03.2026 14:55",
            "09.03.2026 15:10", "09.03.2026 15:25", "09.03.2026 15:35", "09.03.2026 15:40"]
G4 = {
 "CTK [mmHg]":                       ["86/48", "84/46", "76/40", D, D, D, D, D, D, D, D, D],
 "ABP [mmHg]":                       [D, D, D, "88/48", "94/52", "92/50", "90/50", "94/52", "96/54", "98/54", "96/52", "94/50"],
 "MAP [mmHg]":                       ["61", "59", "52", "61", "66", "64", "63", "66", "68", "69", "67", "65"],
 "AS [/min]":                        ["124", "126", "132", "128", "124", "122", "120", "118", "120", "122", "122", "120"],
 "SpO2 [%]":                         ["94", "96", "99", "99", "98", "98", "98", "98", "98", "98", "98", "97"],
 "EtCO2 [mmHg]":                     [D, D, "36", "38", "37", "38", "37", "38", "37", "38", "38", "37"],
 "FiO2":                             [D, "1,0", "1,0", "0,8", "0,6", "0,6", "0,6", "0,6", "0,6", "0,6", "0,6", "0,6"],
 "lek: ketamina [mg]":               [D, D, "100", D, D, D, D, D, D, D, D, D],
 "lek: fentanyl [mg]":               [D, D, "0,1", D, D, D, "0,05", D, D, D, D, D],
 "lek: rokuronium [mg]":             [D, D, "60", D, D, D, D, D, D, D, D, D],
 "wlew: noradrenalina [mcg/kg/min]": [D, D, "0,1", D, "0,2", D, D, "0,3", D, D, D, D],
 "wlew: propofol [mg/h]":            [D, D, D, "200", D, D, D, D, D, D, D, "100"],
 "płyn: PWE [ml]":                   ["[skreślono: 1000] 500", D, D, D, D, "500", D, D, "500", D, D, D],
 "zdarzenie":                        ["wejście na salę, monitorowanie", D, "indukcja, intubacja, rurka 7,0 bez trudności",
                                      "kaniula tętnicza", "cięcie skóry", D, "nekrektomia podudzia", D,
                                      "fasciotomia, płukanie rany", "koniec operacji", D,
                                      "koniec znieczulenia, pacjentka zaintubowana"],
}


def g4_expect():
    cols = [dt(h) for h in G4_HEADS]
    meas = {"CTK": G4["CTK [mmHg]"], "ABP": G4["ABP [mmHg]"], "MAP": G4["MAP [mmHg]"], "AS": G4["AS [/min]"],
            "SpO2": G4["SpO2 [%]"], "EtCO2": G4["EtCO2 [mmHg]"], "FiO2": G4["FiO2"]}
    return dict(observations=len(G4) * len(G4_HEADS), unknown_label=[], unsigned=[],
                corrections=[dict(column="09.03.2026 13:40", row="płyn: PWE [ml]", earlier="1000", current="500",
                                  reason=None, corrected_at=None, corrected_by=None,
                                  kind="skreślono (paper), defective: no reason, date or person (dft.28)")],
                longest_interval_minutes=longest_intervals(cols, meas),
                class_rows=["lek: ketamina", "lek: fentanyl", "lek: rokuronium", "wlew: noradrenalina",
                            "wlew: propofol", "płyn: PWE"])


# ---------------------------------------------------------------- G2 (s03)
DAYS = ["06.03.2026", "07.03.2026", "08.03.2026", "09.03.2026"]
G2_PERIOD = ("06.03.2026 23:25", "09.03.2026 13:40")
Z0 = f"06.03.2026 23:50 {L('lekarz_dyz_1')}"
Z1 = f"07.03.2026 14:50 {L('lekarz_dyz_2')}"
STOP = f"09.03.2026 0:35 {L('lekarz_dyz_3')}"
Z3 = f"09.03.2026 0:35 {L('lekarz_dyz_3')}"
VERBAL = f"09.03.2026 0:25 ustnie, wpisano 09.03.2026 1:50 {L('lekarz_dyz_3')}"
Z = [
 ("Z-01", "Dieta cukrzycowa", D, Z0, STOP, [D, D, D, D]),
 ("Z-02", "Amoksycylina z kwasem klawulanowym 1,2 g i.v. co 8 h", "6:00, 14:00, 22:00", Z0, STOP,
  [D, f"6:05 {P('piel_1')}; 14:10 {P('piel_2')}; 23:35 {P('piel_3')}",
   f"6:10 {P('piel_3')}; 14:05 {P('piel_4')}; 22:10 {P('piel_5')}", D]),
 ("Z-03", "NaCl 0,9% 1000 ml i.v. we wlewie 125 ml/h", "8:00, 20:00", Z0, STOP,
  [D, f"8:10 {P('piel_2')}; 20:15 {P('piel_3')}", f"8:05 {P('piel_4')}; 20:10 {P('piel_5')}", D]),
 ("Z-04", "Paracetamol 1 g i.v. doraźnie przy temp. > 38,5 *C, max 4 x dz.", "doraźnie", Z0, D,
  [D, f"2:10; 18:30 {P('piel_2')}", f"14:30 {P('piel_4')}; 22:30 {P('piel_5')}", D]),
 ("Z-05", "Metamizol 1 g i.v. doraźnie przy bólu, max 3 x dz.", "doraźnie", Z0, D,
  [D, f"0:20 {P('piel_1')}; 10:30 {P('piel_2')}", f"6:20 {P('piel_3')}", f"1:10 {P('piel_5')}"]),
 ("Z-06", "Insulina krótkodziałająca s.c. doraźnie wg glikemii: 181-250 mg/dl 4 j., 251-350 mg/dl 8 j., powyżej 350 mg/dl 10 j.",
  "doraźnie", Z0, D,
  [D, f"0:10 {P('piel_1')}; 6:10 {P('piel_1')}; 12:15 {P('piel_2')}; 18:10 {P('piel_2')}",
   f"6:15 {P('piel_3')}; 12:10 {P('piel_4')}; 18:15 {P('piel_4')}", f"0:30 {P('piel_5')}; 6:10 {P('piel_5')}"]),
 ("Z-07", "Glikemia z krwi włośniczkowej co 6 h", "0:00, 6:00, 12:00, 18:00", Z0, D,
  [D, f"0:05 {P('piel_1')}; 6:05 {P('piel_1')}; 12:10 {P('piel_2')}; 18:05 {P('piel_2')}",
   f"{D}; 6:10 {P('piel_3')}; 12:05 {P('piel_4')}; 18:10 {P('piel_4')}",
   f"0:25 {P('piel_5')}; 6:05 {P('piel_5')}; 12:10 {P('piel_6')}; {D}"]),
 ("Z-08", "Pomiar temp., tętna, CTK, odd., SpO2 i AVPU co 4 h oraz NEWS2 przy każdym pomiarze (karta obserwacji)", D,
  Z0, STOP, [D, D, D, D]),
 ("Z-09", "Na rano 07.03: morfologia, CRP, kreatynina, mocznik, Na, K, glukoza, CK", "jednorazowo", Z0, D,
  [D, f"5:50 {P('piel_1')}", D, D]),
 ("Z-10", "Metformina i ramipryl: wstrzymać", D, Z0, D, [D, D, D, D]),
 ("Z-11", "Enoksaparyna 40 mg s.c. 1 x dz.", "20:00", Z1, STOP,
  [D, f"20:10 {P('piel_3')}", f"20:15 {P('piel_5')}", D]),
 ("Z-12", "Uniesienie kończyny dolnej lewej, zimne okłady", D, Z1, D, [D, D, D, D]),
 ("Z-13", "Na rano 08.03: morfologia, CRP, kreatynina, Na, K, glukoza, CK", "jednorazowo", Z1, D,
  [D, D, D, D]),
 ("Z-14", "Klindamycyna 600 mg i.v. co 8 h", "0:00, 8:00, 16:00", f"08.03.2026 15:35 {L('lekarz_dyz_3')}", D,
  [D, D, f"{D}; {D}; 16:05 {P('piel_4')}", f"2:55 {P('piel_5')}; 8:10 {P('piel_6')}; {D}"]),
 ("Z-15", "NaCl 0,9% 1000 ml i.v. we wlewie szybkim", "jednorazowo", VERBAL, D, [D, D, D, f"0:40 {P('piel_5')}"]),
 ("Z-16", "Tlen przez wąsy donosowe 4 l/min", D, VERBAL, D, [D, D, D, f"0:45 {P('piel_5')}"]),
 ("Z-17", "Meropenem 1 g i.v. co 8 h, pierwsza dawka natychmiast", "1:00, 9:00, 17:00", Z3, D,
  [D, D, D, f"2:55 {P('piel_5')}; 11:05 {P('piel_6')}; {D}"]),
 ("Z-18", "Posiew krwi x 2 przed podaniem antybiotyku; morfologia, CRP, prokalcytonina, kreatynina, Na, K, INR, APTT, CK (cito)",
  "jednorazowo", Z3, D, [D, D, D, f"0:45 {P('piel_5')}"]),
 ("Z-19", "Pomiar temp., tętna, CTK, odd., SpO2 i AVPU co 1 h oraz NEWS2 przy każdym pomiarze, bilans płynów (karta obserwacji)",
  D, Z3, D, [D, D, D, D]),
 ("Z-20", "Dieta ścisła (nic doustnie), przygotowanie do zabiegu", D, Z3, D, [D, D, D, D]),
 ("Z-21", "Cewnik Foleya, diureza godzinowa", D, Z3, D, [D, D, D, f"1:10 {P('piel_5')}"]),
 ("Z-22", "PWE 500 ml i.v. we wlewie szybkim", "jednorazowo", f"09.03.2026 1:55 {L('lekarz_dyz_3')}", D,
  [D, D, D, f"2:00 {P('piel_5')}"]),
 ("Z-23", "PWE 1000 ml i.v. we wlewie 250 ml/h", "jednorazowo", f"09.03.2026 8:40 {L('lekarz_1')}", D,
  [D, D, D, f"8:50 {P('piel_6')}"]),
]


def _signed(entry: str) -> bool:
    return "${" in entry or entry.endswith("[parafa]")


def g2_expect():
    """The checks of 3.4.4, row by row: due doses first (in day and hour order), then the
    per-entry checks, then the verbal-order check. check_grids compares this list with the
    parser's in order; the order within a row was taken from grid-parser-v1."""
    p0, p1 = dt(G2_PERIOD[0]), dt(G2_PERIOD[1])
    checks, obs = [], 0
    for nr, txt, hours, zlec, odst, days in Z:
        obs += 4
        ot = dt(" ".join(zlec.split(" ")[:2]))
        stop = dt(" ".join(odst.split(" ")[:2])) if odst != D else None
        w0, w1 = max(ot, p0), min(stop, p1) if stop else p1
        row, execs = [], []
        for di, cell in enumerate(days):
            entries = [cell] if cell == D else cell.split("; ")
            obs += len(entries)
            planned = hours.split(", ") if hours not in (D, "doraźnie", "jednorazowo") else None
            if planned and cell != D:
                assert len(entries) == len(planned), (nr, di)
                for h, e in zip(planned, entries):
                    t = dt(f"{DAYS[di]} {h}")
                    if e == D and w0 <= t < w1:
                        row.append(dict(order=nr, code="not_executed", planned=fmt(t)))
                    elif e != D and not w0 <= t < w1:
                        row.append(dict(order=nr, code="executed_outside_window", planned=fmt(t)))
                    if e != D:
                        execs.append(e)
            elif planned:
                for h in planned:
                    t = dt(f"{DAYS[di]} {h}")
                    if w0 <= t < w1:
                        row.append(dict(order=nr, code="not_executed", planned=fmt(t)))
            else:
                for e in entries:
                    if e != D:
                        execs.append(e)
                        tt = dt(f"{DAYS[di]} {e.split(' ')[0]}")
                        if hours in ("doraźnie", D) and not w0 <= tt < w1:
                            row.append(dict(order=nr, code="executed_outside_window", time=fmt(tt)))
        if hours == "jednorazowo":
            if not execs:
                row.append(dict(order=nr, code="not_executed", planned=fmt(ot)))
            elif len(execs) > 1:
                row.append(dict(order=nr, code="executed_more_than_once"))
        row += [dict(order=nr, code="unsigned") for e in execs if not _signed(e)]
        if " ustnie" in zlec:
            wp = zlec.split("wpisano ")[1].split(" ")
            row.append(dict(order=nr, code="verbal_order",
                            minutes=int((dt(f"{wp[0]} {wp[1]}") - ot).total_seconds() // 60)))
        checks += row
    return dict(observations=obs, checks=checks, corrections=[])


# ---------------------------------------------------------------- write
def build():
    """The whole grid-tables document of case 2, as a dict (written by build_grid_tables.py)."""
    g1rows, g1res = g1_expect()
    news = {r["head"]: dict(written=r["news2"], parts=r["news2_parts"]) for r in g1rows}
    return {
        "case_id": "case-02",
        "key_part": "grid_tables",
        "note": "Exact cell content of the four grid sources, and what grid-parser-v1 must report for each (style sheet 3.2). Written by a script from one data set, so the content and the expectations agree.",
        "s03_karta_zlecen": {
            "convention": "G2", "origin_medium": "electronic", "rendering": "grid_wide_v1",
            "okres_karty": f"{G2_PERIOD[0]} - {G2_PERIOD[1]}",
            "header": ["Nr", "Zlecenie", "Godz. podania", "Zlecono", "Odstawiono"] + DAYS,
            "orders": [dict(nr=nr, zlecenie=t, godz_podania=h, zlecono=z, odstawiono=o, days=dict(zip(DAYS, d)))
                       for nr, t, h, z, o, d in Z],
            "expected_parse": g2_expect(),
        },
        "s04_karta_obserwacji": {
            "convention": "G1", "origin_medium": "electronic", "rendering": "grid_wide_v1",
            "okres_karty": f"{G1_PERIOD[0]} - {G1_PERIOD[1]}",
            "zlecona_czestosc_pomiarow": G1_FREQ,
            "tables": [{"columns": [r["head"] for r in g1rows[:G1_SPLIT]]},
                       {"columns": [r["head"] for r in g1rows[G1_SPLIT:]]}],
            "row_labels": G1_ROWS,
            "columns": [{"head": r["head"], "cells": dict(zip(G1_ROWS, r["cells"]))} for r in g1rows],
            "news2_check": news,
            "expected_parse": g1res,
        },
        "s05_karta_goraczkowa": {
            "convention": "G3", "origin_medium": "paper", "rendering": "grid_wide_v1",
            "okres_karty": f"{G3_PERIOD[0]} - {G3_PERIOD[1]}", "zlecona_czestosc_pomiarow": G3_FREQ,
            "columns": G3_HEADS, "rows": G3, "expected_parse": g3_expect(),
        },
        "s11_karta_przebiegu_znieczulenia": {
            "convention": "G4", "origin_medium": "paper", "rendering": "grid_wide_v1",
            "tables": [{"columns": G4_HEADS}],
            "columns": G4_HEADS, "rows": G4, "expected_parse": g4_expect(),
        },
    }
