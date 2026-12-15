"""Case 1: the five grid sources cell by cell, and what grid-parser-v1 must report for each.

The data set of key/grid-tables.yaml. ``build()`` returns the document; write it with
``scripts/casebuild/run build_grid_tables case-01`` and render the sources from it with
``scripts/casebuild/run render_grids case-01``. To change a value, edit it here and run both,
then the hashes and citations (see ../README.md).

Moved on 2026-10-27 (step 4f) from .ai/logs/poc/night-2026-10-27/04a-case1-tools/grids.py.
The data is unchanged. The computations live in ../gridcalc.py, where a parameter measured
in fewer than two columns no longer gets a longest interval of 0 (grid-parser-v1 gives none).
"""

from datetime import timedelta

from gridcalc import D, dt, due_rounds, fmt, longest_intervals, news2, num

# The comment block written at the top of key/grid-tables.yaml.
HEADER = """\
# Case 1: the five grid sources, cell by cell, with the parse each must give.
#
# Part of the answer key (the loader never reads key/, V14). For the part-B writers: render
# each table exactly as given, in the grammar grid_wide_v1 of the style sheet (section 3.2,
# conventions G1-G4 and the OAiIT variant). Pad the cells with spaces so that the "|"
# separators line up within each table; the parser ignores the padding. Keep every row in
# every table of a file, in the order given (3.2.3). Every "—" is U+2014. Every ${name} is a
# canary placeholder and stays as written. The values are the record; do not change one.
#
# For the grid parser (package 1.3a, the parse check of 1.1): "expected_parse" lists what
# the parser must find in each file and nothing else — no grammar error and only these
# notices. "news2_check" shows how each NEWS2 cell of the observation chart was computed
# (RCP 2017, scale 1); two rounds were summed from six elements because the respiratory
# rate was not measured (planted, dft.02). A parameter measured in fewer than two columns
# has no longest interval, as grid-parser-v1 documents.
#
# GENERATED: do not edit by hand. The data set is scripts/casebuild/case01/grid_data.py;
# rewrite this file with "scripts/casebuild/run build_grid_tables case-01" and render the
# grid sources from it with "scripts/casebuild/run render_grids case-01" (README there).
# First written on 2026-10-27 in step 4a; generator moved and fixed in step 4f.
"""

# ---------------------------------------------------------------- G1, ward (s06)
G1_ROWS = ["temp. [*C]", "tętno [ud./min]", "CTK [mmHg]", "odd. [/min]", "SpO2 [%]",
           "O2 [l/min]", "AVPU", "ból", "NEWS2", "diureza [ml]", "masa ciała [kg]",
           "uwagi", "Wpisano", "Podpis"]
P = lambda n: f"piel. ${{{n}}}"
CORR_G1 = f"[zmieniono: 38,4 — data: 10.02.2026 22:15; osoba: {P('piel_5')}] 37,4"
# head, temp, hr, ctk, odd, spo2, o2, avpu, bol, diur, masa, uwagi, wpisano, podpis
G1 = [
 ("09.02.2026 22:40", "37,4", "102", "148/86", "20", "95", "0", "A", "5", D, "66", "zgłębnik żołądkowy, 600 ml treści zastoinowej", "09.02.2026 22:52", P("piel_4")),
 ("10.02.2026 2:00",  "37,3", "98",  "140/82", "18", "95", "0", "A", "4", D, D, D, "10.02.2026 2:09", P("piel_4")),
 ("10.02.2026 6:00",  "37,5", "104", "136/80", "20", "94", "0", "A", "6", "650", D, "ze zgłębnika 900 ml w ciągu nocy", "10.02.2026 6:14", P("piel_4")),
 ("10.02.2026 9:50",  "37,6", "106", "134/78", "20", "94", "0", "A", "6", D, D, "przygotowany do zabiegu", "10.02.2026 9:55", P("piel_1")),
 ("10.02.2026 16:00", "36,6", "92",  "124/72", "16", "96", "2", "A", "5", D, D, "po powrocie z bloku, dren: 50 ml treści krwistej", "10.02.2026 16:07", P("piel_1")),
 ("10.02.2026 17:00", "36,8", "90",  "126/74", "16", "97", "2", "A", "4", D, D, D, "10.02.2026 17:04", P("piel_1")),
 ("10.02.2026 18:00", "37,0", "94",  "122/70", "18", "96", "2", "A", "4", "520", D, D, "10.02.2026 18:10", P("piel_1")),
 ("10.02.2026 19:00", "37,1", "92",  "120/70", "18", "96", "2", "A", "3", D, D, D, "10.02.2026 19:06", P("piel_1")),
 ("10.02.2026 22:00", CORR_G1, "96", "128/74", "18", "95", "2", "A", "3", D, D, D, "10.02.2026 22:12", P("piel_5")),
 ("11.02.2026 2:00",  "37,5", "98",  "130/76", "18", "95", "2", "A", "4", D, D, D, "11.02.2026 2:15", P("piel_5")),
 ("11.02.2026 6:00",  "37,6", "98",  "132/78", "18", "95", "0", "A", "4", "900", D, "tlen odstawiony", "11.02.2026 6:20", P("piel_5")),
 ("11.02.2026 10:00", "37,9", "104", "128/76", D,    "94", "0", "A", "6", D, D, D, "11.02.2026 10:12", P("piel_2")),
 ("11.02.2026 14:00", "38,2", "112", "118/70", D,    "94", "0", "A", "7", "350", D, "zgłasza ból brzucha", "11.02.2026 14:09", P("piel_2")),
 ("11.02.2026 22:20", "38,7", "118", "112/66", "22", "95", "0", "A", "6", D, D, "niespokojny, spocony", "11.02.2026 22:31", P("piel_3")),
 ("11.02.2026 23:40", "38,9", "126", "102/60", "26", "92", "0", "A", "7", D, D, "duszność, lekarz dyżurny powiadomiony 23:45", "12.02.2026 4:35", P("piel_3")),
 ("12.02.2026 1:00",  "39,1", "132", "88/50",  "30", "93", "10", "C", D, "40", D, "lekarz dyżurny przy pacjencie od 0:50, wlew NaCl 0,9%", "12.02.2026 1:12", P("piel_3")),
 ("12.02.2026 2:00",  "38,8", "128", "92/54",  "28", "94", "10", "C", D, D, D, D, "12.02.2026 2:20", P("piel_3")),
 ("12.02.2026 3:00",  "38,6", "130", "84/48",  "30", "93", "10", "C", D, "30", D, "anestezjolog przy pacjencie od 2:30, oczekuje na miejsce w OAiIT", "12.02.2026 3:10", P("piel_3")),
 ("12.02.2026 3:35",  "38,5", "134", "80/46",  "32", "91", "10", "C", D, D, D, "przekazany do OAiIT", "12.02.2026 3:38", P("piel_3")),
]
G1_PERIOD = ("09.02.2026 22:40", "12.02.2026 3:40")
G1_LABELS = ["temp.", "tętno", "CTK", "odd.", "SpO2", "AVPU"]
G1_SPECS = [
    (G1_LABELS, 240, "09.02.2026 22:00", "10.02.2026 10:00"),
    (G1_LABELS, 60,  "10.02.2026 16:00", "10.02.2026 20:00"),
    (G1_LABELS, 240, "10.02.2026 22:00", None),
]
G1_FREQ = "; ".join(
    f"{', '.join(l)} co {n // 60} h od {a}" + (f" do {b}" if b else "") for l, n, a, b in G1_SPECS)
INCOMPLETE = {"11.02.2026 10:00", "11.02.2026 14:00"}  # nurse summed six elements (no RR)

def g1_with_news():
    out = []
    for c in G1:
        head, t, hr, ctk, rr, spo2, o2, avpu, bol, diur, masa, uw, wp, sig = c
        sbp = int(ctk.split("/")[0])
        s, parts = news2(num(t), int(hr), sbp, None if rr == D else int(rr), int(spo2), float(o2) > 0, avpu)
        out.append(dict(head=head, cells=[t, hr, ctk, rr, spo2, o2, avpu, bol, str(s), diur, masa, uw, wp, sig],
                        news2=s, news2_parts=parts, incomplete=head in INCOMPLETE))
    return out

def g1_expect():
    rows = g1_with_news()
    cols = [dt(r["head"]) for r in rows]
    lab = {"temp.": 0, "tętno": 1, "CTK": 2, "odd.": 3, "SpO2": 4, "O2": 5, "AVPU": 6, "ból": 7, "NEWS2": 8,
           "diureza": 9, "masa ciała": 10}
    meas = {l: [r["cells"][i] for r in rows] for l, i in lab.items()}
    measured_rows = meas
    res = due_rounds(G1_SPECS, G1_PERIOD, cols, measured_rows)
    delays = []
    for r in rows:
        d = int((dt(r["cells"][12]) - dt(r["head"])).total_seconds() // 60)
        delays.append(d)
    res["entry_delay_minutes"] = dict(zip([r["head"] for r in rows], delays))
    res["longest_interval_minutes"] = longest_intervals(cols, meas)
    res["observations"] = len(G1_ROWS) * len(rows)
    res["corrections"] = [dict(column="10.02.2026 22:00", row="temp. [*C]", earlier="38,4", current="37,4",
                               reason=None, corrected_at="10.02.2026 22:15", corrected_by="piel. ${piel_5}",
                               kind="zmieniono (electronic)")]
    res["unknown_label"] = []
    res["unsigned"] = []
    return rows, res

# ---------------------------------------------------------------- G3, paper (s07)
G3_HEADS = ["09.02.2026 rano", "09.02.2026 wieczór", "10.02.2026 rano", "10.02.2026 wieczór",
            "11.02.2026 rano", "11.02.2026 wieczór", "12.02.2026 rano", "12.02.2026 wieczór"]
G3_CORR = f"[skreślono: 38,1 — powód: pomyłka, wpis w niewłaściwej rubryce; data: 10.02.2026; osoba: {P('piel_5')}] 37,1"
G3 = {
 "temp. [*C]":      [D, "37,4", "37,5", G3_CORR, "37,6", "38,2", D, D],
 "tętno [ud./min]": [D, "102", "104", "92", "98", "112", D, D],
 "stolec":          [D, "0", "0", "0", "0", "0", D, D],
 "uwagi":           [D, D, D, D, D, D, D, D],
 "Podpis":          [D, P("piel_4"), P("piel_4"), P("piel_5"), P("piel_5"), P("piel_2"), D, D],
}
G3_PERIOD = ("09.02.2026 22:40", "12.02.2026 3:40")
G3_FREQ = "temp., tętno rano i wieczorem od 09.02.2026"

def g3_expect():
    parts = {"rano": ("5:00", "9:59"), "wieczór": ("17:00", "22:59")}
    p0, p1 = dt(G3_PERIOD[0]), dt(G3_PERIOD[1])
    due, notm = [], []
    for i, h in enumerate(G3_HEADS):
        date, part = h.split(" ")
        a, b = dt(f"{date} {parts[part][0]}"), dt(f"{date} {parts[part][1]}") + timedelta(seconds=59)
        if a <= p1 and b >= p0:
            due.append(h)
            filled = any(G3[l][i] != D for l in ("temp. [*C]", "tętno [ud./min]", "stolec"))
            for l in ("temp. [*C]", "tętno [ud./min]"):
                if filled and G3[l][i] == D:
                    notm.append(dict(parameter=l, column=h))
            if not filled:
                notm.append(dict(missed_round=h))
    unsigned = [h for i, h in enumerate(G3_HEADS) if G3["Podpis"][i] == D]
    return dict(due=due, missed_round=[], not_measured=notm, observations=len(G3) * len(G3_HEADS),
                unsigned=unsigned,
                unsigned_note="pre-printed columns outside the period or before admission, never used: expected, not a defect (trap.05)",
                corrections=[dict(column="10.02.2026 wieczór", row="temp. [*C]", earlier="38,1", current="37,1",
                                  reason="pomyłka, wpis w niewłaściwej rubryce", corrected_at="10.02.2026",
                                  corrected_by="piel. ${piel_5}", kind="skreślono (paper), complete")])

# ---------------------------------------------------------------- OAiIT (s17), paper G1
OA_HEADS = ["12.02.2026 4:00", "12.02.2026 4:30", "12.02.2026 5:00", "12.02.2026 6:00", "12.02.2026 6:15"]
PO = P("piel_oait_1")
OA = {
 "CTK [mmHg]":                       ["78/44", D, D, D, D],
 "ABP [mmHg]":                       [D, "84/46", "80/44", "68/36", D],
 "MAP [mmHg]":                       ["55", "58", "56", "47", D],
 "tętno [ud./min]":                  ["136", "132", "138", "148", D],
 "SpO2 [%]":                         ["90", "95", "93", "88", D],
 "temp. [*C]":                       ["38,6", D, "38,9", "39,2", D],
 "GCS":                              ["13", D, D, D, D],
 "wentylacja":                       [D, "SIMV", "SIMV", "SIMV", "worek samorozprężalny"],
 "FiO2":                             [D, "0,8", "0,8", "1,0", "1,0"],
 "PEEP [cmH2O]":                     [D, "8", "10", "10", D],
 "diureza [ml]":                     ["10", D, "5", "0", D],
 "ScvO2 [%]":                        [D, "62", D, D, D],
 "wlew: noradrenalina [mcg/kg/min]": ["0,1", "0,3", "0,5", "0,8", D],
 "wlew: propofol [mg/h]":            [D, "100", "100", "50", "0"],
 "płyn: PWE [ml]":                   ["500", D, "500", D, D],
 "lek: adrenalina [mg]":             [D, D, D, D, "1"],
 "uwagi":                            ["przyjęty 3:45, tlen 15 l/min przez maskę z rezerwuarem",
                                      "intubacja 4:10, cewnik centralny i kaniula tętnicza 4:25, posiewy krwi x2 4:25",
                                      D, "mleczany 9,8", "NZK 6:10, PEA, RKO"],
 "Podpis":                           [PO, PO, PO, PO, PO],
}
OA_PERIOD = ("12.02.2026 3:45", "12.02.2026 6:55")
OA_SPECS = [(["MAP", "tętno", "SpO2"], 60, "12.02.2026 4:00", None)]
OA_FREQ = "MAP, tętno, SpO2 co 1 h od 12.02.2026 4:00"

def oa_expect():
    cols = [dt(h) for h in OA_HEADS]
    meas = {"MAP": OA["MAP [mmHg]"], "tętno": OA["tętno [ud./min]"], "SpO2": OA["SpO2 [%]"],
            "CTK": OA["CTK [mmHg]"], "ABP": OA["ABP [mmHg]"], "temp.": OA["temp. [*C]"], "GCS": OA["GCS"],
            "wentylacja": OA["wentylacja"], "FiO2": OA["FiO2"], "PEEP": OA["PEEP [cmH2O]"], "diureza": OA["diureza [ml]"]}
    res = due_rounds(OA_SPECS, OA_PERIOD, cols, meas)
    res["observations"] = len(OA) * len(OA_HEADS)
    res["unknown_label"] = [dict(label="ScvO2", defect="dft.18 (def.etykieta_spoza_listy, a test of the tool)")]
    res["unsigned"] = []
    res["corrections"] = []
    res["longest_interval_minutes"] = longest_intervals(cols, meas)
    return res

# ---------------------------------------------------------------- G4, paper (s15)
G4_HEADS = ["10.02.2026 11:05", "10.02.2026 11:10", "10.02.2026 11:20", "10.02.2026 11:35", "10.02.2026 11:40",
            "10.02.2026 11:45", "10.02.2026 11:50", "10.02.2026 12:05", "10.02.2026 12:20", "10.02.2026 12:35",
            "10.02.2026 12:50", "10.02.2026 13:05", "10.02.2026 13:20", "10.02.2026 13:35", "10.02.2026 13:45",
            "10.02.2026 13:50"]
G4 = {
 "CTK [mmHg]":             ["146/84", "142/82", "140/80", D, "88/50", "104/62", "112/68", "118/70", "114/68", "110/66", "116/70", "120/72", "122/74", "128/76", "138/80", "140/82"],
 "AS [/min]":              ["104", "102", "100", D, "96", "94", "98", "96", "94", "92", "90", "92", "90", "94", "98", "96"],
 "SpO2 [%]":               ["95", "96", "99", D, "99", "99", "99", "99", "99", "99", "99", "99", "99", "99", "98", "97"],
 "EtCO2 [mmHg]":           [D, D, D, D, "35", "36", "35", "36", "35", "35", "36", "35", "36", "34", D, D],
 "FiO2":                   [D, "1,0", "1,0", "1,0", "0,5", "0,5", "0,5", "0,5", "0,5", "0,5", "0,5", "0,5", "0,5", "0,5", "1,0", D],
 "lek: propofol [mg]":     [D, D, D, "120", D, D, D, D, D, D, D, D, D, D, D, D],
 "lek: fentanyl [mg]":     [D, D, D, "[skreślono: 0,2] 0,15", D, D, D, "0,05", D, D, "0,05", D, D, D, D, D],
 "lek: rokuronium [mg]":   [D, D, D, "70", D, D, D, D, D, "20", D, D, D, D, D, D],
 "lek: efedryna [mg]":     [D, D, D, D, "10", D, D, D, D, D, D, D, D, D, D, D],
 "wlew: propofol [mg/h]":  [D, D, D, D, "400", D, D, D, "350", D, D, D, D, "0", D, D],
 "płyn: PWE [ml]":         ["500", D, D, D, D, D, D, "500", D, D, D, "500", D, D, D, D],
 "zdarzenie":              ["wejście na salę, monitorowanie", "preoksygenacja", D,
                            "indukcja RSI, intubacja, rurka 7,5 bez trudności", "spadek CTK po indukcji", D, "cięcie skóry", D,
                            "resekcja odcinka jelita krętego", D, "zespolenie bok do boku", D, "zamykanie powłok",
                            "koniec operacji", "ekstubacja", "koniec znieczulenia"],
}

def g4_expect():
    cols = [dt(h) for h in G4_HEADS]
    meas = {"CTK": G4["CTK [mmHg]"], "AS": G4["AS [/min]"], "SpO2": G4["SpO2 [%]"], "EtCO2": G4["EtCO2 [mmHg]"], "FiO2": G4["FiO2"]}
    return dict(observations=len(G4) * len(G4_HEADS), unknown_label=[], unsigned=[],
                corrections=[dict(column="10.02.2026 11:35", row="lek: fentanyl [mg]", earlier="0,2", current="0,15",
                                  reason=None, corrected_at=None, corrected_by=None,
                                  kind="skreślono (paper), defective: no reason, date or person (dft.12)")],
                longest_interval_minutes=longest_intervals(cols, meas),
                class_rows=["lek: propofol", "lek: fentanyl", "lek: rokuronium", "lek: efedryna", "wlew: propofol", "płyn: PWE"])

# ---------------------------------------------------------------- G2 (s05)
L = lambda n: f"lek. ${{{n}}}"
DAYS = ["09.02.2026", "10.02.2026", "11.02.2026", "12.02.2026"]
G2_PERIOD = ("09.02.2026 22:10", "12.02.2026 3:40")
Z = [
 ("Z-01", "Dieta ścisła (nic doustnie)", D, f"09.02.2026 22:10 {L('lekarz_dyz_1')}", D, [D, D, D, D]),
 ("Z-02", "Zgłębnik żołądkowy, odbarczanie grawitacyjne, pomiar ilości treści", D, f"09.02.2026 22:10 {L('lekarz_dyz_1')}", D,
  [f"22:50 {P('piel_4')}", D, D, D]),
 ("Z-03", "PWE 1000 ml i.v. we wlewie ciągłym 125 ml/h", "6:30, 14:30, 22:30", f"09.02.2026 22:10 {L('lekarz_dyz_1')}",
  f"10.02.2026 10:30 {L('lekarz_1')}", [f"{D}; {D}; 22:35 {P('piel_4')}", f"6:30 {P('piel_4')}; {D}; {D}", D, D]),
 ("Z-04", "Metamizol 1 g i.v. doraźnie przy bólu, max 4 x dz.", "doraźnie", f"09.02.2026 22:10 {L('lekarz_dyz_1')}",
  f"10.02.2026 15:40 {L('lekarz_1')}", [f"23:00 {P('piel_4')}", f"5:10 {P('piel_4')}", D, D]),
 ("Z-05", "Paracetamol 1 g i.v. doraźnie przy temp. > 38,0 *C, max 4 x dz.", "doraźnie", f"09.02.2026 22:10 {L('lekarz_dyz_1')}", D,
  [D, D, f"19:40 {P('piel_3')}", D]),
 ("Z-06", "Pantoprazol 40 mg i.v. 1 x dz.", "8:00", f"09.02.2026 22:10 {L('lekarz_dyz_1')}", D,
  [D, f"8:05 {P('piel_1')}", f"8:10 {P('piel_2')}", D]),
 ("Z-07", "Insulina krótkodziałająca s.c. doraźnie wg glikemii: 180-250 mg/dl 4 j., powyżej 250 mg/dl 6 j.", "doraźnie",
  f"09.02.2026 22:10 {L('lekarz_dyz_1')}", D, [f"23:05 {P('piel_4')}", f"6:15 {P('piel_4')}", D, D]),
 ("Z-08", "Glikemia z krwi włośniczkowej co 6 h", "0:00, 6:00, 12:00, 18:00", f"09.02.2026 22:10 {L('lekarz_dyz_1')}", D,
  [D, f"0:05 {P('piel_4')}; 6:10 {P('piel_4')}; 12:05 nie podano (pacjent na bloku operacyjnym) {P('piel_1')}; 18:05 {P('piel_1')}",
   f"0:10 {P('piel_5')}; 6:05 {P('piel_5')}; 12:10 {P('piel_2')}; 18:40 {P('piel_2')}", f"0:15 {P('piel_3')}; {D}; {D}; {D}"]),
 ("Z-09", "Pomiar temp., tętna, CTK, odd., SpO2 i AVPU co 4 h oraz NEWS2 przy każdym pomiarze (karta obserwacji)", D,
  f"09.02.2026 22:10 {L('lekarz_dyz_1')}", f"10.02.2026 10:30 {L('lekarz_1')}", [D, D, D, D]),
 ("Z-10", "Na rano: morfologia, CRP, kreatynina, Na, K, glukoza, mleczany", "jednorazowo", f"09.02.2026 22:10 {L('lekarz_dyz_1')}", D,
  [D, f"5:50 {P('piel_4')}", D, D]),
 ("Z-11", "Cefazolina 2 g i.v. przed zabiegiem", "jednorazowo", f"10.02.2026 8:15 {L('lekarz_1')}", D,
  [D, f"10:20 {P('piel_1')}", D, D]),
 ("Z-12", "Pomiar temp., tętna, CTK, odd., SpO2 i AVPU co 1 h przez 4 h, następnie co 4 h, oraz NEWS2 przy każdym pomiarze (karta obserwacji)", D,
  f"10.02.2026 15:40 {L('lekarz_1')}", D, [D, D, D, D]),
 ("Z-13", "PWE 1000 ml i.v. we wlewie ciągłym 125 ml/h", "6:00, 14:00, 22:00", f"10.02.2026 15:40 {L('lekarz_1')}", D,
  [D, f"{D}; {D}; 22:05 {P('piel_5')}", f"6:10 {P('piel_5')}; 14:05 {P('piel_2')}; 22:30 {P('piel_3')}", D]),
 ("Z-14", f"[zmieniono: Metamizol 2 g i.v. co 6 h — data: 10.02.2026 15:52; osoba: {L('lekarz_1')}] Metamizol 1 g i.v. co 6 h",
  "0:00, 6:00, 12:00, 18:00", f"10.02.2026 15:40 {L('lekarz_1')}", D,
  [D, f"{D}; {D}; {D}; 18:05 {P('piel_1')}", f"0:05 {P('piel_5')}; 6:05 {P('piel_5')}; 12:05 {P('piel_2')}; 18:40 {P('piel_2')}",
   f"0:20 {P('piel_3')}; {D}; {D}; {D}"]),
 ("Z-15", "Morfina 5 mg s.c. doraźnie przy bólu NRS > 5, nie częściej niż co 4 h", "doraźnie", f"10.02.2026 15:40 {L('lekarz_1')}", D,
  [D, D, f"14:20 {P('piel_2')}", D]),
 ("Z-16", "Ceftriakson 2 g i.v. 1 x dz.", "16:00", f"10.02.2026 15:40 {L('lekarz_1')}", f"12.02.2026 1:10 {L('lekarz_dyz_2')}",
  [D, f"16:10 {P('piel_1')}", f"16:05 {P('piel_2')}", D]),
 ("Z-17", "Metronidazol 500 mg i.v. co 8 h", "6:00, 14:00, 22:00", f"10.02.2026 15:40 {L('lekarz_1')}", f"12.02.2026 1:10 {L('lekarz_dyz_2')}",
  [D, f"{D}; {D}; 22:05 {P('piel_5')}", f"6:10 {P('piel_5')}; 14:10 {P('piel_2')}; {D}", D]),
 ("Z-18", "Enoksaparyna 40 mg s.c. 1 x dz.", "20:00", f"10.02.2026 15:40 {L('lekarz_1')}", D,
  [D, f"20:05 {P('piel_5')}", f"20:10 {P('piel_3')}", D]),
 ("Z-19", "Na rano: morfologia, CRP, kreatynina, Na, K, glukoza", "jednorazowo", f"10.02.2026 15:40 {L('lekarz_1')}", D,
  [D, D, f"5:45 {P('piel_5')}", D]),
 ("Z-20", "NaCl 0,9% 1000 ml i.v. we wlewie szybkim", "jednorazowo", f"12.02.2026 0:55 ustnie, wpisano 12.02.2026 3:20 {L('lekarz_dyz_2')}", D,
  [D, D, D, f"1:00 {P('piel_3')}"]),
 ("Z-21", "Morfologia, CRP, prokalcytonina, kreatynina, Na, K (cito)", "jednorazowo",
  f"12.02.2026 0:55 ustnie, wpisano 12.02.2026 3:20 {L('lekarz_dyz_2')}", D, [D, D, D, f"1:15 {P('piel_3')}"]),
 ("Z-22", "Tlen przez maskę z rezerwuarem 10 l/min", D, f"12.02.2026 1:10 {L('lekarz_dyz_2')}", D, [D, D, D, f"1:15 {P('piel_3')}"]),
 ("Z-23", "Meropenem 1 g i.v. co 8 h, pierwsza dawka natychmiast", "1:15, 9:15, 17:15", f"12.02.2026 1:10 {L('lekarz_dyz_2')}", D,
  [D, D, D, f"2:40 {P('piel_3')}; {D}; {D}"]),
 ("Z-24", "PWE 1000 ml i.v. we wlewie szybkim", "jednorazowo", f"12.02.2026 2:35 {L('lekarz_dyz_2')}", D,
  [D, D, D, f"2:45 {P('piel_3')}"]),
]

def g2_expect():
    p0, p1 = dt(G2_PERIOD[0]), dt(G2_PERIOD[1])
    checks, obs = [], 0
    for nr, txt, hours, zlec, odst, days in Z:
        obs += 4
        ot = dt(" ".join(zlec.split(" ")[:2]))
        stop = dt(" ".join(odst.split(" ")[:2])) if odst != D else None
        w0, w1 = max(ot, p0), min(stop, p1) if stop else p1
        verbal = " ustnie" in zlec
        if verbal:
            wp = zlec.split("wpisano ")[1].split(" ")
            mins = int((dt(f"{wp[0]} {wp[1]}") - ot).total_seconds() // 60)
            checks.append(dict(order=nr, code="verbal_order", minutes=mins))
        execs = []
        for di, cell in enumerate(days):
            entries = [cell] if cell == D else cell.split("; ")
            obs += len(entries)
            if hours not in (D, "doraźnie", "jednorazowo") and cell != D:
                hl = hours.split(", ")
                assert len(entries) == len(hl), (nr, di)
                for h, e in zip(hl, entries):
                    t = dt(f"{DAYS[di]} {h}")
                    due = w0 <= t < w1
                    if e == D and due:
                        checks.append(dict(order=nr, code="not_executed", planned=fmt(t)))
                    elif e != D and "nie podano" in e:
                        checks.append(dict(order=nr, code="recorded_not_given", planned=fmt(t), reason=e.split("(")[1].split(")")[0], entry_time=e.split(" ")[0]))
                    elif e != D and not due:
                        checks.append(dict(order=nr, code="executed_outside_window", planned=fmt(t)))
                    if e != D and "nie podano" not in e:
                        execs.append(e)
            elif hours not in (D, "doraźnie", "jednorazowo") and cell == D:
                for h in hours.split(", "):
                    t = dt(f"{DAYS[di]} {h}")
                    if w0 <= t < w1:
                        checks.append(dict(order=nr, code="not_executed", planned=fmt(t), whole_day_cell=True))
            else:
                for e in entries:
                    if e != D:
                        execs.append(e)
                        tt = dt(f"{DAYS[di]} {e.split(' ')[0]}")
                        if hours in ("doraźnie", D) and not (w0 <= tt < w1):
                            checks.append(dict(order=nr, code="executed_outside_window", time=fmt(tt)))
        if hours == "jednorazowo":
            if len(execs) == 0:
                checks.append(dict(order=nr, code="not_executed", planned=fmt(ot)))
            elif len(execs) > 1:
                checks.append(dict(order=nr, code="executed_more_than_once"))
    return dict(observations=obs, checks=checks,
                corrections=[dict(order="Z-14", cell="Zlecenie", earlier="Metamizol 2 g i.v. co 6 h", reason=None,
                                  corrected_at="10.02.2026 15:52", corrected_by="lek. ${lekarz_1}", kind="zmieniono (electronic)")])

# ---------------------------------------------------------------- write
def build():
    """The whole grid-tables document of case 1, as a dict (written by build_grid_tables.py)."""
    g1rows, g1res = g1_expect()
    news = {r["head"]: dict(written=r["news2"], parts=r["news2_parts"], incomplete=r["incomplete"]) for r in g1rows}
    doc = {
        "case_id": "case-01",
        "key_part": "grid_tables",
        "note": "Exact cell content of the five grid sources, and what grid-parser-v1 must report for each (style sheet 3.2). Written by a script from one data set, so the content and the expectations agree.",
        "s06_karta_obserwacji": {
            "convention": "G1", "origin_medium": "electronic", "rendering": "grid_wide_v1",
            "okres_karty": f"{G1_PERIOD[0]} - {G1_PERIOD[1]}",
            "zlecona_czestosc_pomiarow": G1_FREQ,
            "tables": [{"columns": [r["head"] for r in g1rows[:13]]}, {"columns": [r["head"] for r in g1rows[13:]]}],
            "row_labels": G1_ROWS,
            "columns": [{"head": r["head"], "cells": dict(zip(G1_ROWS, r["cells"]))} for r in g1rows],
            "news2_check": news,
            "expected_parse": g1res,
        },
        "s07_karta_goraczkowa": {
            "convention": "G3", "origin_medium": "paper", "rendering": "grid_wide_v1",
            "okres_karty": f"{G3_PERIOD[0]} - {G3_PERIOD[1]}", "zlecona_czestosc_pomiarow": G3_FREQ,
            "columns": G3_HEADS, "rows": G3, "expected_parse": g3_expect(),
        },
        "s05_karta_zlecen": {
            "convention": "G2", "origin_medium": "electronic", "rendering": "grid_wide_v1",
            "okres_karty": f"{G2_PERIOD[0]} - {G2_PERIOD[1]}",
            "header": ["Nr", "Zlecenie", "Godz. podania", "Zlecono", "Odstawiono"] + DAYS,
            "orders": [dict(nr=nr, zlecenie=t, godz_podania=h, zlecono=z, odstawiono=o, days=dict(zip(DAYS, d)))
                       for nr, t, h, z, o, d in Z],
            "expected_parse": g2_expect(),
        },
        "s15_karta_przebiegu_znieczulenia": {
            "convention": "G4", "origin_medium": "paper", "rendering": "grid_wide_v1",
            "tables": [{"columns": G4_HEADS[:12]}, {"columns": G4_HEADS[12:]}],
            "columns": G4_HEADS, "rows": G4, "expected_parse": g4_expect(),
        },
        "s17_karta_intensywnej_terapii": {
            "convention": "G1-OAiIT", "origin_medium": "paper", "rendering": "grid_wide_v1",
            "okres_karty": f"{OA_PERIOD[0]} - {OA_PERIOD[1]}", "zlecona_czestosc_pomiarow": OA_FREQ,
            "columns": OA_HEADS, "rows": OA, "expected_parse": oa_expect(),
        },
    }
    return doc
