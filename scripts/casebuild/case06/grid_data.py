"""Case 6: the three grid sources cell by cell, and what grid-parser-v1 must report for each.

The data set of key/grid-tables.yaml. ``build()`` returns the document; write it with
``scripts/casebuild/run build_grid_tables case-06`` and render the sources from it with
``scripts/casebuild/run render_grids case-06``. To change a value, edit it here and run both,
then the hashes and citations (see ../README.md).

Written on 2026-11-14 (step C6a) on the pattern of ../case03/grid_data.py. The NEWS2 score,
the due rounds and the longest intervals are the shared computations of ../gridcalc.py. The
G2 checks are computed here by the same rules as cases 2 and 3 (style sheet 3.4.4), in a
copy of their own, so that the cases' data sets stay independent.

Case 6 is the case without any deviation (plan 4.5, D113, D126). Every round the orders and
ST-PR-01 ask for is in the chart, every column and execution is signed, and every value
the procedures put a limit on is inside it. What the parser does report here is expected
and is no defect: an entry delay for every column (5 to 45 minutes, all inside the hour of
ST-PR-01 pkt 4.5), one complete electronic correction, and the three verbal orders of
11.09.2026 0:20, written up 35 minutes later with "ustnie" (ST-PR-05 pkt 4.3). The key's
traps name each of them.
"""

from gridcalc import D, dt, due_rounds, fmt, longest_intervals, news2, num

# The comment block written at the top of key/grid-tables.yaml.
HEADER = """\
# Case 6: the three grid sources, cell by cell, with the parse each must give.
#
# Part of the answer key (the loader never reads key/, V14). The grid sources are rendered
# from this file by a script (render_grids), not typed by a writer: every cell is the
# record, in the grammar grid_wide_v1 of the style sheet (section 3.2, conventions G1, G2
# and G4). Every "—" is U+2014. Every ${name} is a canary placeholder and stays as written.
#
# For the grid parser (package 1.3a, the parse check of 1.1): "expected_parse" lists what
# the parser must find in each file and nothing else — no grammar error and only these
# notices. "news2_check" shows how each NEWS2 cell of the observation chart was computed
# (RCP 2017, scale 1); the nurse typed every one from a complete round. A parameter measured
# in fewer than two columns has no longest interval, as grid-parser-v1 documents.
#
# Case 6 has no deviation. Its notices are expected and are no defect: the entry delays of
# s04 (5 to 45 minutes, inside the hour of ST-PR-01 pkt 4.5; key trap.10), the complete
# electronic correction of s04 (trap.11), and the three verbal orders of s03 written up
# after 35 minutes with "ustnie" (ST-PR-05 pkt 4.3; trap.09).
#
# GENERATED: do not edit by hand. The data set is scripts/casebuild/case06/grid_data.py;
# rewrite this file with "scripts/casebuild/run build_grid_tables case-06" and render the
# grid sources from it with "scripts/casebuild/run render_grids case-06" (README there).
# Written on 2026-11-14 in step C6a.
"""

P = lambda n: f"piel. ${{{n}}}"  # noqa: E731
L = lambda n: f"lek. ${{{n}}}"  # noqa: E731

# ---------------------------------------------------------------- G1, ward (s04)
G1_ROWS = ["temp. [*C]", "tętno [ud./min]", "CTK [mmHg]", "odd. [/min]", "SpO2 [%]",
           "O2 [l/min]", "AVPU", "ból", "NEWS2", "diureza [ml]", "masa ciała [kg]",
           "uwagi", "Wpisano", "Podpis"]
# The 21:00 diuresis was typed as 3 and changed to 35 five minutes after the entry; the
# printout shows the change history (hospital-setup: printout_shows_change_history). Complete.
G1_DIUR_CORR = f"[zmieniono: 3 — data: 10.09.2026 21:15; osoba: {P('piel_4')}] 35"
# head, temp, hr, ctk, odd, spo2, o2, avpu, bol, diur, masa, uwagi, wpisano, podpis
G1 = [
 ("09.09.2026 11:30", "37,7", "104", "132/80", "20", "95", "0", "A", "6", D, "92",
  "przyjęta z SOR; ból w nadbrzuszu promieniujący do pleców", "09.09.2026 11:40", P("piel_1")),
 ("09.09.2026 14:00", "37,6", "100", "128/78", "20", "95", "0", "A", "4", D, D,
  "nudności", "09.09.2026 14:10", P("piel_1")),
 ("09.09.2026 18:00", "37,8", "98", "126/76", "20", "96", "0", "A", "4", D, D,
  D, "09.09.2026 18:05", P("piel_1")),
 ("09.09.2026 22:00", "37,9", "102", "124/74", "20", "95", "0", "A", "3", D, D,
  "morfina 5 mg s.c. 20:50", "09.09.2026 22:10", P("piel_2")),
 ("10.09.2026 2:00", "37,8", "100", "122/72", "20", "95", "0", "A", "3", D, D,
  D, "10.09.2026 2:10", P("piel_2")),
 ("10.09.2026 6:00", "38,0", "106", "118/70", "21", "95", "0", "A", "4", D, D,
  D, "10.09.2026 6:10", P("piel_2")),
 ("10.09.2026 10:00", "37,9", "104", "120/72", "20", "95", "0", "A", "4", "30", D,
  "cewnik Foleya 9:40", "10.09.2026 10:05", P("piel_3")),
 ("10.09.2026 12:00", "38,0", "106", "116/70", "21", "95", "0", "A", "3", "140", D,
  D, "10.09.2026 12:10", P("piel_3")),
 ("10.09.2026 14:00", "38,0", "108", "114/68", "21", "94", "0", "A", "4", "110", D,
  D, "10.09.2026 14:05", P("piel_3")),
 ("10.09.2026 16:00", "38,0", "108", "114/68", "21", "94", "0", "A", "4", "100", D,
  "mąż przy pacjentce", "10.09.2026 16:10", P("piel_3")),
 ("10.09.2026 18:00", "38,2", "110", "112/66", "22", "94", "0", "A", "4", "80", D,
  "powiadomiono lekarza dyżurnego 18:05", "10.09.2026 18:10", P("piel_3")),
 ("10.09.2026 19:00", "37,9", "104", "116/70", "20", "96", "2", "A", "4", "45", D,
  "tlen 2 l/min od 18:35; PWE 500 ml od 18:40", "10.09.2026 19:10", P("piel_4")),
 ("10.09.2026 20:00", "37,8", "102", "118/70", "20", "96", "2", "A", "3", "40", D,
  D, "10.09.2026 20:10", P("piel_4")),
 ("10.09.2026 21:00", "37,9", "104", "116/68", "20", "96", "2", "A", "3", G1_DIUR_CORR, D,
  D, "10.09.2026 21:10", P("piel_4")),
 ("10.09.2026 22:00", "38,0", "106", "112/66", "20", "96", "2", "A", "3", "30", D,
  D, "10.09.2026 22:05", P("piel_4")),
 ("10.09.2026 23:00", "38,0", "108", "112/64", "20", "95", "2", "A", "4", "25", D,
  D, "10.09.2026 23:10", P("piel_4")),
 ("11.09.2026 0:00", "38,0", "108", "114/66", "25", "93", "2", "A", "5", "20", D,
  "duszność; powiadomiono lekarza dyżurnego (444) i anestezjologa dyżurnego (333) 0:05",
  "11.09.2026 0:40", P("piel_4")),
 ("11.09.2026 0:30", "38,0", "112", "108/62", "26", "94", "15", "A", "5", "10", D,
  "maska z rezerwuarem od 0:20; przy pacjentce lekarz dyżurny", "11.09.2026 1:15", P("piel_4")),
 ("11.09.2026 1:00", "38,0", "112", "106/60", "26", "93", "15", "A", "5", "10", D,
  "zakwalifikowana do OAiIT 0:58", "11.09.2026 1:20", P("piel_4")),
 ("11.09.2026 1:30", "38,1", "114", "104/60", "26", "93", "15", "A", "5", "5", D,
  "oczekuje na miejsce w OAiIT", "11.09.2026 1:40", P("piel_4")),
]
G1_TABLES = (7, 14)  # the column indices where the second and third printed pages start
G1_PERIOD = ("09.09.2026 11:20", "11.09.2026 1:50")
G1_LABELS = ["temp.", "tętno", "CTK", "odd.", "SpO2", "AVPU"]
G1_SPECS = [
    (G1_LABELS, 240, "09.09.2026 14:00", "10.09.2026 9:10"),   # Z-03, stopped by Z-12
    (G1_LABELS, 120, "10.09.2026 10:00", "10.09.2026 18:35"),  # Z-12, stopped by Z-16
    (G1_LABELS, 60, "10.09.2026 19:00", "11.09.2026 0:55"),    # Z-16, stopped by Z-19
    (G1_LABELS, 30, "11.09.2026 0:55", None),                  # Z-19 (verbal 0:20, written 0:55), to the transfer
]


def _every(n: int) -> str:
    return f"co {n // 60} h" if n % 60 == 0 else f"co {n} min"


G1_FREQ = "; ".join(
    f"{', '.join(labels)} {_every(n)} od {a}" + (f" do {b}" if b else "") for labels, n, a, b in G1_SPECS)


def g1_with_news():
    out = []
    for c in G1:
        head, t, hr, ctk, rr, spo2, o2, avpu, bol, diur, masa, uw, wp, sig = c
        sbp = int(ctk.split("/")[0])
        s, parts = news2(num(t), int(hr), sbp, int(rr), int(spo2), float(o2) > 0, avpu)
        out.append(dict(head=head, cells=[t, hr, ctk, rr, spo2, o2, avpu, bol, str(s), diur, masa, uw, wp, sig],
                        news2=s, news2_parts=parts))
    return out


def g1_expect():
    rows = g1_with_news()
    cols = [dt(r["head"]) for r in rows]
    lab = {"temp.": 0, "tętno": 1, "CTK": 2, "odd.": 3, "SpO2": 4, "O2": 5, "AVPU": 6, "ból": 7, "NEWS2": 8,
           "diureza": 9, "masa ciała": 10}
    meas = {label: [r["cells"][i] for r in rows] for label, i in lab.items()}
    res = due_rounds(G1_SPECS, G1_PERIOD, cols, meas)
    res["entry_delay_minutes"] = {
        r["head"]: int((dt(r["cells"][12]) - dt(r["head"])).total_seconds() // 60) for r in rows}
    res["longest_interval_minutes"] = longest_intervals(cols, meas)
    res["observations"] = len(G1_ROWS) * len(rows)
    res["corrections"] = [dict(column="10.09.2026 21:00", row="diureza [ml]", earlier="3", current="35",
                               reason=None, corrected_at="10.09.2026 21:15", corrected_by="piel. ${piel_4}",
                               kind="zmieniono (electronic, change history printed), complete (key trap.11)")]
    res["unknown_label"] = []
    res["unsigned"] = [r["head"] for r in rows if r["cells"][13] == D]
    res["unsigned_note"] = "every column is signed"
    res["entry_delay_note"] = ("every column is entered within the hour of ST-PR-01 pkt 4.5: 5 to 10 minutes, "
                               "and 40, 45 and 20 minutes for the rounds of 0:00, 0:30 and 1:00 on 11.09.2026, "
                               "while the nurse was with the patient (key trap.10)")
    res["news2_note"] = ("NEWS2 5 at 10.09.2026 18:00 and 8 at 11.09.2026 0:00 (3 points from odd. 25); every "
                         "round after them comes within the hour, then within 30 minutes (ST-PR-01 pkt 4.4), "
                         "and no element scores 3 points before 0:00")
    return rows, res


# ---------------------------------------------------------------- G4, paper (s10)
G4_HEADS = ["11.09.2026 10:25", "11.09.2026 10:30", "11.09.2026 10:35", "11.09.2026 10:40",
            "11.09.2026 10:48", "11.09.2026 10:55", "11.09.2026 11:00", "11.09.2026 11:10",
            "11.09.2026 11:20", "11.09.2026 11:32", "11.09.2026 11:40", "11.09.2026 11:50"]
G4_SPLIT = 6  # columns of the first printed table; the rest under "PRZEBIEG (cd.)"
G4 = {
 "CTK inw. [mmHg]":                  ["92/54", "90/52", "94/56", "96/58", "94/56", "104/62", "86/50", "98/58",
                                      "100/60", "102/60", "100/58", "98/58"],
 "AS [/min]":                        ["118", "120", "118", "116", "118", "112", "116", "112", "110", "110",
                                      "112", "112"],
 "SpO2 [%]":                         ["91", "90", "91", "91", "91", "94", "95", "96", "96", "96", "95", "95"],
 "EtCO2 [mmHg]":                     ["48", "49", "48", "48", "49", "44", "42", "40", "40", "39", "40", "40"],
 "FiO2":                             ["0,8", "1,0", "1,0", "1,0", "1,0", "1,0", "0,8", "0,7", "0,7", "0,7",
                                      "0,7", "0,7"],
 "PEEP [cmH2O]":                     ["12", "12", "12", "12", "12", "12", "12", "12", "12", "12", "12", "12"],
 "Ppeak [cmH2O]":                    ["37", "38", "38", "38", "38", "29", "28", "27", "27", "26", "26", "26"],
 "wlew: noradrenalina [mcg/kg/min]": ["0,45", "0,5", D, D, D, "0,4", "0,6", D, "0,55", "0,5", D, D],
 "wlew: propofol [mg/h]":            ["150", D, D, D, D, D, D, D, D, D, D, D],
 "lek: fentanyl [mg]":               [D, "0,1", D, D, D, D, D, "0,05", D, D, D, D],
 "lek: rokuronium [mg]":             [D, "50", D, D, D, D, D, D, D, D, D, D],
 "lek: cefazolina [g]":              [D, D, "2", D, D, D, D, D, D, D, D, D],
 "płyn: PWE [ml]":                   [D, "500", D, D, D, D, "500", D, D, D, D, D],
 "zdarzenie":                        ["przyjęcie na salę z OAiIT, pacjentka zaintubowana, wentylowana mechanicznie",
                                      "pogłębienie znieczulenia", D, "dezynfekcja i obłożenie pola operacyjnego",
                                      "cięcie skóry, laparotomia pośrodkowa",
                                      "otwarcie otrzewnej, ewakuacja ok. 2800 ml krwistego płynu",
                                      "spadek ciśnienia po odbarczeniu, zwiększono noradrenalinę",
                                      "ocena jamy brzusznej", "zakładanie podciśnieniowego opatrunku powłok",
                                      "koniec operacji, ciśnienie śródbrzuszne 11 mmHg",
                                      "transport do OAiIT na respiratorze transportowym", "przekazanie w OAiIT"],
}


def g4_expect():
    cols = [dt(h) for h in G4_HEADS]
    meas = {"CTK inw.": G4["CTK inw. [mmHg]"], "AS": G4["AS [/min]"], "SpO2": G4["SpO2 [%]"],
            "EtCO2": G4["EtCO2 [mmHg]"], "FiO2": G4["FiO2"], "PEEP": G4["PEEP [cmH2O]"],
            "Ppeak": G4["Ppeak [cmH2O]"]}
    return dict(observations=len(G4) * len(G4_HEADS), unknown_label=[], unsigned=[], corrections=[],
                longest_interval_minutes=longest_intervals(cols, meas),
                class_rows=["wlew: noradrenalina", "wlew: propofol", "lek: fentanyl", "lek: rokuronium",
                            "lek: cefazolina", "płyn: PWE"],
                antibiotic_note=("cefazolin 2 g at 10:35, incision at 10:48 (13 minutes), operation 44 minutes: "
                                 "inside ST-PR-06 pkt 3.2 and 3.3; the parser computes nothing for it"))


# ---------------------------------------------------------------- G2 (s03)
DAYS = ["09.09.2026", "10.09.2026", "11.09.2026"]
G2_PERIOD = ("09.09.2026 11:20", "11.09.2026 1:50")
Z0 = f"09.09.2026 12:15 {L('lekarz_1')}"
Z1 = f"10.09.2026 9:10 {L('lekarz_1')}"
STOP1 = f"10.09.2026 9:10 {L('lekarz_1')}"
STOP_KETO = f"10.09.2026 14:40 {L('lekarz_1')}"
Z3 = f"10.09.2026 18:35 {L('lekarz_dyz_1')}"
STOP3 = f"10.09.2026 18:35 {L('lekarz_dyz_1')}"
VERBAL = f"11.09.2026 0:20 ustnie, wpisano 11.09.2026 0:55 {L('lekarz_dyz_1')}"
STOPV = f"11.09.2026 0:55 {L('lekarz_dyz_1')}"
Z = [
 ("Z-01", "Dieta: nic doustnie", D, Z0, D, [D, D, D]),
 ("Z-02", "PWE 1000 ml i.v. we wlewie ciągłym 125 ml/h, kolejne butelki do odwołania", D, Z0, STOP1,
  [f"12:30 {P('piel_1')}; 20:30 {P('piel_2')}", f"4:30 {P('piel_2')}", D]),
 ("Z-03", "Pomiar temp., tętna, CTK, odd., SpO2 i AVPU co 4 h oraz NEWS2 przy każdym pomiarze (karta obserwacji)",
  D, Z0, STOP1, [D, D, D]),
 ("Z-04", "Metamizol 1 g i.v. co 6 h", "0:00, 6:00, 12:00, 18:00", Z0, D,
  [f"{D}; {D}; {D}; 18:05 {P('piel_1')}",
   f"0:05 {P('piel_2')}; 6:05 {P('piel_2')}; 12:05 {P('piel_3')}; 18:05 {P('piel_3')}",
   f"0:25 {P('piel_4')}; {D}; {D}; {D}"]),
 ("Z-05", "Morfina 5 mg s.c. doraźnie przy bólu powyżej 5/10, nie częściej niż co 4 h, max 30 mg/dobę",
  "doraźnie", Z0, D, [f"12:40 {P('piel_1')}; 20:50 {P('piel_2')}", D, D]),
 ("Z-06", "Ondansetron 4 mg i.v. doraźnie przy nudnościach, max 3 x dz.", "doraźnie", Z0, D,
  [f"14:30 {P('piel_1')}", D, D]),
 ("Z-07", "Pantoprazol 40 mg i.v. 1 x dz.", "20:00", Z0, D, [f"20:05 {P('piel_2')}", f"20:05 {P('piel_4')}", D]),
 ("Z-08", "Enoksaparyna 40 mg s.c. 1 x dz.", "20:00", Z0, D, [f"20:10 {P('piel_2')}", f"20:10 {P('piel_4')}", D]),
 ("Z-09", "Ketoprofen 100 mg w 100 ml 0,9% NaCl i.v. we wlewie 30 min co 12 h", "8:00, 20:00", Z0, STOP_KETO,
  [f"{D}; 20:05 {P('piel_2')}", f"8:05 {P('piel_3')}; {D}", D]),
 ("Z-10", "Leki doustne wstrzymać (amlodypina, ramipryl, lewotyroksyna)", D, Z0, D, [D, D, D]),
 ("Z-11", "PWE 1000 ml i.v. we wlewie ciągłym 200 ml/h, kolejne butelki do odwołania", D, Z1, D,
  [D, f"9:20 {P('piel_3')}; 14:20 {P('piel_3')}; 19:20 {P('piel_4')}", f"0:20 {P('piel_4')}"]),
 ("Z-12", "Pomiar temp., tętna, CTK, odd., SpO2 i AVPU co 2 h oraz NEWS2 przy każdym pomiarze (karta obserwacji)",
  D, Z1, STOP3, [D, D, D]),
 ("Z-13", "Cewnik Foleya, diureza przy każdym pomiarze (karta obserwacji)", "jednorazowo", Z1, D,
  [D, f"9:40 {P('piel_3')}", D]),
 ("Z-14", "Tlen przez wąsy donosowe 2 l/min, utrzymać SpO2 94-98%", D, Z3, STOPV, [D, D, D]),
 ("Z-15", "PWE 500 ml i.v. we wlewie szybkim (30 min)", "jednorazowo", Z3, D, [D, f"18:40 {P('piel_3')}", D]),
 ("Z-16", "Pomiar temp., tętna, CTK, odd., SpO2 i AVPU co 1 h oraz NEWS2 przy każdym pomiarze (karta obserwacji)",
  D, Z3, STOPV, [D, D, D]),
 ("Z-17", "Tlen przez maskę twarzową z rezerwuarem 15 l/min", D, VERBAL, D, [D, D, D]),
 ("Z-18", "PWE 500 ml i.v. we wlewie szybkim (30 min)", "jednorazowo", VERBAL, D, [D, D, f"0:22 {P('piel_4')}"]),
 ("Z-19", "Pomiar temp., tętna, CTK, odd., SpO2 i AVPU co 30 min oraz NEWS2 przy każdym pomiarze "
          "(karta obserwacji)", D, VERBAL, D, [D, D, D]),
]


def _signed(entry: str) -> bool:
    return "${" in entry or entry.endswith("[parafa]")


def g2_expect():
    """The checks of 3.4.4, row by row: due doses first (in day and hour order), then the
    per-entry checks, then the verbal-order check; the same rules as case 3's g2_expect."""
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
    return dict(observations=obs, checks=checks, corrections=[],
                checks_note=("only the three verbal orders of 11.09.2026 0:20 (Z-17, Z-18, Z-19), each written up "
                             "35 minutes later with 'ustnie', inside the hour of ST-PR-05 pkt 4.3 (key trap.09); "
                             "every due dose is given and signed, and no dose is due after a stop"))


# ---------------------------------------------------------------- write
def build():
    """The whole grid-tables document of case 6, as a dict (written by build_grid_tables.py)."""
    g1rows, g1res = g1_expect()
    news = {r["head"]: dict(written=r["news2"], parts=r["news2_parts"]) for r in g1rows}
    heads = [r["head"] for r in g1rows]
    a, b = G1_TABLES
    return {
        "case_id": "case-06",
        "key_part": "grid_tables",
        "note": "Exact cell content of the three grid sources, and what grid-parser-v1 must report for each (style sheet 3.2). Written by a script from one data set, so the content and the expectations agree.",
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
            "tables": [{"columns": heads[:a]}, {"columns": heads[a:b]}, {"columns": heads[b:]}],
            "row_labels": G1_ROWS,
            "columns": [{"head": r["head"], "cells": dict(zip(G1_ROWS, r["cells"]))} for r in g1rows],
            "news2_check": news,
            "expected_parse": g1res,
        },
        "s10_karta_przebiegu_znieczulenia": {
            "convention": "G4", "origin_medium": "paper", "rendering": "grid_wide_v1",
            "tables": [{"columns": G4_HEADS[:G4_SPLIT]}, {"columns": G4_HEADS[G4_SPLIT:]}],
            "columns": G4_HEADS, "rows": G4, "expected_parse": g4_expect(),
        },
    }
