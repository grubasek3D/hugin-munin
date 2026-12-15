"""Case 3: the four grid sources cell by cell, and what grid-parser-v1 must report for each.

The data set of key/grid-tables.yaml. ``build()`` returns the document; write it with
``scripts/casebuild/run build_grid_tables case-03`` and render the sources from it with
``scripts/casebuild/run render_grids case-03``. To change a value, edit it here and run both,
then the hashes and citations (see ../README.md).

Written on 2026-11-14 (step C3a) on the pattern of ../case02/grid_data.py. The NEWS2 score,
the due rounds and the longest intervals are the shared computations of ../gridcalc.py. The
G2 checks are computed here by the same rules as case 2's (style sheet 3.4.4); they are
copied, not imported, so that the two cases' data sets stay independent.

Profile "clean and timely": every round is entered within 10 minutes, every column and
execution is signed, no round is missed, and the two corrections (an electronic change in
s04, a paper strike-through in s05) carry every field. The care deviations of the key show
in these grids only as values (AVPU V at 2:00, cefazolin 70 minutes before the incision, a
"doraźnie" order without a maximum dose); the parser finds no notice for them.
"""

from gridcalc import D, dt, due_rounds, fmt, longest_intervals, news2, num

# The comment block written at the top of key/grid-tables.yaml.
HEADER = """\
# Case 3: the four grid sources, cell by cell, with the parse each must give.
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
# Profile "clean and timely": no missed round, no unsigned entry of the record, entries
# within 10 minutes, complete corrections. The "unsigned" notices of s05 are the
# pre-printed columns of the paper chart before the admission and after the transfer
# (key trap.07), not defects.
#
# GENERATED: do not edit by hand. The data set is scripts/casebuild/case03/grid_data.py;
# rewrite this file with "scripts/casebuild/run build_grid_tables case-03" and render the
# grid sources from it with "scripts/casebuild/run render_grids case-03" (README there).
# Written on 2026-11-14 in step C3a.
"""

P = lambda n: f"piel. ${{{n}}}"  # noqa: E731
L = lambda n: f"lek. ${{{n}}}"  # noqa: E731

# ---------------------------------------------------------------- G1, ward (s04)
G1_ROWS = ["temp. [*C]", "tętno [ud./min]", "CTK [mmHg]", "odd. [/min]", "SpO2 [%]",
           "O2 [l/min]", "AVPU", "ból", "NEWS2", "diureza [ml]", "masa ciała [kg]",
           "uwagi", "Wpisano", "Podpis"]
# The 20:00 diuresis was typed as 20 and changed to 200 ten minutes later; the printout
# shows the change history (hospital-setup: printout_shows_change_history). Complete.
G1_DIUR_CORR = f"[zmieniono: 20 — data: 11.05.2026 20:15; osoba: {P('piel_2')}] 200"
# head, temp, hr, ctk, odd, spo2, o2, avpu, bol, diur, masa, uwagi, wpisano, podpis
G1 = [
 ("11.05.2026 10:50", "37,4", "102", "154/90", "20", "94", "0", "A", "7", D, "128",
  "przyjęty z SOR; ból w okolicy pępka, uwypuklenie twarde", "11.05.2026 11:00", P("piel_1")),
 ("11.05.2026 13:40", "37,3", "98", "148/88", "18", "95", "0", "A", "6", D, D,
  "przygotowany do zabiegu, zgłębnik żołądkowy", "11.05.2026 13:45", P("piel_1")),
 ("11.05.2026 18:00", "36,6", "88", "142/82", "16", "95", "2", "A", "5", "250", D,
  "powrót z sali pooperacyjnej 17:55; tlen 2 l/min, cewnik Foleya", "11.05.2026 18:10", P("piel_1")),
 ("11.05.2026 19:00", "36,8", "86", "140/80", "16", "95", "2", "A", "6", D, D,
  D, "11.05.2026 19:10", P("piel_2")),
 ("11.05.2026 20:00", "37,0", "84", "138/80", "16", "95", "2", "A", "7", G1_DIUR_CORR, D,
  "żona przy pacjencie", "11.05.2026 20:05", P("piel_2")),
 ("11.05.2026 21:00", "37,0", "80", "134/78", "14", "94", "2", "A", "4", D, D,
  "morfina 10 mg s.c. 20:40", "11.05.2026 21:05", P("piel_2")),
 ("11.05.2026 22:00", "36,9", "76", "130/76", "14", "94", "0", "A", "3", "200", D,
  "tlen odstawiony 21:30; senny, łatwo nawiązuje kontakt", "11.05.2026 22:10", P("piel_2")),
 ("12.05.2026 2:00", "36,7", "64", "124/72", "12", "94", "0", "V", D, "150", D,
  "śpi, budzi się na głos, odpowiada na pytania, ponownie zasypia; chrapie", "12.05.2026 2:10", P("piel_2")),
]
G1_PERIOD = ("11.05.2026 10:45", "12.05.2026 4:50")
G1_LABELS = ["temp.", "tętno", "CTK", "odd.", "SpO2", "AVPU"]
G1_SPECS = [
    (G1_LABELS, 240, "11.05.2026 11:20", "11.05.2026 13:50"),  # Z-04, stopped before theatre
    (G1_LABELS, 60, "11.05.2026 18:00", "11.05.2026 22:00"),   # Z-09, the first 4 h after recovery
    (G1_LABELS, 240, "11.05.2026 22:00", None),                # Z-09, then every 4 h
]
G1_FREQ = "; ".join(
    f"{', '.join(labels)} co {n // 60} h od {a}" + (f" do {b}" if b else "") for labels, n, a, b in G1_SPECS)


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
    meas = {label: [r["cells"][i] for r in rows] for label, i in lab.items()}
    res = due_rounds(G1_SPECS, G1_PERIOD, cols, meas)
    res["entry_delay_minutes"] = {
        r["head"]: int((dt(r["cells"][12]) - dt(r["head"])).total_seconds() // 60) for r in rows}
    res["longest_interval_minutes"] = longest_intervals(cols, meas)
    res["observations"] = len(G1_ROWS) * len(rows)
    res["corrections"] = [dict(column="11.05.2026 20:00", row="diureza [ml]", earlier="20", current="200",
                               reason=None, corrected_at="11.05.2026 20:15", corrected_by="piel. ${piel_2}",
                               kind="zmieniono (electronic, change history printed), complete")]
    res["unknown_label"] = []
    res["unsigned"] = [r["head"] for r in rows if r["cells"][13] == D]
    res["unsigned_note"] = "every column is signed"
    res["news2_note"] = ("12.05.2026 2:00: NEWS2 4 with 3 points from AVPU V (key trap.03); the parser "
                         "computes no notice for it, and by the ordered frequency the next round is due "
                         "only at 6:00, after the end of the chart (trap.04)")
    return rows, res


# ---------------------------------------------------------------- G3, paper (s05)
G3_HEADS = ["11.05.2026 rano", "11.05.2026 wieczór", "12.05.2026 rano", "12.05.2026 wieczór"]
G3_CORR = f"[skreślono: 48 — powód: pomyłka przy przepisywaniu; data: 11.05.2026; osoba: {P('piel_2')}] 84"
G3 = {
 "temp. [*C]":      [D, "37,0", D, D],
 "tętno [ud./min]": [D, G3_CORR, D, D],
 "stolec":          [D, "0", D, D],
 "uwagi":           [D, D, D, D],
 "Podpis":          [D, P("piel_2"), D, D],
}
G3_PERIOD = ("11.05.2026 10:45", "12.05.2026 4:50")
G3_FREQ = "temp., tętno rano i wieczorem od 11.05.2026"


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
    return dict(
        due=due, missed_round=[], not_measured=[], observations=len(G3) * len(G3_HEADS),
        unsigned=unsigned,
        unsigned_note=("pre-printed columns before the admission (11.05 rano) and after the transfer "
                       "(12.05 rano, 12.05 wieczór), never used: expected, not a defect (trap.07)"),
        values_note="the evening point copies the observation chart's 20:00 round (37,0 and 84): no disagreement",
        corrections=[dict(column="11.05.2026 wieczór", row="tętno [ud./min]", earlier="48", current="84",
                          reason="pomyłka przy przepisywaniu", corrected_at="11.05.2026",
                          corrected_by="piel. ${piel_2}", kind="skreślono (paper), complete")])


# ---------------------------------------------------------------- G4, paper (s11)
G4_HEADS = ["11.05.2026 14:00", "11.05.2026 14:05", "11.05.2026 14:10", "11.05.2026 14:15",
            "11.05.2026 14:20", "11.05.2026 14:25", "11.05.2026 14:30", "11.05.2026 14:45",
            "11.05.2026 15:00", "11.05.2026 15:10", "11.05.2026 15:15", "11.05.2026 15:30",
            "11.05.2026 15:45", "11.05.2026 16:00", "11.05.2026 16:15", "11.05.2026 16:20",
            "11.05.2026 16:25", "11.05.2026 16:30", "11.05.2026 16:35", "11.05.2026 16:40"]
G4_SPLIT = 13  # columns of the first printed table; the rest under "PRZEBIEG (cd.)"
G4 = {
 "CTK [mmHg]":            ["158/94", "156/92", "152/90", "128/76", "146/88", "152/90", "132/80", "126/76",
                           "124/74", "128/76", "140/84", "134/80", "130/78", "128/76", "130/78", "132/80",
                           "138/84", "142/86", "148/88", "146/86"],
 "AS [/min]":             ["104", "102", "100", "92", "118", "112", "96", "90", "88", "86", "94", "90", "88",
                           "86", "88", "88", "92", "96", "100", "98"],
 "SpO2 [%]":              ["94", "95", "98", "99", "86", "92", "97", "98", "98", "98", "98", "98", "98",
                           "98", "98", "98", "98", "97", "95", "94"],
 "EtCO2 [mmHg]":          [D, D, D, D, D, "48", "42", "38", "37", "37", "38", "38", "37",
                           "37", "38", "38", "40", "42", D, D],
 "FiO2":                  [D, D, "1,0", "1,0", "1,0", "1,0", "0,8", "0,5", "0,5", "0,5", "0,5", "0,5", "0,5",
                           "0,5", "0,5", "0,5", "1,0", "1,0", D, D],
 "lek: cefazolina [g]":   [D, "3", D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D],
 "lek: fentanyl [mg]":    [D, D, D, "0,15", D, D, D, D, D, D, "0,1", D, "0,05", D, D, D, D, D, D, D],
 "lek: propofol [mg]":    [D, D, D, "200", D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D],
 "lek: rokuronium [mg]":  [D, D, D, "100", D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D],
 "lek: ondansetron [mg]": [D, D, D, D, D, D, D, D, D, D, D, D, D, D, "4", D, D, D, D, D],
 "lek: sugammadeks [mg]": [D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, "400", D, D, D],
 "płyn: PWE [ml]":        ["500", D, D, D, D, D, D, D, D, D, "500", D, D, D, D, D, D, D, D, D],
 "zdarzenie":             ["wejście na salę, monitorowanie standardowe", D, "preoksygenacja",
                           "szybka indukcja, laryngoskopia bezpośrednia: Cormack-Lehane III, intubacja nieudana",
                           "wentylacja przez maskę twarzową",
                           "intubacja videolaryngoskopem (druga próba), rurka 8,0",
                           "cewnik Foleya, ułożenie pacjenta", D,
                           "oczekiwanie na operatora (zabieg na sali 1)", D, "cięcie skóry", D,
                           "uwolnienie uwięźniętej pętli jelita cienkiego", "wszycie siatki", D,
                           "koniec operacji", "odwrócenie blokady nerwowo-mięśniowej", D,
                           "ekstubacja, pacjent przytomny", "przekazanie do sali pooperacyjnej"],
}


def g4_expect():
    cols = [dt(h) for h in G4_HEADS]
    meas = {"CTK": G4["CTK [mmHg]"], "AS": G4["AS [/min]"], "SpO2": G4["SpO2 [%]"],
            "EtCO2": G4["EtCO2 [mmHg]"], "FiO2": G4["FiO2"]}
    return dict(observations=len(G4) * len(G4_HEADS), unknown_label=[], unsigned=[], corrections=[],
                longest_interval_minutes=longest_intervals(cols, meas),
                class_rows=["lek: cefazolina", "lek: fentanyl", "lek: propofol", "lek: rokuronium",
                            "lek: ondansetron", "lek: sugammadeks", "płyn: PWE"],
                antibiotic_note=("cefazolin at 14:05, incision at 15:15 (70 min), no second dose: dev.04; "
                                 "the parser computes nothing for it"))


# ---------------------------------------------------------------- G2 (s03)
DAYS = ["11.05.2026", "12.05.2026"]
G2_PERIOD = ("11.05.2026 10:45", "12.05.2026 4:50")
Z0 = f"11.05.2026 11:20 {L('lekarz_1')}"
STOP0 = f"11.05.2026 13:50 {L('lekarz_1')}"
Z1 = f"11.05.2026 17:15 {L('chirurg_1')}"
Z = [
 ("Z-01", "Dieta: nic doustnie", D, Z0, Z1, [D, D]),
 ("Z-02", "Zgłębnik żołądkowy, odbarczenie żołądka", "jednorazowo", Z0, D, [f"11:35 {P('piel_1')}", D]),
 ("Z-03", "NaCl 0,9% 1000 ml i.v. we wlewie 125 ml/h", "jednorazowo", Z0, D, [f"11:40 {P('piel_1')}", D]),
 ("Z-04", "Pomiar temp., tętna, CTK, odd., SpO2 i AVPU co 4 h oraz NEWS2 przy każdym pomiarze (karta obserwacji)",
  D, Z0, STOP0, [D, D]),
 ("Z-05", "Drotaweryna 40 mg i.v. doraźnie przy bólu, max 3 x dz.", "doraźnie", Z0, STOP0,
  [f"12:30 {P('piel_1')}", D]),
 ("Z-06", "Amlodypina 10 mg p.o. i perindopryl 8 mg p.o.: wstrzymać", D, Z0, D, [D, D]),
 ("Z-07", "Przygotowanie do zabiegu: golenie pola operacyjnego", "jednorazowo", Z0, D,
  [f"13:30 {P('piel_1')}", D]),
 ("Z-08", "Dieta: nic doustnie do rana 12.05, następnie płyny małymi łykami", D, Z1, D, [D, D]),
 ("Z-09", "Pomiar temp., tętna, CTK, odd., SpO2 i AVPU co 1 h przez 4 h, następnie co 4 h, "
          "oraz NEWS2 przy każdym pomiarze (karta obserwacji)", D, Z1, D, [D, D]),
 ("Z-10", "PWE 1000 ml i.v. we wlewie 100 ml/h", "jednorazowo", Z1, D, [f"18:05 {P('piel_1')}", D]),
 ("Z-11", "Paracetamol 1 g w 100 ml roztworu gotowego do stosowania i.v. we wlewie 15 min co 6 h", "0:00, 6:00, 12:00, 18:00", Z1, D,
  [f"{D}; {D}; {D}; 18:05 {P('piel_1')}", f"0:05 {P('piel_2')}; {D}; {D}; {D}"]),
 ("Z-12", "Ketoprofen 100 mg w 100 ml 0,9% NaCl i.v. we wlewie 30 min co 12 h", "8:00, 20:00", Z1, D, [f"{D}; 20:05 {P('piel_2')}", D]),
 ("Z-13", "Morfina 10 mg s.c. doraźnie przy bólu", "doraźnie", Z1, D,
  [f"20:40 {P('piel_2')}", f"0:50 {P('piel_2')}"]),
 ("Z-14", "Ondansetron 4 mg i.v. doraźnie przy nudnościach, max 3 x dz.", "doraźnie", Z1, D, [D, D]),
 ("Z-15", "Enoksaparyna 40 mg s.c. 1 x dz.", "22:00", Z1, D, [f"22:05 {P('piel_2')}", D]),
 ("Z-16", "Tlen przez wąsy donosowe 2 l/min", D, Z1, f"11.05.2026 21:30 {L('lekarz_dyz_1')}", [D, D]),
 ("Z-17", "Cewnik Foleya, pomiar diurezy co 4 h", D, Z1, D, [D, D]),
]


def _signed(entry: str) -> bool:
    return "${" in entry or entry.endswith("[parafa]")


def g2_expect():
    """The checks of 3.4.4, row by row: due doses first (in day and hour order), then the
    per-entry checks, then the verbal-order check; the same rules as case 2's g2_expect."""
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
                checks_note=("no check at all: every due dose is given and signed, no verbal order; the "
                             "morphine order Z-13 has no maximum daily dose (dev.01), which is not a check of "
                             "the grammar"))


# ---------------------------------------------------------------- write
def build():
    """The whole grid-tables document of case 3, as a dict (written by build_grid_tables.py)."""
    g1rows, g1res = g1_expect()
    news = {r["head"]: dict(written=r["news2"], parts=r["news2_parts"]) for r in g1rows}
    return {
        "case_id": "case-03",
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
            "tables": [{"columns": [r["head"] for r in g1rows]}],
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
            "tables": [{"columns": G4_HEADS[:G4_SPLIT]}, {"columns": G4_HEADS[G4_SPLIT:]}],
            "columns": G4_HEADS, "rows": G4, "expected_parse": g4_expect(),
        },
    }
