"""Case 1: how each grid source is framed around its tables. The cells come only from
key/grid-tables.yaml; the frame lines from this file (s05, s06, s07, as step 4b1 wrote them)
or from key/writing-plan.yaml (s15, s17, as step 4b2 took them). Used by render_grids.py.
"""

import re

from layout import RULE, footer, page_head, table

PATIENT = "Pacjent: ${pacjent_nazwisko} ${pacjent_imie}     PESEL: ${pesel}"
UNIT = "Oddział Chirurgii Ogólnej"
HEADER_LABEL = "Data i godz."


def _quoted(note: str, start: str) -> str:
    """The single-quoted line of a plan note that starts with ``start``."""
    for m in re.finditer(r"'([^']*)'", note):
        if m.group(1).startswith(start):
            return m.group(1)
    raise SystemExit(f"plan note has no line starting {start!r}")


def _grid(sec: dict, heads: list[str]) -> list[str]:
    rows_of = {lab: dict(zip(sec["columns"], map(str, vals))) for lab, vals in sec["rows"].items()}
    return table([[HEADER_LABEL, *heads]] + [[lab] + [rows_of[lab][h] for h in heads] for lab in rows_of])


def s06(gt: dict, plan: dict) -> list[str]:
    g1 = gt["s06_karta_obserwacji"]
    cells = {c["head"]: c["cells"] for c in g1["columns"]}
    lines = [page_head(f"Strona 1 z {len(g1['tables'])}"), UNIT, "KARTA OBSERWACJI", PATIENT, RULE,
             f"Okres karty: {g1['okres_karty']}",
             f"Zlecona częstość pomiarów: {g1['zlecona_czestosc_pomiarow']}", ""]
    for k, t in enumerate(g1["tables"]):
        if k:
            lines += ["", page_head(f"Strona {k + 1} z {len(g1['tables'])}")]
        rows = [["Data i godz.", *t["columns"]]]
        rows += [[lab] + [cells[h][lab] for h in t["columns"]] for lab in g1["row_labels"]]
        lines += table(rows)
    return [*lines, RULE, footer("10:18")]


def s07(gt: dict, plan: dict) -> list[str]:
    g3 = gt["s07_karta_goraczkowa"]
    rows = [["Data i pora", *g3["columns"]]] + [[lab, *vals] for lab, vals in g3["rows"].items()]
    return ["KARTA GORĄCZKOWA", "[Transkrypcja karty papierowej]", PATIENT,
            f"Okres karty: {g3['okres_karty']}",
            f"Zlecona częstość pomiarów: {g3['zlecona_czestosc_pomiarow']}", "", *table(rows)]


def s05(gt: dict, plan: dict) -> list[str]:
    g2 = gt["s05_karta_zlecen"]
    hdr = g2["header"]
    rows = [hdr] + [[o["nr"], o["zlecenie"], o["godz_podania"], o["zlecono"], o["odstawiono"]]
                    + [o["days"][d] for d in hdr[5:]] for o in g2["orders"]]
    return [page_head("Strona 1 z 1"), UNIT, "KARTA ZLECEŃ LEKARSKICH", PATIENT, RULE,
            f"Okres karty: {g2['okres_karty']}", "", *table(rows), RULE, footer("10:16")]


def s15(gt: dict, plan: dict) -> list[str]:
    g4 = gt["s15_karta_przebiegu_znieczulenia"]
    t1, t2 = (_grid(g4, t["columns"]) for t in g4["tables"])
    p = plan["s15"]
    return [*p["header_lines"], *t1, "PRZEBIEG (cd.)", *t2, *p["text_lines_after"]]


def s17(gt: dict, plan: dict) -> list[str]:
    oa = gt["s17_karta_intensywnej_terapii"]
    note = plan["s17"]["note"]
    assert _quoted(note, "Okres karty: ") == "Okres karty: " + oa["okres_karty"]
    assert _quoted(note, "Zlecona częstość pomiarów: ") == (
        "Zlecona częstość pomiarów: " + oa["zlecona_czestosc_pomiarow"])
    return [plan["s17"]["title_as_written"], "[Transkrypcja karty papierowej]", PATIENT,
            _quoted(note, "Doba: "), _quoted(note, "Kolumny "), _quoted(note, "Okres karty: "),
            _quoted(note, "Zlecona częstość pomiarów: "), "", *_grid(oa, oa["columns"]),
            _quoted(note, "Bilans "), _quoted(note, "Podpis lekarza: ")]


# source id -> frame function; the file name comes from the manifest.
FRAMES = {"s05": s05, "s06": s06, "s07": s07, "s15": s15, "s17": s17}
