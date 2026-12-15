"""Run grid-parser-v1 on every grid source of a case and compare each field of
key/grid-tables.yaml's expected_parse with the result.

    scripts/casebuild/run check_grids case-01

Checks per file: no error and gaps not withheld; the report holds only the expected
notices; observation count; due rounds; missed rounds and not_measured gaps (spec, due,
window, bounding columns); entry delays per column, in the report and in the result's
structured entry_delays; longest intervals per parameter; corrections; unsigned columns;
illegible cells (added for case 2, step C2a); unknown labels; class rows; the order checks
of G2. Then every observation's span: text[start:end] == quote, and the quote is the whole cell (or the
whole entry of a G2 day cell) between its separators. Finally each missed round the key
plants (a defect with parser code missed_round) must be found.
Moved on 2026-10-27 (step 4f) from 04c-case1-tools/check_grids.py.
"""

import sys
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo

import caselib
import paths

from hugin.case.text import sha256_text
from hugin.grid.cells import GridText
from hugin.grid.timegrid import due_rounds

if len(sys.argv) != 2:
    raise SystemExit("usage: check_grids.py <case id or case directory>")
CASE = paths.case_dir(sys.argv[1])
GT = caselib.load_yaml(CASE / "key" / "grid-tables.yaml")
KEY = caselib.load_yaml(CASE / "key" / "key.yaml")
SECTIONS = {k.split("_")[0]: k for k, v in GT.items() if isinstance(v, dict) and "expected_parse" in v}
ZONE = ZoneInfo("Europe/Warsaw")
problems: list[str] = []


def need(cond: bool, msg: str) -> None:
    if not cond:
        problems.append(msg)


def fmt(dt: datetime) -> str:
    dt = dt.astimezone(ZONE)
    return f"{dt.day:02d}.{dt.month:02d}.{dt.year} {dt.hour}:{dt.minute:02d}"


def fmt_part(dt: datetime) -> str:
    dt = dt.astimezone(ZONE)
    return f"{dt.day:02d}.{dt.month:02d}.{dt.year} {'rano' if dt.hour < 12 else 'wieczór'}"


def label(o) -> str:
    return f"{o.parameter} [{o.unit}]" if o.unit else o.parameter


def line_col(text: str, offset: int) -> tuple[int, int]:
    line = text.count("\n", 0, offset) + 1
    return line, offset - (text.rfind("\n", 0, offset) + 1) + 1


def span_is_cell(text: str, start: int, end: int, g2: bool) -> bool:
    """The span is a whole cell: bounded by | (or ; in a G2 day cell) or the line's ends,
    with only spaces between, and no space or separator at its own ends."""
    quote = text[start:end]
    if quote != quote.strip() or "|" in quote:
        return False
    i = start - 1
    while i >= 0 and text[i] == " ":
        i -= 1
    j = end
    while j < len(text) and text[j] == " ":
        j += 1
    left_ok = i < 0 or text[i] in "|\n" or (g2 and text[i] == ";")
    right_ok = j >= len(text) or text[j] in "|\n" or (g2 and text[j] == ";")
    return left_ok and right_ok


def at(result, text, item):
    """The observation whose cell starts at a report item's line and column."""
    for o in result.observations:
        if line_col(text, o.cell.char_start) == (item.line, item.column):
            return o
    return None


case = caselib.case_input(CASE)
texts = {s.source_id: s.content for s in case.sources}
results = caselib.grid_results(case)
print("grid sources parsed:", ", ".join(results))
for sid, res in results.items():
    text = texts[sid]
    exp = GT[SECTIONS[sid]]["expected_parse"]
    obs = {o.observation_id: o for o in res.observations}
    g2 = res.convention == "G2"
    print(f"\n{sid} ({res.convention}): {len(res.observations)} observations, "
          f"{len(res.errors)} errors, gaps_withheld {res.gaps_withheld}")
    need(not res.errors, f"{sid}: errors {[(e.code, e.line) for e in res.errors]}")
    need(not res.gaps_withheld, f"{sid}: gaps withheld")
    need(len(res.observations) == exp["observations"],
         f"{sid}: observations {len(res.observations)} != {exp['observations']}")

    # report: only the expected notices
    codes = Counter(r.code for r in res.report)
    want = Counter()
    want["correction"] = len(exp.get("corrections") or [])
    want["unknown_label"] = len(exp.get("unknown_label") or [])
    want["unsigned"] = len(exp.get("unsigned") or [])
    want["entry_delay"] = len(exp.get("entry_delay_minutes") or {})
    want["illegible"] = len(exp.get("illegible") or [])
    print("   report:", dict(codes))
    need(+codes == +want, f"{sid}: report {dict(codes)} != expected {dict(+want)}")

    # due rounds, missed rounds, not_measured
    if "due" in exp:
        gtext = GridText(sid, text, sha256_text(text), ZONE)
        due = []
        for spec in res.specs:
            rounds = due_rounds(gtext, spec, res.period, 20_000) or []
            due += [(fmt_part if spec.every_minutes is None else fmt)(r.due) for r in rounds]
        print("   due:", due)
        need(due == [str(d) for d in exp["due"]], f"{sid}: due rounds differ: {due}")
    missed = [g for g in res.gaps if g.kind == "missed_round"]
    got_missed = [
        {
            "spec": res.specs[g.spec - 1].span.quote,
            "due": fmt(g.due),
            "window": [fmt(g.window_start), fmt(g.window_end)],
            "subtype": g.subtype,
            "last_column_before": g.before.time.as_written if g.before else None,
            "first_column_after": g.after.time.as_written if g.after else None,
        }
        for g in missed
    ]
    print("   missed_round:", got_missed)
    need(got_missed == (exp.get("missed_round") or []), f"{sid}: missed rounds differ")
    nm = [g for g in res.gaps if g.kind == "not_measured"]
    got_nm = [
        {
            "parameter": obs[g.observation_ids[0]].parameter,
            "due": fmt(g.due),
            "window": [fmt(g.window_start), fmt(g.window_end)],
            "columns": [obs[i].time.as_written for i in g.observation_ids],
        }
        for g in nm
    ]
    print("   not_measured:", got_nm)
    need(got_nm == (exp.get("not_measured") or []), f"{sid}: not_measured differs")
    others = [g.kind for g in res.gaps if g.kind not in ("missed_round", "not_measured")]
    need(not others, f"{sid}: other gaps {others}")

    # entry delays, by the column of their Wpisano cell
    if "entry_delay_minutes" in exp:
        delays = {}
        for item in res.report:
            if item.code == "entry_delay":
                o = at(res, text, item)
                delays[o.time.as_written if o else f"?{item.line}:{item.column}"] = item.minutes
        print("   entry delays:", list(delays.values()))
        need(delays == {str(k): v for k, v in exp["entry_delay_minutes"].items()},
             f"{sid}: entry delays differ: {delays}")
        # The structured delay the rendering prints (D11 (a), 2026-10-27) says the same.
        structured = {obs[d.observation_id].time.as_written: d.minutes for d in res.entry_delays}
        need(structured == {str(k): v for k, v in exp["entry_delay_minutes"].items()},
             f"{sid}: structured entry delays differ: {structured}")

    # longest intervals
    if "longest_interval_minutes" in exp:
        name = {o.parameter_id: o.parameter for o in res.observations if o.parameter_id}
        got_li = {name[x.parameter_id]: x.minutes for x in res.longest_intervals}
        exp_li = {str(k): v for k, v in exp["longest_interval_minutes"].items()}
        print("   longest intervals:", got_li)
        need(got_li == exp_li,
             f"{sid}: longest intervals differ: got {got_li} expected {exp_li}")

    # corrections
    got_corr = []
    for o in res.observations:
        for c in o.corrections:
            got_corr.append({
                **({"order": o.parameter, "cell": "Zlecenie"} if g2 else
                   {"column": o.time.as_written, "row": label(o)}),
                "earlier": c.value,
                **({} if g2 else {"current": o.value}),
                "reason": c.reason,
                "corrected_at": c.corrected_at.as_written if c.corrected_at else None,
                "corrected_by": c.corrected_by.as_written if c.corrected_by else None,
            })
    exp_corr = [{k: (str(v) if v is not None else None) for k, v in c.items() if k != "kind"}
                for c in exp.get("corrections") or []]
    print("   corrections:", got_corr)
    need(got_corr == exp_corr, f"{sid}: corrections differ: {got_corr} vs {exp_corr}")

    # unsigned columns, unknown labels, class rows
    uns = [at(res, text, r) for r in res.report if r.code == "unsigned"]
    got_uns = [o.time.as_written if o else "?" for o in uns]
    need(got_uns == [str(u) for u in exp.get("unsigned") or []], f"{sid}: unsigned {got_uns}")
    if uns:
        print("   unsigned columns:", got_uns)
    ill = [at(res, text, r) for r in res.report if r.code == "illegible"]
    got_ill = [{"column": o.time.as_written, "row": label(o)} if o else "?" for o in ill]
    need(got_ill == (exp.get("illegible") or []), f"{sid}: illegible cells {got_ill}")
    if ill:
        print("   illegible cells:", got_ill)
    unknown = sorted({o.parameter for o in res.observations if o.parameter_id is None and not g2})
    need(unknown == sorted(u["label"] for u in exp.get("unknown_label") or []),
         f"{sid}: unknown labels {unknown}")
    if unknown:
        print("   unknown labels:", unknown)
    if "class_rows" in exp:
        classes = sorted({o.parameter for o in res.observations
                          if o.parameter_id in ("par.lek", "par.wlew", "par.plyn", "par.wyd")})
        print("   class rows:", classes)
        need(classes == sorted(exp["class_rows"]), f"{sid}: class rows {classes}")

    # G2 order checks
    if g2:
        hours_of = {o.parameter: o.value for o in res.observations
                    if o.observation_id.endswith(".c2")}
        got_checks = []
        for k in res.order_checks:
            item = {"order": obs[k.order_id].parameter, "code": k.kind}
            if k.kind == "recorded_not_given":
                e = obs[k.observation_ids[0]]
                n = int(e.observation_id.split(".")[-1][1:])
                planned = [h.strip() for h in hours_of[item["order"]].split(",")][n - 1]
                day = caselib.DAY_HEADS[sid]
                col = int(e.observation_id.split(".")[3][1:])
                item |= {"planned": f"{day[col]} {planned}", "reason": k.reason.quote,
                         "entry_time": e.time.as_written}
            if k.kind == "not_executed":
                item["planned"] = fmt(k.due)
            if k.kind == "verbal_order":
                item["minutes"] = k.minutes
            got_checks.append(item)
        print("   order checks:", got_checks)
        need(got_checks == exp["checks"], f"{sid}: order checks differ: {got_checks}")

    # every observation's span is its cell
    bad = [o.observation_id for o in res.observations
           if text[o.cell.char_start:o.cell.char_end] != o.cell.quote
           or not span_is_cell(text, o.cell.char_start, o.cell.char_end, g2)]
    bad_time = [o.observation_id for o in res.observations
                if o.time.span and text[o.time.span.char_start:o.time.span.char_end] != o.time.span.quote]
    print(f"   spans equal to their cell: {len(res.observations) - len(bad)}/{len(res.observations)};"
          f" time spans matching: {len(res.observations) - len(bad_time)}/{len(res.observations)}")
    need(not bad, f"{sid}: spans not equal to their cell: {bad[:5]}")
    need(not bad_time, f"{sid}: time spans not matching: {bad_time[:5]}")

# the planted missed rounds: every defect of the key whose parser code is missed_round
planted = [d for d in KEY["defects"] if (d.get("parser") or {}).get("code") == "missed_round"]
for d in planted:
    p = d["parser"]
    found = [g for g in results[d["source"]].gaps if g.kind == "missed_round" and fmt(g.due) == p["due"]
             and g.subtype == p["subtype"]
             and [g.before.time.as_written, g.after.time.as_written] == p.get("bounding_columns", [
                 g.before.time.as_written, g.after.time.as_written])]
    print(f"\nplanted missed round {d['id']} ({d['source']} {p['due']}, {p['subtype']}):",
          "FOUND" if found else "NOT FOUND")
    need(len(found) == 1, f"{d['id']}: the planted missed round is not found")
print(f"PROBLEMS: {len(problems)}")
for p in problems:
    print("  -", p)
sys.exit(1 if problems else 0)
