"""Check every citation of a case's answer key with the app's citation checker (hugin.cite,
citation-checker-v1), then run a control: the same check on a copy of the key with seven
planted errors must report each.

    scripts/casebuild/run check_citations case-01

For every citation of every fact, deviation, defect, time disagreement and trap: it is a
valid TextSpan (offsets, a quote of the right length, NFC); then hugin.cite.check_spans runs
span checks 1 to 5 on the case as the loader gives it, and reports a code: its source is one
of the case (unknown_source), the quote stands at its offsets (not_at_offsets) with its
prefix and suffix around it (context_mismatch), and on a grid source it is a cell, a G2
entry, a key line or within a text line, or inside one cell, the key's "sub" form
(grid_not_a_cell). The text of render_source read from the files must equal the loader's
content. Coverage, kept here: every item has a citation; every source a fact or deviation
lists is cited; a defect's own source is cited; every reading of a time disagreement has its
source cited ("all electronic printouts": every printout); and the as_written of a reading
(unless elided with "...") stands verbatim in its source.

Moved on 2026-10-27 (step 4f) from 04c-case1-tools/check_citations.py. The span check moved
onto hugin.cite on 2026-10-27 (step C2); app/backend/tests/test_case_01.py keeps the old
check for a parity test until it is removed.
"""

import argparse
import copy
import sys
from collections import Counter

import caselib
import paths
from pydantic import ValidationError

from hugin.case.loader import load_case
from hugin.case.manifest import CaseInput
from hugin.case.values import TextSpan
from hugin.cite import CitationReport, InputResult, OwnedSpan, check_spans

type Place = tuple[str, int]  # an item's id and the 1-based index of one of its citations


def key_spans(key: dict) -> tuple[list[OwnedSpan], dict[Place, str]]:
    """Every citation of the key that is a TextSpan, as an owned span: its owner is the item's
    id, its index its place among the item's citations. And why each other one is not."""
    spans: list[OwnedSpan] = []
    invalid: dict[Place, str] = {}
    for group in caselib.GROUPS:
        for item in key[group]:
            for n, c in enumerate(item.get("citations") or [], 1):
                try:
                    span = TextSpan.model_validate(c)
                except ValidationError as exc:
                    invalid[item["id"], n] = f"not a TextSpan ({exc.errors()[0]['msg']})"
                    continue
                spans.append(OwnedSpan(owner=item["id"], index=n, span=span, role="key_citation"))
    return spans, invalid


def span_failures(key: dict, case: CaseInput) -> tuple[InputResult, dict[Place, str]]:
    """The span check of the key: hugin.cite's result, and every citation that failed it,
    with the code (and source) or why it is not a TextSpan."""
    spans, failed = key_spans(key)
    result = check_spans(case, spans)
    failed |= {(f.owner, f.index): f"{f.source_id} {f.code}" for f in result.failures}
    return result, failed


def check(key: dict, case: CaseInput, printouts: set[str], verbose: bool = False) -> list[str]:
    texts = {s.source_id: case.content_of(s.source_id) for s in case.sources}
    result, failed = span_failures(key, case)
    problems: list[str] = []
    counts: Counter = Counter()
    per_source: Counter = Counter()
    unique = repeated = 0
    verbatim = [0, 0]
    for group in caselib.GROUPS:
        for item in key[group]:
            iid = item["id"]
            cits = item.get("citations") or []
            if not cits:
                problems.append(f"{iid}: no citation")
            cited = set()
            for n, c in enumerate(cits, 1):
                if (iid, n) in failed:
                    problems.append(f"{iid} #{n}: {failed[iid, n]}")
                    continue
                cited.add(c["source_id"])
                counts[group] += 1
                per_source[c["source_id"]] += 1
                if texts[c["source_id"]].count(c["quote"]) == 1:
                    unique += 1
                else:
                    repeated += 1
            if group in ("facts", "deviations"):
                problems += [f"{iid}: source {s} listed but not cited" for s in item["sources"] if s not in cited]
            if group == "defects" and item["source"] not in cited:
                problems.append(f"{iid}: its source {item['source']} is not cited")
            if group == "time_disagreements":
                for r in item["readings"]:
                    every = r["source"].startswith("all")
                    if not (printouts if every else {r["source"]}) <= cited:
                        problems.append(f"{iid}: reading from {r['source']} not cited")
                    if not every and "..." not in r["as_written"]:
                        verbatim[1] += 1
                        if r["as_written"] in texts[r["source"]]:
                            verbatim[0] += 1
                        else:
                            problems.append(f"{iid}: as_written {r['as_written']!r} not in {r['source']}")
    if verbose:
        print(CitationReport(case_id=case.case_id, inputs=(result,)).render())
        print("citations by kind:", dict(counts), "total:", sum(counts.values()))
        print("items:", {g: len(key[g]) for g in caselib.GROUPS}, "items without a citation:",
              sum(1 for g in caselib.GROUPS for i in key[g] if not i.get("citations")))
        print(f"quotes unique in their source: {unique}; occurring more than once (the offsets pick one): {repeated}")
        print("sources cited:", len(per_source), "of", len(texts), dict(sorted(per_source.items())))
        print(f"time-disagreement readings whose as_written stands verbatim in its source: {verbatim[0]}/{verbatim[1]}")
    return problems


def plant_errors(key: dict, texts: dict[str, str]) -> tuple[dict, list[str]]:
    """A copy of the key with seven errors, each in a different item; and the prefixes of
    the problems the check must report for them, with the code where hugin.cite gives one.

    Errors 2 and 3 go into the first deviation and the first defect. A key with no
    deviation or no defect (case 6, the case without any deviation, plants neither) takes
    them in facts instead: the last facts that no other error uses."""
    broken = copy.deepcopy(key)
    facts, devs, dfts = broken["facts"], broken["deviations"], broken["defects"]
    tds, traps = broken["time_disagreements"], broken["traps"]
    expect = []
    f6 = next(f for f in facts[1:] if len(set(f["sources"])) > 1)  # the fact of error 6
    spare = [f for f in reversed(facts[1:]) if f is not f6 and f.get("citations")]
    c = facts[0]["citations"][0]  # 1. offsets shifted by one
    c["char_start"] += 1
    c["char_end"] += 1
    expect.append(f"{facts[0]['id']} #1: {c['source_id']} not_at_offsets")
    item = devs[0] if devs else spare.pop(0)
    c = item["citations"][0]  # 2. one character of the quote changed
    c["quote"] = ("x" if c["quote"][0] != "x" else "y") + c["quote"][1:]
    expect.append(f"{item['id']} #1: {c['source_id']} not_at_offsets")
    d = dfts[0] if dfts else spare.pop(0)  # 3. the wrong source
    c = d["citations"][0]
    c["source_id"] = next(s for s in texts if s != c["source_id"])
    expect.append(f"{d['id']} #1: {c['source_id']} not_at_offsets")
    t = next(t for t in tds if len(t["citations"]) > 1)  # 4. a span one longer than its quote
    t["citations"][1]["char_end"] += 1
    expect.append(f"{t['id']} #2: not a TextSpan")
    traps[0]["citations"] = []  # 5. an item left without citations
    expect.append(f"{traps[0]['id']}: no citation")
    f = f6  # 6. a listed source uncited
    last = f["sources"][-1]
    f["citations"] = [c for c in f["citations"] if c["source_id"] != last]
    expect.append(f"{f['id']}: source {last}")
    t2 = next(x for x in tds if x is not t and any(len(c["quote"]) > 3 for c in x["citations"]))
    n, c = next((n, c) for n, c in enumerate(t2["citations"], 1) if len(c["quote"]) > 3)
    c["quote"] = c["quote"][::-1] if c["quote"][::-1] != c["quote"] else "#" * len(c["quote"])
    expect.append(f"{t2['id']} #{n}: {c['source_id']} not_at_offsets")  # 7. same length, not the text
    return broken, expect


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("case", help="case id (case-01) or case directory")
    args = ap.parse_args()
    case = paths.case_dir(args.case)
    key = caselib.load_yaml(case / "key" / "key.yaml")
    files = caselib.rendered(case)
    loaded = load_case(case)
    printouts = caselib.printouts(caselib.manifest(case))
    same = files == {s.source_id: s.content for s in loaded.sources}
    print("render_source of the files equals the loader's content:", same)
    problems = check(key, loaded, printouts, verbose=True)
    if not same:
        problems.append("the rendered files and the loader's content differ")
    print(f"PROBLEMS: {len(problems)}")
    for p in problems:
        print("  -", p)
    broken, expect = plant_errors(key, files)
    control = check(broken, loaded, printouts)
    print(f"\nCONTROL (7 planted errors): {len(control)} problems reported")
    for p in control:
        print("  -", p)
    missed = [e for e in expect if not any(p.startswith(e) for p in control)]
    print("control: every planted error reported" if not missed else f"control: MISSED {missed}")
    return 1 if problems or missed else 0


if __name__ == "__main__":
    sys.exit(main())
