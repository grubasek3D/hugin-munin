"""Generate the citations of a case's answer key from key/citations.yaml, its one source of
truth, and write them into key/key.yaml. With --check, write nothing and fail if key.yaml's
citations are not what citations.yaml and the current sources give.

    scripts/casebuild/run fill_citations case-01 [--check]

Each entry of citations.yaml (forms in its header) is resolved on the text the loader gives
(render_source, D6) into {source_id, char_start, char_end, quote}, plus a section_hint for a
grid cell, and validated as hugin.case.values.TextSpan. A quote must occur exactly once in
its source unless the entry names its occurrence; a grid cell's span comes from
grid-parser-v1. key.yaml's lines are edited in place, so its comments and layout stay: the
"citations:" block of each fact, deviation, defect and time disagreement (added at the end
of an item that has none), and each trap in block style with its sources and citations.
Moved on 2026-10-27 (step 4f) from 04c-case1-tools/fill_citations.py.
"""

import argparse
import json
import re
import sys

import caselib
import paths

from hugin.case.loader import CaseLoadError, load_case
from hugin.case.values import TextSpan

ITEM = re.compile(r"^  - id: (\S+)$")
TRAP_FLOW = re.compile(r"^  - \{id: (trap\.\d+), ")
END_OF_ITEM = re.compile(r"^(  - |  #|\S)")


class Resolver:
    def __init__(self, case_path) -> None:
        try:
            case = load_case(case_path)
        except CaseLoadError as exc:
            raise SystemExit(f"the case does not load ({exc}); run fill_hashes first if a source changed") from exc
        self.texts = {s.source_id: s.content for s in case.sources}
        self.results = caselib.grid_results(case)
        self.problems: list[str] = []

    def span(self, sid: str, start: int, end: int, hint: str | None = None) -> dict:
        d = {"source_id": sid, "char_start": start, "char_end": end,
             "quote": self.texts[sid][start:end]}
        if hint:
            d["section_hint"] = hint
        TextSpan.model_validate(d)
        return d

    @staticmethod
    def occurrences(text: str, quote: str) -> list[int]:
        found, i = [], text.find(quote)
        while i >= 0:
            found.append(i)
            i = text.find(quote, i + 1)
        return found

    def pick(self, item: str, sid: str, hits: list[tuple[int, int]], ref: dict):
        n = ref.get("n")
        if n is None and len(hits) != 1:
            self.problems.append(f"{item}: {sid}: {len(hits)} occurrences of {ref}")
            return None
        if n is not None and not 1 <= n <= len(hits):
            self.problems.append(f"{item}: {sid}: occurrence {n} of {len(hits)} in {ref}")
            return None
        return hits[(n or 1) - 1]

    @staticmethod
    def hint(res, o, column: str, entry: int | None) -> str:
        if res.convention == "G2":
            return f"{o.parameter} | {column}" + (f" | wpis {entry}" if entry else "")
        row = f"{o.parameter} [{o.unit}]" if o.unit else o.parameter
        return f"{row} | {o.time.as_written}"

    def resolve(self, item: str, ref: dict) -> list[dict]:
        sid = ref["s"]
        if ref.get("all"):
            return [self.span(s, m.start(), m.end())
                    for s, t in self.texts.items() for m in re.finditer(ref["re"], t)]
        if sid not in self.texts:
            self.problems.append(f"{item}: unknown source {sid}")
            return []
        text = self.texts[sid]
        if "row" in ref:
            res = self.results[sid]
            if ref["col"] == "*":
                return [self.span(sid, o.cell.char_start, o.cell.char_end,
                                  self.hint(res, o, o.time.as_written, None))
                        for o in res.observations if o.parameter == ref["row"]]
            try:
                o = caselib.find_cell(res, str(ref["row"]), str(ref["col"]), ref.get("e"))
            except LookupError as exc:
                self.problems.append(f"{item}: {exc}")
                return []
            start, end = o.cell.char_start, o.cell.char_end
            if "sub" in ref:
                at = self.occurrences(o.cell.quote, ref["sub"])
                if len(at) != 1:
                    self.problems.append(f"{item}: {sid}: {len(at)} occurrences of {ref['sub']!r} in the cell")
                    return []
                start, end = start + at[0], start + at[0] + len(ref["sub"])
            return [self.span(sid, start, end, self.hint(res, o, str(ref["col"]), ref.get("e")))]
        if "q" in ref:
            hits = [(i, i + len(ref["q"])) for i in self.occurrences(text, ref["q"])]
        else:
            hits = [(m.start(), m.end()) for m in re.finditer(ref["re"], text)]
        chosen = self.pick(item, sid, hits, ref)
        return [self.span(sid, *chosen)] if chosen else []


def emit(c: dict, indent: str) -> str:
    fields = ", ".join(
        f"{k}: {json.dumps(v, ensure_ascii=False) if isinstance(v, str) and k != 'source_id' else v}"
        for k, v in c.items())
    return f"{indent}- {{{fields}}}"


def block(cits: list[dict]) -> list[str]:
    return ["    citations:"] + [emit(c, "      ") for c in cits]


def write_key(key_text: str, key_data: dict, resolved: dict[str, list[dict]]) -> tuple[str, dict]:
    """key.yaml with every resolved item's citations replaced; and how many each got."""
    traps = {t["id"]: t for t in key_data.get("traps", [])}
    lines = key_text.split("\n")
    out: list[str] = []
    written: dict[str, int] = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        m_trap = TRAP_FLOW.match(line)
        m = ITEM.match(line)
        iid = m_trap.group(1) if m_trap else m.group(1) if m else None
        if iid is None or iid not in resolved:
            out.append(line)
            i += 1
            continue
        j = i + 1
        if not m_trap:
            while j < len(lines) and not END_OF_ITEM.match(lines[j]):
                j += 1
        body = [] if m_trap else lines[i + 1:j]
        kept, k = [], 0
        while k < len(body):
            if body[k].startswith("    citations:"):
                k += 1
                while k < len(body) and body[k].startswith("      - "):
                    k += 1
                continue
            if iid.startswith("trap.") and body[k].startswith("    sources:"):
                k += 1
                continue
            kept.append(body[k])
            k += 1
        blanks = []
        while kept and not kept[-1].strip():
            blanks.append(kept.pop())
        cits = resolved[iid]
        if m_trap:
            out += [f"  - id: {iid}", f"    what: {json.dumps(traps[iid]['what'], ensure_ascii=False)}"]
        else:
            out.append(line)
        out += kept
        if iid.startswith("trap."):
            out.append(f"    sources: [{', '.join(dict.fromkeys(c['source_id'] for c in cits))}]")
        out += block(cits) + blanks
        written[iid] = len(cits)
        i = j
    return "\n".join(out), written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("case", help="case id (case-01) or case directory")
    ap.add_argument("--check", action="store_true", help="compare only; write nothing")
    args = ap.parse_args()
    case = paths.case_dir(args.case)
    key_path = case / "key" / "key.yaml"
    spec = caselib.load_yaml(case / "key" / "citations.yaml")
    r = Resolver(case)
    # A group may be empty (case 6 has no deviation and no defect): "deviations: {}" or null.
    resolved = {item: [c for ref in refs for c in r.resolve(item, ref)]
                for group in spec.values() for item, refs in (group or {}).items()}
    if r.problems:
        print(f"PROBLEMS: {len(r.problems)}")
        for p in r.problems:
            print("  -", p)
        return 1
    key_text = key_path.read_text(encoding="utf-8")
    new_text, written = write_key(key_text, caselib.load_yaml(key_path), resolved)
    missing = sorted(set(resolved) - set(written))
    key_items = {i["id"] for g in caselib.GROUPS for i in caselib.load_yaml(key_path).get(g) or []}
    unspecified = sorted(key_items - set(resolved))
    print(f"items: {len(written)}; citations: {sum(written.values())}; "
          f"in citations.yaml but not in the key: {missing or 'none'}; "
          f"key items with no entry in citations.yaml: {unspecified or 'none'}")
    if missing or unspecified:
        return 1
    if args.check:
        same = new_text == key_text
        print("key.yaml citations:", "up to date" if same else "STALE (run fill_citations)")
        return 0 if same else 1
    key_path.write_text(new_text, encoding="utf-8")
    print(f"wrote {paths.shown(key_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
