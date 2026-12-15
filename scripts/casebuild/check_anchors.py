"""Check that every verbatim anchor of a case's writing plan stands in its source exactly once.

    scripts/casebuild/run check_anchors case-02 [--require-all]

The writing plan (key/writing-plan.yaml) gives the writers of part B the sentences the key's
citations will quote: a source's "anchors" and "header_anchors", and per entry, part or
sheet its "header", "approval", "text_verbatim" and "anchors". This tool reads each source
as the loader renders it (render_source: NFC, \\n, an .eml decoded) and reports every anchor
that is missing or occurs more than once. A source whose file does not exist yet is listed
and skipped, unless --require-all is given. Nothing is written.

Added on 2026-11-14 (step C2a) for case 2, so that the writers (C2b1, C2b2) and the
citation step (C2c) can check the documents against the plan before any citation exists.
It is not part of check_all.
"""

import argparse
import sys

import caselib
import paths

from hugin.case.text import render_source

TEXT_KEYS = ("header", "approval", "text_verbatim")
LIST_KEYS = ("anchors", "header_anchors")
NESTED = ("entries", "parts", "sheets")


def anchors_of(plan: dict) -> list[str]:
    """Every verbatim string a plan entry asks for, in plan order, without repeats."""
    found: list[str] = []

    def take(block: dict) -> None:
        for k in LIST_KEYS:
            found.extend(block.get(k) or [])
        for k in TEXT_KEYS:
            value = block.get(k)
            if isinstance(value, str) and value != "none":
                found.append(value)

    take(plan)
    for k in NESTED:
        for block in plan.get(k) or []:
            if isinstance(block, dict):  # case 1 also lists plain strings under these keys
                take(block)
    return list(dict.fromkeys(found))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("case", help="case id (case-02) or case directory")
    ap.add_argument("--require-all", action="store_true", help="a source not written yet is a problem")
    args = ap.parse_args()
    case = paths.case_dir(args.case)
    plan = caselib.load_yaml(case / "key" / "writing-plan.yaml")
    manifest = {s["source_id"]: s for s in caselib.manifest(case)["sources"]}
    problems, checked, waiting = [], 0, []
    for entry in plan["sources"]:
        sid = entry["id"]
        wanted = anchors_of(entry)
        if not wanted:
            continue
        source = manifest[sid]
        path = case / "sources" / source["file"]
        if not path.is_file():
            waiting.append(sid)
            continue
        text = render_source(path.read_bytes(), source.get("media_type", "text/plain"))
        for anchor in wanted:
            checked += 1
            n = text.count(anchor)
            if n != 1:
                problems.append(f"{sid}: {'missing' if n == 0 else f'{n} times'}: {anchor[:90]}")
    if args.require_all:
        problems += [f"{sid}: not written" for sid in waiting]
    print("anchors checked:", checked, "| sources not written yet:", ", ".join(waiting) or "none")
    print("PROBLEMS:", len(problems))
    for p in problems:
        print("  -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
