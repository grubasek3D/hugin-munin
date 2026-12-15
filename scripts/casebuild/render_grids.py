"""Render a case's grid sources from key/grid-tables.yaml in their full frames
(case<NN>/frames.py). With --check, write nothing and fail if a file differs.

    scripts/casebuild/run render_grids case-01 [--check]

After a render that changes a file, run fill_hashes and fill_citations (README).
"""

import argparse
import importlib
import sys
import unicodedata

import caselib
import paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("case", help="case id (case-01) or case directory")
    ap.add_argument("--check", action="store_true", help="compare only; write nothing")
    args = ap.parse_args()
    case = paths.case_dir(args.case)
    frames = importlib.import_module(f"{paths.case_module(case)}.frames")
    gt = caselib.load_yaml(case / "key" / "grid-tables.yaml")
    plan = {s["id"]: s for s in caselib.load_yaml(case / "key" / "writing-plan.yaml")["sources"]}
    files = {s["source_id"]: s["file"] for s in caselib.manifest(case)["sources"]}
    differ = 0
    for sid, frame in frames.FRAMES.items():
        text = unicodedata.normalize("NFC", "\n".join(frame(gt, plan)) + "\n")
        target = case / "sources" / files[sid]
        if args.check:
            same = target.read_text(encoding="utf-8") == text
            differ += not same
            print(f"{sid} {files[sid]}: {'identical' if same else 'DIFFERS'}")
        else:
            target.write_text(text, encoding="utf-8", newline="\n")
            print(f"{sid} {files[sid]}: written, {len(text)} code points")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
