"""Write a case's key/grid-tables.yaml from its grid data set (case<NN>/grid_data.py):
every cell of the grid sources and the parse grid-parser-v1 must give. With --check, write
nothing and fail if the file differs from what the data set gives.

    scripts/casebuild/run build_grid_tables case-01 [--check]
"""

import argparse
import importlib
import sys

import paths
import yaml


def render(case) -> str:
    data = importlib.import_module(f"{paths.case_module(case)}.grid_data")
    body = yaml.safe_dump(data.build(), allow_unicode=True, sort_keys=False, width=200)
    return data.HEADER + body


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("case", help="case id (case-01) or case directory")
    ap.add_argument("--check", action="store_true", help="compare only; write nothing")
    args = ap.parse_args()
    case = paths.case_dir(args.case)
    target = case / "key" / "grid-tables.yaml"
    text = render(case)
    if args.check:
        same = target.read_text(encoding="utf-8") == text
        print(f"{paths.shown(target)}: {'up to date' if same else 'DIFFERS from the data set'}")
        return 0 if same else 1
    target.write_text(text, encoding="utf-8")
    print(f"wrote {paths.shown(target)} ({len(text)} code points)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
