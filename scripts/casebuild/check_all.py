"""Run every check of a case in order and print one line per check (the full output with
--verbose). Nothing is written: the build steps run in their --check mode.

    scripts/casebuild/run check_all case-01 [--verbose]
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    ("build_grid_tables", ["--check"]),  # grid-tables.yaml is what the data set gives
    ("render_grids", ["--check"]),       # the grid sources are what grid-tables.yaml gives
    ("fill_hashes", ["--check"]),        # the manifest's hashes match the sources
    ("fill_citations", ["--check"]),     # key.yaml's citations are what citations.yaml gives
    ("check_refs", []),                  # every key reference resolves (1.2)
    ("check_grids", []),                 # grid-parser-v1 gives expected_parse
    ("check_citations", []),             # every quote stands at its span, plus the control
    ("check_case", []),                  # loader, canary, V13, D13, V14 (1.1)
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("case", help="case id (case-01) or case directory")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    failed = 0
    for tool, extra in STEPS:
        run = subprocess.run([sys.executable, str(HERE / f"{tool}.py"), args.case, *extra],
                             capture_output=True, text=True, timeout=600, check=False)
        out = (run.stdout + run.stderr).strip()
        last = out.splitlines()[-1] if out else ""
        # check_refs skips its checks that need the research notes when none is set. Its
        # last line does not say so; this summary must.
        skipped = out.count("skipped (no research notes)")
        if tool == "check_refs" and skipped:
            last += f" ({skipped} checks skipped: HUGIN_NOTES_DIR is not set)"
        print(f"{'ok  ' if run.returncode == 0 else 'FAIL'} {tool:<18} {last}")
        if args.verbose or run.returncode:
            print("\n".join("     " + line for line in out.splitlines()))
        failed += run.returncode != 0
    print(f"checks: {len(STEPS)}; failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
