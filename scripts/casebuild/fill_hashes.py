"""Write content_sha256 of every source into a case's manifest, in the form the loader
checks (V5): sha256_text(render_source(raw, media_type)), the SHA-256 of the UTF-8 bytes of
the normalised text with the placeholders in it. The manifest's lines are edited in place,
so its comments and layout stay. With --check, write nothing and fail on a stale hash.

    scripts/casebuild/run fill_hashes case-01 [--check]
"""

import argparse
import re
import sys

import caselib
import paths

from hugin.case.text import sha256_text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("case", help="case id (case-01) or case directory")
    ap.add_argument("--check", action="store_true", help="compare only; write nothing")
    args = ap.parse_args()
    case = paths.case_dir(args.case)
    path = case / "manifest.yaml"
    hashes = {sid: sha256_text(t) for sid, t in caselib.rendered(case).items()}
    lines = path.read_text(encoding="utf-8").split("\n")
    current, stale, written = None, [], 0
    for i, line in enumerate(lines):
        m = re.match(r"^  - source_id: (\S+)$", line)
        if m:
            current = m.group(1)
        m = re.match(r'^(    content_sha256: )"([0-9a-f]{64})"$', line)
        if m:
            if m.group(2) != hashes[current]:
                stale.append(current)
            lines[i] = f'{m.group(1)}"{hashes[current]}"'
            written += 1
    if written != len(hashes):
        print(f"PROBLEM: {written} content_sha256 lines for {len(hashes)} sources")
        return 1
    if args.check:
        print(f"sources: {len(hashes)}; stale hashes: {stale or 'none'}")
        return 1 if stale else 0
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"sources: {len(hashes)}; hashes written: {written}; changed: {stale or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
