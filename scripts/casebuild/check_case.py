"""The closing checks of package 1.1 for one case, on the case as it is on disk.

    scripts/casebuild/run check_case case-01

  1. load_case succeeds: the manifest validates, every hash matches (V5), the placeholders
     in the sources are exactly canary_placeholders, and no V15 warning;
  2. canary markers (data-handling rule, hugin/case/canary.py): fresh HM-CANARY- markers
     replace every placeholder, the marked case validates with new hashes, every marker is
     in it, no "${" is left, and V13 keeps placeholders and markers out of every field
     other than content;
  3. D13: the manifest holds none of the key's triage, admission, transfer, death or
     resuscitation times, no record source has written_at, and there is no known_frame;
  4. V14: while loading, the loader opens nothing under key/ (an audit hook records every
     open and directory listing).
Moved on 2026-10-27 (step 4f) from 04c-case1-tools/check_case.py.
"""

import logging
import os
import sys

import caselib
import paths

from hugin.case.canary import fresh_markers, substitute_markers
from hugin.case.loader import load_case
from hugin.case.manifest import oversized_sources
from hugin.case.text import MARKER_PREFIX, identity_problem, placeholders_in, sha256_text

problems: list[str] = []
warnings: list[str] = []


class Catch(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        warnings.append(record.getMessage())


logging.getLogger("hugin.case.loader").addHandler(Catch())

opened: list[str] = []


def audit(event: str, args: tuple) -> None:
    if event in ("open", "os.listdir", "os.scandir") and isinstance(args[0], str | bytes):
        opened.append(os.fsdecode(args[0]))


sys.addaudithook(audit)

if len(sys.argv) != 2:
    raise SystemExit("usage: check_case.py <case id or case directory>")
CASE = paths.case_dir(sys.argv[1])
KEY = caselib.load_yaml(CASE / "key" / "key.yaml")
KEY_FILES = {"key", *(p.name for p in (CASE / "key").iterdir())}

# 1 + 4: load, recording every open
opened.clear()
case = load_case(CASE)
names = list(opened)
print(f"load_case: {case.case_id}, {len(case.sources)} sources, "
      f"{sum(len(s.content) for s in case.sources)} code points, V15 warnings: {len(warnings)}")
print("  hashes match the content:", all(sha256_text(s.content) == s.content_sha256 for s in case.sources))
big = max(case.sources, key=lambda s: len(s.content))
print(f"  largest source {big.source_id}: {len(big.content)} code points; oversized: {list(oversized_sources(case))}")
key_opens = [n for n in names if os.path.basename(n) in KEY_FILES or "key/" in n]
print(f"V14: opens and listings during load_case: {len(names)}; under key/: {key_opens}")
print("  names opened:", sorted(set(n for n in names if not n.startswith("/usr") and ".venv" not in n)))
if key_opens:
    problems.append(f"V14: the loader opened {key_opens}")

# 2: canary markers
used = set().union(*(placeholders_in(s.content) for s in case.sources))
declared = set(case.canary_placeholders)
print(f"canary placeholders: declared {len(declared)}, used {len(used)}, equal: {used == declared}")
if used != declared:
    problems.append("placeholders used differ from canary_placeholders")
markers = fresh_markers(case)
marked = substitute_markers(case, markers)
text = "\n".join(s.content for s in marked.sources)
missing = [n for n, m in markers.items() if m not in text]
left = text.count("${")
occurrences = sum(text.count(m) for m in markers.values())
changed = sum(1 for a, b in zip(case.sources, marked.sources) if a.content_sha256 != b.content_sha256)
print(f"  markers: {len(markers)} distinct {MARKER_PREFIX}<uuid4>; in the marked case {occurrences} occurrences;"
      f" missing {len(missing)}; '${{' left: {left}; sources with a new hash: {changed}/{len(case.sources)}")
if missing or left:
    problems.append("markers missing or placeholders left in the marked case")
fields = marked.model_dump(exclude={"sources": {"__all__": {"content", "content_sha256"}}})
flat = []


def walk(v, path):
    if isinstance(v, str):
        flat.append((path, v))
    elif isinstance(v, dict):
        for k, x in v.items():
            walk(x, f"{path}.{k}")
    elif isinstance(v, list | tuple):
        for i, x in enumerate(v):
            walk(x, f"{path}[{i}]")


walk(fields, "case")
leaks = [(p, identity_problem(v)) for p, v in flat if identity_problem(v)]
print(f"  V13: strings outside content checked: {len(flat)}; with a placeholder, marker or PESEL-like run: {len(leaks)}")
if leaks:
    problems.append(f"V13: {leaks[:3]}")

# 3: D13 — no admission, transfer or death time in the manifest
raw = (CASE / "manifest.yaml").read_text(encoding="utf-8")
times = caselib.manifest_times(raw)
forbidden = caselib.d13_times(KEY)
hits = sorted(times & forbidden)
record_written = [s.source_id for s in case.sources if s.source_kind == "record" and s.written_at]
print(f"D13: clock times in the manifest: {sorted(times, key=lambda t: (len(t), t))}")
print(f"  key times of triage, admission, transfer, death and resuscitation: {len(forbidden)};"
      f" in the manifest: {hits}; record sources with written_at: {record_written};"
      f" known_frame field: {'known_frame' in raw}")
if hits or record_written or "known_frame" in raw:
    problems.append("D13: the manifest holds an admission, transfer or death time")

print(f"PROBLEMS: {len(problems)}")
for p in problems:
    print("  -", p)
sys.exit(1 if problems else 0)
