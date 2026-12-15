"""Read testdata/procedures/ST-*.md: the YAML front matter and the clauses. A clause is a
paragraph that starts with its printed number ("5.2. "); its id is <code>.<number>
(ST-PR-01.5.2). Moved on 2026-10-27 (step 4f) from 04a-case1-tools/procs.py.
"""

import re
from pathlib import Path

import yaml

CLAUSE = re.compile(r"^(\d+(?:\.\d+)+)\.\s")
HEAD = re.compile(r"^(#{1,3})\s")


def parse(path: Path) -> tuple[dict, list[tuple[str, str]]]:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise SystemExit(f"{path.name}: no front matter")
    fm_end = text.index("\n---\n", 4)
    fm = yaml.safe_load(text[4:fm_end])
    clauses = []
    for para in re.split(r"\n\s*\n", text[fm_end + 5:]):
        first = para.strip().split("\n")[0]
        m = CLAUSE.match(first)
        if m:
            clauses.append((f"{fm['code']}.{m.group(1)}", para.strip()))
        elif first and not HEAD.match(first):
            raise SystemExit(f"{path.name}: paragraph is neither heading nor clause: {first[:60]}")
    return fm, clauses


def all_clauses(root: Path) -> dict[str, tuple[str, str]]:
    """clause id -> (file name, clause text), for every ST-*.md under ``root``."""
    out: dict[str, tuple[str, str]] = {}
    for p in sorted(root.glob("ST-*.md")):
        for cid, txt in parse(p)[1]:
            if cid in out:
                raise SystemExit(f"duplicate clause id {cid}")
            out[cid] = (p.name, txt)
    return out
