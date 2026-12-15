"""Compare our LangGraph migration with the checkpointer's own DDL, without running it.

    python3.12 -I lgddl.py VENV MIGRATION.sql     # prints JSON; exit 1 if they differ

Reads ``MIGRATIONS`` from the installed ``langgraph/checkpoint/postgres/base.py`` with
``ast.literal_eval`` (nothing of the library is imported or run) and compares it, statement
by statement, with the block of our migration between ``-- BEGIN MIGRATIONS`` and
``-- END MIGRATIONS``. Whitespace is normalised and ``CONCURRENTLY`` is dropped from the
library's index statements: our migration makes the tables new and empty, inside one
transaction, where a concurrent index cannot be built (synthesis D, LangGraph note 3).
``--print`` shows the library's statements in that form, to update the migration after a
version bump.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import re
import sys
from pathlib import Path

BASE = "lib/python3.12/site-packages/langgraph/checkpoint/postgres/base.py"


def library_statements(venv: Path) -> list[str]:
    tree = ast.parse((venv / BASE).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "MIGRATIONS" for t in node.targets
        ):
            return [str(s) for s in ast.literal_eval(node.value)]
    raise ValueError("MIGRATIONS not found in base.py")


def normalise(statement: str) -> str:
    text = re.sub(r"--[^\n]*", "", statement)
    text = text.replace("CONCURRENTLY ", "")
    return re.sub(r"\s+", " ", text).strip().rstrip(";").strip()


def ours(migration: Path) -> list[str]:
    text = migration.read_text()
    block = text.split("-- BEGIN MIGRATIONS", 1)[1].split("-- END MIGRATIONS", 1)[0]
    return [normalise(s) for s in block.split(";") if normalise(s)]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("venv", type=Path)
    p.add_argument("migration", type=Path)
    p.add_argument("--print", action="store_true", dest="show")
    a = p.parse_args()
    lib = [normalise(s) for s in library_statements(a.venv)]
    if a.show:
        print(";\n".join(lib) + ";")
        return 0
    mine = ours(a.migration)
    same = lib == mine
    report = {
        "library_statements": len(lib),
        "migration_statements": len(mine),
        "identical": same,
        "diff": list(difflib.unified_diff(lib, mine, "library", "migration", lineterm=""))[:80],
    }
    print(json.dumps(report, indent=1))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
