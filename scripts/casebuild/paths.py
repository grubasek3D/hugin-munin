"""Where the case-building tools find things: every path comes from the repository root,
which is two levels above this file, or from a command-line argument. Nothing else in
scripts/casebuild/ names a path of its own.

Importing this module also puts ``app/backend`` on ``sys.path``, so that the tools use the
app's own loader, renderer and grid parser (read only; the tools never change app code).
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "app" / "backend"
TESTDATA = REPO / "testdata"
CASES = TESTDATA / "cases"
PROCEDURES = TESTDATA / "procedures"
VOCABULARIES = BACKEND / "hugin" / "case" / "vocabularies.yaml"
# Read-only research notes, outside the repository. There is no default location: the folder
# comes from this environment variable or from a tool's --research argument (see
# research_dir). Tools that can do without the notes skip the checks that need them.
NOTES_ENV = "HUGIN_NOTES_DIR"

if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))


def research_dir(arg: Path | None = None) -> Path | None:
    """The folder of the research notes, or ``None`` when none is given.

    The argument wins over ``HUGIN_NOTES_DIR``. A folder that was given but does not exist
    ends the tool with a message; an unset variable is not an error here, because the
    callers can skip the checks that need the notes and say so.
    """
    chosen = arg
    if chosen is None and os.environ.get(NOTES_ENV):
        chosen = Path(os.environ[NOTES_ENV])
    if chosen is None:
        return None
    chosen = chosen.expanduser()
    if not chosen.is_dir():
        raise SystemExit(f"the research notes folder {str(chosen)!r} does not exist (set {NOTES_ENV})")
    return chosen


def case_dir(arg: str) -> Path:
    """A case given by its id (``case-01``) or by a path to its directory."""
    path = Path(arg)
    if path.is_dir():
        return path.resolve()
    named = CASES / arg
    if named.is_dir():
        return named
    raise SystemExit(f"no case directory {arg!r} (looked in {CASES})")


def case_module(case: Path) -> str:
    """The package of case-specific build data: ``case-01`` -> ``case01``."""
    return case.name.replace("-", "")


def shown(path) -> str:
    """The path relative to the repository when it is inside it, as given otherwise."""
    p = Path(path)
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)
