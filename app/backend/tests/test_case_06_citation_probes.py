"""Case 6 (no deviation): every item of the key stands in a source. ``check_citations`` (the
build-time checker of ``scripts/casebuild``) says so for the case as it is; these tests plant errors
of their own in a copy of the case, in ``tmp_path``, and require the checkers to refuse each of
them: a span moved, a quote altered in its case or its space, a source that does not exist, a
span past the end of the text, a missing citation, a source edited after its citations were
made. They also pin that a quote found twice in its source is only ever a grid cell.
"""

import copy
import importlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from hugin.case import load_case
from hugin.case.loader import CaseLoadError
from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

CASE = REPO_ROOT / "testdata" / "cases" / "case-06"
CASEBUILD = REPO_ROOT / "scripts" / "casebuild"
PARTS = ("facts", "time_disagreements", "traps")  # deviations and defects are empty here


def run(tool: str, case_dir: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 (our script, fixed argv)
        [sys.executable, str(CASEBUILD / f"{tool}.py"), str(case_dir), *args],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        cwd=case_dir.parent,
    )


@pytest.fixture
def case_copy(tmp_path) -> Path:
    target = tmp_path / "case-06"
    shutil.copytree(CASE, target)
    return target


@pytest.fixture(scope="module")
def harness():
    """``scripts/casebuild/check_citations.py``, the build-time checker of the key."""
    sys.path.insert(0, str(CASEBUILD))
    try:
        return importlib.import_module("check_citations")
    finally:
        sys.path.remove(str(CASEBUILD))


@pytest.fixture(scope="module")
def case():
    return load_case(CASE)


@pytest.fixture(scope="module")
def key() -> dict:
    return yaml.safe_load((CASE / "key" / "key.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def printouts(harness) -> set[str]:
    return harness.caselib.printouts(harness.caselib.manifest(CASE))


def problems_after(harness, case, printouts, key: dict, change) -> list[str]:
    broken = copy.deepcopy(key)
    change(broken)
    return harness.check(broken, case, printouts)


def first_citation(key: dict, part: str = "facts", item: int = 5) -> dict:
    return key[part][item]["citations"][0]


def test_the_untouched_key_has_no_problem(harness, case, printouts, key):
    assert harness.check(key, case, printouts) == []


NBSP = "\u00a0"


@pytest.mark.parametrize(
    ("label", "change"),
    [
        (
            "span moved one code point",
            lambda c: c.update(char_start=c["char_start"] + 1, char_end=c["char_end"] + 1),
        ),
        (
            "quote in the wrong letter case",
            lambda c: c.update(quote=c["quote"][0].swapcase() + c["quote"][1:]),
        ),
        (
            "a space of the quote replaced by a no-break space",
            lambda c: c.update(quote=c["quote"].replace(" ", NBSP, 1)),
        ),
        (
            "last letter replaced",
            lambda c: c.update(quote=c["quote"][:-1] + ("x" if c["quote"][-1] != "x" else "y")),
        ),
        (
            "the span points to another source",
            lambda c: c.update(source_id="s17" if c["source_id"] != "s17" else "s16"),
        ),
        (
            "span past the end of the text",
            lambda c: c.update(char_start=10**6, char_end=10**6 + len(c["quote"])),
        ),
        ("span with no length", lambda c: c.update(char_end=c["char_start"])),
        ("span reversed", lambda c: c.update(char_start=c["char_end"], char_end=c["char_start"])),
        ("a quote with a space in front", lambda c: c.update(quote=" " + c["quote"])),
    ],
)
def test_a_planted_error_in_a_citation_is_reported_for_its_item(
    harness, case, printouts, key, label, change
):
    item = key["facts"][5]["id"]
    found = problems_after(harness, case, printouts, key, lambda k: change(first_citation(k)))
    assert [p for p in found if p.startswith(f"{item} #1")], (label, found)


def test_a_citation_naming_a_source_the_case_does_not_have_is_refused(
    harness, case, printouts, key
):
    def change(k):
        first_citation(k).update(source_id="s99")

    try:
        found = problems_after(harness, case, printouts, key, change)
    except (KeyError, ValueError, ValidationError):
        return  # refused by raising: the checker does not pass it
    assert found, "an unknown source passed the check"


@pytest.mark.parametrize("part", PARTS)
def test_an_item_stripped_of_its_citations_is_reported(harness, case, printouts, key, part):
    item = key[part][min(3, len(key[part]) - 1)]["id"]
    found = problems_after(
        harness,
        case,
        printouts,
        key,
        lambda k: k[part][min(3, len(k[part]) - 1)].update(citations=[]),
    )
    assert f"{item}: no citation" in found


def test_a_source_listed_by_a_fact_but_not_cited_is_reported(harness, case, printouts, key):
    def change(k):
        fact = next(f for f in k["facts"] if len(set(f["sources"])) > 1)
        last = fact["sources"][-1]
        fact["citations"] = [c for c in fact["citations"] if c["source_id"] != last]

    found = problems_after(harness, case, printouts, key, change)
    assert any("listed but not cited" in p for p in found)


def test_a_time_reading_that_is_not_in_its_source_is_reported(harness, case, printouts, key):
    def change(k):
        reading = next(
            r for t in k["time_disagreements"] for r in t["readings"] if r["source"] == "s05"
        )
        reading["as_written"] += " (zmieniono)"

    found = problems_after(harness, case, printouts, key, change)
    assert any("as_written" in p and "not in s05" in p for p in found)


def test_a_source_edited_after_the_citations_were_made_is_refused_at_each_step(case_copy):
    """The hash guard (V5) stops the loader first; with the hashes refilled, the citation
    checks refuse the shifted spans and the generated citations are stale."""
    path = case_copy / "sources" / "s05-karta-opieki-pielegniarskiej.txt"
    path.write_text("Uwaga redakcji.\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(CaseLoadError, match="V5"):
        load_case(case_copy)
    stale = run("fill_hashes", case_copy, "--check")
    assert stale.returncode != 0
    assert "s05" in stale.stdout
    assert run("fill_hashes", case_copy).returncode == 0
    shifted = run("check_citations", case_copy)
    assert shifted.returncode == 1
    assert "not_at_offsets" in shifted.stdout
    assert run("fill_citations", case_copy, "--check").returncode != 0


def test_fill_citations_can_regenerate_the_citations_of_a_case_directory_outside_the_repo(
    case_copy,
):
    """The tool's usage says "case id or case directory": after a source edit and
    fill_hashes, fill_citations on the directory regenerates a key that passes the check."""
    path = case_copy / "sources" / "s05-karta-opieki-pielegniarskiej.txt"
    path.write_text("Uwaga redakcji.\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    assert run("fill_hashes", case_copy).returncode == 0
    filled = run("fill_citations", case_copy)
    assert filled.returncode == 0, filled.stderr[-300:]
    assert run("fill_citations", case_copy, "--check").returncode == 0
    assert run("check_citations", case_copy).returncode == 0


def test_a_quote_the_source_holds_twice_is_only_ever_a_grid_cell():
    """A citation's quote must stand once in its source, unless it is a grid cell (a cell's
    span is the cell itself; its section hint names row and column)."""
    case = load_case(CASE)
    key = yaml.safe_load((CASE / "key" / "key.yaml").read_text(encoding="utf-8"))
    repeated = []
    for part in PARTS:
        for item in key[part]:
            for c in item["citations"]:
                if case.content_of(c["source_id"]).count(c["quote"]) > 1 and not c.get(
                    "section_hint"
                ):
                    repeated.append((item["id"], c["source_id"], c["quote"][:50]))
    assert repeated == []
    cells = [
        c
        for part in PARTS
        for item in key[part]
        for c in item["citations"]
        if c.get("section_hint")
    ]
    assert all(
        re.search(r"\|", c["section_hint"]) or c["source_id"] in {"s03", "s04", "s05", "s11"}
        for c in cells
    )


def test_every_item_of_the_key_has_a_citation_and_every_listed_source_is_cited():
    key = yaml.safe_load((CASE / "key" / "key.yaml").read_text(encoding="utf-8"))
    for part in PARTS:
        for item in key[part]:
            cited = {c["source_id"] for c in item["citations"]}
            assert cited, item["id"]
            assert set(item.get("sources") or []) <= cited, item["id"]
            if part == "defects":
                assert item["source"] in cited, item["id"]


def test_a_case_without_deviation_or_defect_has_a_key_that_says_so_and_still_passes(
    harness, case, printouts, key
):
    """The tools were changed in C6a to take a key with none (key["deviations"] == [],
    key["defects"] == []): the checkers pass it, and the empty parts are not an omission."""
    assert key["deviations"] == []
    assert key["defects"] == []
    assert harness.check(key, case, printouts) == []


def test_the_reference_checker_refuses_a_trap_naming_a_clause_that_does_not_exist(case_copy):
    path = case_copy / "key" / "key.yaml"
    text = path.read_text(encoding="utf-8")
    assert "seems_to_break: [ST-PR-01.5.2, ST-PR-01.4.4]" in text
    path.write_text(
        text.replace("[ST-PR-01.5.2, ST-PR-01.4.4]", "[ST-PR-01.5.2, ST-PR-77.4.4]", 1),
        encoding="utf-8",
    )
    done = run("check_refs", case_copy)
    assert "ST-PR-77.4.4 does not exist" in done.stdout
    assert done.returncode != 0 or "PROBLEMS: 1" in done.stdout


def test_the_reference_checker_refuses_a_trap_naming_a_fact_that_does_not_exist(case_copy):
    path = case_copy / "key" / "key.yaml"
    text = path.read_text(encoding="utf-8")
    key = yaml.safe_load(text)
    trap = next(t for t in key["traps"] if t["facts"])
    old = trap["facts"][0]
    marker = f"facts: [{old}"
    assert marker in text, "the key's trap facts are in flow style"
    path.write_text(text.replace(marker, "facts: [f.999, " + old, 1), encoding="utf-8")
    done = run("check_refs", case_copy)
    assert "f.999" in done.stdout


def test_the_untouched_case_passes_the_reference_checker():
    done = run("check_refs", CASE)
    assert "PROBLEMS: 0" in done.stdout, done.stdout[-300:]
    assert done.returncode == 0
