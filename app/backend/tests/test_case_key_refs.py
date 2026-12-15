"""Package 1.2: every procedure clause an answer key names is a clause of
``testdata/procedures``, and every vocabulary reference of the key is in the app's
vocabulary. Run over each ``testdata/cases/*/key/key.yaml``.

The clause grammar is the procedures' own: a clause is a paragraph that starts with its
printed number ("5.2. "), and its id is ``<code>.<number>`` (``ST-PR-01.5.2``). This test
reads ``key/``; V14 binds the loader, not the tests. The fuller build-time check (events,
cast, halves, placeholders, the defect catalogue) is ``scripts/casebuild/check_refs.py``.
"""

import re
from pathlib import Path

import pytest
import yaml

from hugin.case.vocabularies import gap_type_ids, question_ref_ids, resolve_role
from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

PROCEDURES = REPO_ROOT / "testdata" / "procedures"
KEYS = sorted((REPO_ROOT / "testdata" / "cases").glob("*/key/key.yaml"))
CLAUSE = re.compile(r"^(\d+(?:\.\d+)+)\.\s")


def procedure_clauses(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), path.name
    front, body = text[4:].split("\n---\n", 1)
    code = yaml.safe_load(front)["code"]
    numbers = (CLAUSE.match(p.strip()) for p in re.split(r"\n\s*\n", body))
    return [f"{code}.{m.group(1)}" for m in numbers if m]


@pytest.fixture(scope="module")
def clauses() -> set[str]:
    found = [cid for path in sorted(PROCEDURES.glob("ST-*.md")) for cid in procedure_clauses(path)]
    assert len(found) == len(set(found)), "a clause id repeats"
    return set(found)


def clause_refs(key: dict) -> list[tuple[str, str]]:
    """(where, clause id) for every clause the key names."""
    refs = []
    for d in key["deviations"]:
        refs.append((d["id"], d["clause_id"]))
        refs += [(d["id"], c) for c in d.get("also_acceptable") or []]
    for f in key["facts"]:
        refs += [(f["id"], c) for c in f.get("clause_refs") or []]
    for item in key["defects"] + key["time_disagreements"]:
        if item.get("clause_ref"):
            refs.append((item["id"], item["clause_ref"]))
    refs += [("acceptable_extra", a["clause_id"]) for a in key["acceptable_extra"]]
    return refs


def load_key(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_there_are_case_keys_and_procedures(clauses):
    assert KEYS
    assert all(procedure_clauses(p) for p in PROCEDURES.glob("ST-*.md"))
    assert "ST-PR-01.5.2" in clauses
    assert "ST-PR-01.9.9" not in clauses


@pytest.mark.parametrize("key_path", KEYS, ids=lambda p: p.parent.parent.name)
def test_every_clause_reference_of_the_key_resolves(key_path, clauses):
    refs = clause_refs(load_key(key_path))
    assert refs
    assert [(where, cid) for where, cid in refs if cid not in clauses] == []


@pytest.mark.parametrize("key_path", KEYS, ids=lambda p: p.parent.parent.name)
def test_every_vocabulary_reference_of_the_key_resolves(key_path):
    key = load_key(key_path)
    questions, gaps = question_ref_ids(), gap_type_ids()
    bad = [
        (f["id"], q)
        for f in key["facts"]
        for q in f.get("question_refs") or []
        if q not in questions
    ]
    for o in key["outside_knowledge"]:
        bad += [(o["id"], o["gap_type"])] if o["gap_type"] not in gaps else []
        bad += [(o["id"], o["question_ref"])] if o["question_ref"] not in questions else []
        bad += [(o["id"], r) for r in o["known_by"] if resolve_role(r) is None]
    for a in key["checklist_answers"]:
        bad += [(a["id"], ref) for ref in (a["id"], a["item"]) if ref not in questions]
    assert bad == []


def test_a_wrong_clause_reference_is_caught(clauses):
    key = {
        "deviations": [{"id": "dev.x", "clause_id": "ST-PR-01.9.9"}],
        "facts": [],
        "defects": [],
        "time_disagreements": [],
        "acceptable_extra": [],
    }
    assert [cid for _, cid in clause_refs(key) if cid not in clauses] == ["ST-PR-01.9.9"]
