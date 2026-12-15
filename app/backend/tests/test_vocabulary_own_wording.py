"""Night 2026-12-12, step 5 (D190, audit finding M3): the screening questions based on the
SJR problem types and the London Protocol contributory factors carry the project's own
wording, in English (Brief 1 questions Q72-Q93) and in Polish (their checklist mirrors).
Night 2026-12-13, step 7 (D201): so do Q37 and Q40 (built on the standard PJ8.1), the Global
Trigger Tool screen Q59-Q71 and the RCA² action fields Q95-Q101, with their mirrors.

The wording lives in ``scripts/vocabularies/own-wording.yaml``; ``scripts/build-vocabularies.py``
puts it in place of the research text. These tests hold the generated file to that side file,
pin the scope of the rewording, and check the build's guards on small inputs. The source's own
text is in no test: the guard against it is the hash of the research text each entry replaces.
"""

import hashlib
import importlib.util
import re
from types import ModuleType
from typing import Any

import pytest
import yaml

from hugin.case import vocabularies as voc
from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

WORDING = REPO_ROOT / "scripts" / "vocabularies" / "own-wording.yaml"
WORDING_REL = "scripts/vocabularies/own-wording.yaml"
BUILDER = REPO_ROOT / "scripts" / "build-vocabularies.py"
M3_QUESTIONS = {f"Q{n}" for n in range(72, 94)}
GTT_CODES = {
    "Q59": "C2",
    "Q60": "C4",
    "Q61": "C6",
    "Q62": "C7",
    "Q63": "C8",
    "Q64": "C13",
    "Q65": "C14",
    "Q66": "M1",
    "Q67": "M3",
    "Q68": "M4",
    "Q69": "M9",
    "Q70": "S6",
    "Q71": "M11",
}
RCA2_QUESTIONS = {f"Q{n}" for n in range(95, 102)}
D201_QUESTIONS = {"Q37", "Q40"} | set(GTT_CODES) | RCA2_QUESTIONS
REWORDED_QUESTIONS = M3_QUESTIONS | D201_QUESTIONS


@pytest.fixture(scope="module")
def wording() -> dict[str, Any]:
    with WORDING.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


@pytest.fixture(scope="module")
def builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_vocabularies", BUILDER)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- the generated file follows the side file ----------------------------------------------


def test_generated_questions_carry_the_own_wording(wording):
    questions = {item.id: item.text_en for item in voc.vocabularies().brief1_question.items}
    for entry in wording["questions"]:
        assert questions[entry["id"]] == entry["text_en"], entry["id"]


def test_generated_checklist_items_carry_the_own_wording(wording):
    items = {item.id: item.question_pl for item in voc.vocabularies().checklist_item.items}
    for entry in wording["checklist"]:
        assert items[entry["id"]] == entry["question_pl"], entry["id"]


@pytest.mark.parametrize("name", ["brief1_question", "checklist_item"])
def test_both_blocks_name_the_wording_file_with_its_current_hash(name):
    # A wording edit without a rebuild leaves a stale hash here, and this test fails.
    sources = getattr(voc.vocabularies(), name).sources
    repo = [source for source in sources if source.root == "repo"]
    assert [source.path for source in repo] == [WORDING_REL]
    assert repo[0].sha256 == hashlib.sha256(WORDING.read_bytes()).hexdigest()


# --- the scope of the rewording (M3, D201) ---------------------------------------------------


def test_every_reworded_question_and_its_checklist_mirror_is_reworded(wording):
    assert {entry["id"] for entry in wording["questions"]} == REWORDED_QUESTIONS
    mirrors = {
        item.id
        for item in voc.vocabularies().checklist_item.items
        if item.brief1_ref.e in REWORDED_QUESTIONS
    }
    assert len(mirrors) == len(REWORDED_QUESTIONS)
    assert {entry["id"] for entry in wording["checklist"]} == mirrors


def test_reworded_items_quote_nothing(wording):
    # Q37 and Q40 quoted the standard PJ8.1 in quotation marks; no reworded item quotes a source.
    for entry in [*wording["questions"], *wording["checklist"]]:
        text = entry.get("text_en") or entry["question_pl"]
        assert not set(text) & set('"“”„«»'), entry["id"]


def test_reworded_items_keep_their_source_reference():
    # D201: each item keeps its source reference, the trigger code or the RCA² part it names.
    questions = {item.id: item.text_en for item in voc.vocabularies().brief1_question.items}
    for question, code in GTT_CODES.items():
        assert questions[question].endswith(f"(GTT {code})"), question
    assert "RCA² Action Hierarchy" in questions["Q95"]
    assert "(RCA² Warning Sign #8)" in questions["Q101"]
    assert all("PJ8.1" in questions[question] for question in ("Q37", "Q40"))


def test_every_entry_names_its_source_and_the_hash_it_replaces(wording):
    for entry in [*wording["questions"], *wording["checklist"]]:
        assert entry["basis"].strip(), entry["id"]
        assert re.fullmatch(r"[0-9a-f]{64}", entry["replaces"]["sha256"]), entry["id"]


def test_ids_and_sections_are_unchanged_by_the_rewording():
    # The keys of the cases cite Q73, Q75, Q77 and others by id; the sections name the source.
    v = voc.vocabularies()
    sections = {item.id: item.section for item in v.brief1_question.items}
    assert all("SJR" in sections[f"Q{n}"] for n in range(72, 80))
    assert all("London Protocol 2024" in sections[f"Q{n}"] for n in range(80, 94))
    assert all("GTT" in sections[question] for question in GTT_CODES)
    assert all("RCA²" in sections[question] for question in RCA2_QUESTIONS)
    assert sections["Q37"].startswith("1.9 ")
    assert sections["Q40"].startswith("2.1 ")
    cited = {"chk.l2.cmp_infection", "chk.l2.nir_staffing", "chk.l2.gtt_arrest_or_rrt"}
    cited |= {"chk.l2.gtt_oversedation", "chk.l2.participants", "chk.l2.action_owner"}
    assert voc.question_ref_ids() >= REWORDED_QUESTIONS | cited


# --- the build's guards ----------------------------------------------------------------------


def _entry(item_id: str, old: str, new: str, field: str = "text_en") -> dict[str, Any]:
    return {
        "id": item_id,
        "basis": "a named source",
        "replaces": {"sha256": hashlib.sha256(old.encode()).hexdigest()},
        field: new,
    }


def test_apply_wording_replaces_the_text_and_returns_the_ids(builder):
    items = [{"id": "Q1", "text_en": "old"}, {"id": "Q2", "text_en": "kept"}]
    done = builder.apply_wording(items, [_entry("Q1", "old", "new")], "text_en", "question")
    assert done == {"Q1"}
    assert items == [{"id": "Q1", "text_en": "new"}, {"id": "Q2", "text_en": "kept"}]


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (_entry("Q9", "old", "new"), "not a question id"),
        (_entry("Q1", "older", "new"), "research text changed"),
        (_entry("Q1", "old", "old"), "new, non-empty"),
        (_entry("Q1", "old", "  "), "new, non-empty"),
        ({**_entry("Q1", "old", "new"), "basis": " "}, "basis"),
    ],
)
def test_apply_wording_refuses(builder, entry, message):
    items = [{"id": "Q1", "text_en": "old"}]
    with pytest.raises(builder.BuildError, match=message):
        builder.apply_wording(items, [entry], "text_en", "question")
    assert items == [{"id": "Q1", "text_en": "old"}]


def test_apply_wording_refuses_a_repeated_id(builder):
    entries = [_entry("Q1", "old", "new"), _entry("Q1", "old", "other")]
    with pytest.raises(builder.BuildError, match="duplicate"):
        builder.apply_wording([{"id": "Q1", "text_en": "old"}], entries, "text_en", "question")


def test_a_reworded_question_needs_its_checklist_mirror_reworded(builder):
    checklist = [
        {"id": "chk.a", "brief1_ref": {"e": "Q1", "d": []}},
        {"id": "chk.b", "brief1_ref": {"e": None, "d": []}},
    ]
    builder.check_mirrors(checklist, {"Q1"}, {"chk.a"})
    with pytest.raises(builder.BuildError, match=r"chk\.a"):
        builder.check_mirrors(checklist, {"Q1"}, set())


def test_a_reworded_mirror_needs_its_question_reworded(builder):
    # A question taken out of own-wording.yaml while its mirror stays would put the research
    # text of the question back into the generated file.
    checklist = [
        {"id": "chk.a", "brief1_ref": {"e": "Q1", "d": []}},
        {"id": "chk.b", "brief1_ref": {"e": None, "d": []}},
    ]
    builder.check_mirrors(checklist, set(), {"chk.b"})  # an item with no question may stand alone
    with pytest.raises(builder.BuildError, match=r"Q1 \(mirror chk\.a\)"):
        builder.check_mirrors(checklist, set(), {"chk.a"})
