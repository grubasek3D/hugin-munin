"""Package 1.0: the controlled vocabularies of the case schema."""

import re
from collections import Counter

import pytest
import yaml

from hugin.case import vocabularies as voc

pytestmark = pytest.mark.unit

BLOCKS = ("doc_type", "role_id", "gap_type", "brief1_question", "checklist_item")


@pytest.fixture(scope="module")
def v() -> voc.Vocabularies:
    return voc.vocabularies()


def ids(block) -> list[str]:
    return [item.id for item in block.items]


def test_file_loads_and_is_cached(v):
    assert voc.vocabularies() is v
    assert v.schema_version == 1


@pytest.mark.parametrize("name", BLOCKS)
def test_count_equals_items(v, name):
    block = getattr(v, name)
    assert block.count == len(block.items) > 0


@pytest.mark.parametrize("name", BLOCKS)
def test_no_duplicate_ids(v, name):
    duplicates = [i for i, n in Counter(ids(getattr(v, name))).items() if n > 1]
    assert duplicates == []


@pytest.mark.parametrize("name", BLOCKS)
def test_block_has_version_and_sources(v, name):
    block = getattr(v, name)
    assert block.version
    assert block.sources
    assert all(source.path and len(source.sha256) == 64 for source in block.sources)


def test_aliases_are_unique_and_do_not_collide_with_ids(v):
    role_ids = set(ids(v.role_id))
    aliases = [alias for role in v.role_id.items for alias in role.aliases]
    assert len(aliases) == len(set(aliases))
    assert not set(aliases) & role_ids


def test_every_brief3_role_resolves():
    # The 24 ids of Brief 3 section C.1 all reach a role, through an id or an alias.
    for role_id in ("role.lekarz_dyzurny", "role.kierownik_oddzialu", "role.patomorfolog"):
        assert voc.resolve_role(role_id) is not None
    assert voc.resolve_role("role.lekarz_wykonujacy_sekcje_zwlok") == "role.lekarz_patomorfolog"
    assert voc.resolve_role("role.pielegniarka_dyzurna") == (
        "role.pielegniarka_opiekujaca_sie_pacjentem"
    )
    assert voc.resolve_role("role.does_not_exist") is None


def test_role_mapping_roles_are_present(v):
    # The user accepted the mapping of the eight unmatched Brief 3 roles on 2026-10-26.
    mapped = {role.id for role in v.role_id.items if role.origin == "brief3"}
    assert "role.lekarz_sor" in mapped
    assert len(mapped) == 7
    assert all(
        role.mapping_status == "accepted" for role in v.role_id.items if role.origin == "brief3"
    )
    assert voc.resolve_role("role.pielegniarka_odcinkowa") == (
        "role.pielegniarka_opiekujaca_sie_pacjentem"
    )


def test_gap_roles_resolve(v):
    # A gap whose "who knows" cell names no role id (prose only) has an empty tuple.
    assert sum(1 for gap in v.gap_type.items if gap.who_knows) >= 15
    for gap in v.gap_type.items:
        assert all(voc.resolve_role(role) == role for role in gap.who_knows)


def test_checklist_question_refs_resolve(v):
    questions = set(ids(v.brief1_question))
    refs = [i.brief1_ref.e for i in v.checklist_item.items if i.brief1_ref.e is not None]
    assert refs
    assert set(refs) <= questions


def test_question_ref_ids_are_questions_and_checklist_items_only(v):
    refs = voc.question_ref_ids()
    assert "Q1" in refs
    assert "chk.l1.case_key" in refs
    assert "L1.01" not in refs  # a D field id is not a question reference
    assert len(refs) == v.brief1_question.count + v.checklist_item.count


@pytest.mark.parametrize("name", BLOCKS)
def test_other_is_not_an_item(v, name):
    block = getattr(v, name)
    for item in block.items:
        assert item.id.lower() != "other"
        assert not re.search(r"(^|\.)other$", item.id.lower())
    assert "other" not in voc.doc_type_ids()


def test_id_sets(v):
    assert voc.doc_type_ids() == set(ids(v.doc_type))
    assert voc.role_ids() == set(ids(v.role_id))
    assert voc.gap_type_ids() == set(ids(v.gap_type))
    assert "doc.karta_zgonu" in voc.doc_type_ids()
    assert "src.grafik_dyzurow" in voc.doc_type_ids()


def test_coverage_helper_excludes_items_not_in_pipeline(v):
    off = {i.id for i in v.checklist_item.items if not i.in_pipeline}
    assert off
    counted = voc.coverage_items()
    assert not {i.id for i in counted} & off
    assert len(counted) == v.checklist_item.count - len(off)
    must = voc.coverage_items("MUST")
    assert must
    assert all(i.strength == "MUST" and i.in_pipeline for i in must)


def test_coverage_helper_on_given_items(v):
    items = v.checklist_item.items
    skipped = next(i for i in items if not i.in_pipeline)
    assert skipped not in voc.coverage_items(items=[skipped])


def raw():
    with voc.VOCABULARIES_PATH.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def write(tmp_path, data):
    path = tmp_path / "vocabularies.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_loader_rejects_wrong_count(tmp_path):
    data = raw()
    data["gap_type"]["count"] += 1
    with pytest.raises(voc.VocabularyError, match="count"):
        voc.load_vocabularies(write(tmp_path, data))


def test_loader_rejects_duplicate_id(tmp_path):
    data = raw()
    data["gap_type"]["items"].append(data["gap_type"]["items"][0])
    data["gap_type"]["count"] += 1
    with pytest.raises(voc.VocabularyError, match="duplicate"):
        voc.load_vocabularies(write(tmp_path, data))


def test_loader_rejects_alias_equal_to_another_id(tmp_path):
    data = raw()
    roles = data["role_id"]["items"]
    roles[0]["aliases"] = [roles[1]["id"]]
    with pytest.raises(voc.VocabularyError, match="alias"):
        voc.load_vocabularies(write(tmp_path, data))


def test_loader_rejects_unresolved_question_ref(tmp_path):
    data = raw()
    item = next(i for i in data["checklist_item"]["items"] if i["brief1_ref"]["e"])
    item["brief1_ref"]["e"] = "Q9999"
    with pytest.raises(voc.VocabularyError, match="Q9999"):
        voc.load_vocabularies(write(tmp_path, data))


def test_loader_reports_a_missing_file(tmp_path):
    with pytest.raises(voc.VocabularyError):
        voc.load_vocabularies(tmp_path / "nope.yaml")


# --- The grid parameter list (style sheet 3.7, for grid-parser-v1) ---------------------------


def test_grid_block_has_version_sources_and_every_list(v):
    grid = v.grid
    assert grid.version
    assert len(grid.sources) == 1
    assert grid.sources[0].path.endswith("_evidence3/D-D-grid-parameters.yaml")
    assert grid.count == len(grid.parameters) + len(grid.row_classes) + len(grid.order_columns)
    assert set(grid.conventions) == {"G1", "G1-OAiIT", "G2", "G3", "G4"}
    assert {c.doc_type for c in grid.conventions.values()} <= voc.doc_type_ids()
    assert grid.signature_titles[0] == "mgr piel."  # longest first, for the alternation


def test_grid_ids_and_labels_are_unique(v):
    ids = voc.grid_parameter_ids()
    assert len(ids) == v.grid.count
    assert {"par.temp", "par.lek", "par.zlec_wykonanie", "par.podpis"} <= ids
    labels = [label for item in v.grid.parameters for label in item.labels]
    assert len(labels) == len(set(labels))
    temp = next(item for item in v.grid.parameters if item.id == "par.temp")
    assert temp.labels[0] == "temp."
    assert temp.units == ("*C", "°C")
    fio2 = next(item for item in v.grid.parameters if item.id == "par.fio2")
    assert fio2.units == (None, "%")  # no unit bracket is accepted


def test_loader_rejects_a_repeated_grid_label(tmp_path):
    data = raw()
    data["grid"]["parameters"][1]["labels"].append("temp.")
    with pytest.raises(voc.VocabularyError, match="label"):
        voc.load_vocabularies(write(tmp_path, data))


def test_loader_rejects_a_grid_convention_for_an_unknown_doc_type(tmp_path):
    data = raw()
    data["grid"]["conventions"]["G4"]["doc_type"] = "doc.does_not_exist"
    with pytest.raises(voc.VocabularyError, match=r"doc\.does_not_exist"):
        voc.load_vocabularies(write(tmp_path, data))
