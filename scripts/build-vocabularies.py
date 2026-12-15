"""Build the controlled vocabularies of the case schema from the research notes.

Dev-time tool. Run it with the backend venv; it needs PyYAML and nothing else:

    HUGIN_NOTES_DIR=DIR app/backend/.venv/bin/python scripts/build-vocabularies.py
    app/backend/.venv/bin/python scripts/build-vocabularies.py --notes DIR --out FILE

The notes folder has no default. It is the folder of the research notes that holds
``_evidence/``, ``_evidence3/`` and ``extract/``. ``--notes`` wins over the environment
variable ``HUGIN_NOTES_DIR``; with neither the tool stops with a message.

It reads (read only, never writes to the notes):

* Brief 3 ``_evidence3/D-ABCFG.md``: document types (A.2-A.4) and outside sources (B.2),
  Brief 3 roles (C.1) and knowledge gaps (C.2);
* Brief 4 ``extract/roles.yaml`` and ``extract/checklist.yaml``;
* Brief 1 ``_evidence/D-E.md``: the numbered question tables of deliverable E;
* ``scripts/vocabularies/role-mapping.yaml``: the user's decision on the Brief 3 roles that
  roles.yaml does not know;
* ``scripts/vocabularies/doc-type-additions.yaml``: local ``src.*`` ids for the schema's own
  source kinds that Brief 3 does not list, accepted by the user;
* ``scripts/vocabularies/own-wording.yaml``: the project's own wording for the Brief 1
  questions and checklist items whose research text follows a published source too closely
  to be carried in the repository (D190, D201); it replaces that text, ids and meaning unchanged;
* the style sheet's parameter list ``_evidence3/D-D-grid-parameters.yaml`` (section 3.7):
  the controlled grid parameters, copied into the ``grid`` block for ``grid-parser-v1``.

and writes ``app/backend/hugin/case/vocabularies.yaml``. The output is deterministic: a rerun
on unchanged sources gives a byte-identical file. The extraction date of a block is kept
while the block's sources and items are unchanged, and is today's date when they changed.

It fails (exit 1, one message per problem) on a duplicate id, an alias that collides, a
checklist ``brief1_ref.e`` that is not a Brief 1 question id, a Brief 3 role or a gap's role
that resolves to no role, any markdown table that does not have the expected shape, any
grid parameter list that breaks the rules its own header states, and an own-wording entry
that names an unknown id, names no source, no longer matches the research text it replaces,
or rewords a question without its checklist mirror, or a mirror without its question.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTES_ENV = "HUGIN_NOTES_DIR"
DEFAULT_OUT = REPO_ROOT / "app/backend/hugin/case/vocabularies.yaml"
MAPPING = REPO_ROOT / "scripts/vocabularies/role-mapping.yaml"
DOC_ADDITIONS = REPO_ROOT / "scripts/vocabularies/doc-type-additions.yaml"
OWN_WORDING = REPO_ROOT / "scripts/vocabularies/own-wording.yaml"

BRIEF3 = "_evidence3/D-ABCFG.md"
BRIEF1_E = "_evidence/D-E.md"
ROLES = "extract/roles.yaml"
CHECKLIST = "extract/checklist.yaml"
GRID_PARAMETERS = "_evidence3/D-D-grid-parameters.yaml"

SCHEMA_VERSION = 1
HEADER = """\
# GENERATED FILE. Do not edit by hand.
# Controlled vocabularies of the case schema: copies of the ids in the research notes, with
# the version and source of each block. Regenerate (and review the diff) with:
#
#   app/backend/.venv/bin/python scripts/build-vocabularies.py
#
# "other" is not an item of any vocabulary: the schema handles it for doc_type.
# Items listed in scripts/vocabularies/own-wording.yaml carry the project's own wording in
# place of the research text; that file names the source of each.
"""

ROLE_RE = re.compile(r"role\.[a-z0-9_]+")


class BuildError(Exception):
    """The sources do not have the shape or the consistency the build relies on."""


# --- markdown tables -------------------------------------------------------------------------


def split_row(line: str) -> list[str]:
    """Cells of one pipe-table row; ``\\|`` inside a cell is a literal pipe."""
    body = line.strip()
    body = body.removeprefix("|").removesuffix("|")
    return [cell.strip().replace("\\|", "|") for cell in re.split(r"(?<!\\)\|", body)]


def section_lines(lines: list[str], start: str, level: int = 3) -> list[str]:
    """Lines from the heading that starts with ``start`` to the next heading of the same
    or a higher level (fewer or equal ``#``)."""
    index = next((i for i, line in enumerate(lines) if line.startswith(start)), None)
    if index is None:
        raise BuildError(f"heading {start!r} not found")
    end = len(lines)
    for offset, line in enumerate(lines[index + 1 :], start=index + 1):
        match = re.match(r"(#+) ", line)
        if match and len(match.group(1)) <= level:
            end = offset
            break
    return lines[index:end]


def tables(lines: list[str], where: str) -> list[tuple[list[str], list[dict[str, str]]]]:
    """Every pipe table in ``lines`` as (header, rows-as-dicts).

    Expected shape (GitHub-flavoured markdown): a header row, a separator row of dashes,
    then rows until the first line that does not start with ``|``. Every row must have as
    many cells as the header; a mismatch is an error, not a silent skip.
    """
    found = []
    index = 0
    while index < len(lines):
        line = lines[index]
        nxt = lines[index + 1] if index + 1 < len(lines) else ""
        if line.startswith("|") and re.fullmatch(r"\|[\s:|-]+\|?", nxt.strip()):
            header = split_row(line)
            rows = []
            index += 2
            while index < len(lines) and lines[index].startswith("|"):
                cells = split_row(lines[index])
                if len(cells) != len(header):
                    raise BuildError(
                        f"{where}: row has {len(cells)} cells, header has {len(header)}: "
                        f"{lines[index][:80]!r}"
                    )
                rows.append(dict(zip(header, cells, strict=True)))
                index += 1
            found.append((header, rows))
        else:
            index += 1
    return found


def id_rows(lines: list[str], where: str, prefix: str) -> list[dict[str, str]]:
    """Rows of the tables whose first column is ``id`` and whose id starts with ``prefix``.

    A table whose first column is ``id`` but holds no such row is an error. Ids that are
    only mentioned in prose or in other columns are not read.
    """
    rows = []
    for header, table in tables(lines, where):
        if header[0] != "id":
            continue
        picked = [row for row in table if row["id"].startswith(prefix)]
        if len(picked) != len(table):
            raise BuildError(f"{where}: table has an id that does not start with {prefix!r}")
        rows.extend(picked)
    if not rows:
        raise BuildError(f"{where}: no table with an id column of {prefix}* ids")
    return rows


# --- helpers ---------------------------------------------------------------------------------


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def content_hash(items: object) -> str:
    canonical = json.dumps(items, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def check_unique(ids: list[str], what: str) -> None:
    seen: set[str] = set()
    for item in ids:
        if item in seen:
            raise BuildError(f"duplicate {what} id: {item}")
        seen.add(item)


def load_yaml(path: Path) -> Any:  # noqa: ANN401 - YAML is untyped at this boundary
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


# --- vocabularies ----------------------------------------------------------------------------


def build_doc_types(brief3: list[str], additions: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for heading in ("### A.2 ", "### A.3 ", "### A.4 "):
        for row in id_rows(section_lines(brief3, heading), heading.strip(), "doc."):
            items.append(
                {
                    "id": row["id"],
                    "kind": "doc",
                    "name_pl": row["Polish name"],
                    "name_en": row["English gloss"],
                }
            )
    for row in id_rows(section_lines(brief3, "### B.2 "), "B.2", "src."):
        # The Source cell is the Polish name with an English gloss in brackets; kept whole.
        items.append({"id": row["id"], "kind": "src", "name_pl": row["Source"], "name_en": None})
    brief3_ids = {item["id"] for item in items}
    for entry in additions["additions"]:
        # Local additions sit after the Brief 3 ids and never shadow one.
        if entry["id"] in brief3_ids:
            raise BuildError(f"doc-type-additions: {entry['id']} is already a Brief 3 id")
        if entry["kind"] != "src" or not entry["id"].startswith("src."):
            raise BuildError(f"doc-type-additions: {entry['id']} must be a src.* id of kind src")
        if entry["status"] not in ("proposed", "accepted"):
            raise BuildError(f"doc-type-additions: {entry['id']}: status proposed or accepted")
        items.append(
            {
                "id": entry["id"],
                "kind": entry["kind"],
                "name_pl": entry["name_pl"],
                "name_en": entry["name_en"],
            }
        )
    check_unique([item["id"] for item in items], "doc_type")
    return items


def apply_mapping(
    items: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    b3: dict[str, dict[str, str]],
    mapping: dict[str, Any],
) -> None:
    """Add the side file's decisions: an alias on an existing role, or a new role."""
    known = set(by_id) | {a for item in items for a in item["aliases"]}
    entries = {entry["brief3_id"]: entry for entry in mapping["mapping"]}
    check_unique([entry["brief3_id"] for entry in mapping["mapping"]], "role-mapping")
    for brief3_id, entry in entries.items():
        if brief3_id not in b3:
            raise BuildError(f"role-mapping: {brief3_id} is not a Brief 3 role")
        if brief3_id in known:
            raise BuildError(f"role-mapping: {brief3_id} already resolves in roles.yaml")
        if entry["proposal"] == "alias":
            target = by_id.get(entry["alias_of"])
            if target is None:
                raise BuildError(f"role-mapping: {brief3_id} aliases unknown {entry['alias_of']}")
            target["aliases"] = sorted({*target["aliases"], brief3_id})
            target["mapping_status"] = entry["status"]
        elif entry["proposal"] == "new":
            item = {
                "id": brief3_id,
                "name_pl": entry["name_pl"],
                "name_en": entry["name_en"],
                "kind": entry["kind"],
                "origin": "brief3",
                "aliases": [],
                "mapping_status": entry["status"],
            }
            items.append(item)
            by_id[brief3_id] = item
        else:
            raise BuildError(f"role-mapping: {brief3_id}: proposal must be alias or new")


def build_roles(
    brief3: list[str], roles_yaml: dict[str, Any], mapping: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The role items and the lookup id-or-alias -> role id."""
    items: list[dict[str, Any]] = []
    for role in roles_yaml["roles"]:
        aliases = sorted({alias["id"] for alias in role.get("aliases", [])})
        items.append(
            {
                "id": role["id"],
                "name_pl": role["name_pl"],
                "name_en": role["name_en"],
                "kind": role["kind"],
                "origin": role["origin"],
                "aliases": aliases,
                "mapping_status": None,
            }
        )
    if len(items) != roles_yaml["meta"]["count"]:
        raise BuildError(f"roles.yaml: meta.count {roles_yaml['meta']['count']} != {len(items)}")
    by_id = {item["id"]: item for item in items}
    check_unique([item["id"] for item in items], "role")

    b3_rows = id_rows(section_lines(brief3, "### C.1 "), "C.1", "role.")
    b3 = {row["id"]: row for row in b3_rows}
    check_unique([row["id"] for row in b3_rows], "Brief 3 role")

    apply_mapping(items, by_id, b3, mapping)
    check_unique([item["id"] for item in items], "role")

    # Aliases resolve uniquely: not an id, not the alias of another role, not the role's own id.
    lookup: dict[str, str] = {item["id"]: item["id"] for item in items}
    for item in items:
        for alias in item["aliases"]:
            if alias in by_id:
                raise BuildError(f"alias {alias} of {item['id']} is also a role id")
            if alias in lookup:
                raise BuildError(f"alias {alias} of {item['id']} also belongs to {lookup[alias]}")
            lookup[alias] = item["id"]
    # Same roles.yaml alias listed under two roles is caught above; a role listing it twice
    # (two sources) was merged by the set.

    missing = [brief3_id for brief3_id in b3 if brief3_id not in lookup]
    if missing:
        raise BuildError(f"Brief 3 roles with no roles.yaml match and no mapping: {missing}")
    return items, lookup


def build_gaps(brief3: list[str], lookup: dict[str, str]) -> list[dict[str, Any]]:
    items = []
    for row in id_rows(section_lines(brief3, "### C.2 "), "C.2", "gap."):
        who: list[str] = []
        # Only role.* ids in the "Who knows it" cell; roles written as prose there
        # ("the planner", "the staff involved") have no id and are not captured.
        for role_id in ROLE_RE.findall(row["Who knows it"]):
            if role_id not in lookup:
                raise BuildError(f"{row['id']}: unknown role {role_id}")
            if lookup[role_id] not in who:
                who.append(lookup[role_id])
        items.append({"id": row["id"], "label_en": row["Gap"], "who_knows": who})
    check_unique([item["id"] for item in items], "gap_type")
    return items


def build_questions(e_lines: list[str]) -> list[dict[str, Any]]:
    """Question ids Q<n> from the numbered tables of deliverable E.

    Expected shape: tables whose header starts ``# | Question`` and whose first cell is an
    integer, under ``### <section>`` headings inside Parts 1 and 2. The later sections
    (what did not make the list, carried-forward register) have no such table.
    """
    items: list[dict[str, Any]] = []
    section = ""
    block: list[str] = []

    def flush() -> None:
        for header, rows in tables(block, f"E section {section}"):
            if header[:2] != ["#", "Question"]:
                continue
            for row in rows:
                if not row["#"].isdigit():
                    raise BuildError(f"E section {section}: row number {row['#']!r}")
                items.append(
                    {"id": f"Q{int(row['#'])}", "section": section, "text_en": row["Question"]}
                )

    for line in e_lines:
        if line.startswith("### "):
            flush()
            section, block = line.removeprefix("### ").strip(), []
        elif line.startswith("## "):
            flush()
            section, block = "", []
        else:
            block.append(line)
    flush()
    check_unique([item["id"] for item in items], "Brief 1 question")
    numbers = sorted(int(item["id"][1:]) for item in items)
    if numbers != list(range(1, len(numbers) + 1)):
        raise BuildError("Brief 1 question numbers are not 1..N without gaps")
    return items


def build_checklist(checklist: dict[str, Any], questions: set[str]) -> list[dict[str, Any]]:
    items = []
    for raw in checklist["items"]:
        ref = raw.get("brief1_ref") or {}
        e_ref = ref.get("e")
        if e_ref is not None and e_ref not in questions:
            raise BuildError(f"{raw['id']}: brief1_ref.e {e_ref!r} is not a Brief 1 question id")
        items.append(
            {
                "id": raw["id"],
                "question_pl": raw["question_pl"],
                "layer": raw["layer"],
                "state": raw["state"],
                "strength": raw["strength"],
                "in_pipeline": raw["in_pipeline"],
                "brief1_ref": {"e": e_ref, "d": list(ref.get("d") or [])},
            }
        )
    check_unique([item["id"] for item in items], "checklist")
    if len(items) != checklist["meta"]["count"]:
        raise BuildError(f"checklist.yaml: meta.count {checklist['meta']['count']} != {len(items)}")
    return items


def cross_warnings(
    checklist: dict[str, Any], doc_ids: set[str], role_lookup: dict[str, str]
) -> list[str]:
    """Checklist references that resolve in no vocabulary: reported, not fatal."""
    missing: dict[str, set[str]] = defaultdict(set)
    for item in checklist["items"]:
        for doc in [*(item.get("document_types") or []), *(item.get("source_ids") or [])]:
            if doc not in doc_ids:
                missing["document_types/source_ids"].add(doc)
        for role in item.get("roles") or []:
            if isinstance(role, str) and role not in role_lookup:
                missing["roles"].add(role)
    return [f"checklist {field}: unknown {sorted(ids)}" for field, ids in missing.items()]


# --- the project's own wording (D190, D201) --------------------------------------------------


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def apply_wording(
    items: list[dict[str, Any]], entries: list[dict[str, Any]], field: str, what: str
) -> set[str]:
    """Put each entry's own wording in ``field`` of the item with its id; return those ids.

    An entry names its source in ``basis`` and the SHA-256 of the research text it replaces
    in ``replaces.sha256``. A changed research text fails the build: the wording was written
    against the old one and has to be checked again. The source's text is never needed here.
    """
    check_unique([entry["id"] for entry in entries], f"own-wording {what}")
    by_id = {item["id"]: item for item in items}
    for entry in entries:
        item = by_id.get(entry["id"])
        if item is None:
            raise BuildError(f"own-wording: {entry['id']} is not a {what} id")
        if not str(entry.get("basis") or "").strip():
            raise BuildError(f"own-wording: {entry['id']}: basis must name the source")
        if text_sha256(item[field]) != entry["replaces"]["sha256"]:
            raise BuildError(
                f"own-wording: {entry['id']}: the research text changed since the wording was"
                " written; check the wording against it, then update replaces.sha256"
            )
        text = entry[field]
        if not isinstance(text, str) or not text.strip() or text == item[field]:
            raise BuildError(f"own-wording: {entry['id']}: {field} must be new, non-empty text")
        item[field] = text
    return {entry["id"] for entry in entries}


def check_mirrors(
    checklist: list[dict[str, Any]], reworded_questions: set[str], reworded_items: set[str]
) -> None:
    """A question and its checklist mirror (``brief1_ref.e``) are reworded together or not at
    all: otherwise the old text would stay in the repository in one of the two languages."""
    left = sorted(
        item["id"]
        for item in checklist
        if item["brief1_ref"]["e"] in reworded_questions and item["id"] not in reworded_items
    )
    if left:
        raise BuildError(f"own-wording: mirrors of reworded questions keep the old text: {left}")
    orphans = sorted(
        f"{item['brief1_ref']['e']} (mirror {item['id']})"
        for item in checklist
        if item["id"] in reworded_items
        and item["brief1_ref"]["e"] is not None
        and item["brief1_ref"]["e"] not in reworded_questions
    )
    if orphans:
        raise BuildError(f"own-wording: questions of reworded mirrors keep the old text: {orphans}")


# --- the grid parameter list (style sheet 3.7) -----------------------------------------------

PARAMETER_ID_RE = re.compile(r"^par\.[a-z0-9_]+$")
GRID_ROLES = ("measurement", "note", "meta")
GRID_VALUE_KINDS = ("liczba", "cisnienie", "kod", "tekst", "podpis", "czas")
BLANK_MARK = "—"
# What a label may not hold: the grammar's separators (style sheet 3.2.5, 3.2.9).
LABEL_FORBIDDEN = ("[", "]", "|", ", ", " co ")


def build_grid(raw: dict[str, Any], doc_ids: set[str]) -> dict[str, Any]:
    """The ``grid`` block: the parameter list with the fields the parser reads.

    Copied: the conventions, key lines, parts of the day, signature titles and value kinds
    as they stand; for each parameter its id, names, role, labels, units (``None`` for "no
    unit bracket"), value kind, codes and grids. The sources' grades and notes stay in the
    notes. Checked: the rules in the list's own header, and that every convention names a
    known doc_type.
    """
    conventions = {
        name: {
            "doc_type": entry["doc_type"],
            "header_label": entry["header_label"],
            "column_head": entry["column_head"],
        }
        for name, entry in raw["conventions"].items()
    }
    for name, entry in conventions.items():
        if entry["doc_type"] not in doc_ids:
            raise BuildError(f"grid: convention {name} names unknown {entry['doc_type']}")
    prefixes = [entry["prefix"] for entry in raw["row_classes"]]
    parameters = []
    for entry in raw["parameters"]:
        item = {
            "id": entry["id"],
            "name_pl": entry["name_pl"],
            "name_en": entry["name_en"],
            "role": entry["role"],
            "labels": list(entry["labels"]),
            "units": list(entry["units"]),
            "value": entry["value"],
            "codes": list(entry.get("codes") or []),
            "grids": list(entry["grids"]),
        }
        if item["role"] not in GRID_ROLES:
            raise BuildError(f"grid: {item['id']}: role {item['role']!r}")
        if item["value"] not in GRID_VALUE_KINDS:
            raise BuildError(f"grid: {item['id']}: value kind {item['value']!r}")
        if (item["value"] == "kod") != bool(item["codes"]) or BLANK_MARK in item["codes"]:
            raise BuildError(f"grid: {item['id']}: a kod lists its codes, none the blank mark")
        if not item["labels"] or not item["units"]:
            raise BuildError(f"grid: {item['id']}: no labels or no units")
        for label in item["labels"]:
            if any(bad in label for bad in LABEL_FORBIDDEN) or label != label.strip():
                raise BuildError(f"grid: {item['id']}: label {label!r} breaks the label rule")
            if any(label.startswith(f"{prefix} ") for prefix in prefixes):
                raise BuildError(f"grid: {item['id']}: label {label!r} starts with a prefix")
        parameters.append(item)
    row_classes = [
        {
            "id": entry["id"],
            "prefix": entry["prefix"],
            "name_pl": entry["name_pl"],
            "name_en": entry["name_en"],
            "role": entry["role"],
            "typical_units": list(entry["typical_units"]),
            "value": entry["value"],
            "grids": list(entry["grids"]),
        }
        for entry in raw["row_classes"]
    ]
    order_columns = [
        {
            "id": entry["id"],
            "header": entry["header"],
            "name_en": entry["name_en"],
            "value": entry["value"],
        }
        for entry in raw["order_columns"]
    ]
    ids = [item["id"] for item in [*parameters, *row_classes, *order_columns]]
    check_unique(ids, "grid parameter")
    if bad := [item for item in ids if not PARAMETER_ID_RE.match(item)]:
        raise BuildError(f"grid: ids that are not par.*: {bad}")
    texts = [label for item in parameters for label in item["labels"]]
    texts += prefixes + [item["header"] for item in order_columns]
    if duplicates := sorted({text for text in texts if texts.count(text) > 1}):
        raise BuildError(f"grid: labels, prefixes or headers that repeat: {duplicates}")
    for item in [*parameters, *row_classes]:
        if unknown := set(item["grids"]) - set(conventions):
            raise BuildError(f"grid: {item['id']}: unknown grids {sorted(unknown)}")
    return {
        "list_version": raw["list_version"],
        "status": raw["status"],
        "conventions": conventions,
        "key_lines": dict(raw["key_lines"]),
        "parts_of_day": {
            part: {"start": bounds["start"], "end": bounds["end"]}
            for part, bounds in raw["parts_of_day"].items()
        },
        "signature_titles": list(raw["signature_titles"]),
        "value_kinds": dict(raw["value_kinds"]),
        "parameters": parameters,
        "row_classes": row_classes,
        "order_columns": order_columns,
    }


def grid_block(
    payload: dict[str, Any], sources: list[dict[str, str]], previous: dict[str, Any], today: str
) -> dict[str, Any]:
    """Like ``block``, for the grid list: its version hashes everything copied."""
    version = content_hash(payload)[:12]
    same = previous.get("version") == version and previous.get("sources") == sources
    count = sum(len(payload[name]) for name in ("parameters", "row_classes", "order_columns"))
    return {
        "version": version,
        "sources": sources,
        "extracted": previous["extracted"] if same else today,
        "count": count,
        **payload,
    }


# --- output ----------------------------------------------------------------------------------


def block(
    items: list[dict[str, Any]],
    sources: list[dict[str, str]],
    previous: dict[str, Any],
    today: str,
) -> dict[str, Any]:
    version = content_hash(items)[:12]
    # Keep the extraction date while nothing changed, so a rerun is byte-identical.
    same = previous.get("version") == version and previous.get("sources") == sources
    return {
        "version": version,
        "sources": sources,
        "extracted": previous["extracted"] if same else today,
        "count": len(items),
        "items": items,
    }


def source(notes: Path, rel: str) -> dict[str, str]:
    return {"root": "notes", "path": rel, "sha256": sha256(notes / rel)}


def repo_source(path: Path) -> dict[str, str]:
    return {"root": "repo", "path": path.relative_to(REPO_ROOT).as_posix(), "sha256": sha256(path)}


def build(notes: Path, out: Path, today: str) -> tuple[str, list[str]]:
    brief3 = (notes / BRIEF3).read_text(encoding="utf-8").splitlines()
    e_lines = (notes / BRIEF1_E).read_text(encoding="utf-8").splitlines()
    roles_yaml = load_yaml(notes / ROLES)
    checklist = load_yaml(notes / CHECKLIST)
    mapping = load_yaml(MAPPING)
    additions = load_yaml(DOC_ADDITIONS)
    wording = load_yaml(OWN_WORDING)
    grid_raw = load_yaml(notes / GRID_PARAMETERS)

    docs = build_doc_types(brief3, additions)
    roles, lookup = build_roles(brief3, roles_yaml, mapping)
    gaps = build_gaps(brief3, lookup)
    questions = build_questions(e_lines)
    items = build_checklist(checklist, {q["id"] for q in questions})
    reworded = apply_wording(questions, wording["questions"], "text_en", "Brief 1 question")
    mirrors = apply_wording(items, wording["checklist"], "question_pl", "checklist")
    check_mirrors(items, reworded, mirrors)
    warnings = cross_warnings(checklist, {d["id"] for d in docs}, lookup)
    grid = build_grid(grid_raw, {d["id"] for d in docs})

    previous = load_yaml(out) if out.exists() else {}
    previous = previous or {}
    blocks = {
        "doc_type": block(
            docs,
            [source(notes, BRIEF3), repo_source(DOC_ADDITIONS)],
            previous.get("doc_type", {}),
            today,
        ),
        "role_id": block(
            roles,
            [source(notes, ROLES), source(notes, BRIEF3), repo_source(MAPPING)],
            previous.get("role_id", {}),
            today,
        ),
        "gap_type": block(gaps, [source(notes, BRIEF3)], previous.get("gap_type", {}), today),
        "brief1_question": block(
            questions,
            [source(notes, BRIEF1_E), repo_source(OWN_WORDING)],
            previous.get("brief1_question", {}),
            today,
        ),
        "checklist_item": block(
            items,
            [source(notes, CHECKLIST), repo_source(OWN_WORDING)],
            previous.get("checklist_item", {}),
            today,
        ),
        "grid": grid_block(
            grid, [source(notes, GRID_PARAMETERS)], previous.get("grid", {}), today
        ),
    }
    body = yaml.safe_dump(
        {"schema_version": SCHEMA_VERSION, **blocks},
        allow_unicode=True,
        sort_keys=False,
        width=100,
    )
    return HEADER + body, warnings


def notes_root(arg: Path | None, environ: Mapping[str, str] | None = None) -> Path:
    """The folder of the research notes: ``--notes`` first, then ``HUGIN_NOTES_DIR``.

    There is no default location. With neither given, the build stops and says what to set.
    """
    env = os.environ if environ is None else environ
    chosen = arg if arg is not None else (Path(env[NOTES_ENV]) if env.get(NOTES_ENV) else None)
    if chosen is None:
        raise BuildError(
            f"no research notes folder: set {NOTES_ENV} to it or pass --notes DIR"
        )
    return chosen.expanduser()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--notes", type=Path, help=f"research notes folder (or set {NOTES_ENV})")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="file to write")
    parser.add_argument("--date", help="extraction date for changed blocks (default: today)")
    args = parser.parse_args()
    today = args.date or datetime.now().astimezone().date().isoformat()
    try:
        text, warnings = build(notes_root(args.notes), args.out, today)
    except (BuildError, OSError, KeyError, yaml.YAMLError) as exc:
        print(f"build-vocabularies: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    for warning in warnings:
        print(f"build-vocabularies: warning: {warning}", file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    counts = yaml.safe_load(text)
    summary = ", ".join(f"{k} {v['count']}" for k, v in counts.items() if k != "schema_version")
    print(f"build-vocabularies: wrote {args.out} ({summary})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
