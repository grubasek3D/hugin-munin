"""Plan §1.7: the tool makes candidate deviations and gives them to a case model only through
``hugin/case/candidates.py`` (``propose_candidate``, ``add_candidates``), which take fresh
proposals only. The schema refuses a candidate the tool decided itself wherever it is built;
this guard keeps the tool's own path in one place, as the model-id guard keeps model ids in
the registry, and names file and line of every place that leaves it.

What leaves the path, in any ``.py`` file under ``hugin/``:

- a call that builds a ``CandidateDeviation`` (the class, or a class method of it such as
  ``model_validate``), outside the gate;
- a ``CaseModel`` given deviations outside the gate and the store's reader: a ``deviations``
  keyword, a ``**`` splat or a class method (what they hold cannot be seen here);
- ``model_copy(update=...)`` with a ``deviations`` key, a ``**`` splat or an update that is not
  a dict literal;
- ``model_construct``, which skips every validator, the schema's rule included;
- either class imported under another name, which would hide it from this scan;
- since the independent test of 1.7 A3 (2026-12-13): ``model_copy(update=...)`` with a review
  field as a key (``review_state``, ``reviewed_by``, ``reviewed_at``, ``review_history``),
  because ``model_copy`` does not validate; a ``TypeAdapter`` of either class (or of a type
  that names one) outside the gate; either class rebound to another name by an assignment;
  and ``getattr`` that reaches either class by its name as a string.

The store's reader (``hugin/graph/mapping.py``) rebuilds the candidates the store holds with
``CaseModel.model_validate``; the schema refuses a tool-decided candidate there too.

The store's one change to a stored case, ``CaseStore.append_candidates`` (package 1.7, step
A4), stays on the path as well: it withdraws earlier proposals and adds the new candidates
through the gate inside its transaction, and makes candidate nodes only from what the gate
returned (``test_the_stores_append_passes_its_candidates_through_the_gate``).
"""

import ast
from collections.abc import Iterable
from pathlib import Path

import pytest

from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

HUGIN = REPO_ROOT / "app" / "backend" / "hugin"
GATE = HUGIN / "case" / "candidates.py"
READER = HUGIN / "graph" / "mapping.py"
STORE = HUGIN / "graph" / "store.py"
CANDIDATE = "CandidateDeviation"
CASE_MODEL = "CaseModel"
GUARDED = (CANDIDATE, CASE_MODEL)
REVIEW_FIELDS = ("review_state", "reviewed_by", "reviewed_at", "review_history")


def _called(func: ast.expr) -> str | None:
    """The guarded class a call reaches (``X(...)``, ``X.model_validate(...)``,
    ``hugin.case.X(...)``), else the called attribute or name."""
    match func:
        case ast.Name(id=name):
            return name
        case ast.Attribute(value=value, attr=attr):
            inner = _called(value)
            return inner if inner in GUARDED else attr
    return None


def _gives_deviations(call: ast.Call) -> bool:
    if isinstance(call.func, ast.Attribute) and _called(call.func.value) == CASE_MODEL:
        return True  # a class method: its argument's content is not visible here
    return any(keyword.arg in (None, "deviations") for keyword in call.keywords)


def _updates_deviations(call: ast.Call) -> bool:
    for keyword in call.keywords:
        if keyword.arg is None:
            return True
        if keyword.arg == "update":
            value = keyword.value
            if not isinstance(value, ast.Dict):
                return True
            for key in value.keys:
                if key is None or (isinstance(key, ast.Constant) and key.value == "deviations"):
                    return True
    return False


def _sets_review(call: ast.Call) -> bool:
    for keyword in call.keywords:
        if keyword.arg == "update" and isinstance(keyword.value, ast.Dict):
            for key in keyword.value.keys:
                if isinstance(key, ast.Constant) and key.value in REVIEW_FIELDS:
                    return True
    return False


def _names_guarded(node: ast.AST) -> str | None:
    """The guarded class an expression names (``X``, ``hugin.case.X``, ``list[X]``)."""
    for inner in ast.walk(node):
        match inner:
            case ast.Name(id=name) if name in GUARDED:
                return name
            case ast.Attribute(attr=attr) if attr in GUARDED:
                return attr
    return None


def _rebinds(node: ast.AST) -> tuple[str, str] | None:
    """``(class, name)`` when an assignment binds a guarded class itself to a name."""
    match node:
        case ast.Assign(targets=targets, value=ast.Name(id=cls) | ast.Attribute(attr=cls)):
            names = [t.id for t in targets if isinstance(t, ast.Name)]
        case ast.AnnAssign(
            target=ast.Name(id=name), value=ast.Name(id=cls) | ast.Attribute(attr=cls)
        ):
            names = [name]
        case ast.NamedExpr(
            target=ast.Name(id=name), value=ast.Name(id=cls) | ast.Attribute(attr=cls)
        ):
            names = [name]
        case _:
            return None
    if cls in GUARDED and names and names[0] != cls:
        return cls, names[0]
    return None


def _reached_by_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name) and call.func.id == "getattr" and len(call.args) >= 2:
        name = call.args[1]
        if isinstance(name, ast.Constant) and name.value in GUARDED:
            return str(name.value)
    return None


def _call_leak(call: ast.Call, path: Path, gate: Path, reader: Path) -> str | None:
    """What a call does around the gate, if anything: the first rule that matches."""
    called = _called(call.func)
    adapted = next(filter(None, map(_names_guarded, call.args)), None)
    rules = (
        (called == CANDIDATE and path != gate, f"builds a {CANDIDATE}"),
        (
            called == CASE_MODEL and path not in (gate, reader) and _gives_deviations(call),
            f"gives a {CASE_MODEL} deviations",
        ),
        (called == "model_copy" and _updates_deviations(call), "model_copy may replace deviations"),
        (called == "model_copy" and _sets_review(call), "model_copy sets a review field"),
        (
            called == "TypeAdapter" and path != gate and adapted is not None,
            f"adapts {adapted} outside the gate",
        ),
        (called == "model_construct", "model_construct skips the schema"),
    )
    return next((what for hit, what in rules if hit), None)


def _node_leaks(node: ast.AST, path: Path, gate: Path, reader: Path) -> list[str]:
    found: list[str] = []
    if isinstance(node, ast.Import | ast.ImportFrom):
        for alias in node.names:
            short = alias.name.rsplit(".", 1)[-1]
            if short in GUARDED and alias.asname not in (None, short):
                found.append(f"imports {short} as {alias.asname}")
    rebound = _rebinds(node)
    if rebound is not None:
        found.append(f"rebinds {rebound[0]} as {rebound[1]}")
    if isinstance(node, ast.Call):
        by_name = _reached_by_name(node)
        if by_name is not None:
            found.append(f"reaches {by_name} by name")
        leak = _call_leak(node, path, gate, reader)
        if leak is not None:
            found.append(leak)
    return found


def leaks(paths: Iterable[Path], gate: Path = GATE, reader: Path = READER) -> list[str]:
    """``path:line: what`` for every place that builds a candidate or gives a case model
    deviations other than through ``gate`` (``reader`` may rebuild a stored case model)."""
    hits: list[str] = []
    for path in paths:
        where = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        found = [
            (node.lineno, what)
            for node in ast.walk(tree)
            for what in _node_leaks(node, path, gate, reader)
            if hasattr(node, "lineno")
        ]
        hits += [f"{where}:{line}: {what}" for line, what in sorted(found)]
    return hits


def python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def test_the_guard_scans_the_package_and_knows_its_two_places():
    files = python_files(HUGIN)
    assert GATE in files
    assert READER in files
    assert len(files) > 50


def test_no_code_under_hugin_makes_candidates_outside_the_gate():
    hits = leaks(python_files(HUGIN))
    assert hits == [], (
        "candidate deviations are made and added only in hugin/case/candidates.py; found: "
        + ", ".join(hits[:10])
    )


LEAKY = """\
from hugin.case import CandidateDeviation, CaseModel
import hugin.case
from hugin.case import CaseModel as Model

a = CandidateDeviation(deviation_id="d", clause_id="c", statement="s", produced_by=t)
b = hugin.case.CandidateDeviation.model_validate(raw)
c = CaseModel(schema_version=1, case_id="c", sources=s, deviations=(a,))
d = CaseModel(**fields)
e = CaseModel.model_validate_json(text)
f = c.model_copy(update={"deviations": ()})
g = c.model_copy(update=changes)
h = Thing.model_construct()
i = a.model_copy(update={"review_state": "accepted"})
j = a.model_copy(update={"reviewed_by": r, "reviewed_at": now})
k = a.model_copy(update={"review_history": ()})
l = TypeAdapter(CaseModel).validate_python(raw)
m = pydantic.TypeAdapter(list[hugin.case.CandidateDeviation])
CD = CandidateDeviation
n: type = hugin.case.CaseModel
o = getattr(hugin.case, "CandidateDeviation")
"""

CLEAN = """\
from hugin.case import CandidateDeviation, CaseModel

def keep(x: CandidateDeviation) -> bool:
    return isinstance(x, CandidateDeviation)

m = CaseModel(schema_version=1, case_id="c", sources=s, facts=f)
r = row.model_copy(update={"call_id": 1})
CandidateDeviation = CandidateDeviation
t = TypeAdapter(list[int])
u = getattr(row, "call_id")
"""


def test_the_guard_reports_file_and_line_of_each_way_around_the_gate(tmp_path):
    leaky, clean = tmp_path / "leaky.py", tmp_path / "clean.py"
    leaky.write_text(LEAKY, encoding="utf-8")
    clean.write_text(CLEAN, encoding="utf-8")
    assert leaks([clean]) == []
    assert leaks([leaky]) == [
        f"{leaky}:3: imports CaseModel as Model",
        f"{leaky}:5: builds a CandidateDeviation",
        f"{leaky}:6: builds a CandidateDeviation",
        f"{leaky}:7: gives a CaseModel deviations",
        f"{leaky}:8: gives a CaseModel deviations",
        f"{leaky}:9: gives a CaseModel deviations",
        f"{leaky}:10: model_copy may replace deviations",
        f"{leaky}:11: model_copy may replace deviations",
        f"{leaky}:12: model_construct skips the schema",
        f"{leaky}:13: model_copy sets a review field",
        f"{leaky}:14: model_copy sets a review field",
        f"{leaky}:15: model_copy sets a review field",
        f"{leaky}:16: adapts CaseModel outside the gate",
        f"{leaky}:17: adapts CandidateDeviation outside the gate",
        f"{leaky}:18: rebinds CandidateDeviation as CD",
        f"{leaky}:19: rebinds CaseModel as n",
        f"{leaky}:20: reaches CandidateDeviation by name",
    ]


def test_the_gate_may_build_and_add_and_the_reader_may_only_rebuild(tmp_path):
    leaky = tmp_path / "leaky.py"
    leaky.write_text(LEAKY, encoding="utf-8")
    as_gate = leaks([leaky], gate=leaky)
    assert not any("builds a" in hit or "gives a" in hit for hit in as_gate)
    as_reader = leaks([leaky], reader=leaky)
    assert sum("builds a" in hit for hit in as_reader) == 2
    assert not any("gives a" in hit for hit in as_reader)


def _names_called(function: ast.AST) -> set[str]:
    return {
        node.func.id
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }


def test_the_stores_append_passes_its_candidates_through_the_gate():
    tree = ast.parse(STORE.read_text(encoding="utf-8"), filename=str(STORE))
    functions = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}
    # In the append's transaction: the stored case withdrawn and added to by the gate only.
    append = functions["_append"]
    assert {"add_candidates", "_withdrawn", "to_graph"} <= _names_called(append)
    assert "withdraw_proposals" in _names_called(functions["_withdrawn"])
    # The nodes it makes are the graph of the gate's result: to_graph takes add_candidates'.
    assigned = {
        target.id: ast.unparse(node.value)
        for node in ast.walk(append)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert assigned["result"].startswith("add_candidates(base, candidates")
    assert assigned["graph"] == "to_graph(result)"
    # Candidate nodes are made in two places only: a whole case's write and the append's _make.
    makers = sorted(
        name for name, function in functions.items() if "_CREATE_NODES" in ast.unparse(function)
    )
    assert makers == ["_make", "_write"]
    assert "_make" in _names_called(append)
