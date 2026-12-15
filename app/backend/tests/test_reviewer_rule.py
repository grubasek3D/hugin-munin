"""D203: no review act of any reviewed item of the case model, the current one or one in its
history, names a reviewer whose role the tool assigned (``role_basis="assigned_by_tool"``),
whoever produced the item. The positive rule (who is a legitimate reviewer) waits for phase 3.

The rule lives once, in the provenance block ``Derived``, and every reviewed item type
inherits it. The reviewed item types are found, not listed: every model class the case model
can hold that carries a review field. One item of each is taken from the rich case model
(``tests/graph_cases.py``, which sets every field of every case-model class) and checked through
the constructor, its history, the JSON loader and the graph store's reader. The last tests fail
when a reviewed item type is added without the rule: one outside ``Derived``, one that
overrides the rule, or one the rich case model does not hold.
"""

import ast
import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import TypeAliasType, get_args

import pytest
from pydantic import BaseModel, ValidationError

from hugin.case import (
    ByHuman,
    CaseModel,
    Derived,
    Observation,
    ReviewDecision,
    RoleRef,
)
from hugin.case.values import iter_models
from hugin.core.config import REPO_ROOT
from hugin.graph.mapping import CaseGraph, GraphMappingError, from_graph, to_graph
from tests.graph_cases import T0, T1, T2, TOOL, rich_case_model

pytestmark = pytest.mark.unit

HUGIN = REPO_ROOT / "app" / "backend" / "hugin"
VALUES = HUGIN / "case" / "values.py"
RULE = "_no_reviewer_assigned_by_the_tool"
REVIEW_FIELDS = frozenset({"review_state", "reviewed_by", "reviewed_at", "review_history"})
# The review act itself: checked through the item that holds it, not an item of its own.
ACT = ReviewDecision

PERSON = RoleRef(role_id="role.pelnomocnik_ds_jakosci", role_basis="operator_supplied")
BY_THE_TOOL = RoleRef(role_id="role.pelnomocnik_ds_jakosci", role_basis="assigned_by_tool")
PRODUCERS = {"by the tool": TOOL, "by a person": ByHuman(person=PERSON)}
MODEL = rich_case_model()


def reachable(root: type[BaseModel]) -> set[type[BaseModel]]:
    """Every model class a field of ``root`` can hold, through tuples, unions, ``Annotated``
    and ``type`` aliases, ``root`` included."""
    found: set[type[BaseModel]] = set()
    todo: list[object] = [root]
    while todo:
        hint = todo.pop()
        if isinstance(hint, TypeAliasType):
            todo.append(hint.__value__)
        elif isinstance(hint, type) and issubclass(hint, BaseModel):
            if hint not in found:
                found.add(hint)
                todo.extend(field.annotation for field in hint.model_fields.values())
        else:
            todo.extend(get_args(hint))
    return found


def is_reviewed(cls: type[BaseModel]) -> bool:
    return cls is not ACT and bool(REVIEW_FIELDS & set(cls.model_fields))


CLASSES = reachable(CaseModel) | {type(m) for m in iter_models(MODEL)}
ITEM_TYPES = sorted((c for c in CLASSES if is_reviewed(c)), key=lambda c: c.__name__)


def sample(cls: type[BaseModel]) -> BaseModel:
    """The first item of ``cls`` in the rich case model."""
    found = [m for m in iter_models(MODEL) if type(m) is cls]
    assert found, f"{cls.__name__} carries a review state: add one to tests/graph_cases.py"
    return found[0]


def item_id(item: BaseModel) -> str:
    assert isinstance(item, Derived)
    assert item.id_field is not None, f"{type(item).__name__} names no id_field"
    return str(getattr(item, item.id_field))


def reviewed(
    item: BaseModel,
    current: RoleRef = PERSON,
    history: tuple[RoleRef, ...] = (),
    producer: object = None,
) -> BaseModel:
    """``item`` accepted at T2 by ``current``, after one rejection per reviewer in
    ``history``, oldest first; ``producer`` replaces who produced it."""
    times = (T0, T1)
    acts = tuple(
        ReviewDecision(state="rejected", reviewed_by=by, reviewed_at=times[n])
        for n, by in enumerate(history)
    )
    data = item.model_dump() | {
        "review_state": "accepted",
        "reviewed_by": current,
        "reviewed_at": T2,
        "review_history": acts,
    }
    if producer is not None:
        data["produced_by"] = producer
    return type(item).model_validate(data)


def refused(make: Callable[[], object]) -> str:
    with pytest.raises(ValidationError) as caught:
        make()
    return str(caught.value)


def place(item: BaseModel) -> tuple[str, int]:
    """The case-model list that holds ``item``, and its index there."""
    for name in CaseModel.model_fields:
        value = getattr(MODEL, name)
        if isinstance(value, tuple) and item in value:
            return name, value.index(item)
    raise AssertionError(f"{type(item).__name__} is not an item of the case model")


def model_with(original: BaseModel, item: BaseModel) -> CaseModel:
    """The rich case model with ``item`` in place of ``original``."""
    name, index = place(original)
    items = list(getattr(MODEL, name))
    items[index] = item
    fields = {field: getattr(MODEL, field) for field in CaseModel.model_fields}
    return CaseModel(**fields | {name: tuple(items)})


def case_text(item: BaseModel) -> Iterator[str]:
    """Strings in ``item`` with a space in them: statements, questions, quotes, words as
    written. Ids, codes and hashes have none."""
    stack: list[object] = [item.model_dump()]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, list | tuple | set | frozenset):
            stack.extend(value)
        elif isinstance(value, str) and " " in value.strip():
            yield value


# --- What is covered -----------------------------------------------------------------------------


def test_the_reviewed_item_types_are_found_and_a_grid_observation_is_not_one():
    names = {cls.__name__ for cls in ITEM_TYPES}
    assert names >= {"Fact", "StaySegment", "PersonRef", "Gap", "CandidateDeviation"}
    # A reading of a cell has no review state (model.py): nothing for the rule to hold.
    assert Observation in CLASSES
    assert not REVIEW_FIELDS & set(Observation.model_fields)


# --- The rule, on every reviewed item type --------------------------------------------------------


@pytest.mark.parametrize("producer", PRODUCERS, ids=list(PRODUCERS))
@pytest.mark.parametrize("cls", ITEM_TYPES, ids=lambda c: c.__name__)
def test_the_tool_cannot_review_any_item(cls, producer):
    """The current act: the rule is about the reviewer, so it holds whoever produced the
    item; a person (here ``operator_supplied``) still reviews."""
    item = sample(cls)
    by = PRODUCERS[producer]
    assert reviewed(item, PERSON, producer=by).reviewed_by == PERSON
    message = refused(lambda: reviewed(item, BY_THE_TOOL, producer=by))
    assert f"{cls.__name__} {item_id(item)}, review act 0: the tool cannot review" in message


@pytest.mark.parametrize(
    ("current", "history", "act"),
    [
        (PERSON, (BY_THE_TOOL,), 0),
        (PERSON, (PERSON, BY_THE_TOOL), 1),
        (BY_THE_TOOL, (PERSON,), 1),
    ],
    ids=["first act by the tool", "later act by the tool", "current act after a person's"],
)
@pytest.mark.parametrize("cls", ITEM_TYPES, ids=lambda c: c.__name__)
def test_no_act_in_the_history_is_the_tools(cls, current, history, act):
    """Acts are numbered as the graph store numbers its review nodes: history oldest first,
    then the current act."""
    item = sample(cls)
    assert reviewed(item, PERSON, (PERSON, PERSON)).review_history
    message = refused(lambda: reviewed(item, current, history))
    assert f"{cls.__name__} {item_id(item)}, review act {act}: the tool" in message


@pytest.mark.parametrize("cls", ITEM_TYPES, ids=lambda c: c.__name__)
def test_a_withdrawal_by_the_tool_is_refused_too(cls):
    """Withdrawing a decision is a review act like the others."""
    item = reviewed(sample(cls), PERSON, (PERSON,))
    data = item.model_dump() | {"review_state": "proposal", "reviewed_by": PERSON}
    assert cls.model_validate(data).review_state == "proposal"
    message = refused(lambda: cls.model_validate(data | {"reviewed_by": BY_THE_TOOL}))
    assert f"{item_id(item)}, review act 1: the tool cannot review" in message


@pytest.mark.parametrize("cls", ITEM_TYPES, ids=lambda c: c.__name__)
def test_the_refusal_names_the_id_and_the_code_never_case_text(cls):
    item = sample(cls)
    message = refused(lambda: reviewed(item, BY_THE_TOOL))
    assert item_id(item) in message
    assert "assigned_by_tool (V12)" in message
    texts = list(case_text(item))
    assert texts, "the sample holds no case text to look for"
    assert [text for text in texts if text in message] == []


# --- The JSON loader and the graph store's reader -----------------------------------------------


@pytest.mark.parametrize("cls", ITEM_TYPES, ids=lambda c: c.__name__)
def test_the_json_loader_refuses_an_item_the_tool_reviewed(cls):
    original = sample(cls)
    model = model_with(original, reviewed(original, PERSON, (PERSON,)))
    data = json.loads(model.model_dump_json())
    assert CaseModel.model_validate_json(json.dumps(data)) == model
    name, index = place(original)
    for number in (0, 1):  # the act in the history, then the current one
        changed = json.loads(json.dumps(data))
        entry = changed[name][index]
        act = entry["review_history"][0] if number == 0 else entry
        act["reviewed_by"]["role_basis"] = "assigned_by_tool"
        with pytest.raises(ValidationError) as caught:
            CaseModel.model_validate_json(json.dumps(changed))
        expected = f"{item_id(original)}, review act {number}: the tool cannot review"
        assert expected in str(caught.value)


def tampered(graph: CaseGraph, item: BaseModel, act: int) -> CaseGraph:
    """``graph`` with the role of the reviewer of ``item``'s act ``act`` marked as assigned by
    the tool, as a write by other code than the mapping could leave it."""
    assert isinstance(item, Derived)
    assert item.id_field is not None
    starts = {edge.start for edge in graph.edges if edge.type == "HAS_REVIEW"}
    (key,) = [
        n.key
        for n in graph.nodes
        if n.key in starts and n.props.get(item.id_field) == item_id(item)
    ]
    acts = {e.end for e in graph.edges if e.type == "HAS_REVIEW" and e.start == key}
    (target,) = [n.key for n in graph.nodes if n.key in acts and n.props["seq"] == act]
    nodes = tuple(
        replace(n, props={**n.props, "reviewed_by_role_basis": "assigned_by_tool"})
        if n.key == target
        else n
        for n in graph.nodes
    )
    assert nodes != graph.nodes
    return CaseGraph(nodes=nodes, edges=graph.edges)


@pytest.mark.parametrize("act", [0, 1], ids=["history act", "current act"])
@pytest.mark.parametrize("cls", ITEM_TYPES, ids=lambda c: c.__name__)
def test_the_stores_reader_refuses_an_item_the_tool_reviewed(cls, act):
    original = sample(cls)
    item = reviewed(original, PERSON, (PERSON,))
    model = model_with(original, item)
    graph = to_graph(model)
    assert from_graph(graph) == model
    with pytest.raises(GraphMappingError, match="not a valid case model") as caught:
        from_graph(tampered(graph, item, act))
    cause = caught.value.__cause__
    assert isinstance(cause, ValidationError)
    assert f"{item_id(item)}, review act {act}: the tool cannot review" in str(cause)


# --- The guard: no reviewed item type without the rule --------------------------------------------


@pytest.mark.parametrize("cls", ITEM_TYPES, ids=lambda c: c.__name__)
def test_every_reviewed_item_type_inherits_the_rule_and_names_its_id(cls):
    """A class of the case model with a review field is a ``Derived`` that does not override
    the rule and names its id field. ``test_the_tool_cannot_review_any_item`` then shows the
    rule fire on it, which also needs an item of it in the rich case model."""
    assert issubclass(cls, Derived), f"{cls.__name__} has review fields outside Derived"
    assert all(RULE not in vars(base) for base in cls.__mro__ if base is not Derived)
    assert cls.id_field in cls.model_fields


def review_blocks(paths: Iterable[Path], home: Path = VALUES) -> list[str]:
    """``path:line: what`` for every class under ``paths`` that declares a review field, or
    defines the rule, other than ``Derived`` (and ``ReviewDecision``, the act) in ``home``."""
    hits = []
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ClassDef):
                continue
            allowed = path == home and node.name in ("Derived", ACT.__name__)
            for stmt in node.body:
                match stmt:
                    case ast.AnnAssign(target=ast.Name(id=name)) if name in REVIEW_FIELDS:
                        what = f"class {node.name} declares {name}"
                    case ast.FunctionDef(name=name) if name == RULE:
                        what = f"class {node.name} defines {name}"
                    case _:
                        continue
                if not allowed or (node.name != "Derived" and what.endswith(RULE)):
                    hits.append(f"{path}:{stmt.lineno}: {what}")
    return hits


def test_no_review_block_under_hugin_outside_derived():
    paths = sorted(HUGIN.rglob("*.py"))
    assert VALUES in paths
    assert review_blocks(paths) == []


def test_the_scan_reports_file_and_line_of_a_review_block_outside_derived(tmp_path):
    leaky = tmp_path / "leaky.py"
    leaky.write_text(
        "from hugin.case.values import Derived, RoleRef\n"
        "\n"
        "\n"
        "class Verdict:\n"
        "    reviewed_by: RoleRef | None = None\n"
        "\n"
        "\n"
        "class Loose(Derived):\n"
        f"    def {RULE}(self):\n"
        "        return self\n"
        "\n"
        "\n"
        "class Derived:  # the name is not enough: only values.py holds the block\n"
        "    review_state: str = 'proposal'\n",
        encoding="utf-8",
    )
    assert review_blocks([leaky]) == [
        f"{leaky}:5: class Verdict declares reviewed_by",
        f"{leaky}:9: class Loose defines {RULE}",
        f"{leaky}:14: class Derived declares review_state",
    ]
