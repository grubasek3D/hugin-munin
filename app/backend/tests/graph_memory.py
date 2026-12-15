"""An in-memory graph that answers ``CaseStore``'s queries as Neo4j would, with transactions:
the unit tests of the candidates' append (package 1.7, step A4) run the store's real code on
it, with no server.

It knows exactly the store's constant queries (``hugin.graph.store``): the schema statements,
the existence check, the node and edge creates, the read, the census, and the append's delete
and re-sequence. Any other query is an ``AssertionError``. A write transaction works on a copy and
replaces the graph only when its function returns, so a failure anywhere in it leaves the graph
as it was. Item keys are unique per case (``ConstraintError``, as the store's constraints).
``before`` runs a hook before a query, to change the graph as a concurrent writer would;
``fail_at`` raises when a query runs. The live counterpart is ``tests/test_candidates_store.py``.
"""

import copy
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pytz
from neo4j.exceptions import Neo4jError
from neo4j.time import DateTime

from hugin.graph import store
from hugin.graph.mapping import ITEM_KEYS, OWNERSHIP, OWNERSHIP_DEPTH


def constraint_error(message: str) -> Neo4jError:
    return Neo4jError._hydrate_neo4j(
        code="Neo.ClientError.Schema.ConstraintValidationFailed", message=message
    )


@dataclass
class Node:
    label: str
    props: dict[str, Any]


@dataclass
class Edge:
    type: str
    start: str
    end: str
    props: dict[str, Any]


@dataclass
class State:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    made: int = 0


class Result:
    def __init__(self, rows: list[dict[str, Any]] | None = None, created: int = 0) -> None:
        self.rows = rows or []
        self.created = created

    def __iter__(self):
        return iter(self.rows)

    def single(self, strict: bool = False) -> dict[str, Any] | None:
        if strict:
            assert len(self.rows) == 1
        return self.rows[0] if self.rows else None

    def consume(self) -> Any:
        created = self.created

        class Counters:
            relationships_created = created

        class Summary:
            counters = Counters()

        return Summary()


class Record(dict[str, Any]):
    def data(self) -> dict[str, Any]:
        return dict(self)


def _driver_value(value: Any) -> Any:
    if isinstance(value, datetime):
        minutes = int(value.utcoffset().total_seconds() // 60)  # type: ignore[union-attr]
        return DateTime.from_native(value.astimezone(pytz.FixedOffset(minutes)))
    if isinstance(value, tuple):
        return list(value)
    return value


class MemoryGraph:
    """The graph and its transactions (module docstring)."""

    def __init__(self) -> None:
        self.state = State()
        self.queries: list[str] = []
        self.before: dict[str, Callable[[MemoryGraph], None]] = {}
        self.fail_at: dict[str, BaseException] = {}

    # --- a view for the tests ------------------------------------------------------------------

    def snapshot(self) -> tuple[dict[str, tuple[str, dict[str, Any]]], list[tuple[Any, ...]]]:
        """Every node (id, label, properties) and edge, as plain values, for comparison."""
        nodes = {key: (n.label, copy.deepcopy(n.props)) for key, n in self.state.nodes.items()}
        edges = sorted(
            (e.type, e.start, e.end, tuple(sorted((k, repr(v)) for k, v in e.props.items())))
            for e in self.state.edges
        )
        return nodes, edges

    def find(self, label: str, **props: Any) -> list[str]:
        return [
            key
            for key, node in self.state.nodes.items()
            if node.label == label and all(node.props.get(k) == v for k, v in props.items())
        ]

    def add_edge(self, edge_type: str, start: str, end: str, **props: Any) -> None:
        self.state.edges.append(Edge(edge_type, start, end, dict(props)))

    def add_node(self, label: str, **props: Any) -> str:
        self.state.made += 1
        key = f"4:m:{self.state.made}"
        self.state.nodes[key] = Node(label, dict(props))
        return key

    # --- the driver's side ---------------------------------------------------------------------

    def session(self, database: str) -> "Session":
        assert database == "neo4j"
        return Session(self)


class Session:
    def __init__(self, graph: MemoryGraph) -> None:
        self.graph = graph

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute_write(self, work: Callable[..., Any], *args: Any) -> Any:
        working = copy.deepcopy(self.graph.state)
        result = work(Tx(self.graph, working), *args)
        self.graph.state = working  # commit: only when the function returned
        return result

    def execute_read(self, work: Callable[..., Any], *args: Any) -> Any:
        return work(Tx(self.graph, copy.deepcopy(self.graph.state)), *args)

    def run(self, query: str, parameters: Mapping[str, Any] | None = None) -> Result:
        return Tx(self.graph, self.graph.state).run(query, parameters)


class Tx:
    def __init__(self, graph: MemoryGraph, state: State) -> None:
        self.graph = graph
        self.state = state

    def run(self, query: str, parameters: Mapping[str, Any] | None = None) -> Result:  # noqa: PLR0911
        params = dict(parameters or {})
        self.graph.queries.append(query)
        hook = self.graph.before.pop(query, None)
        if hook is not None:
            # A concurrent writer's change, seen by this transaction from here on.
            saved, self.graph.state = self.graph.state, self.state
            hook(self.graph)
            self.graph.state = saved
        failure = self.graph.fail_at.get(query)
        if failure is not None:
            raise failure
        if query in store.SCHEMA:
            return Result()
        if query == store._EXISTS:
            return Result([{"found": len(self._cases(params["case_id"]))}])
        for label, text in store._CREATE_NODES.items():
            if query == text:
                return self._create_nodes(label, params["rows"])
        for edge_type, text in store._CREATE_EDGES.items():
            if query == text:
                return self._create_edges(edge_type, params["rows"])
        if query == store._READ:
            return self._read(params["case_id"])
        if query == store._CENSUS:
            return self._census(params["case_id"])
        if query == store._DELETE_PROPOSALS:
            return self._delete_proposals(params["case_id"], params["ids"], params["component"])
        if query == store._RESEQUENCE:
            return self._resequence(params["case_id"], params["rows"])
        raise AssertionError("a query the store does not hold")

    # --- the queries -----------------------------------------------------------------------------

    def _cases(self, case_id: str) -> list[str]:
        return [
            key
            for key, node in self.state.nodes.items()
            if node.label == "Case" and node.props.get("case_id") == case_id
        ]

    def _create_nodes(self, label: str, rows: list[dict[str, Any]]) -> Result:
        out = []
        for row in rows:
            props = dict(row["props"])
            item_key = ITEM_KEYS.get(label)
            if item_key is not None:
                for node in self.state.nodes.values():
                    if (
                        node.label == label
                        and node.props.get("case_id") == props.get("case_id")
                        and node.props.get(item_key) == props.get(item_key)
                    ):
                        raise constraint_error(
                            f"Node(1) already exists with label `{label}` and properties"
                            f" `case_id` = '{props.get('case_id')}', `{item_key}` = ..."
                        )
            self.state.made += 1
            key = f"4:m:{self.state.made}"
            self.state.nodes[key] = Node(label, props)
            out.append({"key": row["key"], "id": key})
        return Result(out)

    def _create_edges(self, edge_type: str, rows: list[dict[str, Any]]) -> Result:
        made = 0
        for row in rows:
            if row["start"] in self.state.nodes and row["end"] in self.state.nodes:
                self.state.edges.append(Edge(edge_type, row["start"], row["end"], row["props"]))
                made += 1
        return Result(created=made)

    def _owned(self, case_key: str) -> list[str]:
        found: list[str] = []
        level = [case_key]
        for _ in range(OWNERSHIP_DEPTH):
            level = [e.end for e in self.state.edges if e.start in level and e.type in OWNERSHIP]
            found += [key for key in level if key not in found]
        return found

    def _read(self, case_id: str) -> Result:
        cases = self._cases(case_id)
        if not cases:
            return Result()
        (case_key,) = cases
        rows = []
        for key in [case_key, *self._owned(case_key)]:
            node = self.state.nodes[key]
            rows.append(
                Record(
                    id=key,
                    labels=[node.label],
                    props={k: _driver_value(v) for k, v in node.props.items()},
                    out=[
                        {
                            "type": e.type,
                            "end": e.end,
                            "props": {k: _driver_value(v) for k, v in e.props.items()},
                        }
                        for e in self.state.edges
                        if e.start == key
                    ],
                )
            )
        return Result(rows)

    def _census(self, case_id: str) -> Result:
        cases = self._cases(case_id)
        if not cases:
            return Result()
        labels = Counter(self.state.nodes[k].label for k in [cases[0], *self._owned(cases[0])])
        return Result([{"label": label, "nodes": n} for label, n in sorted(labels.items())])

    def _deviations(self, case_id: str) -> dict[str, str]:
        """The case's candidates by id: id -> node key."""
        cases = self._cases(case_id)
        if not cases:
            return {}
        keys = [
            e.end for e in self.state.edges if e.start == cases[0] and e.type == "HAS_DEVIATION"
        ]
        return {self.state.nodes[k].props["deviation_id"]: k for k in keys}

    def _delete_proposals(self, case_id: str, ids: list[str], component: str) -> Result:
        deleted = 0
        for deviation_id, key in self._deviations(case_id).items():
            props = self.state.nodes[key].props
            reviewed = any(e.start == key and e.type == "HAS_REVIEW" for e in self.state.edges)
            if (
                deviation_id in ids
                and props.get("produced_by_kind") == "tool"
                and props.get("produced_by_component") == component
                and props.get("review_state") == "proposal"
                and not reviewed
            ):
                del self.state.nodes[key]
                self.state.edges = [e for e in self.state.edges if key not in (e.start, e.end)]
                deleted += 1
        return Result([{"deleted": deleted}])

    def _resequence(self, case_id: str, rows: list[dict[str, Any]]) -> Result:
        held = self._deviations(case_id)
        moved = 0
        for row in rows:
            key = held.get(row["id"])
            if key is not None:
                self.state.nodes[key].props["seq"] = row["seq"]
                moved += 1
        return Result([{"moved": moved}])
