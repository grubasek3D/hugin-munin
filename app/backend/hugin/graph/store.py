"""The case store: a ``CaseModel`` written to Neo4j and read back (package 1.3a).

``CaseStore`` writes a whole case in one transaction and reads it back in one query, through
the mapping in ``hugin.graph.mapping`` (pydantic on both sides). A case is written once:
writing a case id that is stored already is refused (``CaseExistsError``), because its review
decisions cannot be rebuilt from the sources, and ``delete`` removes a case on purpose.

The one change a stored case takes is ``append_candidates`` (package 1.7, step A4; design
note ``tech/candidates-v1.md`` §7): the tool's new candidate deviations, in one transaction,
with the earlier unreviewed candidates of the same tool component that the caller names taken
out. Inside that
transaction the store reads the case, withdraws the named candidates and passes the new ones
through ``hugin.case.candidates.add_candidates`` itself, so what it writes is always what the
gate returned; it then makes only the candidates' nodes and edges. Other changes (a review
act, a re-ingest) come with the phase that needs them.

Every query is a constant of this module. Labels and edge types come from the mapping's fixed
tables, checked against a pattern when the module loads; case text only ever travels as a
parameter (security.md: Cypher is written by us and parameterized). Errors name ids, labels and
counts, never a property value.
"""

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import timezone
from typing import Any, Final

from neo4j import Driver, ManagedTransaction, Session
from neo4j.exceptions import ConstraintError
from neo4j.time import DateTime

from hugin.case.candidates import CandidateRefusedError, add_candidates, withdraw_proposals
from hugin.case.model import CandidateDeviation, CaseModel
from hugin.graph.mapping import (
    CASE,
    DEVIATION,
    EDGES,
    ITEM_KEYS,
    LABELS,
    OWNERSHIP,
    OWNERSHIP_DEPTH,
    PART_LABELS,
    CaseGraph,
    GraphEdge,
    GraphNode,
    Props,
    PropValue,
    from_graph,
    owner_ref,
    to_graph,
)

# Community has one user database.
DATABASE: Final = "neo4j"


class GraphStoreError(Exception):
    """The store refused a write, or holds something the mapping cannot read."""


class CaseExistsError(GraphStoreError):
    """The case is stored already; it is never overwritten."""


class CaseNotFoundError(GraphStoreError):
    """No case with this id is stored."""


class ReviewedCandidatesError(GraphStoreError):
    """An append would take out a candidate that carries a review act, or one that another
    producer made (another tool component or a person): neither is ever replaced or deleted
    (design note §7). ``deviation_id`` names it when the store knows which."""

    def __init__(self, message: str, deviation_id: str | None = None) -> None:
        super().__init__(message)
        self.deviation_id = deviation_id


class CandidatesChangedError(GraphStoreError):
    """The case's candidates are not the ones the caller read: another run or a review act
    changed them meanwhile. Nothing was written; read the case again. ``deviation_id`` names
    the candidate when the store knows which."""

    def __init__(self, message: str, deviation_id: str | None = None) -> None:
        super().__init__(message)
        self.deviation_id = deviation_id


@dataclass(frozen=True, slots=True)
class AppendResult:
    """What one ``append_candidates`` changed: the candidates it made and those it took out,
    by id, and how many kept candidates moved up a place (``seq``) to close the gaps."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    moved: int


# --- Queries -----------------------------------------------------------------------------------

_LABEL = re.compile(r"^[A-Z][A-Za-z]*$")
_TYPE = re.compile(r"^[A-Z][A-Z_]*$")
if not all(_LABEL.match(label) for label in LABELS) or not all(_TYPE.match(t) for t in EDGES):
    raise AssertionError("a label or edge type of the mapping is not a plain name")

# The case id is unique; (case_id, id) is unique per item label; (case_id, owner, seq) is
# unique per part label, so a second review act or cell version written at a place that is
# taken (two writers appending at once) fails instead of making the case unreadable.
# Each constraint brings its own range index. The store's own queries use only the Case one:
# read and delete start at the Case node and walk edges, and the writer creates nodes and
# joins them by element id. The others serve a lookup of one item by its id (the integration
# tests' queries, later a review act). Community has no existence constraint: the writer
# always sets the properties, the reader checks them.
SCHEMA: Final = (
    "CREATE CONSTRAINT hugin_case_key IF NOT EXISTS FOR (n:Case) REQUIRE n.case_id IS UNIQUE",
    *(
        f"CREATE CONSTRAINT hugin_{label.lower()}_key IF NOT EXISTS "
        f"FOR (n:{label}) REQUIRE (n.case_id, n.{key}) IS UNIQUE"
        for label, key in ITEM_KEYS.items()
    ),
    *(
        f"CREATE CONSTRAINT hugin_{label.lower()}_seq IF NOT EXISTS "
        f"FOR (n:{label}) REQUIRE (n.case_id, n.owner, n.seq) IS UNIQUE"
        for label in PART_LABELS
    ),
)
# How Neo4j 5.26 words a violation of hugin_case_key; the message names no constraint. Pinned
# by tests/test_graph_store.py: if the wording changes, a race shows as GraphStoreError.
_CASE_KEY_VIOLATION = re.compile(
    r"^Node\(\d+\) already exists with label `Case` and property `case_id` = "
)

_EXISTS: Final = "MATCH (c:Case {case_id: $case_id}) RETURN count(c) AS found"
_CREATE_NODES: Final = {
    label: (
        f"UNWIND $rows AS row CREATE (n:{label}) SET n = row.props "
        "RETURN row.key AS key, elementId(n) AS id"
    )
    for label in LABELS
}
_CREATE_EDGES: Final = {
    edge_type: (
        "UNWIND $rows AS row "
        "MATCH (a) WHERE elementId(a) = row.start "
        "MATCH (b) WHERE elementId(b) = row.end "
        f"CREATE (a)-[r:{edge_type}]->(b) SET r = row.props"
    )
    for edge_type in EDGES
}
# Everything a case owns hangs below its Case node by the ownership edges, at most
# OWNERSHIP_DEPTH steps down; nothing else is walked, so another case is never reached.
_OWNED: Final = (
    f"MATCH (c:Case {{case_id: $case_id}}) "
    f"OPTIONAL MATCH (c)-[:{'|'.join(OWNERSHIP)}*1..{OWNERSHIP_DEPTH}]->(n) "
    "WITH c, collect(DISTINCT n) AS owned "
)
# One statement, so the case is read as one snapshot.
_READ: Final = (
    _OWNED + "UNWIND [c] + owned AS n "
    "RETURN elementId(n) AS id, labels(n) AS labels, properties(n) AS props, "
    "COLLECT { MATCH (n)-[r]->(m) "
    "RETURN {type: type(r), end: elementId(m), props: properties(r)} } AS out"
)
_DELETE: Final = (
    _OWNED + "FOREACH (n IN owned | DETACH DELETE n) DETACH DELETE c "
    "RETURN size(owned) + 1 AS deleted"
)
# What delete would remove, by label: no row when the case is not stored.
_CENSUS: Final = (
    _OWNED + "UNWIND [c] + owned AS n UNWIND labels(n) AS label "
    "RETURN label, count(*) AS nodes ORDER BY label"
)
# The append's two changes to nodes that exist. A candidate is taken out only while it is a
# proposal of the tool component that asks (``$component``) and has no review act: the gate
# checked that on the transaction's read, and the query checks it again, so a review act that
# landed meanwhile fails the count instead of being deleted. The WHERE clause is one
# conjunction (a unit test pins its parts). A candidate owns nothing else (``HAS_REVIEW`` is
# its only ownership edge), so DETACH DELETE removes the node and its own edges only.
_DELETE_PROPOSALS: Final = (
    f"MATCH (c:{CASE} {{case_id: $case_id}})-[:HAS_DEVIATION]->(d:{DEVIATION}) "
    "WHERE d.deviation_id IN $ids AND d.produced_by_kind = 'tool' "
    "AND d.produced_by_component = $component AND d.review_state = 'proposal' "
    "AND NOT EXISTS { (d)-[:HAS_REVIEW]->() } "
    "DETACH DELETE d RETURN count(*) AS deleted"
)
# A kept candidate's place in the case's list, after earlier ones were taken out: the reader
# wants ``seq`` to run from 0 without a gap.
_RESEQUENCE: Final = (
    f"UNWIND $rows AS row MATCH (c:{CASE} {{case_id: $case_id}})-[:HAS_DEVIATION]->"
    f"(d:{DEVIATION} {{deviation_id: row.id}}) SET d.seq = row.seq RETURN count(d) AS moved"
)


# --- Values to and from the driver -------------------------------------------------------------


def _to_driver(props: Props) -> dict[str, object]:
    return {key: list(value) if isinstance(value, tuple) else value for key, value in props.items()}


def _from_driver(props: Mapping[str, object], where: str) -> dict[str, PropValue]:
    """Driver values as mapping values: a datetime with a fixed UTC offset, a tuple of
    strings for a list. Anything the mapping never writes is refused."""
    found: dict[str, PropValue] = {}
    for key, value in props.items():
        match value:
            case bool() | int() | str():
                found[key] = value
            case DateTime() if value.tzinfo is not None:
                native = value.to_native()
                offset = native.utcoffset()
                if offset is None:
                    raise GraphStoreError(f"{where}: {key} has no UTC offset")
                found[key] = native.replace(tzinfo=timezone(offset))
            case list() if all(isinstance(item, str) for item in value):
                found[key] = tuple(str(item) for item in value)
            case _:
                raise GraphStoreError(f"{where}: {key} holds a {type(value).__name__}")
    return found


def graph_from_records(records: Iterable[Mapping[str, Any]]) -> CaseGraph:
    """The ``CaseGraph`` in the rows of the read query: one row per node, with its outgoing
    edges. Keys are Neo4j element ids."""
    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    for record in records:
        labels = list(record["labels"])
        if len(labels) != 1:
            raise GraphStoreError(f"a node with the labels {labels}, want one")
        key = str(record["id"])
        nodes.append(
            GraphNode(key=key, label=labels[0], props=_from_driver(record["props"], labels[0]))
        )
        for out in record["out"]:
            edges.append(
                GraphEdge(
                    type=str(out["type"]),
                    start=key,
                    end=str(out["end"]),
                    props=_from_driver(out["props"], str(out["type"])),
                )
            )
    return CaseGraph(nodes=tuple(nodes), edges=tuple(edges))


# --- Transactions ------------------------------------------------------------------------------


def _write(tx: ManagedTransaction, graph: CaseGraph, case_id: str) -> None:
    if tx.run(_EXISTS, {"case_id": case_id}).single(strict=True)["found"]:
        raise CaseExistsError(f"case {case_id} is stored already; delete it first")
    ids: dict[str, str] = {}
    for label in LABELS:
        rows = [
            {"key": node.key, "props": _to_driver(node.props)}
            for node in graph.nodes
            if node.label == label
        ]
        if rows:
            for record in tx.run(_CREATE_NODES[label], {"rows": rows}):
                ids[str(record["key"])] = str(record["id"])
    if len(ids) != len(graph.nodes):
        raise GraphStoreError(f"case {case_id}: {len(ids)} nodes made, want {len(graph.nodes)}")
    for edge_type in EDGES:
        rows = [
            {"start": ids[edge.start], "end": ids[edge.end], "props": _to_driver(edge.props)}
            for edge in graph.edges
            if edge.type == edge_type
        ]
        if rows:
            made = tx.run(_CREATE_EDGES[edge_type], {"rows": rows}).consume()
            if made.counters.relationships_created != len(rows):
                raise GraphStoreError(f"case {case_id}: {edge_type} edges not all made")


def _read(tx: ManagedTransaction, case_id: str) -> list[dict[str, Any]]:
    return [record.data() for record in tx.run(_READ, {"case_id": case_id})]


def _census(tx: ManagedTransaction, case_id: str) -> dict[str, int]:
    return {str(r["label"]): int(r["nodes"]) for r in tx.run(_CENSUS, {"case_id": case_id})}


def _delete(tx: ManagedTransaction, case_id: str) -> int:
    record = tx.run(_DELETE, {"case_id": case_id}).single()
    return 0 if record is None else int(record["deleted"])


def _append(
    tx: ManagedTransaction,
    case_id: str,
    candidates: Sequence[CandidateDeviation],
    component: str,
    clauses: AbstractSet[str],
    seen: frozenset[str],
    replacing: tuple[str, ...],
) -> AppendResult:
    """``CaseStore.append_candidates`` in one transaction (its docstring)."""
    records = _read(tx, case_id)
    if not records:
        raise CaseNotFoundError(f"no case {case_id} in the store")
    stored_graph = graph_from_records(records)
    stored = from_graph(stored_graph)
    if {d.deviation_id for d in stored.deviations} != seen:
        raise CandidatesChangedError(f"case {case_id}: its candidates changed since they were read")
    base = _withdrawn(stored, replacing, component)
    # The gate, here: what is written is exactly what add_candidates adds to the stored case.
    result = add_candidates(base, candidates, clauses=clauses)
    added = result.deviations[len(base.deviations) :]
    new_keys = {owner_ref(DEVIATION, d.deviation_id) for d in added}
    graph = to_graph(result)
    nodes = [node for node in graph.nodes if node.key in new_keys]
    if len(nodes) != len(added) or any(node.label != DEVIATION for node in nodes):
        raise GraphStoreError(f"case {case_id}: the new candidates are not plain proposals")
    edges = [e for e in graph.edges if e.start in new_keys or e.end in new_keys]
    _take_out(tx, case_id, replacing, component)
    moved = _close_up(tx, case_id, stored_graph, base)
    _make(tx, case_id, nodes, edges, _element_ids(stored_graph))
    return AppendResult(added=tuple(d.deviation_id for d in added), removed=replacing, moved=moved)


def _withdrawn(stored: CaseModel, replacing: tuple[str, ...], component: str) -> CaseModel:
    """The stored case without the candidates to replace, through the gate."""
    try:
        return withdraw_proposals(stored, replacing, component=component)
    except CandidateRefusedError as exc:
        if exc.code == "not_held":
            raise CandidatesChangedError(
                f"case {stored.case_id}: candidate {exc.deviation_id} is no longer stored",
                exc.deviation_id,
            ) from exc
        why = "another producer made it" if exc.code == "other_producer" else "it has a review act"
        raise ReviewedCandidatesError(
            f"case {stored.case_id}: candidate {exc.deviation_id} is not replaced: {why}",
            exc.deviation_id,
        ) from exc


def _take_out(
    tx: ManagedTransaction, case_id: str, replacing: tuple[str, ...], component: str
) -> None:
    if not replacing:
        return
    parameters = {"case_id": case_id, "ids": list(replacing), "component": component}
    deleted = tx.run(_DELETE_PROPOSALS, parameters)
    if deleted.single(strict=True)["deleted"] != len(replacing):
        raise ReviewedCandidatesError(
            f"case {case_id}: a candidate to replace is no longer an unreviewed proposal of"
            f" {component} (a review act landed meanwhile)"
        )


def _close_up(tx: ManagedTransaction, case_id: str, stored: CaseGraph, base: CaseModel) -> int:
    """The kept candidates at places 0 to k - 1, in their order; how many moved."""
    places = {
        node.props.get("deviation_id"): node.props.get("seq")
        for node in stored.nodes
        if node.label == DEVIATION
    }
    moves = [
        {"id": d.deviation_id, "seq": seq}
        for seq, d in enumerate(base.deviations)
        if places.get(d.deviation_id) != seq
    ]
    if moves:
        moved = tx.run(_RESEQUENCE, {"case_id": case_id, "rows": moves})
        if moved.single(strict=True)["moved"] != len(moves):
            raise GraphStoreError(f"case {case_id}: a kept candidate could not be moved")
    return len(moves)


def _make(
    tx: ManagedTransaction,
    case_id: str,
    nodes: Sequence[GraphNode],
    edges: Sequence[GraphEdge],
    elements: dict[str, str],
) -> None:
    """The new candidates' nodes, then their edges; an edge's other end is a stored node, by
    the element id the read gave (``elements``)."""
    rows = [{"key": node.key, "props": _to_driver(node.props)} for node in nodes]
    if rows:
        for record in tx.run(_CREATE_NODES[DEVIATION], {"rows": rows}):
            elements[str(record["key"])] = str(record["id"])
    for edge_type in EDGES:
        typed = [edge for edge in edges if edge.type == edge_type]
        ends = [(elements.get(edge.start), elements.get(edge.end)) for edge in typed]
        if any(start is None or end is None for start, end in ends):
            raise GraphStoreError(f"case {case_id}: a {edge_type} edge to a node not stored")
        edge_rows = [
            {"start": start, "end": end, "props": _to_driver(edge.props)}
            for edge, (start, end) in zip(typed, ends, strict=True)
        ]
        if edge_rows:
            made = tx.run(_CREATE_EDGES[edge_type], {"rows": edge_rows}).consume()
            if made.counters.relationships_created != len(edge_rows):
                raise GraphStoreError(f"case {case_id}: {edge_type} edges not all made")


def _element_ids(graph: CaseGraph) -> dict[str, str]:
    """The mapping's key of each stored case node and item (``case``, ``Fact/f01``) to its
    element id: what an edge of ``to_graph`` names as its end."""
    found: dict[str, str] = {}
    for node in graph.nodes:
        if node.label == CASE:
            found["case"] = node.key
        elif node.label in ITEM_KEYS:
            item_id = node.props.get(ITEM_KEYS[node.label])
            if isinstance(item_id, str):
                found[owner_ref(node.label, item_id)] = node.key
    return found


class CaseStore:
    """Cases in the graph store. The caller owns the driver (``hugin.graph.smoke.open_driver``)."""

    def __init__(self, driver: Driver, database: str = DATABASE) -> None:
        self._driver = driver
        self._database = database
        self._schema_ready = False

    def _session(self) -> Session:
        return self._driver.session(database=self._database)

    def ensure_schema(self) -> None:
        """Create the constraints if they are missing; safe to run at every start. ``write``
        runs it once per store object."""
        with self._session() as session:
            for statement in SCHEMA:
                session.run(statement).consume()
        self._schema_ready = True

    def write(self, model: CaseModel) -> None:
        """Store ``model`` in one transaction: all of it or nothing."""
        graph = to_graph(model)
        if not self._schema_ready:
            self.ensure_schema()
        try:
            with self._session() as session:
                session.execute_write(_write, graph, model.case_id)
        except ConstraintError as exc:
            if _CASE_KEY_VIOLATION.match(exc.message or ""):
                # Another writer stored the same case between the check and the commit.
                raise CaseExistsError(f"case {model.case_id} was stored meanwhile") from exc
            # Any other key: a mapping bug or a stray node, never a benign race.
            raise GraphStoreError(
                f"case {model.case_id}: a uniqueness constraint refused the write"
            ) from exc

    def read(self, case_id: str) -> CaseModel:
        """The stored case, validated as a ``CaseModel``."""
        with self._session() as session:
            records = session.execute_read(_read, case_id)
        if not records:
            raise CaseNotFoundError(f"no case {case_id} in the store")
        return from_graph(graph_from_records(records))

    def census(self, case_id: str) -> dict[str, int]:
        """The nodes of a stored case by label, its Case node included: what ``delete`` would
        remove. Empty when no case of this id is stored."""
        with self._session() as session:
            return session.execute_read(_census, case_id)

    def delete(self, case_id: str) -> int:
        """Remove the case and everything it owns; the number of nodes removed (0: none)."""
        with self._session() as session:
            return session.execute_write(_delete, case_id)

    def append_candidates(
        self,
        case_id: str,
        candidates: Sequence[CandidateDeviation],
        *,
        component: str,
        clauses: AbstractSet[str],
        seen: Collection[str],
        replacing: Iterable[str] = (),
    ) -> AppendResult:
        """Add the new ``candidates`` of the tool component ``component`` (``candidates-v1``)
        to the stored case, and take out the earlier candidates ``replacing`` names, in one
        transaction: all of it or nothing.

        In the transaction: the case is read; its candidates must be exactly ``seen`` (the
        ids the caller's read held), else ``CandidatesChangedError``; ``replacing`` is
        withdrawn through the gate (``withdraw_proposals``: fresh proposals of ``component``
        only; a reviewed candidate, another tool's or a person's is
        ``ReviewedCandidatesError``); ``candidates`` go through ``add_candidates`` with the
        corpus's ``clauses`` (a refusal, ``CandidateRefusedError``, is the caller's bug).
        Then the named candidates are deleted (the delete query checks again that each is an
        unreviewed proposal of ``component``), the kept ones take places 0 to k - 1 in their
        order, and the new ones are made after them with their ``RESTS_ON``, ``CITES`` and
        ``HAS_DEVIATION`` edges. No other node or edge of the case is touched.
        """
        if not isinstance(clauses, AbstractSet):
            raise TypeError("clauses must be a set of clause ids")
        if not self._schema_ready:
            self.ensure_schema()
        named = tuple(dict.fromkeys(replacing))
        try:
            with self._session() as session:
                return session.execute_write(
                    _append, case_id, tuple(candidates), component, clauses, frozenset(seen), named
                )
        except ConstraintError as exc:
            # Another writer made a candidate under one of these ids between the read and the
            # commit; the uniqueness constraint keeps the case readable.
            raise CandidatesChangedError(
                f"case {case_id}: a uniqueness constraint refused the append"
            ) from exc
