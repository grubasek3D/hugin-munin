"""The case model as a graph and back: mapping ``graph-store-v1`` (package 1.3a).

``to_graph`` turns a ``CaseModel`` into a ``CaseGraph``: plain nodes and edges whose properties
Neo4j can hold (a string, an integer, a boolean, a datetime with a UTC offset, a tuple of
strings; never None). ``from_graph`` turns a ``CaseGraph`` back and validates it as a
``CaseModel``, so pydantic is the boundary on both sides of the store. Both are pure: the unit
tests run them with no server, and ``hugin.graph.store`` only moves a ``CaseGraph`` to and from
Neo4j.

The layout (design note ``tech/graph-store-v1.md``):

- One node per item of the case model: ``Case``, ``Source``, ``Fact``, ``StaySegment``,
  ``Person``, ``Gap``, ``Observation``, ``CandidateDeviation``. Each belongs to its case through
  a ``HAS_*`` edge and carries ``case_id`` and ``seq``, its place in the model's list.
- What an item holds a list of becomes owned nodes ("parts"): ``ReviewDecision`` (every
  review act), ``ObservationVersion`` (every value of a grid cell), ``PersonRole``,
  ``SuggestedRole``. A part carries ``case_id``, ``owner`` (its item as ``<label>/<id>``) and
  ``seq``, so the store can refuse a second part with the same place.
- A quote is a ``CITES`` edge to its ``Source``, with the span's properties and the field the
  span fills (``citations``, ``effective``, ``cell``...).
- A value object inside a node (``RoleRef``, ``TimeStamp``, ``ByTool``, ``ByHuman``) is
  flattened into prefixed properties: ``performer_role_id``, ``effective_start``.
- Links between items are edges: ``LINKS_TO`` (fact to fact), ``ANSWERED_BY`` (gap to source),
  ``RESTS_ON`` (candidate to its evidence), and ``REFERS_TO`` from an item to each person its
  roles name. ``REFERS_TO`` is derived from the flattened roles, for queries; ``from_graph``
  checks that the edges are exactly the persons the roles name.

The change record: an item's review acts are ``ReviewDecision`` nodes in order, the last one
its current state (cached on the item as ``review_state`` so a query can filter on it); a grid
cell's values are ``ObservationVersion`` nodes, oldest first, the last one the value the cell
shows now. Earlier versions carry the correction that struck them through.

``from_graph`` is strict: an unknown label, edge type or property, an edge between the wrong
labels or out of the case, a node with no owner or two, a gap in a ``seq``, a cached
``review_state`` that is not the latest decision, ``REFERS_TO`` edges that differ from the
roles: each is a ``GraphMappingError``. Errors name labels, property names, edge types and
ids (an id only when it has the id pattern), never a property value: values are case text.
"""

import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Final

from pydantic import BaseModel, ValidationError

from hugin.case.model import (
    CandidateDeviation,
    CaseModel,
    Fact,
    Gap,
    Observation,
    PersonRef,
    SourceStamp,
    StaySegment,
)
from hugin.case.values import (
    ID_PATTERN,
    ByHuman,
    ByTool,
    CitedTimeStamp,
    Derived,
    ReviewDecision,
    RoleRef,
    TextSpan,
    iter_models,
)

MAPPING_VERSION: Final = "graph-store-v1"

type PropValue = str | int | bool | datetime | tuple[str, ...]
type Props = Mapping[str, PropValue]


class GraphMappingError(Exception):
    """A case model that cannot become a graph, or a graph that is not a case model."""


# --- Labels and edge types ---------------------------------------------------------------------

CASE: Final = "Case"
SOURCE: Final = "Source"
FACT: Final = "Fact"
SEGMENT: Final = "StaySegment"
PERSON: Final = "Person"
PERSON_ROLE: Final = "PersonRole"
GAP: Final = "Gap"
SUGGESTED_ROLE: Final = "SuggestedRole"
OBSERVATION: Final = "Observation"
VERSION: Final = "ObservationVersion"
# "Candidate" stays in the label: the store never holds a deviation, only a proposal of one.
DEVIATION: Final = "CandidateDeviation"
REVIEW: Final = "ReviewDecision"

LABELS: Final = (
    CASE,
    SOURCE,
    FACT,
    SEGMENT,
    PERSON,
    PERSON_ROLE,
    GAP,
    SUGGESTED_ROLE,
    OBSERVATION,
    VERSION,
    DEVIATION,
    REVIEW,
)

# The parts an item owns. The store makes (case_id, owner, seq) unique for each of them.
PART_LABELS: Final = (REVIEW, VERSION, PERSON_ROLE, SUGGESTED_ROLE)

# The nodes a case's lists become, with the property that identifies each in its case. The
# store makes (case_id, id property) unique for each of these labels.
ITEM_KEYS: Final[Mapping[str, str]] = {
    SOURCE: "source_id",
    FACT: "fact_id",
    SEGMENT: "segment_id",
    PERSON: "person_ref",
    GAP: "gap_id",
    OBSERVATION: "observation_id",
    DEVIATION: "deviation_id",
}

_REVIEWED = frozenset({FACT, SEGMENT, PERSON, GAP, DEVIATION})
_CITING = frozenset({FACT, SEGMENT, PERSON, PERSON_ROLE, GAP, OBSERVATION, VERSION, DEVIATION})

# Edge type -> (labels it may start at, labels it may end at).
EDGES: Final[Mapping[str, tuple[frozenset[str], frozenset[str]]]] = {
    # Ownership: every node but the case has exactly one owner, at most two steps from it.
    "HAS_SOURCE": (frozenset({CASE}), frozenset({SOURCE})),
    "HAS_FACT": (frozenset({CASE}), frozenset({FACT})),
    "HAS_SEGMENT": (frozenset({CASE}), frozenset({SEGMENT})),
    "HAS_PERSON": (frozenset({CASE}), frozenset({PERSON})),
    "HAS_GAP": (frozenset({CASE}), frozenset({GAP})),
    "HAS_OBSERVATION": (frozenset({CASE}), frozenset({OBSERVATION})),
    "HAS_DEVIATION": (frozenset({CASE}), frozenset({DEVIATION})),
    "HAS_REVIEW": (_REVIEWED, frozenset({REVIEW})),
    "HAS_VERSION": (frozenset({OBSERVATION}), frozenset({VERSION})),
    "HAS_ROLE": (frozenset({PERSON}), frozenset({PERSON_ROLE})),
    "SUGGESTS": (frozenset({GAP}), frozenset({SUGGESTED_ROLE})),
    # Evidence and links.
    "CITES": (_CITING, frozenset({SOURCE})),
    "LINKS_TO": (frozenset({FACT}), frozenset({FACT})),
    "ANSWERED_BY": (frozenset({GAP}), frozenset({SOURCE})),
    "RESTS_ON": (frozenset({DEVIATION}), frozenset({FACT, OBSERVATION, GAP})),
    "REFERS_TO": (
        frozenset({FACT, SEGMENT, PERSON, GAP, OBSERVATION, DEVIATION}),
        frozenset({PERSON}),
    ),
}
OWNERSHIP: Final = (
    "HAS_SOURCE",
    "HAS_FACT",
    "HAS_SEGMENT",
    "HAS_PERSON",
    "HAS_GAP",
    "HAS_OBSERVATION",
    "HAS_DEVIATION",
    "HAS_REVIEW",
    "HAS_VERSION",
    "HAS_ROLE",
    "SUGGESTS",
)
# How far below the case node the ownership tree reaches (the store's read and delete walk it).
OWNERSHIP_DEPTH: Final = 2

# The case's lists, in model order: model field, label, the case's edge to it.
_LISTS: Final = (
    ("facts", FACT, "HAS_FACT"),
    ("segments", SEGMENT, "HAS_SEGMENT"),
    ("persons", PERSON, "HAS_PERSON"),
    ("gaps", GAP, "HAS_GAP"),
    ("observations", OBSERVATION, "HAS_OBSERVATION"),
    ("deviations", DEVIATION, "HAS_DEVIATION"),
)

# Fields a person of the case is not named in: the producer and the reviewers (as V10 in
# hugin.case.model, which does not resolve them either).
_REVIEW_FIELDS = frozenset({"produced_by", "reviewed_by", "review_history"})
_SPAN_PROPS = frozenset(TextSpan.model_fields) - {"source_id"}


@dataclass(frozen=True, slots=True)
class GraphNode:
    """``key`` identifies the node within one ``CaseGraph`` and nothing else: ``to_graph``
    makes readable keys, the store's reader uses Neo4j's element ids."""

    key: str
    label: str
    props: Props


@dataclass(frozen=True, slots=True)
class GraphEdge:
    type: str
    start: str
    end: str
    props: Props


@dataclass(frozen=True, slots=True)
class CaseGraph:
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]


# --- Property values ---------------------------------------------------------------------------


def _join(prefix: str, name: str) -> str:
    return f"{prefix}_{name}" if prefix else name


def _value(value: object) -> PropValue:
    match value:
        case bool() | int() | str():
            return value
        case datetime():
            return fixed_offset(value)
        case tuple() if all(isinstance(item, str) for item in value):
            return tuple(str(item) for item in value)
        case _:
            raise GraphMappingError(f"a {type(value).__name__} cannot be a property")


# Neo4j's DateTime takes offsets from -18:00 to +18:00 (real zones reach +14:00); Python's
# timezone allows up to 24 hours.
_MAX_OFFSET = timedelta(hours=18)


def fixed_offset(value: datetime) -> datetime:
    """The same instant with its UTC offset as a fixed zone.

    The store keeps the offset the writer stated, not a zone name: the case model's JSON form
    does the same. The driver reads offsets back in whole minutes, so an offset with seconds
    (a pre-1900 local mean time) is refused rather than shifted.
    """
    offset = value.utcoffset()
    if offset is None:
        raise GraphMappingError("a datetime without a UTC offset")
    if offset % timedelta(minutes=1):
        raise GraphMappingError("a UTC offset with seconds: the store keeps whole minutes")
    if abs(offset) > _MAX_OFFSET:
        raise GraphMappingError("a UTC offset beyond ±18:00: Neo4j refuses it")
    return value.replace(tzinfo=timezone(offset))


class _Out:
    """The properties of one node or edge being written."""

    def __init__(self, **props: object) -> None:
        self.props: dict[str, PropValue] = {}
        for key, value in props.items():
            self.put(key, value)

    def put(self, key: str, value: object) -> None:
        # Neo4j stores no null, and an empty list has no element type: both are left out and
        # read back as the field's default.
        if value is None or value == ():
            return
        if key in self.props:
            raise GraphMappingError(f"property {key} written twice")
        self.props[key] = _value(value)

    def flat(
        self, prefix: str, model: BaseModel | None, skip: frozenset[str] = frozenset()
    ) -> None:
        if model is None:
            return
        for name in type(model).model_fields:
            if name not in skip:
                self.put(_join(prefix, name), getattr(model, name))


# --- CaseModel -> CaseGraph --------------------------------------------------------------------


class _Builder:
    def __init__(self, case_id: str) -> None:
        self.case_id = case_id
        self.nodes: dict[str, GraphNode] = {}
        self.edges: list[GraphEdge] = []

    def node(self, label: str, key: str, out: _Out) -> str:
        if key in self.nodes:
            raise GraphMappingError(f"node {key} made twice")
        self.nodes[key] = GraphNode(key=key, label=label, props=out.props)
        return key

    def edge(self, edge_type: str, start: str, end: str, out: _Out | None = None) -> None:
        # Endpoints are checked once every node is made (``graph``): a node's spans are
        # collected before the node itself.
        props = {} if out is None else out.props
        self.edges.append(GraphEdge(type=edge_type, start=start, end=end, props=props))

    def item(self, label: str, owner_edge: str, item_id: str, seq: int, out: _Out) -> str:
        out.put("case_id", self.case_id)
        out.put("seq", seq)
        key = self.node(label, owner_ref(label, item_id), out)
        self.edge(owner_edge, "case", key)
        return key

    def child(self, parent: str, owner_edge: str, label: str, seq: int, out: _Out) -> str:
        # An item's key is its owner reference (``item``), so a part names its owner by it.
        out.put("case_id", self.case_id)
        out.put("owner", parent)
        out.put("seq", seq)
        key = self.node(label, f"{parent}/{label}/{seq}", out)
        self.edge(owner_edge, parent, key)
        return key

    def cite(self, start: str, field: str, seq: int, span: TextSpan) -> None:
        out = _Out(field=field, seq=seq)
        out.flat("", span, skip=frozenset({"source_id"}))
        self.edge("CITES", start, f"{SOURCE}/{span.source_id}", out)

    def time(self, key: str, out: _Out, prefix: str, time: CitedTimeStamp | None) -> None:
        if time is None:
            return
        out.flat(prefix, time, skip=frozenset({"span"}))
        if time.span is not None:
            self.cite(key, prefix, 0, time.span)

    def target(self, edge_type: str, start: str, label: str, target_id: str, seq: int) -> None:
        self.edge(edge_type, start, f"{label}/{target_id}", _Out(seq=seq))

    def graph(self) -> CaseGraph:
        for edge in self.edges:
            if edge.start not in self.nodes or edge.end not in self.nodes:
                raise GraphMappingError(f"a {edge.type} edge to or from a node that was not made")
        return CaseGraph(nodes=tuple(self.nodes.values()), edges=tuple(self.edges))


def to_graph(model: CaseModel) -> CaseGraph:
    """The nodes and edges that hold ``model``."""
    b = _Builder(model.case_id)
    b.node(
        CASE,
        "case",
        _Out(
            case_id=model.case_id,
            schema_version=model.schema_version,
            graph_mapping=MAPPING_VERSION,
        ),
    )
    for seq, source in enumerate(model.sources):
        out = _Out()
        out.flat("", source)
        b.item(SOURCE, "HAS_SOURCE", source.source_id, seq, out)
    keys: list[tuple[str, Derived | Observation]] = []
    for seq, fact in enumerate(model.facts):
        keys.append((_fact(b, fact, seq), fact))
    for seq, segment in enumerate(model.segments):
        keys.append((_segment(b, segment, seq), segment))
    for seq, person in enumerate(model.persons):
        keys.append((_person(b, person, seq), person))
    for seq, gap in enumerate(model.gaps):
        keys.append((_gap(b, gap, seq), gap))
    for seq, observation in enumerate(model.observations):
        keys.append((_observation(b, observation, seq), observation))
    for seq, deviation in enumerate(model.deviations):
        keys.append((_deviation(b, deviation, seq), deviation))
    for key, item in keys:
        own = item.person_ref if isinstance(item, PersonRef) else None
        for person_ref in persons_named(item, own):
            b.edge("REFERS_TO", key, f"{PERSON}/{person_ref}")
    return b.graph()


def owner_ref(label: str, item_id: str) -> str:
    """How a part names the item it belongs to: ``Fact/f01``. Ids have no ``/``."""
    return f"{label}/{item_id}"


def persons_named(item: BaseModel, own: str | None = None) -> list[str]:
    """The person keys the roles inside ``item`` name, sorted; not the producer's or the
    reviewers', and not ``own`` (a person's roles name that person)."""
    keys = {
        model.person_ref
        for model in iter_models(item, skip=_REVIEW_FIELDS)
        if isinstance(model, RoleRef) and model.person_ref is not None
    }
    if own is not None:
        keys.discard(own)
    return sorted(keys)


def _produced_by(out: _Out, produced: ByTool | ByHuman) -> None:
    out.put("produced_by_kind", produced.kind)
    match produced:
        case ByTool():
            out.flat("produced_by", produced, skip=frozenset({"kind"}))
        case ByHuman(person=person):
            out.flat("produced_by_person", person)


def _derived(b: _Builder, key: str, out: _Out, item: Derived) -> None:
    """The provenance block: citations, the flattened provenance, and the review record.

    Every review act is a node, oldest first: the history, then the latest move. V12 sets
    ``reviewed_by`` and ``reviewed_at`` exactly when a person has acted, so the item's three
    review fields and its history are one list of decisions. ``review_state`` stays on the item
    as well, for queries."""
    for seq, span in enumerate(item.citations):
        b.cite(key, "citations", seq, span)
    out.flat("asserted_by", item.asserted_by)
    b.time(key, out, "recorded", item.recorded)
    b.time(key, out, "effective", item.effective)
    _produced_by(out, item.produced_by)
    out.put("review_state", item.review_state)
    decisions = list(item.review_history)
    if item.reviewed_by is not None and item.reviewed_at is not None:
        decisions.append(
            ReviewDecision(
                state=item.review_state,
                reviewed_by=item.reviewed_by,
                reviewed_at=item.reviewed_at,
            )
        )
    for seq, decision in enumerate(decisions):
        act = _Out(state=decision.state, reviewed_at=decision.reviewed_at)
        act.flat("reviewed_by", decision.reviewed_by)
        b.child(key, "HAS_REVIEW", REVIEW, seq, act)


def _fact(b: _Builder, fact: Fact, seq: int) -> str:
    out = _Out(
        fact_id=fact.fact_id,
        kind=fact.kind,
        statement=fact.statement,
        status=fact.status,
        attribute=fact.attribute,
        diagnosis_role=fact.diagnosis_role,
    )
    out.flat("performer", fact.performer)
    key = f"{FACT}/{fact.fact_id}"
    _derived(b, key, out, fact)
    for link_seq, link in enumerate(fact.links):
        out_link = _Out(relation=link.relation, seq=link_seq)
        b.edge("LINKS_TO", key, f"{FACT}/{link.fact_id}", out_link)
    return b.item(FACT, "HAS_FACT", fact.fact_id, seq, out)


def _segment(b: _Builder, segment: StaySegment, seq: int) -> str:
    out = _Out(
        segment_id=segment.segment_id,
        unit=segment.unit,
        unit_as_written=segment.unit_as_written,
    )
    key = f"{SEGMENT}/{segment.segment_id}"
    b.time(key, out, "start", segment.start)
    b.time(key, out, "end", segment.end)
    _derived(b, key, out, segment)
    return b.item(SEGMENT, "HAS_SEGMENT", segment.segment_id, seq, out)


def _person(b: _Builder, person: PersonRef, seq: int) -> str:
    out = _Out(person_ref=person.person_ref)
    key = f"{PERSON}/{person.person_ref}"
    _derived(b, key, out, person)
    b.item(PERSON, "HAS_PERSON", person.person_ref, seq, out)
    for role_seq, held in enumerate(person.roles):
        role_out = _Out()
        role_out.flat("role", held.role)
        role_key = f"{key}/{PERSON_ROLE}/{role_seq}"
        if held.period is not None:
            b.time(role_key, role_out, "period_start", held.period.start)
            b.time(role_key, role_out, "period_end", held.period.end)
        b.child(key, "HAS_ROLE", PERSON_ROLE, role_seq, role_out)
    return key


def _gap(b: _Builder, gap: Gap, seq: int) -> str:
    out = _Out(
        gap_id=gap.gap_id,
        question=gap.question,
        question_ref=gap.question_ref,
        gap_type=gap.gap_type,
        why_it_matters=gap.why_it_matters,
        expected_in=gap.expected_in,
        state=gap.state,
    )
    key = f"{GAP}/{gap.gap_id}"
    _derived(b, key, out, gap)
    b.item(GAP, "HAS_GAP", gap.gap_id, seq, out)
    for role_seq, role in enumerate(gap.suggested_roles):
        role_out = _Out()
        role_out.flat("", role)
        b.child(key, "SUGGESTS", SUGGESTED_ROLE, role_seq, role_out)
    for source_seq, source_id in enumerate(gap.answered_by):
        b.target("ANSWERED_BY", key, SOURCE, source_id, source_seq)
    return key


def _observation(b: _Builder, observation: Observation, seq: int) -> str:
    out = _Out(
        observation_id=observation.observation_id,
        parameter=observation.parameter,
        parameter_id=observation.parameter_id,
        unit=observation.unit,
    )
    key = f"{OBSERVATION}/{observation.observation_id}"
    b.time(key, out, "time", observation.time)
    out.flat("author", observation.author)
    _produced_by(out, observation.produced_by)
    b.item(OBSERVATION, "HAS_OBSERVATION", observation.observation_id, seq, out)
    # The values of the cell, oldest first: each struck-through value with the correction that
    # replaced it, then the value the cell shows now, cited by the cell's span.
    for version_seq, correction in enumerate(observation.corrections):
        version_key = f"{key}/{VERSION}/{version_seq}"
        version_out = _Out(value=correction.value, reason=correction.reason)
        b.cite(version_key, "span", 0, correction.span)
        b.time(version_key, version_out, "corrected_at", correction.corrected_at)
        version_out.flat("corrected_by", correction.corrected_by)
        b.child(key, "HAS_VERSION", VERSION, version_seq, version_out)
    current = len(observation.corrections)
    current_key = f"{key}/{VERSION}/{current}"
    b.cite(current_key, "cell", 0, observation.cell)
    b.child(key, "HAS_VERSION", VERSION, current, _Out(value=observation.value))
    return key


def _deviation(b: _Builder, deviation: CandidateDeviation, seq: int) -> str:
    out = _Out(
        deviation_id=deviation.deviation_id,
        clause_id=deviation.clause_id,
        statement=deviation.statement,
    )
    key = f"{DEVIATION}/{deviation.deviation_id}"
    _derived(b, key, out, deviation)
    # The evidence, each list in its own order: facts, observations, gaps.
    for label, ids in (
        (FACT, deviation.fact_ids),
        (OBSERVATION, deviation.observation_ids),
        (GAP, deviation.gap_ids),
    ):
        for item_seq, item_id in enumerate(ids):
            b.target("RESTS_ON", key, label, item_id, item_seq)
    return b.item(DEVIATION, "HAS_DEVIATION", deviation.deviation_id, seq, out)


# --- CaseGraph -> CaseModel --------------------------------------------------------------------


type Fields = dict[str, object]


class _In:
    """The properties of one node or edge being read; ``done`` refuses any left over."""

    def __init__(self, props: Props, where: str) -> None:
        self._props = dict(props)
        self.where = where

    def take(self, key: str) -> PropValue | None:
        return self._props.pop(key, None)

    def move(self, fields: Fields, *names: str) -> None:
        for name in names:
            value = self._props.pop(name, None)
            if value is not None:
                fields[name] = value

    def flat(
        self, prefix: str, model: type[BaseModel], skip: frozenset[str] = frozenset()
    ) -> Fields | None:
        found: Fields = {}
        for name in model.model_fields:
            if name not in skip:
                value = self._props.pop(_join(prefix, name), None)
                if value is not None:
                    found[name] = value
        return found or None

    def done(self) -> None:
        if self._props:
            raise GraphMappingError(f"{self.where}: unknown properties {sorted(self._props)}")


def _put(fields: Fields, name: str, value: object) -> None:
    if value is not None:
        fields[name] = value


def _ordered[T](pairs: Iterable[tuple[PropValue | None, T]], where: str) -> list[T]:
    """The items in ``seq`` order; the ``seq`` values must be exactly 0 to n - 1."""
    by_seq: dict[int, T] = {}
    count = 0
    for seq, item in pairs:
        count += 1
        if not isinstance(seq, int) or isinstance(seq, bool) or seq in by_seq:
            raise GraphMappingError(f"{where}: a seq is missing, repeated or not a number")
        by_seq[seq] = item
    if set(by_seq) != set(range(count)):
        raise GraphMappingError(f"{where}: seq does not run from 0 to {count - 1}")
    return [by_seq[seq] for seq in range(count)]


class _View:
    """A ``CaseGraph`` checked against the layout, with lookups for the readers."""

    def __init__(self, graph: CaseGraph) -> None:
        self.nodes: dict[str, GraphNode] = {}
        for node in graph.nodes:
            if node.label not in LABELS:
                raise GraphMappingError(f"a node with the unknown label {node.label!r}")
            if node.key in self.nodes:
                raise GraphMappingError("two nodes with one key")
            self.nodes[node.key] = node
        cases = [node for node in self.nodes.values() if node.label == CASE]
        if len(cases) != 1:
            raise GraphMappingError(f"{len(cases)} Case nodes, want 1")
        self.case = cases[0]
        self.case_id = self.case.props.get("case_id")
        self.out: dict[str, list[GraphEdge]] = defaultdict(list)
        self.owner_of: dict[str, str] = {}
        owners: dict[str, int] = defaultdict(int)
        for edge in graph.edges:
            rule = EDGES.get(edge.type)
            if rule is None:
                raise GraphMappingError(f"an edge of the unknown type {edge.type!r}")
            start, end = self.nodes.get(edge.start), self.nodes.get(edge.end)
            if start is None or end is None:
                raise GraphMappingError(f"a {edge.type} edge leaves the case")
            if start.label not in rule[0] or end.label not in rule[1]:
                raise GraphMappingError(f"a {edge.type} edge from {start.label} to {end.label}")
            if edge.props and (edge.type in OWNERSHIP or edge.type == "REFERS_TO"):
                raise GraphMappingError(f"a {edge.type} edge with properties")
            self.out[edge.start].append(edge)
            if edge.type in OWNERSHIP:
                owners[edge.end] += 1
                self.owner_of[edge.end] = edge.start
        for node in self.nodes.values():
            if node.label != CASE and owners[node.key] != 1:
                raise GraphMappingError(f"a {node.label} node with {owners[node.key]} owners")
        # Items by (label, id), for the REFERS_TO check.
        self.item_keys = {
            (node.label, node.props.get(ITEM_KEYS[node.label])): node.key
            for node in self.nodes.values()
            if node.label in ITEM_KEYS
        }

    def where(self, node: GraphNode) -> str:
        """A node for an error message: its label, and its id when it has the id pattern (a
        tampered graph could hold text there)."""
        item_id = _safe_id(node.props.get(ITEM_KEYS.get(node.label, "")))
        if item_id is not None:
            return f"{node.label} {item_id}"
        owner = self.owner_of.get(node.key)
        if node.label in PART_LABELS and owner is not None:
            return f"{node.label} of {self.where(self.nodes[owner])}"
        return node.label

    def read(self, node: GraphNode) -> _In:
        """The node's properties without ``seq`` (checked by whoever ordered it), and without
        ``case_id`` and ``owner`` once they are checked against the case and the owner."""
        props = _In(node.props, self.where(node))
        props.take("seq")
        if (node.label in ITEM_KEYS or node.label in PART_LABELS) and props.take(
            "case_id"
        ) != self.case_id:
            raise GraphMappingError(f"{props.where}: case_id is not the case's")
        if node.label in PART_LABELS:
            owner = self.nodes[self.owner_of[node.key]]
            item_id = owner.props.get(ITEM_KEYS[owner.label])
            expected = owner_ref(owner.label, item_id) if isinstance(item_id, str) else None
            if props.take("owner") != expected:
                raise GraphMappingError(f"{props.where}: owner is not the node that owns it")
        return props

    def edges(self, key: str, edge_type: str) -> list[tuple[_In, GraphNode]]:
        return [
            (_In(edge.props, f"{edge_type} of {self.where(self.nodes[key])}"), self.nodes[edge.end])
            for edge in self.out[key]
            if edge.type == edge_type
        ]

    def children(self, key: str, edge_type: str) -> list[GraphNode]:
        nodes = [node for _, node in self.edges(key, edge_type)]
        where = f"{edge_type} of {self.where(self.nodes[key])}"
        return _ordered(((node.props.get("seq"), node) for node in nodes), where)

    def targets(self, key: str, edge_type: str, label: str) -> list[PropValue | None]:
        """The ids of the ``label`` nodes the ``edge_type`` edges point to, in ``seq`` order."""
        pairs = []
        for props, node in self.edges(key, edge_type):
            if node.label == label:
                pairs.append((props.take("seq"), node.props.get(ITEM_KEYS[label])))
                props.done()
        return _ordered(pairs, f"{edge_type} of {self.where(self.nodes[key])} to {label}")

    def cites(self, key: str) -> "_Cites":
        return _Cites(self, key)


class _Cites:
    """The spans of one node by the field they fill."""

    def __init__(self, view: _View, key: str) -> None:
        self.where = view.where(view.nodes[key])
        self._by_field: dict[str, list[tuple[PropValue | None, Fields]]] = defaultdict(list)
        for props, source in view.edges(key, "CITES"):
            field = props.take("field")
            seq = props.take("seq")
            if not isinstance(field, str):
                raise GraphMappingError(f"{self.where}: a CITES edge without its field")
            span: Fields = {"source_id": source.props.get("source_id")}
            props.move(span, *sorted(_SPAN_PROPS))
            props.done()
            self._by_field[field].append((seq, span))

    def many(self, field: str) -> list[Fields]:
        return _ordered(self._by_field.pop(field, []), f"{self.where}: {field}")

    def one(self, field: str) -> Fields | None:
        found = self.many(field)
        if len(found) > 1:
            raise GraphMappingError(f"{self.where}: {len(found)} spans for {field}, want 1")
        return found[0] if found else None

    def time(self, props: _In, prefix: str) -> Fields | None:
        found = props.flat(prefix, CitedTimeStamp, skip=frozenset({"span"}))
        span = self.one(prefix)
        if found is None:
            if span is not None:
                raise GraphMappingError(f"{self.where}: a span for {prefix} without its time")
            return None
        _put(found, "span", span)
        return found

    def done(self) -> None:
        if self._by_field:
            raise GraphMappingError(
                f"{self.where}: spans of unknown fields {sorted(self._by_field)}"
            )


def from_graph(graph: CaseGraph) -> CaseModel:
    """The case model ``graph`` holds, validated; ``GraphMappingError`` if it holds none."""
    view = _View(graph)
    case = _In(view.case.props, CASE)
    fields: Fields = {}
    case.move(fields, "case_id", "schema_version")
    if case.take("graph_mapping") != MAPPING_VERSION:
        raise GraphMappingError(f"the graph was not written by mapping {MAPPING_VERSION}")
    case.done()
    fields["sources"] = [_source(view, node) for node in view.children(view.case.key, "HAS_SOURCE")]
    readers: dict[str, Callable[[_View, GraphNode], Fields]] = {
        FACT: _read_fact,
        SEGMENT: _read_segment,
        PERSON: _read_person,
        GAP: _read_gap,
        OBSERVATION: _read_observation,
        DEVIATION: _read_deviation,
    }
    for name, label, edge_type in _LISTS:
        fields[name] = [
            readers[label](view, node) for node in view.children(view.case.key, edge_type)
        ]
    try:
        model = CaseModel.model_validate(fields)
    except ValidationError as exc:
        raise GraphMappingError(
            f"case {_safe_id(view.case_id)}: the graph is not a valid case model"
        ) from exc
    _check_refers_to(view, model)
    return model


_ID = re.compile(ID_PATTERN)


def _safe_id(value: object) -> str | None:
    return value if isinstance(value, str) and _ID.match(value) else None


def _check_refers_to(view: _View, model: CaseModel) -> None:
    """``REFERS_TO`` is derived from the roles: refuse edges that differ from them, so a
    query through the edges cannot disagree with the model."""
    lists: tuple[tuple[str, tuple[BaseModel, ...]], ...] = (
        (FACT, model.facts),
        (SEGMENT, model.segments),
        (PERSON, model.persons),
        (GAP, model.gaps),
        (OBSERVATION, model.observations),
        (DEVIATION, model.deviations),
    )
    for label, items in lists:
        for item in items:
            item_id = getattr(item, ITEM_KEYS[label])
            key = view.item_keys[(label, item_id)]
            stored = sorted(
                str(person.props.get("person_ref")) for _, person in view.edges(key, "REFERS_TO")
            )
            own = item_id if label == PERSON else None
            if stored != persons_named(item, own):
                raise GraphMappingError(
                    f"{view.where(view.nodes[key])}: REFERS_TO is not the persons its roles name"
                )


def _source(view: _View, node: GraphNode) -> Fields:
    props = view.read(node)
    fields: Fields = {}
    props.move(fields, *SourceStamp.model_fields)
    props.done()
    return fields


def _read_produced_by(props: _In) -> Fields:
    match props.take("produced_by_kind"):
        case "tool":
            return {
                "kind": "tool",
                **(props.flat("produced_by", ByTool, frozenset({"kind"})) or {}),
            }
        case "human":
            return {"kind": "human", "person": props.flat("produced_by_person", RoleRef)}
        case _:
            raise GraphMappingError(f"{props.where}: produced_by_kind is missing or unknown")


def _read_review(view: _View, node: GraphNode) -> Fields:
    props = view.read(node)
    fields: Fields = {}
    props.move(fields, "state", "reviewed_at")
    _put(fields, "reviewed_by", props.flat("reviewed_by", RoleRef))
    props.done()
    return fields


def _read_derived(view: _View, node: GraphNode, props: _In, cites: _Cites, fields: Fields) -> None:
    fields["citations"] = cites.many("citations")
    _put(fields, "asserted_by", props.flat("asserted_by", RoleRef))
    _put(fields, "recorded", cites.time(props, "recorded"))
    _put(fields, "effective", cites.time(props, "effective"))
    fields["produced_by"] = _read_produced_by(props)
    decisions = [_read_review(view, child) for child in view.children(node.key, "HAS_REVIEW")]
    latest = decisions[-1].get("state") if decisions else "proposal"
    if props.take("review_state") != latest:
        raise GraphMappingError(f"{props.where}: review_state is not its latest review decision")
    if decisions:
        *history, current = decisions
        fields["review_state"] = current.pop("state", None)
        fields |= current
        fields["review_history"] = history


def _read_fact(view: _View, node: GraphNode) -> Fields:
    props, cites = view.read(node), view.cites(node.key)
    fields: Fields = {}
    props.move(fields, "fact_id", "kind", "statement", "status", "attribute", "diagnosis_role")
    _put(fields, "performer", props.flat("performer", RoleRef))
    links = []
    for edge, target in view.edges(node.key, "LINKS_TO"):
        link: Fields = {"fact_id": target.props.get("fact_id")}
        seq = edge.take("seq")
        edge.move(link, "relation")
        edge.done()
        links.append((seq, link))
    fields["links"] = _ordered(links, f"LINKS_TO of {props.where}")
    _read_derived(view, node, props, cites, fields)
    props.done()
    cites.done()
    return fields


def _read_segment(view: _View, node: GraphNode) -> Fields:
    props, cites = view.read(node), view.cites(node.key)
    fields: Fields = {}
    props.move(fields, "segment_id", "unit", "unit_as_written")
    _put(fields, "start", cites.time(props, "start"))
    _put(fields, "end", cites.time(props, "end"))
    _read_derived(view, node, props, cites, fields)
    props.done()
    cites.done()
    return fields


def _read_person(view: _View, node: GraphNode) -> Fields:
    props, cites = view.read(node), view.cites(node.key)
    fields: Fields = {}
    props.move(fields, "person_ref")
    roles = []
    for child in view.children(node.key, "HAS_ROLE"):
        role_props, role_cites = view.read(child), view.cites(child.key)
        held: Fields = {"role": role_props.flat("role", RoleRef)}
        period: Fields = {}
        _put(period, "start", role_cites.time(role_props, "period_start"))
        _put(period, "end", role_cites.time(role_props, "period_end"))
        if period:
            held["period"] = period
        role_props.done()
        role_cites.done()
        roles.append(held)
    fields["roles"] = roles
    _read_derived(view, node, props, cites, fields)
    props.done()
    cites.done()
    return fields


def _read_gap(view: _View, node: GraphNode) -> Fields:
    props, cites = view.read(node), view.cites(node.key)
    fields: Fields = {}
    props.move(
        fields,
        "gap_id",
        "question",
        "question_ref",
        "gap_type",
        "why_it_matters",
        "expected_in",
        "state",
    )
    roles = []
    for child in view.children(node.key, "SUGGESTS"):
        role_props = view.read(child)
        roles.append(role_props.flat("", RoleRef))
        role_props.done()
    fields["suggested_roles"] = roles
    fields["answered_by"] = view.targets(node.key, "ANSWERED_BY", SOURCE)
    _read_derived(view, node, props, cites, fields)
    props.done()
    cites.done()
    return fields


def _read_observation(view: _View, node: GraphNode) -> Fields:
    props, cites = view.read(node), view.cites(node.key)
    fields: Fields = {}
    props.move(fields, "observation_id", "parameter", "parameter_id", "unit")
    _put(fields, "time", cites.time(props, "time"))
    _put(fields, "author", props.flat("author", RoleRef))
    fields["produced_by"] = _read_produced_by(props)
    versions = view.children(node.key, "HAS_VERSION")
    if not versions:
        raise GraphMappingError(f"{props.where}: an observation with no version")
    *earlier, current = versions
    corrections = []
    for version in earlier:
        version_props, version_cites = view.read(version), view.cites(version.key)
        correction: Fields = {}
        version_props.move(correction, "value", "reason")
        _put(correction, "span", version_cites.one("span"))
        _put(correction, "corrected_at", version_cites.time(version_props, "corrected_at"))
        _put(correction, "corrected_by", version_props.flat("corrected_by", RoleRef))
        version_props.done()
        version_cites.done()
        corrections.append(correction)
    fields["corrections"] = corrections
    current_props, current_cites = view.read(current), view.cites(current.key)
    current_props.move(fields, "value")
    _put(fields, "cell", current_cites.one("cell"))
    current_props.done()
    current_cites.done()
    props.done()
    cites.done()
    return fields


def _read_deviation(view: _View, node: GraphNode) -> Fields:
    props, cites = view.read(node), view.cites(node.key)
    fields: Fields = {}
    props.move(fields, "deviation_id", "clause_id", "statement")
    fields["fact_ids"] = view.targets(node.key, "RESTS_ON", FACT)
    fields["observation_ids"] = view.targets(node.key, "RESTS_ON", OBSERVATION)
    fields["gap_ids"] = view.targets(node.key, "RESTS_ON", GAP)
    _read_derived(view, node, props, cites, fields)
    props.done()
    cites.done()
    return fields
