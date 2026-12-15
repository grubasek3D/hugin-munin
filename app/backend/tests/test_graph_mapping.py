"""Package 1.3a: the case model as a graph and back (mapping ``graph-store-v1``), with no
server. The live round trip is in ``tests/test_graph_store.py`` (``integration``)."""

import random
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest

from hugin.case import CaseModel, Derived, Fact, ReviewDecision
from hugin.case.values import iter_models
from hugin.graph.mapping import (
    CASE,
    EDGES,
    LABELS,
    MAPPING_VERSION,
    OWNERSHIP,
    OWNERSHIP_DEPTH,
    CaseGraph,
    GraphEdge,
    GraphMappingError,
    GraphNode,
    _Out,
    from_graph,
    to_graph,
)
from tests.graph_cases import CET, T1, T2, TOOL, rich_case_model

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def model():
    return rich_case_model()


@pytest.fixture(scope="module")
def graph(model):
    return to_graph(model)


def node(graph, key):
    return next(n for n in graph.nodes if n.key == key)


def out(graph, key, edge_type):
    return [e for e in graph.edges if e.start == key and e.type == edge_type]


def children(graph, key, edge_type):
    found = [node(graph, e.end) for e in out(graph, key, edge_type)]
    return sorted(found, key=lambda n: n.props["seq"])


def assert_same(read, model):
    """Equal as pydantic objects, and equal in JSON, which also shows each UTC offset: two
    datetimes at one instant compare equal even when the offset was lost."""
    assert read == model
    assert read.model_dump_json() == model.model_dump_json()


# --- The round trip ------------------------------------------------------------------------------


def test_the_rich_case_uses_every_label_and_edge_type(graph):
    assert {n.label for n in graph.nodes} == set(LABELS)
    assert {e.type for e in graph.edges} == set(EDGES)


def test_the_rich_case_sets_every_field_of_every_model(model):
    """So the round trip covers each field: a field the mapping forgot would come back empty.
    The provenance block is mapped by one function for every item, so its fields count across
    all items."""
    classes = {type(item) for item in iter_models(model)}
    assert {c.__name__ for c in classes} == {
        "CaseModel", "SourceStamp", "Fact", "FactLink", "StaySegment", "PersonRef",
        "PersonRole", "RolePeriod", "Gap", "Observation", "Correction", "CandidateDeviation",
        "TextSpan", "CitedTimeStamp", "RoleRef", "ByTool", "ByHuman", "ReviewDecision",
    }  # fmt: skip
    seen = defaultdict(set)
    for item in iter_models(model):
        for name, info in type(item).model_fields.items():
            value = getattr(item, name)
            if value in (None, ()) or (not info.is_required() and value == info.default):
                continue
            pooled = isinstance(item, Derived) and name in Derived.model_fields
            seen[Derived if pooled else type(item)].add(name)
    missing = {
        cls.__name__: sorted(set(cls.model_fields) - seen[cls] - {"kind"})
        for cls in classes | {Derived}
        if not issubclass(cls, Derived) or cls is Derived
    }
    missing |= {
        cls.__name__: sorted(set(cls.model_fields) - set(Derived.model_fields) - seen[cls])
        for cls in classes
        if issubclass(cls, Derived)
    }
    assert {name: fields for name, fields in missing.items() if fields} == {}


def test_a_case_model_round_trips(model, graph):
    assert_same(from_graph(graph), model)


def test_the_round_trip_needs_neither_the_keys_nor_the_order(model, graph):
    # The store hands back its own element ids, in an order of its own.
    rng = random.Random(1327)  # noqa: S311 (a shuffle, not a secret)
    new_keys = {n.key: f"4:{rng.getrandbits(64):x}:{i}" for i, n in enumerate(graph.nodes)}
    nodes = [replace(n, key=new_keys[n.key]) for n in graph.nodes]
    edges = [replace(e, start=new_keys[e.start], end=new_keys[e.end]) for e in graph.edges]
    rng.shuffle(nodes)
    rng.shuffle(edges)
    assert_same(from_graph(CaseGraph(nodes=tuple(nodes), edges=tuple(edges))), model)


def test_a_case_with_sources_only_round_trips(model):
    bare = CaseModel(schema_version=1, case_id="case-t01", sources=model.sources)
    graph = to_graph(bare)
    assert [n.label for n in graph.nodes] == [CASE] + ["Source"] * len(model.sources)
    assert_same(from_graph(graph), bare)


def test_to_graph_is_deterministic(model, graph):
    assert to_graph(model) == graph


# --- Properties -----------------------------------------------------------------------------------


def test_every_property_is_a_value_neo4j_holds(graph):
    for item in (*graph.nodes, *graph.edges):
        for key, value in item.props.items():
            assert value is not None, key
            assert value != (), key
            assert isinstance(value, str | int | bool | datetime | tuple), key
            if isinstance(value, tuple):
                assert all(isinstance(v, str) for v in value), key
            if isinstance(value, datetime):
                assert isinstance(value.tzinfo, timezone), key


def test_items_carry_their_case_seq_and_id(graph):
    # The model lists f04, f01, f02, f03: seq is the model's order, not the id's.
    fact = node(graph, "Fact/f02")
    assert (fact.props["case_id"], fact.props["seq"], fact.props["fact_id"]) == (
        "case-t01",
        2,
        "f02",
    )
    assert node(graph, "Fact/f04").props["seq"] == 0
    assert [node(graph, f"Person/{p}").props["seq"] for p in ("piel-2", "lekarz-1", "piel-1")] == [
        0,
        1,
        2,
    ]
    assert node(graph, "case").props == {
        "case_id": "case-t01",
        "schema_version": 1,
        "graph_mapping": MAPPING_VERSION,
    }


def test_value_objects_are_flattened_with_their_field_as_prefix(graph):
    props = node(graph, "Fact/f01").props
    assert props["performer_role_id"] == "role.pielegniarka_opiekujaca_sie_pacjentem"
    assert props["performer_person_ref"] == "piel-2"
    assert props["asserted_by_as_written"] == "lek."
    assert props["effective_precision"] == "part_of_day"
    assert props["effective_approximate"] is True
    assert props["produced_by_kind"] == "tool"
    assert props["produced_by_model_id"] == "test-model"
    assert "effective_span" not in props  # a span is an edge
    human = node(graph, "Fact/f03").props
    assert human["produced_by_kind"] == "human"
    assert human["produced_by_person_role_id"] == "role.pelnomocnik_ds_jakosci"


def test_datetimes_keep_their_offset_not_their_zone_name(graph):
    reviews = children(graph, "Fact/f01", "HAS_REVIEW")
    # T1 is 10:30 in Europe/Warsaw on 25 March 2026, before the clocks change: +01:00.
    assert reviews[1].props["reviewed_at"].utcoffset() == timedelta(hours=1)
    assert reviews[1].props["reviewed_at"] == T1
    assert reviews[2].props["reviewed_at"].tzinfo == UTC
    assert reviews[2].props["reviewed_at"].microsecond == T2.microsecond


def fact_of(model, fact_id):
    return next(f for f in model.facts if f.fact_id == fact_id)


@pytest.mark.parametrize(
    ("offset", "message"),
    [
        (timedelta(hours=1, seconds=30), "whole minutes"),
        # Neo4j refuses an offset beyond 18 hours; Python allows up to 24.
        (timedelta(hours=19), "beyond ±18:00"),
        (-timedelta(hours=18, minutes=1), "beyond ±18:00"),
    ],
)
def test_an_offset_the_store_cannot_keep_is_refused(model, offset, message):
    odd = timezone(offset)
    accepted = fact_of(model, "f03")
    fact = accepted.model_copy(update={"reviewed_at": datetime(2026, 3, 25, tzinfo=odd)})
    with pytest.raises(GraphMappingError, match=message):
        to_graph(model.model_copy(update={"facts": (fact,)}))


@pytest.mark.parametrize("hours", [18, -18, 14])
def test_an_offset_within_18_hours_is_kept(model, hours):
    accepted = fact_of(model, "f03")
    at = datetime(2026, 3, 25, tzinfo=timezone(timedelta(hours=hours)))
    fact = accepted.model_copy(update={"reviewed_at": at, "links": ()})
    small = model.model_copy(update={"facts": (fact,), "deviations": ()})
    assert_same(from_graph(to_graph(small)), small)


def test_an_empty_list_and_a_none_are_left_out(graph):
    g02 = node(graph, "Gap/g02").props
    assert g02["expected_in"] == ("not_recorded",)
    assert "why_it_matters" not in g02
    assert "gap_type" not in g02
    assert node(graph, "Gap/g01").props["expected_in"] == (
        "doc.karta_obserwacji",
        "doc.historia_choroby",
    )


# --- Citations, links, evidence ------------------------------------------------------------------


def test_a_quote_is_a_cites_edge_with_its_field_and_place(graph):
    cites = out(graph, "Fact/f01", "CITES")
    fields = Counter(e.props["field"] for e in cites)
    assert fields == {"citations": 2, "recorded": 1, "effective": 1}
    listed = sorted(
        (e for e in cites if e.props["field"] == "citations"), key=lambda e: e.props["seq"]
    )
    assert [e.end for e in listed] == ["Source/s02", "Source/s01"]
    second = listed[1].props
    assert second["quote"] == "38,9"
    assert {"prefix", "suffix", "section_hint", "content_sha256"} <= set(second)
    assert second["char_end"] - second["char_start"] == 4


def test_a_time_without_a_span_has_no_cites_edge(graph):
    gap = node(graph, "Gap/g01")
    assert gap.props["recorded_basis"] == "system_metadata"
    assert "recorded" not in {e.props["field"] for e in out(graph, "Gap/g01", "CITES")}


def test_links_answers_and_evidence_are_ordered_edges(graph):
    links = sorted(out(graph, "Fact/f02", "LINKS_TO"), key=lambda e: e.props["seq"])
    assert [(e.end, e.props["relation"]) for e in links] == [
        ("Fact/f03", "contradicts"),
        ("Fact/f01", "follows"),
    ]
    answers = sorted(out(graph, "Gap/g01", "ANSWERED_BY"), key=lambda e: e.props["seq"])
    assert [e.end for e in answers] == ["Source/s04", "Source/s03"]
    evidence = {(e.end, e.props["seq"]) for e in out(graph, "CandidateDeviation/d01", "RESTS_ON")}
    assert evidence == {
        ("Fact/f02", 0),
        ("Fact/f01", 1),
        ("Observation/o-odd-1000", 0),
        ("Gap/g01", 0),
    }


def test_refers_to_joins_items_to_the_persons_they_name(graph):
    refers = {(e.start, e.end) for e in graph.edges if e.type == "REFERS_TO"}
    assert refers == {
        ("Fact/f01", "Person/lekarz-1"),  # asserted_by
        ("Fact/f01", "Person/piel-2"),  # performer
        ("Person/piel-2", "Person/piel-1"),  # asserted_by of a person record
        ("Observation/o-temp-1400", "Person/piel-1"),  # author and corrected_by, once
    }
    # Not the reviewer (reviewer-1 is no person of the case), not a person to itself.


def refers_to(graph, start, end):
    return next(e for e in graph.edges if (e.type, e.start, e.end) == ("REFERS_TO", start, end))


@pytest.mark.parametrize(
    "change",
    [
        "drop one",
        "drop all",
        "add one",
        "repeat one",
    ],
)
def test_from_graph_refuses_refers_to_that_differs_from_the_roles(graph, change):
    # REFERS_TO is derived from the roles; an edge set that differs (a role changed and its
    # edge forgotten) would make queries disagree with the model.
    edge = refers_to(graph, "Fact/f01", "Person/piel-2")
    tampered = {
        "drop one": lambda: with_edges(graph, drop=lambda e: e == edge),
        "drop all": lambda: with_edges(graph, drop=lambda e: e.type == "REFERS_TO"),
        "add one": lambda: with_edges(
            graph, add=[GraphEdge("REFERS_TO", "Fact/f02", "Person/piel-1", {})]
        ),
        "repeat one": lambda: with_edges(graph, add=[edge]),
    }[change]()
    with pytest.raises(GraphMappingError, match="REFERS_TO is not the persons its roles name"):
        from_graph(tampered)


# --- The change record --------------------------------------------------------------------------


def test_every_review_act_is_a_node_and_the_last_is_the_state(graph):
    reviews = children(graph, "Fact/f01", "HAS_REVIEW")
    assert [r.props["state"] for r in reviews] == ["accepted", "proposal", "rejected"]
    assert [r.props["seq"] for r in reviews] == [0, 1, 2]
    assert reviews[2].props["reviewed_by_role_label"] == "kierownik oddziału"
    assert node(graph, "Fact/f01").props["review_state"] == "rejected"
    # A withdrawal is the last act of g01: a proposal with its record.
    assert [r.props["state"] for r in children(graph, "Gap/g01", "HAS_REVIEW")] == [
        "rejected",
        "proposal",
    ]
    assert node(graph, "Gap/g01").props["review_state"] == "proposal"
    # A new proposal has no act at all.
    assert children(graph, "Fact/f02", "HAS_REVIEW") == []
    assert node(graph, "Fact/f02").props["review_state"] == "proposal"


def test_review_acts_per_item_are_the_history_and_the_latest_move(model, graph):
    items = [*model.facts, *model.segments, *model.persons, *model.gaps, *model.deviations]
    labels = {"Fact": "fact_id", "StaySegment": "segment_id", "Person": "person_ref"}
    labels |= {"Gap": "gap_id", "CandidateDeviation": "deviation_id"}
    for item in items:
        label, field = next((k, v) for k, v in labels.items() if hasattr(item, v))
        acts = children(graph, f"{label}/{getattr(item, field)}", "HAS_REVIEW")
        assert len(acts) == len(item.review_history) + (item.reviewed_by is not None)


def test_a_grid_cell_keeps_every_value_as_a_version(graph):
    versions = children(graph, "Observation/o-temp-1400", "HAS_VERSION")
    assert [v.props["value"] for v in versions] == ["38,2", "37,8", "37,2"]
    defective, proper, current = versions
    # A part names its case and its owner, so the store can keep (case, owner, seq) unique.
    part = {"case_id", "owner", "seq"}
    assert {v.props["owner"] for v in versions} == {"Observation/o-temp-1400"}
    assert set(defective.props) == part | {"value"}
    assert proper.props["reason"] == "pomyłka, wpis w niewłaściwej rubryce"
    assert proper.props["corrected_by_person_ref"] == "piel-1"
    assert proper.props["corrected_at_precision"] == "day"
    assert {e.props["field"] for e in out(graph, proper.key, "CITES")} == {"span", "corrected_at"}
    # The current value is cited by the cell.
    assert set(current.props) == part | {"value"}
    assert [e.props["field"] for e in out(graph, current.key, "CITES")] == ["cell"]
    assert "value" not in node(graph, "Observation/o-temp-1400").props
    dash = children(graph, "Observation/o-odd-1000", "HAS_VERSION")
    assert [v.props["value"] for v in dash] == ["—"]


def test_the_ownership_tree_is_two_steps_deep():
    owner = {}
    for edge_type in OWNERSHIP:
        starts, ends = EDGES[edge_type]
        for label in ends:
            assert label not in owner, f"{label} has two ownership types"
            owner[label] = starts
    assert set(owner) == set(LABELS) - {CASE}

    def depth(label):
        return 0 if label == CASE else 1 + max(depth(s) for s in owner[label])

    assert max(depth(label) for label in LABELS) == OWNERSHIP_DEPTH


# --- from_graph refuses what it does not know -----------------------------------------------------


def tamper_node(graph, key, **changes):
    nodes = []
    for n in graph.nodes:
        props = {k: v for k, v in (dict(n.props) | changes).items() if v is not None}
        nodes.append(replace(n, props=props) if n.key == key else n)
    return CaseGraph(nodes=tuple(nodes), edges=graph.edges)


def keep(edge):
    return False


def with_edges(graph, add=(), drop=keep):
    return CaseGraph(
        nodes=graph.nodes, edges=tuple(e for e in graph.edges if not drop(e)) + tuple(add)
    )


def cite_of(graph, key, field):
    return next(e for e in out(graph, key, "CITES") if e.props["field"] == field)


TAMPERINGS = {
    "unknown property": (
        lambda g: tamper_node(g, "Fact/f01", verdict="SECRET-TEXT"),
        r"Fact f01: unknown properties \['verdict'\]",
    ),
    "unknown label": (
        lambda g: CaseGraph(
            nodes=(*g.nodes, GraphNode(key="x", label="Verdict", props={})), edges=g.edges
        ),
        "unknown label",
    ),
    "unknown edge type": (
        lambda g: with_edges(g, add=[GraphEdge("CAUSED", "Fact/f01", "Fact/f02", {})]),
        "unknown type",
    ),
    "edge out of the case": (
        lambda g: with_edges(g, add=[GraphEdge("LINKS_TO", "Fact/f01", "elsewhere", {"seq": 9})]),
        "leaves the case",
    ),
    "edge between the wrong labels": (
        lambda g: with_edges(g, add=[GraphEdge("LINKS_TO", "Fact/f01", "Gap/g01", {"seq": 9})]),
        "LINKS_TO edge from Fact to Gap",
    ),
    "two owners": (
        lambda g: with_edges(g, add=[GraphEdge("HAS_FACT", "case", "Fact/f01", {})]),
        "Fact node with 2 owners",
    ),
    "no owner": (
        lambda g: with_edges(g, drop=lambda e: e.type == "HAS_FACT" and e.end == "Fact/f04"),
        "Fact node with 0 owners",
    ),
    "ownership edge with properties": (
        lambda g: with_edges(
            g,
            add=[GraphEdge("HAS_FACT", "case", "Fact/f04", {"seq": 3})],
            drop=lambda e: e.type == "HAS_FACT" and e.end == "Fact/f04",
        ),
        "HAS_FACT edge with properties",
    ),
    "a gap in seq": (lambda g: tamper_node(g, "Fact/f04", seq=7), "seq does not run from 0 to 3"),
    "a seq repeated": (lambda g: tamper_node(g, "Fact/f04", seq=1), "repeated"),
    "a seq not a number": (lambda g: tamper_node(g, "Fact/f04", seq="3"), "not a number"),
    "two cases": (
        lambda g: CaseGraph(
            nodes=(*g.nodes, replace(node(g, "case"), key="case-2")), edges=g.edges
        ),
        "2 Case nodes",
    ),
    "another mapping": (
        lambda g: tamper_node(g, "case", graph_mapping="SECRET-TEXT"),
        "the graph was not written by mapping graph-store-v1",
    ),
    "a part naming another owner": (
        lambda g: tamper_node(g, "Fact/f01/ReviewDecision/0", owner="Fact/f02"),
        "ReviewDecision of Fact f01: owner is not the node that owns it",
    ),
    "a part without its owner": (
        lambda g: tamper_node(g, "Observation/o-temp-1400/ObservationVersion/1", owner=None),
        "ObservationVersion of Observation o-temp-1400: owner is not",
    ),
    "a part of another case": (
        lambda g: tamper_node(g, "Gap/g01/SuggestedRole/0", case_id="case-t02"),
        "SuggestedRole of Gap g01: case_id is not the case's",
    ),
    "an id that is not an id is not echoed": (
        lambda g: tamper_node(g, "Fact/f02", fact_id="SECRET-TEXT here", verdict="x"),
        r"^Fact: unknown properties \['verdict'\]",
    ),
    "an item of another case": (
        lambda g: tamper_node(g, "Gap/g02", case_id="case-t02"),
        "Gap g02: case_id is not the case's",
    ),
    "a cached review state that is not the latest act": (
        lambda g: tamper_node(g, "Fact/f01", review_state="accepted"),
        "Fact f01: review_state is not its latest review decision",
    ),
    "a review state with no act": (
        lambda g: tamper_node(g, "Fact/f02", review_state="accepted"),
        "Fact f02: review_state",
    ),
    "an observation with no version": (
        lambda g: CaseGraph(
            nodes=tuple(n for n in g.nodes if not n.key.startswith("Observation/o-odd-1000/")),
            edges=tuple(
                e
                for e in g.edges
                if not e.end.startswith("Observation/o-odd-1000/")
                and not e.start.startswith("Observation/o-odd-1000/")
            ),
        ),
        "o-odd-1000: an observation with no version",
    ),
    "a span for a missing time": (
        lambda g: tamper_node(
            g,
            "Fact/f02",
            effective_precision=None,
            effective_basis=None,
            effective_as_written=None,
            effective_end=None,
            effective_approximate=None,
        ),
        "a span for effective without its time",
    ),
    "a span of an unknown field": (
        lambda g: with_edges(
            g,
            add=[
                replace(
                    cite_of(g, "Fact/f02", "recorded"),
                    props={**cite_of(g, "Fact/f02", "recorded").props, "field": "verdict"},
                )
            ],
        ),
        r"spans of unknown fields \['verdict'\]",
    ),
    "two spans for one field": (
        lambda g: with_edges(g, add=[cite_of(g, "Fact/f02", "recorded")]),
        "seq is missing, repeated",
    ),
    "a cites edge without its field": (
        lambda g: with_edges(
            g,
            add=[replace(cite_of(g, "Fact/f02", "recorded"), props={"seq": 0, "quote": "x"})],
            drop=lambda e: e == cite_of(g, "Fact/f02", "recorded"),
        ),
        "a CITES edge without its field",
    ),
    "an unknown producer": (
        lambda g: tamper_node(g, "Fact/f02", produced_by_kind="oracle"),
        "produced_by_kind is missing or unknown",
    ),
    "a value the case model refuses": (
        lambda g: tamper_node(g, "Fact/f01", kind="SECRET-TEXT"),
        "the graph is not a valid case model",
    ),
}


@pytest.mark.parametrize("name", TAMPERINGS)
def test_from_graph_refuses_a_graph_that_is_not_the_layout(graph, name):
    tamper, message = TAMPERINGS[name]
    with pytest.raises(GraphMappingError, match=message) as caught:
        from_graph(tamper(graph))
    # Errors name properties and ids, never a value.
    assert "SECRET-TEXT" not in str(caught.value)


def test_to_graph_refuses_a_value_that_is_no_property():
    with pytest.raises(GraphMappingError, match="a float cannot be a property"):
        _Out(x=1.5)


def test_a_fact_review_round_trips_after_a_withdrawal_and_a_new_decision(model):
    withdrawn = Fact(
        fact_id="f09",
        kind="other",
        statement="Wpis do sprawdzenia.",
        citations=fact_of(model, "f01").citations[:1],
        produced_by=TOOL,
        review_state="accepted",
        reviewed_by=fact_of(model, "f01").reviewed_by,
        reviewed_at=datetime(2026, 3, 27, tzinfo=CET),
        review_history=(
            *fact_of(model, "f01").review_history,
            ReviewDecision(
                state="rejected", reviewed_by=fact_of(model, "f01").reviewed_by, reviewed_at=T2
            ),
        ),
    )
    small = CaseModel(
        schema_version=1, case_id="case-t01", sources=model.sources, facts=(withdrawn,)
    )
    graph = to_graph(small)
    assert len(children(graph, "Fact/f09", "HAS_REVIEW")) == 4
    assert_same(from_graph(graph), small)
