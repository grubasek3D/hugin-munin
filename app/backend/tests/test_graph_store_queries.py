"""Package 1.3a: the case store's queries and its boundary with the driver, with no server
(a fake transaction). The live round trip is in ``tests/test_graph_store.py``."""

import random
from datetime import date, datetime, timedelta, timezone

import pytest
import pytz
from neo4j.exceptions import ConstraintError, Neo4jError
from neo4j.time import DateTime

from hugin.case.values import TextSpan, iter_models
from hugin.graph import store
from hugin.graph.mapping import EDGES, ITEM_KEYS, LABELS, PART_LABELS, from_graph, to_graph
from hugin.graph.store import (
    SCHEMA,
    CaseExistsError,
    CaseNotFoundError,
    CaseStore,
    GraphStoreError,
    graph_from_records,
)
from tests.graph_cases import rich_case_model

pytestmark = pytest.mark.unit

QUERIES = {
    store._EXISTS,
    store._READ,
    store._DELETE,
    *store._CREATE_NODES.values(),
    *store._CREATE_EDGES.values(),
    *SCHEMA,
}


@pytest.fixture(scope="module")
def model():
    return rich_case_model()


class Result:
    def __init__(self, rows=(), created=0):
        self.rows = list(rows)
        self.created = created

    def __iter__(self):
        return iter(self.rows)

    def single(self, strict=False):
        if strict:
            assert len(self.rows) == 1
        return self.rows[0] if self.rows else None

    def consume(self):
        class Counters:
            relationships_created = self.created

        class Summary:
            counters = Counters()

        return Summary()


class Tx:
    """Answers the store's queries as Neo4j would, and records each one."""

    def __init__(self, found=0, records=(), lose_an_edge=False):
        self.found = found
        self.records = list(records)
        self.lose_an_edge = lose_an_edge
        self.calls = []

    def run(self, query, parameters=None):
        self.calls.append((query, parameters))
        if query == store._EXISTS:
            return Result([{"found": self.found}])
        if query in store._CREATE_NODES.values():
            return Result({"key": r["key"], "id": f"4:x:{r['key']}"} for r in parameters["rows"])
        if query in store._CREATE_EDGES.values():
            return Result(created=len(parameters["rows"]) - self.lose_an_edge)
        if query == store._READ:
            return Result(Record(r) for r in self.records)
        if query in SCHEMA:
            return Result()
        raise AssertionError("a query the store does not hold")


class Record(dict):
    def data(self):
        return dict(self)


class Session:
    def __init__(self, tx, fail=None):
        self.tx = tx
        self.fail = fail

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute_write(self, work, *args):
        if self.fail is not None:
            raise self.fail
        return work(self.tx, *args)

    def execute_read(self, work, *args):
        return work(self.tx, *args)

    def run(self, query):
        return self.tx.run(query)


class Driver:
    def __init__(self, tx, fail=None):
        self.tx = tx
        self.fail = fail
        self.databases = []

    def session(self, database):
        self.databases.append(database)
        return Session(self.tx, self.fail)


def server_records(graph, seed=7):
    """The rows the read query returns for ``graph``: element ids, lists, driver datetimes
    with pytz offsets (as the driver hydrates them), nodes in any order."""
    ids = {node.key: f"4:abc:{i}" for i, node in enumerate(graph.nodes)}

    def driver_value(value):
        if isinstance(value, tuple):
            return list(value)
        if isinstance(value, datetime):
            minutes = int(value.utcoffset().total_seconds() // 60)
            return DateTime.from_native(value.astimezone(pytz.FixedOffset(minutes)))
        return value

    records = [
        Record(
            id=ids[node.key],
            labels=[node.label],
            props={k: driver_value(v) for k, v in node.props.items()},
            out=[
                {
                    "type": edge.type,
                    "end": ids[edge.end],
                    "props": {k: driver_value(v) for k, v in edge.props.items()},
                }
                for edge in graph.edges
                if edge.start == node.key
            ],
        )
        for node in graph.nodes
    ]
    random.Random(seed).shuffle(records)  # noqa: S311 (a shuffle, not a secret)
    return records


# --- The queries ------------------------------------------------------------------------------


def test_every_item_label_has_a_uniqueness_constraint_per_case():
    assert len(SCHEMA) == 1 + len(ITEM_KEYS) + len(PART_LABELS)
    assert "FOR (n:Case) REQUIRE n.case_id IS UNIQUE" in SCHEMA[0]
    for label, key in ITEM_KEYS.items():
        assert any(f"FOR (n:{label}) REQUIRE (n.case_id, n.{key}) IS UNIQUE" in s for s in SCHEMA)
    assert all("IF NOT EXISTS" in statement for statement in SCHEMA)


def test_every_part_label_keeps_its_place_unique():
    # Review 1r, S1: two writers appending at once must not both store seq n.
    assert set(PART_LABELS) == {
        "ReviewDecision",
        "ObservationVersion",
        "PersonRole",
        "SuggestedRole",
    }
    for label in PART_LABELS:
        statement = f"FOR (n:{label}) REQUIRE (n.case_id, n.owner, n.seq) IS UNIQUE"
        assert any(statement in s for s in SCHEMA)


def test_one_create_query_per_label_and_edge_type():
    assert set(store._CREATE_NODES) == set(LABELS)
    assert set(store._CREATE_EDGES) == set(EDGES)
    assert store._CREATE_NODES["Fact"].startswith("UNWIND $rows AS row CREATE (n:Fact)")
    assert "CREATE (a)-[r:CITES]->(b) SET r = row.props" in store._CREATE_EDGES["CITES"]


def test_read_and_delete_walk_only_the_ownership_edges():
    for query in (store._READ, store._DELETE):
        assert "MATCH (c:Case {case_id: $case_id})" in query
        assert "*1..2]->(n)" in query
        assert "CITES" not in query.split("*1..2")[0]
        assert "REFERS_TO" not in query.split("*1..2")[0]


def test_a_write_sends_case_text_only_as_parameters(model):
    tx = Tx()
    driver = Driver(tx)
    CaseStore(driver).write(model)
    assert {query for query, _ in tx.calls} <= QUERIES
    # Case text is what the models keep out of repr: quotes, words as written, statements.
    words = {
        value
        for item in iter_models(model)
        for name, info in type(item).model_fields.items()
        if not info.repr and isinstance(value := getattr(item, name), str)
    }
    assert {span.quote for span in iter_models(model) if isinstance(span, TextSpan)} <= words
    for query, _ in tx.calls:
        assert not [word for word in words if word in query]
    assert set(driver.databases) == {"neo4j"}


def test_a_write_makes_every_node_and_edge_of_the_mapping(model):
    tx = Tx()
    CaseStore(Driver(tx)).write(model)
    graph = to_graph(model)
    node_rows = [row for q, p in tx.calls if q in store._CREATE_NODES.values() for row in p["rows"]]
    edge_rows = [row for q, p in tx.calls if q in store._CREATE_EDGES.values() for row in p["rows"]]
    assert len(node_rows) == len(graph.nodes)
    assert len(edge_rows) == len(graph.edges)
    # Edges point at the ids the server gave the nodes; tuples go out as lists.
    assert all(row["start"].startswith("4:x:") for row in edge_rows)
    gap = next(row for row in node_rows if row["key"] == "Gap/g01")
    assert gap["props"]["expected_in"] == ["doc.karta_obserwacji", "doc.historia_choroby"]
    # Nothing is made before the existence check, schema statements run first.
    first_write = next(i for i, (q, _) in enumerate(tx.calls) if q == store._EXISTS)
    assert all(q in SCHEMA for q, _ in tx.calls[:first_write])


def test_the_schema_runs_once_per_store(model):
    tx = Tx()
    cases = CaseStore(Driver(tx))
    cases.write(model)
    cases.write(model.model_copy(update={"case_id": "case-t02"}))
    assert sum(q in SCHEMA for q, _ in tx.calls) == len(SCHEMA)


def test_a_stored_case_is_never_overwritten(model):
    tx = Tx(found=1)
    with pytest.raises(CaseExistsError, match="case-t01 is stored already"):
        CaseStore(Driver(tx)).write(model)
    assert not [q for q, _ in tx.calls if "CREATE (" in q]


def constraint_error(message):
    return Neo4jError._hydrate_neo4j(
        code="Neo.ClientError.Schema.ConstraintValidationFailed", message=message
    )


def test_a_race_on_the_case_constraint_is_a_case_exists_error(model):
    # The wording of Neo4j 5.26.32, as tests/test_graph_store.py sees it live.
    error = constraint_error(
        "Node(55) already exists with label `Case` and property `case_id` = 'case-t01'"
    )
    assert isinstance(error, ConstraintError)
    with pytest.raises(CaseExistsError, match="stored meanwhile"):
        CaseStore(Driver(Tx(), fail=error)).write(model)


@pytest.mark.parametrize(
    "message",
    [
        "Node(57) already exists with label `Fact` and properties `case_id` = 'case-t01', "
        "`fact_id` = 'f01'",
        "Node(60) already exists with label `ReviewDecision` and properties `case_id` = "
        "'case-t01', `owner` = 'Fact/f01', `seq` = 2",
        "Node(61) already exists with label `Cases` and property `case_id` = 'case-t01'",
        "",
    ],
)
def test_any_other_constraint_is_no_race(model, message):
    # Review 1r, M3: only the Case key can race; anything else is a bug and stays loud.
    error = constraint_error(message)
    with pytest.raises(GraphStoreError, match="a uniqueness constraint refused") as caught:
        CaseStore(Driver(Tx(), fail=error)).write(model)
    assert not isinstance(caught.value, CaseExistsError)
    assert caught.value.__cause__ is error


def test_an_edge_the_server_did_not_make_fails_the_write(model):
    with pytest.raises(GraphStoreError, match="edges not all made"):
        CaseStore(Driver(Tx(lose_an_edge=True))).write(model)


# --- Reading -------------------------------------------------------------------------------------


def test_a_read_rebuilds_the_case_from_the_rows_the_server_returns(model):
    records = server_records(to_graph(model))
    read = CaseStore(Driver(Tx(records=records))).read("case-t01")
    assert read == model
    assert read.model_dump_json() == model.model_dump_json()


def test_driver_datetimes_come_back_with_a_fixed_offset(model):
    graph = graph_from_records(server_records(to_graph(model)))
    times = [v for n in graph.nodes for v in n.props.values() if isinstance(v, datetime)]
    assert times
    assert all(type(t.tzinfo) is timezone for t in times)
    assert from_graph(graph) == model


def test_no_rows_is_no_case():
    with pytest.raises(CaseNotFoundError, match="no case case-x"):
        CaseStore(Driver(Tx())).read("case-x")


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (1.5, "holds a float"),
        (DateTime(2026, 3, 15, 12, 0, 0), "holds a DateTime"),  # no time zone
        (date(2026, 3, 15), "holds a date"),
        ([1, 2], "holds a list"),
        ({"a": 1}, "holds a dict"),
    ],
)
def test_a_value_the_mapping_never_writes_is_refused(value, message):
    record = Record(id="4:a:0", labels=["Case"], props={"x": value}, out=[])
    with pytest.raises(GraphStoreError, match=message):
        graph_from_records([record])


def test_a_node_with_two_labels_is_refused():
    record = Record(id="4:a:0", labels=["Fact", "Gap"], props={}, out=[])
    with pytest.raises(GraphStoreError, match="labels"):
        graph_from_records([record])


def test_a_named_zone_from_the_server_becomes_its_offset():
    # The store writes offsets only; a zone name written by hand reads back as its offset.
    summer = pytz.timezone("Europe/Warsaw").localize(datetime(2026, 7, 1, 12, 0))  # noqa: DTZ001
    record = Record(id="4:a:0", labels=["Case"], props={"t": DateTime.from_native(summer)}, out=[])
    (node,) = graph_from_records([record]).nodes
    assert node.props["t"] == summer
    assert node.props["t"].tzinfo == timezone(timedelta(hours=2))
