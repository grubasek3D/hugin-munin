"""Package 1.3a: the graph store, live: the login, and a case model written and read back
(mapping ``graph-store-v1``). Needs the store started (``scripts/neo4j-up.sh``).

Meant for the app's jail, where the store is reached through the bridge hugin-jail adds:

    deploy/devbox/hugin-jail pytest -m integration tests/test_graph_store.py

On the host the same tests need ``127.0.0.1:54630`` on ``HUGIN_EGRESS_ALLOW`` in ``.env``.
"""

import subprocess
import sys
import uuid
from collections import Counter

import pytest
from neo4j.exceptions import ConstraintError, CypherSyntaxError

from hugin.case import CaseModel
from hugin.core.secrets import EnvSecrets
from hugin.core.startup import startup
from hugin.graph import (
    CaseExistsError,
    CaseNotFoundError,
    CaseStore,
    GraphSettings,
    GraphStoreError,
    to_graph,
)
from hugin.graph import store as store_module
from hugin.graph.mapping import ITEM_KEYS, PART_LABELS
from hugin.graph.smoke import open_driver
from hugin.graph.store import SCHEMA, graph_from_records
from tests.graph_cases import rich_case_model

pytestmark = pytest.mark.integration


def test_graph_ping_logs_in_through_the_apps_startup():
    result = subprocess.run(  # noqa: S603 (fixed argv)
        [sys.executable, "-m", "hugin", "graph-ping"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "neo4j 5.26.32 community at bolt://127.0.0.1:54630" in result.stdout
    assert "settings    as configured" in result.stdout


def test_a_query_runs_behind_the_egress_guard(egress_hook):
    # The app's own startup: in the jail it checks that lo is the only interface and allows
    # the model's socket and the bridged Bolt port, nothing else.
    startup()
    settings = GraphSettings.from_secrets(EnvSecrets())
    with open_driver(settings) as driver:
        records, _, _ = driver.execute_query("RETURN $text AS echo, 1 + 1 AS two", text="Zażółć")
    assert [(r["echo"], r["two"]) for r in records] == [("Zażółć", 2)]


# --- The case store (mapping graph-store-v1) ----------------------------------------------------


class Live:
    """The store behind the app's startup, and the cases a test wrote, removed afterwards."""

    def __init__(self, driver):
        self.driver = driver
        self.store = CaseStore(driver)
        self.case_ids = []

    def new_case_id(self):
        case_id = f"it-{uuid.uuid4().hex[:12]}"
        self.case_ids.append(case_id)
        return case_id

    def query(self, text, **params):
        records, _, _ = self.driver.execute_query(text, params, database_="neo4j")
        return [record.data() for record in records]

    def node_count(self):
        return self.query("MATCH (n) RETURN count(n) AS n")[0]["n"]


@pytest.fixture
def live(egress_hook):
    startup()
    settings = GraphSettings.from_secrets(EnvSecrets())
    with open_driver(settings) as driver:
        live = Live(driver)
        yield live
        for case_id in live.case_ids:
            live.store.delete(case_id)


def test_a_case_model_round_trips_through_the_store(live):
    model = rich_case_model(live.new_case_id())
    live.store.write(model)
    read = live.store.read(model.case_id)
    assert read == model
    # JSON shows every UTC offset; == alone would pass on a lost offset.
    assert read.model_dump_json() == model.model_dump_json()


def test_the_store_holds_the_graph_of_the_mapping(live):
    model = rich_case_model(live.new_case_id())
    before = live.node_count()
    live.store.write(model)
    with live.driver.session(database="neo4j") as session:
        stored = graph_from_records(session.execute_read(store_module._read, model.case_id))
    mapped = to_graph(model)
    assert Counter(n.label for n in stored.nodes) == Counter(n.label for n in mapped.nodes)
    assert Counter(e.type for e in stored.edges) == Counter(e.type for e in mapped.edges)
    assert live.node_count() == before + len(mapped.nodes)


def test_the_change_record_can_be_queried(live):
    model = rich_case_model(live.new_case_id())
    live.store.write(model)
    case_id = model.case_id
    versions = live.query(
        "MATCH (:Case {case_id: $case_id})-[:HAS_OBSERVATION]->"
        "(:Observation {observation_id: 'o-temp-1400'})-[:HAS_VERSION]->(v) "
        "RETURN v.value AS value, v.reason AS reason ORDER BY v.seq",
        case_id=case_id,
    )
    assert [v["value"] for v in versions] == ["38,2", "37,8", "37,2"]
    assert versions[1]["reason"] == "pomyłka, wpis w niewłaściwej rubryce"
    acts = live.query(
        "MATCH (:Fact {case_id: $case_id, fact_id: 'f01'})-[:HAS_REVIEW]->(r) "
        "RETURN r.state AS state ORDER BY r.seq",
        case_id=case_id,
    )
    assert [a["state"] for a in acts] == ["accepted", "proposal", "rejected"]
    open_facts = live.query(
        "MATCH (f:Fact {case_id: $case_id, review_state: 'proposal'}) "
        "RETURN f.fact_id AS id ORDER BY id",
        case_id=case_id,
    )
    assert [f["id"] for f in open_facts] == ["f02", "f04"]
    quotes = live.query(
        "MATCH (:Fact {case_id: $case_id, fact_id: 'f02'})-[c:CITES {field: 'citations'}]->"
        "(s:Source) RETURN s.source_id AS source, c.quote AS quote",
        case_id=case_id,
    )
    assert quotes == [{"source": "s03", "quote": "Pielęgniarka dzwoniła do mnie przed trzecią"}]


def test_a_stored_case_is_not_overwritten(live):
    model = rich_case_model(live.new_case_id())
    live.store.write(model)
    changed = CaseModel(schema_version=1, case_id=model.case_id, sources=model.sources)
    with pytest.raises(CaseExistsError):
        live.store.write(changed)
    assert live.store.read(model.case_id) == model


def test_a_failed_write_leaves_nothing(live, monkeypatch):
    model = rich_case_model(live.new_case_id())
    before = live.node_count()
    # The last edges of the write fail: everything before them must be rolled back.
    monkeypatch.setitem(store_module._CREATE_EDGES, "REFERS_TO", "RETURN 1 +")
    with pytest.raises(CypherSyntaxError):
        live.store.write(model)
    assert live.node_count() == before
    with pytest.raises(CaseNotFoundError):
        live.store.read(model.case_id)


def test_cases_with_the_same_item_ids_live_side_by_side(live):
    first, second = (rich_case_model(live.new_case_id()) for _ in range(2))
    before = live.node_count()
    live.store.write(first)
    live.store.write(second)
    removed = live.store.delete(first.case_id)
    assert removed == len(to_graph(first).nodes)
    with pytest.raises(CaseNotFoundError):
        live.store.read(first.case_id)
    assert live.store.read(second.case_id) == second
    assert live.node_count() == before + len(to_graph(second).nodes)
    assert live.store.delete(first.case_id) == 0


def test_the_schema_is_in_place(live):
    live.store.ensure_schema()
    live.store.ensure_schema()  # idempotent
    constraints = live.query(
        "SHOW CONSTRAINTS YIELD name, type, labelsOrTypes, properties "
        "WHERE name STARTS WITH 'hugin_' RETURN name, type, labelsOrTypes, properties"
    )
    assert {c["type"] for c in constraints} == {"UNIQUENESS"}
    found = {(c["labelsOrTypes"][0], tuple(c["properties"])) for c in constraints}
    expected = {("Case", ("case_id",))}
    expected |= {(label, ("case_id", key)) for label, key in ITEM_KEYS.items()}
    expected |= {(label, ("case_id", "owner", "seq")) for label in PART_LABELS}
    assert found == expected
    assert len(SCHEMA) == len(expected) == 12


# Copies one part of the case with all its properties: the second act or version a writer
# would store at a place that is taken. Test-only Cypher, labels from the mapping's table.
_COPY_A_PART = {
    label: (
        f"MATCH (:Case {{case_id: $case_id}})-[*1..2]->(p:{label}) WITH p LIMIT 1 "
        f"CREATE (q:{label}) SET q = properties(p)"
    )
    for label in PART_LABELS
}


@pytest.mark.parametrize("label", PART_LABELS)
def test_a_repeated_seq_is_refused_by_the_store(live, label):
    # Review 1r, S1: two writers appending at once would both take the next seq; the second
    # must fail, not leave a case the reader refuses.
    model = rich_case_model(live.new_case_id())
    live.store.write(model)
    before = live.node_count()
    with pytest.raises(ConstraintError, match=f"label `{label}`"):
        live.query(_COPY_A_PART[label], case_id=model.case_id)
    assert live.node_count() == before
    assert live.store.read(model.case_id) == model


def test_a_race_on_the_case_key_is_a_case_exists_error(live, monkeypatch):
    # The real wording of a Case-key violation: the existence check is skipped, so the
    # second write reaches the constraint as a racing writer would.
    model = rich_case_model(live.new_case_id())
    live.store.write(model)
    monkeypatch.setattr(store_module, "_EXISTS", "RETURN 0 AS found")
    with pytest.raises(CaseExistsError, match="stored meanwhile"):
        live.store.write(model)
    assert live.store.read(model.case_id) == model


def test_another_constraint_is_no_race(live):
    # A stray Fact with the case's id and a fact id the model uses: the item key refuses the
    # write, and that is reported as a store error, not as a case that exists.
    model = rich_case_model(live.new_case_id())
    live.query("CREATE (:Fact {case_id: $case_id, fact_id: 'f01'})", case_id=model.case_id)
    try:
        with pytest.raises(GraphStoreError, match="a uniqueness constraint refused") as caught:
            live.store.write(model)
        assert not isinstance(caught.value, CaseExistsError)
        with pytest.raises(CaseNotFoundError):
            live.store.read(model.case_id)
    finally:
        live.query("MATCH (f:Fact {case_id: $case_id}) DELETE f", case_id=model.case_id)
