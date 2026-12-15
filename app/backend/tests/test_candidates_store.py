"""Package 1.7, steps A4 and A5, against the live graph store: ``append_candidates`` written and
read back, the rerun rule, a reviewed candidate never replaced, the delete query's own check, a
failed append rolled back, and ``python -m hugin candidates`` end to end on a synthetic case.

Every case is written under a fresh id ``it-<hex>`` and deleted afterwards; no test reads or
writes a stored case of ``testdata/cases/`` (case 1 stays as the main session stored it). No
model is called. Needs the store started (``scripts/neo4j-up.sh``); meant for the app's jail,
run from the repository root:

    J=deploy/devbox/hugin-jail
    $J pytest -m integration -k candidates_store

The unit counterparts are ``tests/test_graph_store_append.py`` (the same append on an in-memory
graph) and ``tests/test_candidates_command.py``.
"""

import uuid
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest
from neo4j.exceptions import CypherSyntaxError

from hugin import __main__ as cli
from hugin.case import ByTool, CaseModel, load_case, propose_candidate, source_stamps
from hugin.case.candidates import add_candidates
from hugin.case.model import CandidateDeviation
from hugin.core.secrets import EnvSecrets
from hugin.core.startup import startup
from hugin.deviations.record import read_candidates_record
from hugin.graph import CaseStore, GraphSettings
from hugin.graph import store as store_module
from hugin.graph.smoke import open_driver
from hugin.graph.store import ReviewedCandidatesError
from hugin.grid import observations_of, parse_case
from tests.graph_cases import REVIEWER, rich_case_model
from tests.test_candidates_command import FIRST, PROCEDURE, SECOND, facts, typing_bytes
from tests.test_ingest_run import write_case

pytestmark = pytest.mark.integration

CLAUSES = frozenset({"ST-PR-79.1.1", "ST-PR-79.1.2", "ST-PR-79.1.3"})
OURS = "candidates-v1"
T = datetime(2026, 12, 13, 9, 0, tzinfo=UTC)


class Live:
    """The store behind the app's startup, and the cases a test wrote, removed afterwards."""

    def __init__(self, driver: Any) -> None:
        self.driver = driver
        self.store = CaseStore(driver)
        self.case_ids: list[str] = []

    def new_case_id(self) -> str:
        case_id = f"it-{uuid.uuid4().hex[:12]}"
        self.case_ids.append(case_id)
        return case_id

    def query(self, text: str, **params: Any) -> list[dict[str, Any]]:
        records, _, _ = self.driver.execute_query(text, params, database_="neo4j")
        return [record.data() for record in records]

    def node_count(self) -> int:
        return int(self.query("MATCH (n) RETURN count(n) AS n")[0]["n"])


@pytest.fixture
def live(egress_hook) -> Iterator[Live]:
    startup()
    settings = GraphSettings.from_secrets(EnvSecrets())
    with open_driver(settings) as driver:
        live = Live(driver)
        try:
            yield live
        finally:
            for case_id in live.case_ids:
                live.store.delete(case_id)


def proposal(
    deviation_id: str,
    clause_id: str = "ST-PR-79.1.1",
    *,
    facts: tuple[str, ...] = ("f02",),
    run: str = "run-1",
    **kw: Any,
) -> CandidateDeviation:
    return propose_candidate(
        deviation_id=deviation_id,
        clause_id=clause_id,
        statement=f"Szablon kandydata {deviation_id}.",
        produced_by=ByTool(component=OURS, run_id=run),
        fact_ids=facts,
        **kw,
    )


def rejected(candidate: CandidateDeviation) -> CandidateDeviation:
    fields = candidate.model_dump() | {
        "review_state": "rejected",
        "reviewed_by": REVIEWER.model_dump(),
        "reviewed_at": T,
    }
    return CandidateDeviation.model_validate(fields)


def ids(model: CaseModel) -> list[str]:
    return [d.deviation_id for d in model.deviations]


# --- The append --------------------------------------------------------------------------------


def test_an_append_round_trips_and_adds_only_candidate_nodes(live):
    model = rich_case_model(live.new_case_id())
    live.store.write(model)
    census, nodes = live.store.census(model.case_id), live.node_count()
    span = model.facts[1].citations[0]
    new = [
        proposal("d.ST-PR-79.1.1.f02", facts=("f02", "f01"), citations=(span,)),
        proposal("d.ST-PR-79.1.2.o1", "ST-PR-79.1.2", facts=(), observation_ids=("o-temp-1400",)),
    ]
    result = live.store.append_candidates(
        model.case_id, new, component=OURS, clauses=CLAUSES, seen=ids(model)
    )
    assert result.added == ("d.ST-PR-79.1.1.f02", "d.ST-PR-79.1.2.o1")
    expected = add_candidates(model, new, clauses=CLAUSES)
    read = live.store.read(model.case_id)
    assert read == expected
    assert read.model_dump_json() == expected.model_dump_json()
    assert Counter(live.store.census(model.case_id)) - Counter(census) == {"CandidateDeviation": 2}
    assert live.node_count() == nodes + 2
    edges = live.query(
        "MATCH (:Case {case_id: $case_id})-[:HAS_DEVIATION]->(d:CandidateDeviation)-[r]->() "
        "WHERE d.deviation_id IN $ids RETURN type(r) AS type, count(*) AS n ORDER BY type",
        case_id=model.case_id,
        ids=list(result.added),
    )
    assert {e["type"]: e["n"] for e in edges} == {"CITES": 1, "RESTS_ON": 3}


def test_a_rerun_replaces_fresh_proposals_and_keeps_the_others_in_order(live):
    model = rich_case_model(live.new_case_id())
    a = proposal("d.ST-PR-79.1.1.f02")
    b = proposal("d.ST-PR-79.1.3.f04", "ST-PR-79.1.3", facts=("f04",))
    base = model.model_copy(update={"deviations": (a, model.deviations[0], b, model.deviations[1])})
    live.store.write(base)
    again = [
        proposal("d.ST-PR-79.1.1.f02", run="run-2"),
        proposal("d.x", "ST-PR-79.1.2", run="run-2"),
    ]
    result = live.store.append_candidates(
        base.case_id,
        again,
        component=OURS,
        clauses=CLAUSES,
        seen=ids(base),
        replacing=[a.deviation_id, b.deviation_id],
    )
    assert (result.removed, result.moved) == ((a.deviation_id, b.deviation_id), 2)
    read = live.store.read(base.case_id)
    assert read.deviations == (model.deviations[0], model.deviations[1], *again)
    for name in CaseModel.model_fields:
        if name != "deviations":
            assert getattr(read, name) == getattr(base, name)


def test_a_reviewed_candidate_is_never_replaced(live):
    model = rich_case_model(live.new_case_id())
    ours = rejected(proposal("d.ST-PR-79.1.1.f02"))
    base = model.model_copy(update={"deviations": (*model.deviations, ours)})
    live.store.write(base)
    nodes = live.node_count()
    with pytest.raises(ReviewedCandidatesError):
        live.store.append_candidates(
            base.case_id,
            [],
            component=OURS,
            clauses=CLAUSES,
            seen=ids(base),
            replacing=[ours.deviation_id],
        )
    assert live.node_count() == nodes
    assert live.store.read(base.case_id) == base


def other_tools(deviation_id: str, **kw: Any) -> CandidateDeviation:
    """A fresh proposal of another tool component: never ours to replace."""
    return proposal(deviation_id, **kw).model_copy(
        update={"produced_by": ByTool(component="other-tool-v1")}
    )


def test_the_delete_query_spares_a_reviewed_candidate_on_the_server(live):
    # The query's own check, on Neo4j's Cypher, with every candidate of the case named: of a
    # fresh and a reviewed candidate of ours, another tool's fresh one, a rejected tool's and
    # a person's, only our fresh one goes. Rolled back, so the case stays readable.
    model = rich_case_model(live.new_case_id())
    fresh, done = proposal("d.fresh"), rejected(proposal("d.done", facts=("f01",)))
    other = other_tools("d.other", facts=("f04",))
    base = model.model_copy(update={"deviations": (*model.deviations, fresh, done, other)})
    live.store.write(base)
    with live.driver.session(database="neo4j") as session:
        tx = session.begin_transaction()
        try:
            row = tx.run(
                store_module._DELETE_PROPOSALS,
                {
                    "case_id": base.case_id,
                    "ids": ["d.fresh", "d.done", "d.other", "d01", "d02"],
                    "component": OURS,
                },
            ).single(strict=True)
            assert row["deleted"] == 1
            left = tx.run(
                "MATCH (:Case {case_id: $case_id})-[:HAS_DEVIATION]->(d) "
                "RETURN d.deviation_id AS id, d.review_state AS state ORDER BY id",
                {"case_id": base.case_id},
            ).data()
            assert [(r["id"], r["state"]) for r in left] == [
                ("d.done", "rejected"),  # the reviewed candidate of ours survives
                ("d.other", "proposal"),
                ("d01", "rejected"),
                ("d02", "proposal"),
            ]
        finally:
            tx.rollback()
    assert live.store.read(base.case_id) == base


def test_a_replace_keeps_every_reviewed_and_unnamed_candidate_of_the_case(live):
    # Review 03-a4-a5 (mutation 1): a replace through the store on a case that holds, beside
    # the proposal it replaces, a reviewed candidate of ours, an unnamed fresh one of ours,
    # another tool's fresh one and the fixture's two. Only the named one goes; a WHERE clause
    # that is not one conjunction (AND changed to OR anywhere) deletes more, and the delete's
    # count fails the append.
    model = rich_case_model(live.new_case_id())
    named = proposal("d.named")
    reviewed = rejected(proposal("d.reviewed", facts=("f01",)))
    unnamed = proposal("d.unnamed", "ST-PR-79.1.3", facts=("f04",))
    other = other_tools("d.other", facts=("f03",))
    kept = (model.deviations[0], reviewed, unnamed, model.deviations[1], other)
    base = model.model_copy(update={"deviations": (named, *kept)})
    live.store.write(base)
    new = proposal("d.new", "ST-PR-79.1.2", run="run-2")
    result = live.store.append_candidates(
        base.case_id,
        [new],
        component=OURS,
        clauses=CLAUSES,
        seen=ids(base),
        replacing=[named.deviation_id],
    )
    assert (result.added, result.removed, result.moved) == (("d.new",), ("d.named",), 5)
    read = live.store.read(base.case_id)
    assert read.deviations == (*kept, new)
    survivor = next(d for d in read.deviations if d.deviation_id == "d.reviewed")
    assert (survivor.review_state, survivor.reviewed_by) == ("rejected", REVIEWER)


def test_a_failed_append_leaves_the_case_as_it_was(live, monkeypatch):
    model = rich_case_model(live.new_case_id())
    fresh = proposal("d.ST-PR-79.1.1.f02")
    base = model.model_copy(
        update={"deviations": (model.deviations[0], fresh, model.deviations[1])}
    )
    live.store.write(base)
    nodes = live.node_count()
    # The last edges fail: the delete, the move and the new nodes before them are rolled back.
    monkeypatch.setitem(store_module._CREATE_EDGES, "RESTS_ON", "RETURN 1 +")
    with pytest.raises(CypherSyntaxError):
        live.store.append_candidates(
            base.case_id,
            [proposal("d.new", facts=("f01",))],
            component=OURS,
            clauses=CLAUSES,
            seen=ids(base),
            replacing=[fresh.deviation_id],
        )
    assert live.node_count() == nodes
    assert live.store.read(base.case_id) == base


# --- The command, end to end -----------------------------------------------------------------


def test_the_command_on_a_synthetic_case_in_the_real_store(live, monkeypatch, tmp_path, capsys):
    case_id = live.new_case_id()
    case_dir = write_case(tmp_path / "cases", case_id)
    procedures = tmp_path / "procedures"
    procedures.mkdir()
    (procedures / "ST-PR-79-proba.md").write_text(PROCEDURE, encoding="utf-8")
    (procedures / "clause-typing.yaml").write_bytes(typing_bytes(procedures))
    monkeypatch.setenv("HUGIN_CASES_DIR", str(tmp_path / "cases"))
    monkeypatch.setenv("HUGIN_PROCEDURES_DIR", str(procedures))
    monkeypatch.setenv("HUGIN_CANDIDATES_RUNS_DIR", str(tmp_path / "candidates"))
    case = load_case(case_dir)
    model = CaseModel(
        schema_version=1,
        case_id=case_id,
        sources=source_stamps(case),
        facts=facts(),
        observations=observations_of(parse_case(case)),
    )
    live.store.write(model)
    runs = tmp_path / "candidates" / case_id

    def run(*argv: str) -> int:
        return cli.main(["candidates", case_id, "--checks-only", *argv])

    census = live.store.census(case_id)
    assert run("--dry-run") == 0
    assert live.store.census(case_id) == census
    assert run() == 0
    stored = live.store.read(case_id)
    assert [d.deviation_id for d in stored.deviations] == [FIRST, SECOND]
    after_first = live.store.census(case_id)
    assert run() == 1  # proposals_exist
    assert live.store.census(case_id) == after_first
    assert run("--replace") == 0
    assert live.store.census(case_id) == after_first
    codes = sorted(
        (read_candidates_record(p).started, read_candidates_record(p).exit_status)
        for p in runs.iterdir()
    )
    assert [status for _, status in codes] == [0, 0, 1, 0]
    capsys.readouterr()
