"""Package 1.3a: observations from the grid parser round-trip through the graph store, live.

The worked examples of the style sheet (``case-grids``) and ``case-t01`` are parsed by
``grid-parser-v1``, written to Neo4j as one case model each and read back equal. Needs the
store started (``scripts/neo4j-up.sh``); meant for the app's jail:

    deploy/devbox/hugin-jail .venv/bin/pytest -m integration tests/test_grid_store.py
"""

import uuid
from pathlib import Path

import pytest

from hugin.case import CaseModel, load_case, source_stamps
from hugin.core.secrets import EnvSecrets
from hugin.core.startup import startup
from hugin.graph import CaseStore, GraphSettings
from hugin.graph.smoke import open_driver
from hugin.grid import observations_of, parse_case

pytestmark = pytest.mark.integration

FIXTURES = Path(__file__).parent / "fixtures" / "cases"


@pytest.fixture
def store(egress_hook):
    startup()
    settings = GraphSettings.from_secrets(EnvSecrets())
    written: list[str] = []
    with open_driver(settings) as driver:
        case_store = CaseStore(driver)
        yield case_store, written
        for case_id in written:
            case_store.delete(case_id)


@pytest.mark.parametrize("fixture", ["case-grids", "case-t01"])
def test_parsed_observations_round_trip_through_the_store(store, fixture):
    case_store, written = store
    case = load_case(FIXTURES / fixture)
    results = parse_case(case)
    assert results
    assert all(result.errors == () for result in results)
    model = CaseModel(
        schema_version=1,
        case_id=f"it-{uuid.uuid4().hex[:12]}",
        sources=source_stamps(case),
        observations=observations_of(results),
    )
    written.append(model.case_id)
    case_store.write(model)
    read = case_store.read(model.case_id)
    assert read == model
    # JSON shows every UTC offset; == alone would pass on a lost offset.
    assert read.model_dump_json() == model.model_dump_json()
    assert sum(o.parameter_id is None for o in read.observations) == (
        6 if fixture == "case-grids" else 0
    )
