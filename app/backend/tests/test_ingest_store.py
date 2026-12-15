"""Ingest step 8 against the live graph store (design note ``tech/ingest-v1.md`` §13, integration):
a run's case model written and read back equal, the overwrite refused, ``case-delete``.

No model is called: the provider is the real adapter on the fake model server of
``tests/test_ingest_budget.py``. The store is the real one, reached through the app's startup.
Every case is written under a fresh id ``it-<hex>`` in a temporary directory and deleted
afterwards. Needs the store started (``scripts/neo4j-up.sh``); meant for the app's jail:
    deploy/devbox/hugin-jail .venv/bin/pytest -m integration tests/test_ingest_store.py
"""

import shutil
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from hugin import __main__ as cli
from hugin.calllog import JsonlCallLog
from hugin.case import CaseModel, load_case
from hugin.core.config import REPO_ROOT, Settings
from hugin.core.secrets import EnvSecrets
from hugin.core.startup import startup
from hugin.graph import CaseNotFoundError, CaseStore, GraphSettings, to_graph
from hugin.graph.smoke import open_driver
from hugin.grid import observations_of, parse_case
from hugin.ingest.record import read_record
from hugin.ingest.run import RunResult, ingest
from tests.test_ingest_budget import FakeModel, make_provider
from tests.test_ingest_run import GRID_ANSWER, MERGE_ANSWER, PROSE_ANSWER, write_case

pytestmark = pytest.mark.integration

CASE_01 = REPO_ROOT / "testdata" / "cases" / "case-01"
EMPTY = {"facts": []}


class Live:
    """The store behind the app's startup, and the case ids a test made, deleted afterwards."""

    def __init__(self, store: CaseStore, tmp_path: Path) -> None:
        self.store = store
        self.tmp_path = tmp_path
        self.case_ids: list[str] = []

    def new_case_id(self) -> str:
        case_id = f"it-{uuid.uuid4().hex[:12]}"
        self.case_ids.append(case_id)
        return case_id

    async def run(self, case_dir: Path, *answers: Any, store: Any = None) -> RunResult:
        model = FakeModel(*answers)
        provider = make_provider(
            model, window=262_144, calllog=JsonlCallLog(self.tmp_path / "calllog")
        )
        return await ingest(
            load_case(case_dir),
            provider,
            self.store if store is None else store,
            runs_dir=self.tmp_path / "ingest",
        )


@pytest.fixture
def live(egress_hook, tmp_path) -> Iterator[Live]:
    startup()
    settings = GraphSettings.from_secrets(EnvSecrets())
    with open_driver(settings) as driver:
        live = Live(CaseStore(driver), tmp_path)
        try:
            yield live
        finally:
            for case_id in live.case_ids:
                live.store.delete(case_id)


def case_01_as(parent: Path, case_id: str) -> Path:
    """A copy of case 1 under ``case_id`` (the loader wants the directory's name in the
    manifest): its manifest and sources, the key left out."""
    root = parent / case_id
    shutil.copytree(CASE_01 / "sources", root / "sources")
    manifest = (CASE_01 / "manifest.yaml").read_text(encoding="utf-8")
    assert manifest.count("\ncase_id: case-01\n") == 1
    (root / "manifest.yaml").write_text(
        manifest.replace("\ncase_id: case-01\n", f"\ncase_id: {case_id}\n"), encoding="utf-8"
    )
    return root


async def test_a_runs_case_model_round_trips_through_the_store(live, tmp_path):
    case_id = live.new_case_id()
    case_dir = write_case(tmp_path / "cases", case_id)
    result = await live.run(case_dir, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)

    assert result.stored, result.detail
    assert result.model is not None
    read = live.store.read(case_id)
    assert read == result.model
    # JSON shows every UTC offset; == alone would pass on a lost offset.
    assert read.model_dump_json() == result.model.model_dump_json()
    assert [fact.fact_id for fact in read.facts] == [f.fact_id for f in result.model.facts]
    assert sum(len(fact.links) for fact in read.facts) == 1
    record = read_record(result.path)
    assert (record.stored, record.exit_status) == (True, 0)


async def test_the_census_counts_what_the_mapping_wrote(live, tmp_path):
    case_id = live.new_case_id()
    result = await live.run(
        write_case(tmp_path / "cases", case_id), PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER
    )
    assert result.model is not None
    expected = Counter(node.label for node in to_graph(result.model).nodes)
    assert live.store.census(case_id) == dict(expected)
    assert live.store.census(f"it-{uuid.uuid4().hex[:12]}") == {}


async def test_case_1_with_no_facts_stores_every_observation_of_its_grids(live, tmp_path):
    """Case 1 under a fresh id, every document answered with no fact: the store holds the
    parser's observations of every grid source, read back equal (§8)."""
    case_id = live.new_case_id()
    case_dir = case_01_as(tmp_path / "cases", case_id)
    result = await live.run(case_dir, *[EMPTY] * 200)

    assert result.stored, result.detail
    read = live.store.read(case_id)
    assert read == result.model
    observations = observations_of(parse_case(load_case(case_dir)))
    assert len(observations) > 100
    assert read.observations == observations
    assert read.facts == ()
    assert result.record.merge is not None
    assert result.record.merge.call_ids == ()  # fewer than two facts: no merge call


async def test_a_stored_case_is_refused_before_any_call(live, tmp_path):
    case_id = live.new_case_id()
    case_dir = write_case(tmp_path / "cases", case_id)
    first = await live.run(case_dir, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    assert first.stored, first.detail

    second = await live.run(case_dir)  # no answer: a model call would fail the test
    assert not second.stored
    assert second.exit_status == 1
    assert second.record.failures == ("case_exists",)
    assert second.detail is not None
    assert f"python -m hugin case-delete {case_id} --yes" in second.detail
    assert live.store.read(case_id) == first.model


class NoCensus:
    """The live store without its census, so the run reaches the write: the store's own
    refusal (``CaseExistsError`` in the write transaction) is what stops it."""

    def __init__(self, store: CaseStore) -> None:
        self.store = store

    def census(self, case_id: str) -> dict[str, int]:
        return {}

    def write(self, model: CaseModel) -> None:
        self.store.write(model)


async def test_a_write_over_a_stored_case_is_refused_by_the_store(live, tmp_path):
    case_id = live.new_case_id()
    case_dir = write_case(tmp_path / "cases", case_id)
    first = await live.run(case_dir, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    assert first.stored, first.detail

    second = await live.run(
        case_dir, PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER, store=NoCensus(live.store)
    )
    assert not second.stored
    assert second.record.failures == ("case_exists",)
    assert live.store.read(case_id) == first.model


# --- The commands, through main() and the app's startup ------------------------------------------


@pytest.fixture
def command(monkeypatch, tmp_path):
    """``main()`` on the app's own settings and store, the call log and the run records in
    the test's directory, ``open_provider`` on the fake model."""
    monkeypatch.setenv("HUGIN_INGEST_RUNS_DIR", str(tmp_path / "ingest"))
    monkeypatch.setenv("HUGIN_CALLLOG_DIR", str(tmp_path / "calllog"))

    def arrange(*answers: Any) -> FakeModel:
        model = FakeModel(*answers)

        def open_fake(settings: Settings, model_id: str | None = None):
            return make_provider(model, calllog=JsonlCallLog(settings.calllog_dir))

        monkeypatch.setattr(cli, "open_provider", open_fake)
        return model

    return arrange


@contextmanager
def no_store_change(live: Live, case_id: str) -> Iterator[None]:
    before = live.store.census(case_id)
    yield
    assert live.store.census(case_id) == before


def test_ingest_then_refused_overwrite_then_case_delete(live, command, tmp_path, capsys):
    case_id = live.new_case_id()
    case_dir = write_case(tmp_path / "cases", case_id)

    command(PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    assert cli.main(["ingest", str(case_dir)]) == 0
    out = capsys.readouterr().out
    assert f"stored    {case_id}" in out
    stored = live.store.read(case_id)
    assert len(stored.facts) == 4

    model = command()
    with no_store_change(live, case_id):
        assert cli.main(["ingest", str(case_dir)]) == 1
    captured = capsys.readouterr()
    assert f"python -m hugin case-delete {case_id} --yes" in captured.err
    assert model.chats == []
    assert len(list((tmp_path / "ingest" / case_id).iterdir())) == 2

    with no_store_change(live, case_id):
        assert cli.main(["case-delete", case_id]) == 0
    out = capsys.readouterr().out.splitlines()
    nodes = sum(live.store.census(case_id).values())
    assert out[0].startswith(f"case      {case_id}: {nodes} nodes (1 Case, ")
    assert out[1] == "nothing deleted: pass --yes to delete these nodes"

    assert cli.main(["case-delete", case_id, "--yes"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == f"deleted {nodes} nodes of case {case_id}"
    with pytest.raises(CaseNotFoundError):
        live.store.read(case_id)
    assert cli.main(["case-delete", case_id, "--yes"]) == 1


# --- P6 and P9 against the real store: a failed run leaves nothing ------------------------------


def nodes_of(live: Live, case_id: str) -> int:
    """Every node that names the case, found by property, not by the store's own census."""
    with live.store._session() as session:  # a raw count, independent of census
        row = session.run(
            "MATCH (n) WHERE n.case_id = $id OR n.id = $id RETURN count(n) AS n", {"id": case_id}
        ).single()
    return int(row["n"])


async def test_a_failed_document_leaves_nothing_in_the_store(live, tmp_path):
    from hugin.ingest.document import SCHEMA_RETRIES  # noqa: PLC0415
    from tests.test_ingest_run import INVALID  # noqa: PLC0415

    case_id = live.new_case_id()
    result = await live.run(
        write_case(tmp_path / "cases", case_id), PROSE_ANSWER, *[INVALID] * (SCHEMA_RETRIES + 1)
    )
    assert not result.stored
    assert (result.record.failures, result.exit_status) == (("document_failed",), 1)
    assert live.store.census(case_id) == {}
    assert nodes_of(live, case_id) == 0


async def test_a_failed_merge_leaves_nothing_in_the_store(live, tmp_path):
    from hugin.ingest.document import SCHEMA_RETRIES  # noqa: PLC0415
    from tests.test_ingest_run import INVALID  # noqa: PLC0415

    case_id = live.new_case_id()
    result = await live.run(
        write_case(tmp_path / "cases", case_id),
        PROSE_ANSWER,
        GRID_ANSWER,
        *[INVALID] * (SCHEMA_RETRIES + 1),
    )
    assert not result.stored
    assert (result.record.failures, result.exit_status) == (("merge_failed",), 1)
    assert result.record.merge is not None
    assert result.record.merge.status == "failed"
    assert live.store.census(case_id) == {}
    assert nodes_of(live, case_id) == 0


async def test_an_unparsed_grid_leaves_nothing_in_the_store(live, tmp_path, monkeypatch):
    from hugin.grid import parser as parser_module  # noqa: PLC0415

    def overflow(self):
        raise OverflowError("date out of range")

    monkeypatch.setattr(parser_module._Parse, "run", overflow)
    case_id = live.new_case_id()
    result = await live.run(write_case(tmp_path / "cases", case_id))
    assert not result.stored
    assert (result.record.failures, result.exit_status) == (("unparsed",), 1)
    assert live.store.census(case_id) == {}
    assert nodes_of(live, case_id) == 0


async def test_a_merge_cut_on_purpose_is_stored_in_the_real_store(live, tmp_path):
    from hugin.ingest.run import ingest  # noqa: PLC0415

    case_id = live.new_case_id()
    case = load_case(write_case(tmp_path / "cases", case_id))
    model = FakeModel(PROSE_ANSWER, GRID_ANSWER)
    provider = make_provider(model, window=262_144, calllog=JsonlCallLog(tmp_path / "calllog"))
    result = await ingest(
        case, provider, live.store, runs_dir=tmp_path / "ingest", merge_call=False
    )
    assert result.stored, result.detail
    assert result.exit_status == 0
    assert result.record.merge is not None
    assert result.record.merge.status == "cut"
    read = live.store.read(case_id)
    assert all(fact.links == () for fact in read.facts)
    assert len(read.facts) == 4


async def test_case_delete_leaves_no_node_that_names_the_case(live, command, tmp_path):
    case_id = live.new_case_id()
    result = await live.run(
        write_case(tmp_path / "cases", case_id), PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER
    )
    assert result.stored
    assert nodes_of(live, case_id) > 0
    assert cli.main(["case-delete", case_id, "--yes"]) == 0
    assert live.store.census(case_id) == {}
    assert nodes_of(live, case_id) == 0
