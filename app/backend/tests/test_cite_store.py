"""Citation checker step C4 against the live graph store (citation-checker-v1 §9,
integration): ``python -m hugin check-citations`` reads back a case model that a fake-model
ingest wrote, with its run record, and passes it at 100%; a quote edited in the store through
Cypher is then reported as ``not_at_offsets``, by ids and codes only. Case 1, every document
answered with no fact, passes on every observation of its grids.

No model is called: the provider is the real adapter on the fake model server of
``tests/test_ingest_budget.py``. The store is the real one, reached through the app's startup.
Every case is written under a fresh id ``it-<hex>`` in a temporary directory and deleted
afterwards. Needs the store started (``scripts/neo4j-up.sh``); meant for the app's jail:
    deploy/devbox/hugin-jail .venv/bin/pytest -m integration tests/test_cite_store.py
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from hugin import __main__ as cli
from hugin.calllog import JsonlCallLog
from hugin.case import load_case
from hugin.core.config import Settings
from hugin.core.secrets import EnvSecrets
from hugin.core.startup import startup
from hugin.graph import CaseStore, GraphSettings
from hugin.graph.smoke import open_driver
from hugin.grid import observations_of, parse_case
from tests.test_cite_stored import ANSWERS, STATEMENTS, write_case
from tests.test_ingest_budget import FakeModel, make_provider
from tests.test_ingest_store import Live, case_01_as

pytestmark = pytest.mark.integration

EMPTY = {"facts": []}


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


@pytest.fixture
def command(monkeypatch, tmp_path):
    """``main()`` on the app's own settings and store, the call log and the run records in
    the test's directory, ``open_provider`` on the fake model with ``answers``."""
    monkeypatch.setenv("HUGIN_INGEST_RUNS_DIR", str(tmp_path / "ingest"))
    monkeypatch.setenv("HUGIN_CALLLOG_DIR", str(tmp_path / "calllog"))

    def arrange(*answers: Any) -> None:
        model = FakeModel(*answers)

        def open_fake(settings: Settings, model_id: str | None = None):
            return make_provider(model, calllog=JsonlCallLog(settings.calllog_dir))

        monkeypatch.setattr(cli, "open_provider", open_fake)

    return arrange


def edit_quote(live: Live, case_id: str, fact_id: str, seq: int) -> int:
    """Change the first character of the stored quote of a fact's citation ``seq`` (from 0,
    as the store numbers them), behind the store's back; the number of edges changed. The
    length stays, so the span still reads back (``TextSpan`` checks it)."""
    with live.store._session() as session:  # a raw write: what a stray edit would do
        row = session.run(
            "MATCH (f:Fact {case_id: $case_id, fact_id: $fact_id})"
            "-[r:CITES {field: 'citations', seq: $seq}]->() "
            "SET r.quote = (CASE left(r.quote, 1) WHEN 'x' THEN 'y' ELSE 'x' END) "
            "+ substring(r.quote, 1) RETURN count(r) AS edited",
            {"case_id": case_id, "fact_id": fact_id, "seq": seq},
        ).single()
    return int(row["edited"])


def test_a_stored_case_passes_then_an_edited_quote_is_caught(live, command, tmp_path, capsys):
    case_id = live.new_case_id()
    case_dir = write_case(tmp_path / "cases", case_id)
    command(*ANSWERS)
    assert cli.main(["ingest", str(case_dir)]) == 0
    capsys.readouterr()

    assert cli.main(["check-citations", str(case_dir)]) == 0
    captured = capsys.readouterr()
    out = captured.out.splitlines()
    assert out[0] == f"check-citations {case_id}"
    assert out[1].startswith("stored: ")
    assert out[1].endswith(" ok (100.0%); 8 observations, no drift; 3 computed refs, 3 ok")
    assert out[2] == "notices: none"
    assert captured.err == ""

    assert edit_quote(live, case_id, "f.p1.001", 0) == 1
    assert cli.main(["check-citations", str(case_dir)]) == 1
    captured = capsys.readouterr()
    failures = [line for line in captured.out.splitlines() if line.startswith("  ")]
    assert failures == ["  f.p1.001 #1 p1 not_at_offsets"]
    assert captured.err == f"error: case {case_id}: citations below 100% (1 failure)\n"
    model = live.store.read(case_id)
    quotes = {span.quote for fact in model.facts for span in fact.citations}
    texts = [t for t in (*STATEMENTS, *quotes) if len(t) > 2 and t in captured.out]
    assert texts == []


def test_case_1_passes_on_every_observation_of_its_grids(live, command, tmp_path, capsys):
    """Case 1 under a fresh id, every document answered with no fact: the stored
    observations equal today's parse, and every span stands in its source."""
    case_id = live.new_case_id()
    case_dir: Path = case_01_as(tmp_path / "cases", case_id)
    command(*[EMPTY] * 200)
    assert cli.main(["ingest", str(case_dir)]) == 0
    capsys.readouterr()

    assert cli.main(["check-citations", str(case_dir)]) == 0
    out = capsys.readouterr().out.splitlines()
    observations = len(observations_of(parse_case(load_case(case_dir))))
    assert observations > 100
    assert out[1].endswith(
        f" ok (100.0%); {observations} observations, no drift; 0 computed refs, 0 ok"
    )


def test_a_stored_quote_of_another_length_does_not_read_back(live, command, tmp_path, capsys):
    """A quote one character longer than its offsets is refused by the case model on the
    read (the mapping rebuilds a ``TextSpan``): the command stops before checking and names
    only the error's class."""
    case_id = live.new_case_id()
    case_dir = write_case(tmp_path / "cases", case_id)
    command(*ANSWERS)
    assert cli.main(["ingest", str(case_dir)]) == 0
    with live.store._session() as session:
        session.run(
            "MATCH (f:Fact {case_id: $case_id, fact_id: 'f.p1.001'})"
            "-[r:CITES {field: 'citations', seq: 0}]->() SET r.quote = r.quote + 'x'",
            {"case_id": case_id},
        ).consume()
    capsys.readouterr()
    assert cli.main(["check-citations", str(case_dir)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "error: the stored case does not read back (GraphMappingError)\n"
