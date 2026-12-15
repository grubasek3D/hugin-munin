"""Package 1.7, step A5: ``python -m hugin candidates CASE_ID --checks-only`` end to end, with
no server and no model (design note ``tech/candidates-v1.md`` §1, §7, §10, §11).

The case is the synthetic ``case-u1`` of ``tests/test_ingest_run.py`` (a prose note and an
observation chart), stored as a case model built here: its sources' stamps, every observation
the grid parser gives, and two synthetic facts. The procedure ``ST-PR-79`` and its typing are
written in the test, so no choice of the real typing (``testdata/procedures/
clause-typing.yaml``) is used, and no answer key is read. The store is the real
``CaseStore`` on the in-memory graph of ``tests/graph_memory.py``; the canary run uses a twin
that holds the case model as it is, so a marker can sit in a fact statement past the schema,
as a leak would arrive. The live counterpart is ``tests/test_candidates_store.py``.
"""

import hashlib
import json
import logging
import os
import stat
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml
from neo4j.exceptions import ServiceUnavailable

from hugin import __main__ as cli
from hugin.case import (
    ByTool,
    CaseModel,
    CitedTimeStamp,
    Fact,
    TextSpan,
    load_case,
    source_stamps,
)
from hugin.case.candidates import CandidateRefusedError, add_candidates, withdraw_proposals
from hugin.case.model import CandidateDeviation
from hugin.case.text import sha256_text
from hugin.core.config import Settings
from hugin.core.startup import startup
from hugin.deviations import command
from hugin.deviations.propose import ChecksInputError, StatementError
from hugin.deviations.record import (
    EXIT_STATUS,
    RECORD_FORMAT,
    CandidatesRunRecord,
    FailureCode,
    read_candidates_record,
)
from hugin.deviations.typing_loader import clause_text_sha256
from hugin.graph import CaseNotFoundError, CaseStore, GraphConfigError
from hugin.graph.store import AppendResult, CandidatesChangedError
from hugin.grid import observations_of, parse_case
from hugin.ingest.record import RecordError
from hugin.retrieval import load_procedures
from hugin.retrieval.index import corpus_sha256
from tests.graph_cases import REVIEWER
from tests.graph_memory import MemoryGraph
from tests.test_ingest_run import CASE_ID, PROSE, write_case

pytestmark = pytest.mark.unit

CET = timezone(timedelta(hours=1))
INGEST_RUN = "20261113T030405Z-0a1b2c"
INGEST = ByTool(component="ingest-v1", run_id=INGEST_RUN, model_id="test-model")
FIRST = "d.ST-PR-79.1.1.f1"  # the interval: called 22:40, seen 23:30, 50 min over 30
SECOND = "d.ST-PR-79.1.2.g1.t1.r1.c1"  # the frequency: temp. at 22:00, next at 0:15
REVIEW_TIME = datetime(2026, 12, 13, 8, 0, tzinfo=CET)

PROCEDURE = """---
code: ST-PR-79
title: Próba polecenia
clause_id_rule: "<code>.<number>: the clause printed 1.1. has the id ST-PR-79.1.1"
---

# ST-PR-79 Próba polecenia

## 1. Postępowanie

1.1. Ocena stanu następuje w ciągu 30 minut od powiadomienia.

1.2. Temperaturę mierzy się co godzinę.

1.3. Lekarz opisuje rozmowę z rodziną.

1.4. Klauzula bez typowania.
"""
EVENTS: dict[str, Any] = {
    "ev.call": {
        "label": "powiadomienie o wyniku próby",
        "facts": {
            "kinds": ["escalation_call"],
            "statuses": ["done", "unknown"],
            "stems": [["powiadom"]],
        },
    },
    "ev.assessment": {
        "label": "ocena stanu przy łóżku",
        "facts": {"kinds": ["consultation"], "statuses": ["done"], "stems": [["zbada"]]},
    },
}
CLAUSES: dict[str, Any] = {
    "ST-PR-79.1.1": {
        "kind": "interval",
        "from": "ev.call",
        "to": "ev.assessment",
        "within_minutes": 30,
        "limit_from": "clause",
    },
    "ST-PR-79.1.2": {
        "kind": "frequency",
        "parameter_id": "par.temp",
        "bands": [{"within_minutes": 60}],
        "limit_from": "clause",
    },
    "ST-PR-79.1.3": {"kind": "needs_reading"},
}


# --- The world of the command ---------------------------------------------------------------------


def typing_bytes(procedures_dir: Path, clauses: dict[str, Any] = CLAUSES) -> bytes:
    hashes = {
        c.id: clause_text_sha256(c) for p in load_procedures(procedures_dir) for c in p.clauses
    }
    data = {
        "typing_format": 1,
        "events": EVENTS,
        "clauses": {cid: {"text_sha256": hashes[cid], **entry} for cid, entry in clauses.items()},
    }
    return yaml.safe_dump(data, allow_unicode=True, sort_keys=False).encode("utf-8")


def p1_span(quote: str) -> TextSpan:
    start = PROSE.index(quote)
    return TextSpan(source_id="p1", char_start=start, char_end=start + len(quote), quote=quote)


def at(hour: int, minute: int) -> CitedTimeStamp:
    start = datetime(2026, 2, 11, hour, minute, tzinfo=CET)
    return CitedTimeStamp(
        as_written="22:20",  # the span's quote; the time is the test's
        start=start,
        end=start + timedelta(seconds=59),
        precision="minute",
        basis="stated_in_text",
        span=p1_span("22:20"),
    )


def facts(call: str = "Powiadomiono o wyniku próby.") -> tuple[Fact, ...]:
    return (
        Fact(
            fact_id="f1",
            kind="escalation_call",
            statement=call,
            status="done",
            effective=at(22, 40),
            citations=(p1_span("Wpis lekarski 11.02.2026 22:20"),),
            produced_by=INGEST,
        ),
        Fact(
            fact_id="f2",
            kind="consultation",
            statement="Zbadano pacjenta przy łóżku.",
            status="done",
            effective=at(23, 30),
            citations=(p1_span("tętno 112/min"),),
            produced_by=INGEST,
        ),
    )


class ModelStore:
    """The store's twin for the canary run: the case model as it is, appended through the
    same gate functions the store's transaction uses."""

    def __init__(self, model: CaseModel) -> None:
        self.model = model

    def read(self, case_id: str) -> CaseModel:
        if case_id != self.model.case_id:
            raise CaseNotFoundError(f"no case {case_id} in the store")
        return self.model

    def append_candidates(
        self,
        case_id: str,
        candidates: Sequence[CandidateDeviation],
        *,
        component: str,
        clauses: frozenset[str],
        seen: Sequence[str],
        replacing: Sequence[str] = (),
    ) -> AppendResult:
        assert component == "candidates-v1"
        if {d.deviation_id for d in self.model.deviations} != set(seen):
            raise CandidatesChangedError("changed")
        base = withdraw_proposals(self.model, replacing, component=component)
        self.model = add_candidates(base, candidates, clauses=clauses)
        added = tuple(c.deviation_id for c in candidates)
        return AppendResult(added=added, removed=tuple(replacing), moved=0)


class Env:
    """Settings in the test's directory, the case and the procedures written there, a store
    whose openings are counted."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tmp = tmp_path
        self.case_dir = write_case(tmp_path / "cases")
        self.procedures_dir = tmp_path / "procedures"
        self.procedures_dir.mkdir()
        (self.procedures_dir / "ST-PR-79-proba.md").write_text(PROCEDURE, encoding="utf-8")
        self.write_typing(typing_bytes(self.procedures_dir))
        self.settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            cases_dir=tmp_path / "cases",
            procedures_dir=self.procedures_dir,
            candidates_runs_dir=tmp_path / "candidates",
        )
        self.graph = MemoryGraph()
        self.store: Any = CaseStore(self.graph)  # type: ignore[arg-type]
        self.opened = 0
        self.written: list[Path] = []
        monkeypatch.setattr(cli, "startup", lambda: startup(self.settings))
        env = self

        @contextmanager
        def opened() -> Iterator[Any]:
            env.opened += 1
            yield env.store

        monkeypatch.setattr(cli, "open_case_store", opened)

    def write_typing(self, raw: bytes) -> None:
        (self.procedures_dir / "clause-typing.yaml").write_bytes(raw)

    def model(self, *, call: str = "Powiadomiono o wyniku próby.") -> CaseModel:
        case = load_case(self.case_dir)
        return CaseModel(
            schema_version=1,
            case_id=CASE_ID,
            sources=source_stamps(case),
            facts=facts(call),
            observations=observations_of(parse_case(case)),
        )

    def store_case(self, model: CaseModel | None = None) -> CaseModel:
        model = model if model is not None else self.model()
        self.graph = MemoryGraph()
        self.store = CaseStore(self.graph)  # type: ignore[arg-type]
        self.store.write(model)
        return model

    def stored(self) -> CaseModel:
        return self.store.read(CASE_ID)

    def run(self, *argv: str, case_id: str = CASE_ID) -> int:
        before = set(self.records(case_id))
        try:
            status = cli.main(["candidates", case_id, *argv])
        finally:
            # Two runs in one second sort by their random part: keep the order they ran in.
            made = sorted(set(self.records(case_id)) - before)
            self.written += made
        # Every run writes one record, on success and on every failure, with the exit status
        # the command returned, owner only; a failure names its code's status.
        (path,) = made
        record = read_candidates_record(path)
        assert record.exit_status == status
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        if record.failures:
            assert status == EXIT_STATUS[record.failures[0].code]
            assert record.stored is False
        return status

    def records(self, case_id: str = CASE_ID) -> list[Path]:
        directory = self.settings.candidates_runs_dir / case_id
        return sorted(directory.iterdir()) if directory.exists() else []

    def last(self, case_id: str = CASE_ID) -> CandidatesRunRecord:
        mine = [path for path in self.written if path.parent.name == case_id]
        return read_candidates_record(mine[-1])


@pytest.fixture
def env(monkeypatch, egress_hook, tmp_path) -> Env:
    for name in list(os.environ):
        if name.startswith("HUGIN_"):
            monkeypatch.delenv(name)
    return Env(tmp_path, monkeypatch)


def lines(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "hugin.deviations.command" and r.levelno == level
    ]


def reviewed(candidate: CandidateDeviation, state: str, **changes: Any) -> CandidateDeviation:
    """The candidate after a person's act (tests may build one; the tool may not)."""
    fields = candidate.model_dump() | changes
    fields |= {
        "review_state": state,
        "reviewed_by": REVIEWER.model_dump(),
        "reviewed_at": REVIEW_TIME,
    }
    return CandidateDeviation.model_validate(fields)


# --- A run ----------------------------------------------------------------------------------------


def test_a_first_run_stores_its_candidates_and_writes_its_record(env, capsys, caplog):
    env.store_case()
    caplog.set_level(logging.DEBUG)
    assert env.run("--checks-only") == 0
    out = capsys.readouterr().out
    record = env.last()
    assert record.format == RECORD_FORMAT == "candidates-run-v1"
    assert (record.exit_status, record.stored, record.failures) == (0, True, ())
    assert record.mode == "checks_only"
    assert record.options.model_dump() == {
        "checks_only": True,
        "dry_run": False,
        "replace": False,
        "split": None,
        "unattended": False,
    }
    assert record.ingest_run_ids == (INGEST_RUN,)
    procedures = load_procedures(env.procedures_dir)
    typing_raw = (env.procedures_dir / "clause-typing.yaml").read_bytes()
    assert record.versions.model_dump() == {
        "candidates": "candidates-v1",
        "typing_sha256": hashlib.sha256(typing_raw).hexdigest(),
        "procedures_sha256": corpus_sha256(procedures),
        "grid_parser": "grid-parser-v1",
        "graph_store": "graph-store-v1",
    }
    assert record.earlier is not None
    assert record.earlier.held == 0
    assert [(c.deviation_id, c.kind, c.stored, c.dropped) for c in record.candidates] == [
        (FIRST, "interval", True, None),
        (SECOND, "frequency", True, None),
    ]
    first = record.candidates[0]
    assert (first.clause_id, first.minutes, first.fact_ids) == (
        "ST-PR-79.1.1",
        ((50, 50),),
        ("f1", "f2"),
    )
    assert record.candidates[1].observation_ids[0] == "g1.t1.r1.c1"
    assert record.counts == {
        "clauses": 4,
        "checked": 2,
        "untyped": 1,
        "not_read": 1,
        "not_checkable": 0,
        "label_refused": 0,
        "untyped_no_entry": 1,
        "proposed": 2,
        "written": 2,
        "dropped": 0,
        "rejected_pair": 0,
        "held_pair": 0,
        "held_id": 0,
        "replaced": 0,
    }
    assert record.checks is not None
    assert [c["state"] for c in record.checks["clauses"]] == [
        "checked",
        "checked",
        "not_read",
        "untyped",
    ]
    # The store holds them, as proposals of this run.
    stored = env.stored()
    assert [d.deviation_id for d in stored.deviations] == [FIRST, SECOND]
    for candidate in stored.deviations:
        assert candidate.produced_by == ByTool(component="candidates-v1", run_id=record.run_id)
        assert candidate.review_state == "proposal"
    # The record: 0600 in 0700 directories.
    path = env.records()[0]
    assert path.name == f"{record.run_id}.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.parent.parent.stat().st_mode) == 0o700
    # The terminal and the log: ids and counts.
    assert f"candidate {FIRST} (interval) stored" in out
    assert "notice: 1 clauses untyped (no_entry 1); see the record" in out
    assert "candidates are proposals: a person accepts or rejects each one" in out
    assert lines(caplog, logging.ERROR) == []
    (closing,) = lines(caplog, logging.INFO)
    assert closing.startswith(f"candidates run={record.run_id} case={CASE_ID} exit=0 stored=true ")
    assert "proposed=2 written=2 dropped=0" in closing


def test_a_dry_run_writes_nothing_to_the_store_and_still_writes_its_record(env, capsys):
    env.store_case()
    before = env.graph.snapshot()
    assert env.run("--checks-only", "--dry-run") == 0
    assert env.graph.snapshot() == before
    record = env.last()
    assert (record.stored, record.options.dry_run, record.exit_status) == (False, True, 0)
    assert [c.stored for c in record.candidates] == [False, False]
    assert record.counts["proposed"] == 2
    assert record.counts["written"] == 0
    assert "dry run: nothing was written to the store" in capsys.readouterr().out


def test_unattended_is_recorded_and_changes_nothing(env):
    env.store_case()
    assert env.run("--checks-only", "--unattended") == 0
    record = env.last()
    assert record.options.unattended is True
    assert record.stored is True


def test_nothing_to_add_and_nothing_to_replace_writes_nothing(env, capsys):
    env.store_case(env.model().model_copy(update={"facts": ()}))
    env.write_typing(typing_bytes(env.procedures_dir, {"ST-PR-79.1.1": CLAUSES["ST-PR-79.1.1"]}))
    before = env.graph.snapshot()
    assert env.run("--checks-only") == 0
    assert env.graph.snapshot() == before
    assert env.last().stored is False
    assert "nothing was written to the store" in capsys.readouterr().out


# --- The rerun rule -------------------------------------------------------------------------------


def test_a_rerun_without_replace_is_refused_and_says_how_to_rerun(env, capsys, caplog):
    env.store_case()
    assert env.run("--checks-only") == 0
    after_first = env.graph.snapshot()
    capsys.readouterr()
    caplog.set_level(logging.DEBUG)
    assert env.run("--checks-only") == 1
    err = capsys.readouterr().err
    assert env.graph.snapshot() == after_first
    record = env.last()
    (failure,) = record.failures
    assert (failure.code, failure.stage, failure.item) == ("proposals_exist", "rerun", FIRST)
    assert (record.exit_status, record.stored) == (1, False)
    assert record.earlier is not None
    assert record.earlier.replaceable == (FIRST, SECOND)
    assert "error: proposals_exist: case case-u1 holds 2 candidates of an earlier run" in err
    assert f"rerun: python -m hugin candidates {CASE_ID} --checks-only --replace" in err
    (error,) = lines(caplog, logging.ERROR)
    assert error == (
        f"candidates failed run={record.run_id} case={CASE_ID} code=proposals_exist"
        f" stage=rerun item={FIRST}"
    )
    (closing,) = lines(caplog, logging.WARNING)
    assert closing.startswith(f"candidates run={record.run_id} case={CASE_ID} exit=1 stored=false")


def test_a_rerun_with_replace_replaces_the_unreviewed_candidates(env):
    env.store_case()
    assert env.run("--checks-only") == 0
    first_run = env.last().run_id
    assert env.run("--checks-only", "--replace") == 0
    record = env.last()
    assert record.run_id != first_run
    assert record.replaced == (FIRST, SECOND)
    assert record.counts["replaced"] == 2
    stored = env.stored()
    assert [d.deviation_id for d in stored.deviations] == [FIRST, SECOND]
    assert {d.produced_by.run_id for d in stored.deviations} == {record.run_id}  # type: ignore[union-attr]


def test_a_rerun_keeps_a_rejected_candidate_and_drops_its_pair(env, capsys):
    env.store_case()
    assert env.run("--checks-only") == 0
    first, second = env.stored().deviations
    env.store_case(
        env.stored().model_copy(update={"deviations": (reviewed(first, "rejected"), second)})
    )
    capsys.readouterr()
    assert env.run("--checks-only", "--replace") == 0
    record = env.last()
    assert record.earlier is not None
    assert (record.earlier.reviewed, record.earlier.replaceable) == ((FIRST,), (SECOND,))
    assert record.replaced == (SECOND,)
    assert [(c.deviation_id, c.stored, c.dropped) for c in record.candidates] == [
        (FIRST, False, "rejected_pair"),
        (SECOND, True, None),
    ]
    assert (record.counts["dropped"], record.counts["rejected_pair"]) == (1, 1)
    stored = env.stored()
    assert stored.deviations[0].review_state == "rejected"  # never replaced
    assert stored.deviations[0].produced_by == first.produced_by
    assert stored.deviations[1].produced_by.run_id == record.run_id  # type: ignore[union-attr]
    assert f"candidate {FIRST} (interval) rejected_pair" in capsys.readouterr().out


def test_an_accepted_pair_is_held_and_its_id_on_other_evidence_too(env):
    env.store_case()
    assert env.run("--checks-only") == 0
    first, second = env.stored().deviations
    other = reviewed(second, "accepted", observation_ids=("g1.t1.r2.c1",))  # another pair
    env.store_case(
        env.stored().model_copy(update={"deviations": (reviewed(first, "accepted"), other)})
    )
    before = env.graph.snapshot()
    assert env.run("--checks-only", "--replace") == 0
    record = env.last()
    assert [(c.deviation_id, c.dropped) for c in record.candidates] == [
        (FIRST, "held_pair"),
        (SECOND, "held_id"),
    ]
    assert record.stored is False  # nothing to add, nothing to replace
    assert env.graph.snapshot() == before


def test_a_review_act_that_lands_after_the_read_is_reviewed_candidates(env, capsys):
    env.store_case()
    assert env.run("--checks-only") == 0
    first, second = env.stored().deviations
    reviewed_meanwhile = env.stored().model_copy(
        update={"deviations": (reviewed(first, "rejected"), second)}
    )
    store = env.store

    class ReviewedMeanwhile:
        def read(self, case_id: str) -> CaseModel:
            model = store.read(case_id)
            env.store_case(reviewed_meanwhile)  # a person's act between the read and the write
            return model

        def append_candidates(self, *args: Any, **kwargs: Any) -> AppendResult:
            return env.store.append_candidates(*args, **kwargs)

    env.store = ReviewedMeanwhile()
    capsys.readouterr()
    assert env.run("--checks-only", "--replace") == 1
    after = env.store
    record = env.last()
    (failure,) = record.failures
    assert (failure.code, failure.stage, failure.item, failure.error) == (
        "reviewed_candidates",
        "write",
        FIRST,
        "ReviewedCandidatesError",
    )
    assert record.stored is False
    assert after.read(CASE_ID).deviations[0].review_state == "rejected"
    assert "error: reviewed_candidates:" in capsys.readouterr().err


def test_candidates_that_changed_since_the_read_are_case_changed(env):
    env.store_case()
    store = env.store
    other_run = CandidateDeviation(
        deviation_id="d.other",
        clause_id="ST-PR-79.1.3",
        statement="Kandydat innego przebiegu.",
        fact_ids=("f1",),
        produced_by=ByTool(component="candidates-v1", run_id="r-other"),
    )

    class AnotherRunMeanwhile:
        def read(self, case_id: str) -> CaseModel:
            found = store.read(case_id)
            env.store_case(env.model().model_copy(update={"deviations": (other_run,)}))
            return found

        def append_candidates(self, *args: Any, **kwargs: Any) -> AppendResult:
            return env.store.append_candidates(*args, **kwargs)

    env.store = AnotherRunMeanwhile()
    assert env.run("--checks-only") == 1
    (failure,) = env.last().failures
    assert (failure.code, failure.stage, failure.error) == (
        "case_changed",
        "write",
        "CandidatesChangedError",
    )
    assert [d.deviation_id for d in env.stored().deviations] == ["d.other"]


# --- Refusals before the store opens --------------------------------------------------------------


@pytest.mark.parametrize("case_id", ["case-02", "case-03", "case-06"])
def test_a_holdout_case_is_refused_before_the_store_opens(env, capsys, case_id):
    assert env.run("--checks-only", case_id=case_id) == 2
    assert env.opened == 0
    assert "holdout_refused" in capsys.readouterr().err
    record = env.last(case_id)
    (failure,) = record.failures
    assert (failure.code, failure.stage, record.exit_status) == ("holdout_refused", "arguments", 2)
    assert record.versions.typing_sha256 is None  # nothing was read


def test_the_holdout_message_is_the_score_sheets(env, capsys):
    assert env.run("--checks-only", case_id="case-02") == 2
    err = capsys.readouterr().err
    assert "error: holdout_refused: case-02 is in the holdout (D152)" in err
    assert env.run("--checks-only", "--split", "holdout") == 2
    assert "error: holdout_refused: case-u1 is not in the holdout" in capsys.readouterr().err
    assert env.opened == 0


def test_a_holdout_case_with_the_flag_goes_on_to_the_case(env):
    # No case-02 in the test's directory: the run gets past the holdout and stops at the case.
    assert env.run("--checks-only", "--split", "holdout", case_id="case-02") == 1
    (failure,) = env.last("case-02").failures
    assert failure.code == "case_not_loaded"
    assert env.last("case-02").options.split == "holdout"


def test_the_full_mode_is_refused_as_stage_2_not_built(env, capsys):
    env.store_case()
    before = env.graph.snapshot()
    assert env.run() == 2
    assert env.opened == 0
    assert env.graph.snapshot() == before
    record = env.last()
    assert record.mode == "full"
    (failure,) = record.failures
    assert failure.code == "stage_2_not_built"
    assert "stage 2 (the model's steps) is not built: run with --checks-only" in (
        capsys.readouterr().err
    )


# --- Every other refusal, with its exit status and its record -------------------------------------


def test_a_case_never_stored_is_case_not_stored(env):
    assert env.run("--checks-only") == 1
    (failure,) = env.last().failures
    assert (failure.code, failure.stage) == ("case_not_stored", "store")


def test_a_source_changed_since_ingest_is_sources_changed(env, capsys):
    env.store_case()
    changed = PROSE.replace("112/min", "118/min")
    (env.case_dir / "sources" / "p1-historia-choroby.txt").write_text(changed, encoding="utf-8")
    manifest = (env.case_dir / "manifest.yaml").read_text(encoding="utf-8")
    manifest = manifest.replace(sha256_text(PROSE), sha256_text(changed))
    (env.case_dir / "manifest.yaml").write_text(manifest, encoding="utf-8")
    before = env.graph.snapshot()
    assert env.run("--checks-only") == 1
    assert env.graph.snapshot() == before
    (failure,) = env.last().failures
    assert (failure.code, failure.stage, failure.item) == ("sources_changed", "sources", "p1")
    assert "read from other texts than the sources have now (p1)" in capsys.readouterr().err


def test_a_stored_observation_that_differs_from_todays_parse_is_grid_drift(env):
    model = env.model()
    first, *rest = model.observations
    drifted = first.model_copy(update={"value": "37,5"})
    env.store_case(model.model_copy(update={"observations": (drifted, *rest)}))
    assert env.run("--checks-only") == 1
    (failure,) = env.last().failures
    assert (failure.code, failure.stage, failure.item) == ("grid_drift", "grid", "g1.t1.r1.c1")


def test_a_missing_or_broken_typing_is_typing_invalid(env):
    env.store_case()
    (env.procedures_dir / "clause-typing.yaml").unlink()
    assert env.run("--checks-only") == 1
    (failure,) = env.last().failures
    assert (failure.code, failure.stage, failure.reasons) == (
        "typing_invalid",
        "typing",
        ("not_readable",),
    )
    broken = dict(CLAUSES)
    broken["ST-PR-79.1.1"] = {**CLAUSES["ST-PR-79.1.1"], "to": "ev.nowhere"}
    env.write_typing(typing_bytes(env.procedures_dir, broken))
    assert env.run("--checks-only") == 1
    (failure,) = env.last().failures
    assert (failure.code, failure.item, failure.reasons) == (
        "typing_invalid",
        "ST-PR-79.1.1",
        ("unknown_event",),
    )
    assert env.opened == 0  # the typing is read before the store opens


def test_a_case_that_does_not_load_is_case_not_loaded(env):
    (env.case_dir / "manifest.yaml").unlink()
    assert env.run("--checks-only") == 1
    (failure,) = env.last().failures
    assert (failure.code, failure.stage) == ("case_not_loaded", "case")


def test_an_unconfigured_store_is_store_unconfigured_exit_2(env, monkeypatch, capsys):
    def unconfigured() -> None:
        raise GraphConfigError("NEO4J_PASSWORD is not set")

    monkeypatch.setattr(cli, "open_case_store", unconfigured)
    assert env.run("--checks-only") == 2
    (failure,) = env.last().failures
    assert (failure.code, failure.error) == ("store_unconfigured", "GraphConfigError")
    assert "NEO4J_PASSWORD is not set" in capsys.readouterr().err


def test_a_store_that_fails_is_store_failed_with_the_class_only(env):
    class Down:
        def read(self, case_id: str) -> CaseModel:
            raise ServiceUnavailable("connection refused at 127.0.0.1:54630")

    env.store = Down()
    assert env.run("--checks-only") == 1
    (failure,) = env.last().failures
    assert (failure.code, failure.stage, failure.error) == (
        "store_failed",
        "store",
        "ServiceUnavailable",
    )


@pytest.mark.parametrize(
    ("raised", "item", "reasons", "error"),
    [
        (
            lambda: CandidateRefusedError("d.x", "repeated_id"),
            "d.x",
            ("repeated_id",),
            "CandidateRefusedError",
        ),
        (lambda: StatementError("d.y", ["judgement"]), "d.y", ("judgement",), "StatementError"),
        (lambda: ChecksInputError("unknown_match", "ev.call"), "ev.call", (), "ChecksInputError"),
    ],
)
def test_a_gate_refusal_or_a_statement_error_is_an_internal_error(
    env, monkeypatch, raised, item, reasons, error
):
    env.store_case()
    before = env.graph.snapshot()

    def broken(*args: Any, **kwargs: Any) -> None:
        raise raised()

    monkeypatch.setattr(command, "propose_candidates", broken)
    assert env.run("--checks-only") == 1
    assert env.graph.snapshot() == before
    (failure,) = env.last().failures
    assert (failure.code, failure.stage, failure.item, failure.reasons, failure.error) == (
        "internal_error",
        "checks",
        item,
        reasons,
        error,
    )


def test_an_unexpected_exception_is_recorded_and_raised(env, monkeypatch, caplog):
    env.store_case()
    caplog.set_level(logging.DEBUG)

    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("a bug")

    monkeypatch.setattr(command, "sift", broken)
    with pytest.raises(RuntimeError, match="a bug"):
        cli.main(["candidates", CASE_ID, "--checks-only"])
    record = read_candidates_record(env.records()[-1])
    (failure,) = record.failures
    assert (failure.code, failure.stage, failure.error) == (
        "internal_error",
        "checks",
        "RuntimeError",
    )
    assert (record.exit_status, record.stored) == (1, False)
    assert len(lines(caplog, logging.ERROR)) == 1


def test_an_interrupt_is_recorded_and_raised(env, monkeypatch, caplog):
    env.store_case()
    before = env.graph.snapshot()
    caplog.set_level(logging.DEBUG)

    def stopped(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(command, "propose_candidates", stopped)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["candidates", CASE_ID, "--checks-only"])
    assert env.graph.snapshot() == before
    record = read_candidates_record(env.records()[-1])
    (failure,) = record.failures
    assert (failure.code, failure.stage, failure.error) == (
        "interrupted",
        "checks",
        "KeyboardInterrupt",
    )
    assert (record.exit_status, record.stored) == (1, False)
    assert lines(caplog, logging.ERROR) == [
        f"candidates failed run={record.run_id} case={CASE_ID} code=interrupted stage=checks"
        " item=- error=KeyboardInterrupt"
    ]


def test_a_record_that_cannot_be_written_stops_before_anything_else(env, capsys):
    env.settings.candidates_runs_dir.write_text("not a directory", encoding="utf-8")
    assert cli.main(["candidates", CASE_ID, "--checks-only"]) == 2
    assert env.opened == 0
    assert "error: run record directory" in capsys.readouterr().err


def test_every_failure_code_has_an_exit_status():
    assert set(EXIT_STATUS) == set(FailureCode.__value__.__args__)
    assert {code for code, status in EXIT_STATUS.items() if status == 2} == {
        "holdout_refused",
        "stage_2_not_built",
        "store_unconfigured",
    }
    assert {code for code, status in EXIT_STATUS.items() if status == 3} == {
        "stored_without_record"
    }


def no_record(monkeypatch: pytest.MonkeyPatch) -> None:
    def fails(path: Path, record: CandidatesRunRecord) -> None:
        raise RecordError(f"run record {path}: No space left on device")

    monkeypatch.setattr(command, "write_candidates_record", fails)


def test_a_record_lost_after_the_write_says_plainly_the_candidates_are_stored(
    env, monkeypatch, capsys, caplog
):
    # Review of 03-a4-a5, defect 2: before the fix this ended 1 with "no run record" only,
    # and the next run's proposals_exist was unexplained.
    env.store_case()
    caplog.set_level(logging.DEBUG)
    with monkeypatch.context() as patched:
        no_record(patched)
        assert cli.main(["candidates", CASE_ID, "--checks-only"]) == 3
    captured = capsys.readouterr()
    assert env.records() == []
    stored = env.stored()
    assert [d.deviation_id for d in stored.deviations] == [FIRST, SECOND]
    run_id = stored.deviations[0].produced_by.run_id  # type: ignore[union-attr]
    assert (
        f"error: stored_without_record: the candidates ARE stored: 2 written to case"
        f" {CASE_ID} by run {run_id} (stored=true, 0 replaced); only the run record is"
        " missing: run record "
    ) in captured.err
    assert "the next run on this case needs --replace, or it stops with proposals_exist" in (
        captured.err
    )
    assert f"rerun: python -m hugin candidates {CASE_ID} --checks-only --replace" in captured.err
    assert f"run       {run_id}, exit 3" in captured.out
    assert "(NOT written)" in captured.out
    assert f"candidate {FIRST} (interval) stored" in captured.out
    assert lines(caplog, logging.ERROR) == [
        f"candidates failed run={run_id} case={CASE_ID} code=stored_without_record"
        " stage=record item=-"
    ]
    (closing,) = lines(caplog, logging.WARNING)[-1:]
    assert closing.startswith(
        f"candidates run={run_id} case={CASE_ID} exit=3 stored=true record=missing "
    )
    assert " written=2 " in closing
    # The next run is refused as the message said, and says how to go on.
    assert env.run("--checks-only") == 1
    (failure,) = env.last().failures
    assert failure.code == "proposals_exist"
    assert "--replace" in capsys.readouterr().err


def test_a_record_lost_without_a_write_says_nothing_was_stored(env, monkeypatch, capsys, caplog):
    env.store_case()
    before = env.graph.snapshot()
    caplog.set_level(logging.DEBUG)
    no_record(monkeypatch)
    assert cli.main(["candidates", CASE_ID, "--checks-only", "--dry-run"]) == 1
    assert env.graph.snapshot() == before
    err = capsys.readouterr().err
    assert "no run record: run record " in err
    assert "nothing was written to the store" in err
    warnings = lines(caplog, logging.WARNING)
    assert warnings[0].endswith(": no run record")
    assert " exit=1 stored=false record=missing " in warnings[-1]


# --- No case text anywhere ------------------------------------------------------------------------


def all_text(env: Env, captured: Any, caplog: pytest.LogCaptureFixture) -> str:
    texts = [captured.out, captured.err]
    texts += [path.read_text(encoding="utf-8") for path in env.records()]
    texts += [r.getMessage() for r in caplog.records]
    return "\n".join(texts)


def test_a_canary_marker_reaches_no_record_log_or_terminal(env, capsys, caplog):
    marker = f"HM-CANARY-{uuid.uuid4()}"
    word = "ZZFAKTZZ"
    model = env.model()
    planted_fact = model.facts[0].model_copy(
        update={"statement": f"Powiadomiono {marker} o wyniku próby {word}."}
    )
    planted = model.model_copy(update={"facts": (planted_fact, *model.facts[1:])})
    store = ModelStore(planted)
    env.store = store
    caplog.set_level(logging.DEBUG)
    assert env.run("--checks-only") == 0  # stored
    assert env.run("--checks-only") == 1  # proposals_exist
    assert env.run("--checks-only", "--dry-run", "--replace") == 0
    drifted = planted.model_copy(
        update={
            "observations": (
                planted.observations[0].model_copy(update={"value": f"37,5 {marker}"}),
                *planted.observations[1:],
            )
        }
    )
    env.store = ModelStore(drifted)
    assert env.run("--checks-only") == 1  # grid_drift
    assert [read_candidates_record(p).exit_status for p in env.written] == [0, 1, 0, 1]
    # The marker's fact was matched and is evidence: the run saw it.
    assert "f1" in store.model.deviations[0].fact_ids
    text = all_text(env, capsys.readouterr(), caplog)
    assert marker not in text
    assert word not in text
    for candidate in store.model.deviations:
        assert marker not in candidate.statement


def test_the_record_holds_no_statement_quote_or_label(env, capsys, caplog):
    env.store_case()
    caplog.set_level(logging.DEBUG)
    assert env.run("--checks-only") == 0
    stored = env.stored()
    text = all_text(env, capsys.readouterr(), caplog)
    words = [
        *(d.statement for d in stored.deviations),
        *(f.statement for f in stored.facts),
        *(span.quote for f in stored.facts for span in f.citations),
        *(event["label"] for event in EVENTS.values()),
        "Temperaturę",
        "lekarz dyżurny poinformowany",
    ]
    for item in words:
        assert item not in text
    record = json.loads(env.records()[0].read_text(encoding="utf-8"))
    assert set(record) == {
        "format",
        "run_id",
        "case_id",
        "started",
        "ended",
        "mode",
        "options",
        "exit_status",
        "stored",
        "failures",
        "ingest_run_ids",
        "versions",
        "earlier",
        "replaced",
        "checks",
        "candidates",
        "counts",
    }


def test_a_record_refuses_a_checks_report_that_holds_a_sentence(env):
    with pytest.raises(ValueError, match="no id or code"):
        CandidatesRunRecord.model_validate(
            {
                "run_id": "20261213T010203Z-abcdef",
                "case_id": CASE_ID,
                "started": "2026-12-13T01:02:03Z",
                "ended": "2026-12-13T01:02:04Z",
                "mode": "checks_only",
                "options": {
                    "checks_only": True,
                    "dry_run": False,
                    "replace": False,
                    "split": None,
                    "unattended": False,
                },
                "exit_status": 0,
                "stored": False,
                "versions": {
                    "candidates": "candidates-v1",
                    "grid_parser": "grid-parser-v1",
                    "graph_store": "graph-store-v1",
                },
                "checks": {"clauses": [{"clause_id": "Powiadomiono o wyniku próby."}]},
            }
        )
