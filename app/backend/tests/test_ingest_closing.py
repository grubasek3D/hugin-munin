"""The closing check of package 1.4 (``hugin/ingest/closing.py``; ingest-v1 §13).

No model is called and no store is reached. The two commands the check runs are replaced by
the real ingest run on the fake model server of ``tests/test_ingest_budget.py`` and the real
``check-citations`` command, both on ``MemoryStore`` and the small synthetic case of
``tests/test_cite_stored.py``; what the check finds is what they leave behind (the run record,
the stored case).
"""

import asyncio
import io
import os
from collections.abc import Sequence
from pathlib import Path

import pytest
from neo4j.exceptions import ServiceUnavailable

from hugin import __main__ as cli
from hugin.case import load_case
from hugin.case.text import sha256_text
from hugin.core.config import REPO_ROOT, Settings
from hugin.core.startup import startup
from hugin.graph import GraphConfigError
from hugin.ingest import closing
from hugin.ingest.closing import COLUMNS, closing_check, record_names, refusal
from hugin.ingest.run import ingest
from tests.test_cite_stored import (
    ANSWERS,
    CASE_ID,
    FILES,
    MANIFEST,
    PROSE,
    STATEMENTS,
    write_case,
)
from tests.test_cli import ALLOWED, fake_case_store
from tests.test_ingest_budget import FakeModel, make_provider
from tests.test_ingest_run import INVALID, MemoryStore

pytestmark = pytest.mark.unit


class Commands:
    """``python -m hugin ingest`` and ``check-citations`` as the check runs them, in process:
    the real run on the fake model and the real command, on one memory store."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.store = MemoryStore()
        self.runs_dir = tmp_path / "ingest"
        self.case_dir = write_case(tmp_path / "cases")
        self.answers: Sequence[object] = ANSWERS
        self.ingest_status: int | None = None  # set: return it without running ingest
        self.ran: list[list[str]] = []
        settings = Settings(
            _env_file=None,
            egress_allow=ALLOWED,
            calllog_dir=tmp_path / "calllog",
            ingest_runs_dir=self.runs_dir,
        )
        monkeypatch.setattr(cli, "startup", lambda: startup(settings))
        fake_case_store(monkeypatch, self.store)

    def __call__(self, arguments: Sequence[str]) -> int:
        self.ran.append(list(arguments))
        match list(arguments):
            case ["-m", "hugin", "ingest", case_dir]:
                if self.ingest_status is not None:
                    return self.ingest_status
                provider = make_provider(FakeModel(*self.answers))
                case = load_case(Path(case_dir))
                result = asyncio.run(ingest(case, provider, self.store, runs_dir=self.runs_dir))
                return result.exit_status
            case ["-m", "hugin", "check-citations", case_dir]:
                return cli.main(["check-citations", case_dir])
            case _:
                raise AssertionError(f"not a command of the check: {arguments}")

    def check(self) -> tuple[int, str]:
        out = io.StringIO()
        status = closing_check(
            str(self.case_dir), CASE_ID, self.runs_dir, self.store.census, self, out
        )
        return status, out.getvalue()


@pytest.fixture
def commands(monkeypatch, egress_hook, tmp_path) -> Commands:
    """``egress_hook``: the commands run the app's startup, which installs the egress guard."""
    return Commands(monkeypatch, tmp_path)


def no_case_text(shown: str) -> None:
    for statement in STATEMENTS:
        assert statement not in shown
    for text in FILES.values():
        for line in text.splitlines():
            if len(line.strip()) > 12:
                assert line.strip() not in shown


# --- The guard ----------------------------------------------------------------------------------


def test_the_guard_passes_an_absent_case_and_names_the_delete_commands_for_a_stored_one():
    assert refusal("case-01", {}) is None
    lines = refusal("case-01", {"Case": 1, "Fact": 40, "Observation": 812})
    assert lines is not None
    assert "case case-01 is in the store already (853 nodes)" in lines[0]
    assert lines[-2:] == [
        "  python -m hugin case-delete case-01",
        "  python -m hugin case-delete case-01 --yes",
    ]


def test_a_case_in_the_store_is_refused_and_nothing_runs(commands, capsys):
    assert commands.check()[0] == 0  # the first check stores the case
    commands.ran.clear()
    status, out = commands.check()
    assert status == 1
    assert commands.ran == []
    assert f"error: case {CASE_ID} is in the store already" in capsys.readouterr().err
    assert f"  python -m hugin case-delete {CASE_ID} --yes" in out
    assert len(record_names(commands.runs_dir, CASE_ID)) == 1


# --- The check ----------------------------------------------------------------------------------


def test_a_stored_case_at_100_percent_passes_and_stays_in_the_store(commands, capsys):
    status, out = commands.check()
    assert status == 0, out
    case_dir = str(commands.case_dir)
    assert commands.ran == [
        ["-m", "hugin", "ingest", case_dir],
        ["-m", "hugin", "check-citations", case_dir],
    ]
    lines = out.splitlines()
    assert f"$ python -m hugin ingest {case_dir}" in lines
    assert f"$ python -m hugin check-citations {case_dir}" in lines
    assert lines.count("(exit 0)") == 2
    table = [line for line in lines if line.startswith("| ")]
    assert table[0] == "| " + " | ".join(COLUMNS) + " |"
    assert [row.split(" | ")[0] for row in table[1:]] == ["| p1", "| g1", "| w1", "| total"]
    assert table[-1].startswith("| total |  | 3 of 3 read | 3 | ")
    assert lines[-6:] == [
        "check     ingest exit 0: yes",
        f"check     {CASE_ID} in the store: yes ({sum(commands.store.census(CASE_ID).values())}"
        " nodes)",
        f"check     run record: {commands.runs_dir / CASE_ID / record(commands)}",
        "check     facts kept: 7 (at least 1): yes",
        "check     citations 100% (check-citations exit 0): yes",
        "closing   PASSED",
    ]
    assert any(line.startswith("merge     done: ") for line in lines)
    assert CASE_ID in commands.store.cases  # not deleted: C5 and the explorer need it
    no_case_text(out + capsys.readouterr().out)


def record(commands: Commands) -> str:
    (name,) = record_names(commands.runs_dir, CASE_ID)
    return name


def test_a_failed_ingest_fails_the_check_and_check_citations_does_not_run(commands, capsys):
    commands.answers = (INVALID, INVALID, INVALID)
    status, out = commands.check()
    assert status == 1
    assert [arguments[2] for arguments in commands.ran] == ["ingest"]
    assert "(exit 1)" in out.splitlines()
    assert "| p1 | text-lines-v1 | failed invalid_output (document) | " in out
    assert "| g1 | - | not_read | 0 | " in out
    assert out.splitlines()[-6:] == [
        "check     ingest exit 0: no",
        f"check     {CASE_ID} in the store: no",
        f"check     run record: {commands.runs_dir / CASE_ID / record(commands)}",
        "check     facts kept: 0 (at least 1): no",
        "check     citations 100% (check-citations exit 0): not run",
        "closing   FAILED",
    ]
    no_case_text(out + capsys.readouterr().out)


def test_a_run_that_kept_no_fact_fails_the_check_though_its_citations_pass(commands, capsys):
    """Review F3 (2026-11-17): the grids' observations alone put the case in the store and
    give check-citations spans at 100%; a run with no fact is still no closing pass."""
    commands.answers = ({"facts": []}, {"facts": []}, {"facts": []}, {"groups": []})
    status, out = commands.check()
    assert status == 1
    lines = out.splitlines()
    assert lines.count("(exit 0)") == 2  # ingest stored the case, check-citations passed
    assert CASE_ID in commands.store.cases
    assert lines[-3:] == [
        "check     facts kept: 0 (at least 1): no",
        "check     citations 100% (check-citations exit 0): yes",
        "closing   FAILED",
    ]
    no_case_text(out + capsys.readouterr().out)


def test_check_citations_fails_a_stored_case_with_nothing_to_check(commands, capsys, tmp_path):
    """Review F3: a prose-only case whose run kept no fact is stored (ingest's gate keeps
    only wrong citations out), but check-citations has no span to check: exit 1."""
    case_id = "case-u4"
    root = tmp_path / "prose" / case_id
    (root / "sources").mkdir(parents=True)
    (root / "sources" / "p1-historia-choroby.txt").write_text(PROSE, encoding="utf-8")
    head = MANIFEST.split("  - source_id: g1")[0]
    manifest = head.format(case_id=case_id, p1=sha256_text(PROSE))
    (root / "manifest.yaml").write_text(manifest, encoding="utf-8")
    commands.answers = ({"facts": []}, {"groups": []})
    assert commands(["-m", "hugin", "ingest", str(root)]) == 0
    assert case_id in commands.store.cases
    capsys.readouterr()
    assert commands(["-m", "hugin", "check-citations", str(root)]) == 1
    shown = capsys.readouterr()
    assert "stored: 0 spans, 0 ok (no spans)" in shown.out
    assert shown.err.strip().splitlines() == [
        f"error: case {case_id}: nothing to check, no span in the stored case; not a pass"
    ]


def test_no_record_fails_the_check(commands):
    commands.ingest_status = 2  # a configuration error: no run, no record
    status, out = commands.check()
    assert status == 1
    assert "check     run record: none written" in out
    assert "| " + " | ".join(COLUMNS) not in out
    assert out.endswith("closing   FAILED\n")


# --- The command ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        (GraphConfigError("NEO4J_URI is not set"), 2, "error: NEO4J_URI is not set"),
        (ServiceUnavailable("refused"), 1, "error: the store: "),
    ],
)
def test_the_command_exits_2_on_configuration_and_1_on_a_store_error(
    monkeypatch, egress_hook, tmp_path, capsys, error, code, message
):
    settings = Settings(_env_file=None, ingest_runs_dir=tmp_path / "ingest")
    monkeypatch.setattr(closing, "startup", lambda: startup(settings))

    def census(case_id: str) -> dict[str, int]:
        raise error

    def must_not_run(arguments: Sequence[str]) -> int:
        raise AssertionError("nothing runs before the store answers")

    monkeypatch.setattr(closing, "store_census", census)
    monkeypatch.setattr(closing, "run_python", must_not_run)
    case_dir = write_case(tmp_path / "cases")
    assert closing.main([str(case_dir)]) == code
    assert message in capsys.readouterr().err


def test_the_command_takes_case_1_by_default_from_app_backend():
    assert closing.DEFAULT_CASE_DIR == "../../testdata/cases/case-01"
    backend = REPO_ROOT / "app" / "backend"
    assert load_case(backend / closing.DEFAULT_CASE_DIR).case_id == "case-01"


def test_the_entry_script_runs_the_check_in_the_jail():
    script = REPO_ROOT / "scripts" / "ingest-closing-check.sh"
    assert os.access(script, os.X_OK)
    text = script.read_text(encoding="utf-8")
    assert '/hugin-jail python -m hugin.ingest.closing "$@"' in text
