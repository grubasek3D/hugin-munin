"""scripts/egress-run.sh (security audit F3, user decision P8, 2026-11-14), on fakes.

The script runs the egress suite in the jail and then counts canary markers in the model
router's journal and the store containers' logs on the host. Here the jail, ``systemctl``,
``journalctl`` and ``docker`` are fakes that record their arguments and print fixture text;
no real log is read and no marker is written anywhere outside ``tmp_path``.
"""

import os
import re
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from hugin.case.text import MARKER_PREFIX
from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

SCRIPT = REPO_ROOT / "scripts" / "egress-run.sh"
CONF = REPO_ROOT / "deploy" / "devbox" / "server-logs.conf"

# A marker as a run makes them, inside a line of synthetic text that must never be printed.
MARKER_LINE = "LOG:  quote 'pacjent HM-CANARY-0f3c9a1e-5b7d-4e2a-9c61-2d8f4b6a7e90 zgłosił'"
CLEAN_LINES = "LOG:  checkpoint starting: time\nLOG:  checkpoint complete\n"

FAKE_JAIL = """#!/bin/bash
date +%s > "$FAKE_DIR/jail.time"
pwd > "$FAKE_DIR/jail.cwd"
printf "%s\\0" "$@" > "$FAKE_DIR/jail.args"
if [[ -n "${FAKE_CALLED:-}" ]]; then  # the suite called the model: the call log grows
  mkdir -p "$FAKE_CALLED" && echo '{}' >> "$FAKE_CALLED/2026-11-17.jsonl"
fi
exit "${FAKE_SUITE_EXIT:-0}"
"""
FAKE_SYSTEMCTL = """#!/bin/bash
printf "%s\\0" "$@" > "$FAKE_DIR/systemctl.args"
echo "${FAKE_LOAD_STATE:-loaded}"
"""
FAKE_JOURNALCTL = """#!/bin/bash
printf "%s\\0" "$@" > "$FAKE_DIR/journalctl.args"
cat "$FAKE_DIR/journal"
exit "${FAKE_JOURNAL_EXIT:-0}"
"""
# docker logs [--since T] NAME: the container's stdout and stderr from two fixture files.
FAKE_DOCKER = """#!/bin/bash
name="${@: -1}"
printf "%s\\0" "$@" >> "$FAKE_DIR/docker.args"
[[ -e "$FAKE_DIR/$name.out" ]] || { echo "Error: No such container: $name" >&2; exit 1; }
cat "$FAKE_DIR/$name.out"
cat "$FAKE_DIR/$name.err" >&2
"""


def conf_values():
    values = {}
    for line in CONF.read_text().splitlines():
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            values[key] = value
    return values


@pytest.fixture
def egress_run(tmp_path):
    """The script in a scratch checkout with a fake jail, and fakes on PATH. Each container of
    the real configuration has a clean log unless a test writes into it."""
    checkout = tmp_path / "checkout"
    (checkout / "scripts").mkdir(parents=True)
    (checkout / "app" / "backend").mkdir(parents=True)
    devbox = checkout / "deploy" / "devbox"
    devbox.mkdir(parents=True)
    shutil.copy2(SCRIPT, checkout / "scripts" / SCRIPT.name)
    shutil.copy2(CONF, devbox / CONF.name)
    fakes = tmp_path / "fakes"
    fakes.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for path, text in (
        (devbox / "hugin-jail", FAKE_JAIL),
        (bin_dir / "systemctl", FAKE_SYSTEMCTL),
        (bin_dir / "journalctl", FAKE_JOURNALCTL),
        (bin_dir / "docker", FAKE_DOCKER),
    ):
        path.write_text(text)
        path.chmod(0o755)
    (fakes / "journal").write_text(CLEAN_LINES)
    for container in conf_values()["CONTAINERS"].split():
        (fakes / f"{container}.out").write_text(CLEAN_LINES)
        (fakes / f"{container}.err").write_text(CLEAN_LINES)

    def run(*args, **extra):
        before = int(time.time())
        result = subprocess.run(  # noqa: S603 (our script, arguments from the tests)
            [str(checkout / "scripts" / SCRIPT.name), *args],
            env={"PATH": f"{bin_dir}:/usr/bin:/bin", "FAKE_DIR": str(fakes), **extra},
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        result.before = before
        return result

    run.checkout = checkout
    run.fakes = fakes
    return run


def recorded(fakes: Path, tool: str) -> list[str]:
    path = fakes / f"{tool}.args"
    return path.read_text().split("\0")[:-1] if path.exists() else []


def counted_lines(output: str) -> dict[str, tuple[int, int]]:
    found = re.findall(r"^(.+): (\d+) marker lines in (\d+) lines$", output, re.MULTILINE)
    return {name: (int(markers), int(lines)) for name, markers, lines in found}


def assert_no_log_text(result):
    for text in (MARKER_LINE, "HM-CANARY-0f3c", "pacjent", "checkpoint"):
        assert text not in result.stdout
        assert text not in result.stderr


def test_the_suite_runs_in_the_jail_and_clean_logs_pass(egress_run):
    result = egress_run("tests/test_canary.py", "-q")
    assert result.returncode == 0, result.stderr
    args = recorded(egress_run.fakes, "jail")
    assert args == [".venv/bin/pytest", "-m", "egress", "tests/test_canary.py", "-q"]
    cwd = (egress_run.fakes / "jail.cwd").read_text().strip()
    assert cwd == str(egress_run.checkout / "app" / "backend")
    unit = conf_values()["ROUTER_UNIT"]
    counts = counted_lines(result.stdout)
    assert counts[f"router journal ({unit})"] == (0, 2)
    for container in conf_values()["CONTAINERS"].split():
        assert counts[f"container log ({container})"] == (0, 4)  # stdout and stderr
    assert "passed" in result.stdout
    assert_no_log_text(result)


def test_without_arguments_the_whole_egress_suite_runs(egress_run):
    assert egress_run().returncode == 0
    assert recorded(egress_run.fakes, "jail") == [".venv/bin/pytest", "-m", "egress"]


def test_both_logs_are_read_from_the_runs_start(egress_run):
    result = egress_run()
    assert result.returncode == 0, result.stderr
    journal = recorded(egress_run.fakes, "journalctl")
    (since,) = [arg.removeprefix("--since=@") for arg in journal if arg.startswith("--since=")]
    start = int(since)
    suite_started = int((egress_run.fakes / "jail.time").read_text())
    assert result.before <= start <= suite_started
    assert f"--unit={conf_values()['ROUTER_UNIT']}" in journal
    assert "--user" in journal
    docker = recorded(egress_run.fakes, "docker")
    utc = datetime.fromtimestamp(start, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for container in conf_values()["CONTAINERS"].split():
        assert ["logs", "--since", utc, container] == docker[:4]
        docker = docker[4:]
    assert docker == []


@pytest.mark.parametrize("where", ["journal", "out", "err"])
def test_a_marker_in_any_log_fails_and_is_counted_not_printed(egress_run, where):
    fakes = egress_run.fakes
    if where == "journal":
        target = fakes / "journal"
        name = f"router journal ({conf_values()['ROUTER_UNIT']})"
    else:
        container = conf_values()["CONTAINERS"].split()[0]
        target = fakes / f"{container}.{where}"
        name = f"container log ({container})"
    target.write_text(CLEAN_LINES + MARKER_LINE + "\n" + MARKER_LINE + "\n")
    result = egress_run()
    assert result.returncode == 1
    assert counted_lines(result.stdout)[name][0] == 2
    assert "a canary marker in a server's log" in result.stdout
    assert_no_log_text(result)


def test_a_failed_suite_fails_and_the_logs_are_still_read(egress_run):
    result = egress_run(FAKE_SUITE_EXIT="3")
    assert result.returncode == 1
    assert "the egress suite (exit 3)" in result.stdout
    assert recorded(egress_run.fakes, "journalctl")
    assert len(counted_lines(result.stdout)) == 1 + len(conf_values()["CONTAINERS"].split())


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"FAKE_JOURNAL_EXIT": "1"}, "cannot read the journal"),
        ({"FAKE_LOAD_STATE": "not-found"}, "cannot read the journal"),
    ],
)
def test_an_unreadable_journal_is_not_a_clean_one(egress_run, extra, message):
    result = egress_run(**extra)
    assert result.returncode == 2
    assert message in result.stderr


def test_a_missing_container_is_not_a_clean_log(egress_run):
    container = conf_values()["CONTAINERS"].split()[-1]
    (egress_run.fakes / f"{container}.out").unlink()
    result = egress_run()
    assert result.returncode == 2
    assert f"cannot read the log of container {container}" in result.stderr


def test_a_failed_suite_wins_over_an_unreadable_log(egress_run):
    result = egress_run(FAKE_SUITE_EXIT="1", FAKE_JOURNAL_EXIT="1")
    assert result.returncode == 1


@pytest.mark.parametrize(
    "conf",
    [
        "ROUTER_UNIT=a.service\n",
        "CONTAINERS=db\n",
        "ROUTER_UNIT=a.service\nCONTAINERS=db\nOTHER=x\n",
        "ROUTER_UNIT=a.service; rm -rf x\nCONTAINERS=db\n",
        "ROUTER_UNIT=a.service\nCONTAINERS=db $(true)\n",
        "ROUTER_UNIT a.service\nCONTAINERS=db\n",
    ],
)
def test_a_wrong_configuration_stops_before_the_suite(egress_run, conf):
    (egress_run.checkout / "deploy" / "devbox" / CONF.name).write_text(conf)
    result = egress_run()
    assert result.returncode == 2
    assert recorded(egress_run.fakes, "jail") == []


def test_the_configuration_names_the_servers_and_the_script_does_not():
    """Host names (the router's unit, the containers) live in deploy/, not in the script."""
    values = conf_values()
    assert set(values) == {"ROUTER_UNIT", "CONTAINERS"}
    script = SCRIPT.read_text()
    for name in [values["ROUTER_UNIT"], *values["CONTAINERS"].split()]:
        assert name not in script


def test_the_script_is_executable():
    assert os.access(SCRIPT, os.X_OK)


# --- more places and edges of the log check (tester, 2026-11-14) -------------------------


def all_log_places():
    """Every log the script reads, as (target file name in the fakes folder, report name)."""
    values = conf_values()
    places = [("journal", f"router journal ({values['ROUTER_UNIT']})")]
    for container in values["CONTAINERS"].split():
        for stream in ("out", "err"):
            places.append((f"{container}.{stream}", f"container log ({container})"))
    return places


@pytest.mark.parametrize(("target", "name"), all_log_places())
def test_a_marker_in_every_configured_log_fails_only_that_log(egress_run, target, name):
    (egress_run.fakes / target).write_text(MARKER_LINE + "\n")
    result = egress_run()
    assert result.returncode == 1
    counts = counted_lines(result.stdout)
    assert counts[name][0] == 1
    assert {other for other, (markers, _) in counts.items() if markers} == {name}
    assert_no_log_text(result)


def test_a_last_line_without_a_newline_is_counted(egress_run):
    (egress_run.fakes / "journal").write_text(CLEAN_LINES + MARKER_LINE)
    result = egress_run()
    assert result.returncode == 1
    assert counted_lines(result.stdout)[f"router journal ({conf_values()['ROUTER_UNIT']})"] == (
        1,
        3,
    )


def test_the_marker_is_the_one_the_app_writes():
    """The script greps what the canary markers start with; a renamed prefix would make the
    host-side check pass on every log."""
    match = re.search(r"^MARKER=(\S+)$", SCRIPT.read_text(), re.MULTILINE)
    assert match
    assert MARKER_PREFIX.startswith(match.group(1))
    assert match.group(1) == MARKER_PREFIX.rstrip("-")


def test_a_log_that_fails_after_a_marker_does_not_pass(egress_run):
    """docker prints the marker line and then exits non-zero: the count is lost, so the run
    must not report a clean log."""
    docker = egress_run.fakes.parent / "bin" / "docker"
    docker.write_text(f'#!/bin/bash\necho "{MARKER_LINE}"\nexit 1\n')
    result = egress_run()
    assert result.returncode != 0
    assert "passed" not in result.stdout
    assert_no_log_text(result)


def test_a_marker_and_a_failed_suite_are_both_reported(egress_run):
    (egress_run.fakes / "journal").write_text(MARKER_LINE + "\n")
    result = egress_run(FAKE_SUITE_EXIT="5")
    assert result.returncode == 1
    assert "the egress suite (exit 5)" in result.stdout
    assert "a canary marker in a server's log" in result.stdout


def test_the_marker_counts_do_not_depend_on_the_suites_output(egress_run):
    """A marker printed by the suite itself (the jail's stdout) is the canary test's business,
    not a server log: only the logs are counted here."""
    jail = egress_run.checkout / "deploy" / "devbox" / "hugin-jail"
    jail.write_text(f'#!/bin/bash\necho "{MARKER_LINE}"\nexit 0\n')
    result = egress_run()
    assert result.returncode == 0
    assert all(markers == 0 for markers, _ in counted_lines(result.stdout).values())


# --- empty logs (security review L2, 2026-11-17) ------------------------------------------


def test_an_empty_router_journal_after_model_calls_is_unread_not_clean(egress_run):
    """Zero lines while the call log grew: a vacuumed or rate-limited journal, or a router that
    logs elsewhere. It must not pass as "0 marker lines"."""
    (egress_run.fakes / "journal").write_text("")
    calls = egress_run.checkout / "var" / "calllog"
    result = egress_run(FAKE_CALLED=str(calls))
    assert result.returncode == 2
    assert "the suite called the model" in result.stderr
    assert "passed" not in result.stdout


def test_an_empty_router_journal_is_a_warning_when_no_model_was_called(egress_run):
    (egress_run.fakes / "journal").write_text("")
    result = egress_run()
    assert result.returncode == 0, result.stderr
    assert f"WARNING: router journal ({conf_values()['ROUTER_UNIT']}) has no line" in result.stdout
    assert "passed" in result.stdout


def test_an_old_call_log_does_not_count_as_a_call_in_this_run(egress_run):
    (egress_run.fakes / "journal").write_text("")
    calls = egress_run.checkout / "var" / "calllog"
    calls.mkdir(parents=True)
    old = calls / "2026-11-16.jsonl"
    old.write_text("{}\n")
    os.utime(old, (1_000_000_000, 1_000_000_000))
    assert egress_run().returncode == 0


def test_an_empty_container_log_is_a_visible_warning_not_a_failure(egress_run):
    """A store may log nothing in a short run (the Neo4j container, 2026-11-17); the log was
    read, so the run stays green and says so."""
    container = conf_values()["CONTAINERS"].split()[0]
    (egress_run.fakes / f"{container}.out").write_text("")
    (egress_run.fakes / f"{container}.err").write_text("")
    result = egress_run()
    assert result.returncode == 0, result.stderr
    assert f"WARNING: container log ({container}) has no line" in result.stdout
    assert counted_lines(result.stdout)[f"container log ({container})"] == (0, 0)
    assert "passed" in result.stdout


def test_logs_with_lines_raise_no_warning(egress_run):
    assert "WARNING" not in egress_run().stdout
