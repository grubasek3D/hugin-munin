"""Step PW1: ``scripts/e2e.sh``, the explorer's end-to-end tests in the network jail, and its
jail side ``scripts/lib/e2e-in-jail.sh``: what they refuse before anything starts.

The run itself (the page in Playwright's Chromium against the API, in one jail unit) is the
script's own job and needs the database stack: ``scripts/e2e.sh RUN_ID`` from the repository
root (``.ai/rules/testing.md``).
"""

import os
import re
import subprocess

import pytest

from hugin.core.config import REPO_ROOT
from tests.api_runs import explorer_run_id

pytestmark = pytest.mark.unit

E2E = REPO_ROOT / "scripts" / "e2e.sh"
IN_JAIL = REPO_ROOT / "scripts" / "lib" / "e2e-in-jail.sh"
RUNS = REPO_ROOT / "var" / "e2e"
RUN_ID = explorer_run_id()


@pytest.fixture
def recorded(tmp_path):
    """systemd-run, systemctl and node on PATH that only record that they ran."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    for name in ("systemd-run", "systemctl", "node"):
        fake = bin_dir / name
        fake.write_text(f'#!/bin/bash\necho "{name} $*" >> {calls}\n')
        fake.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if key != "JAIL_CHECKOUT"}
    env["PATH"] = f"{bin_dir}:/usr/bin:/bin"
    return env, calls


def _runs():
    return sorted(path.name for path in RUNS.iterdir()) if RUNS.is_dir() else []


@pytest.mark.parametrize("args", [(), ("latest",), ("../x",), (f"{RUN_ID}x",), ("-g", "x")])
def test_e2e_refuses_anything_but_a_run_id_first(recorded, args):
    env, calls = recorded
    before = _runs()
    result = subprocess.run(  # noqa: S603 (our script, arguments from the tests)
        [str(E2E), *args], capture_output=True, text=True, env=env, check=False
    )
    assert result.returncode == 64
    assert not calls.exists()
    assert _runs() == before


def test_the_jail_side_refuses_to_run_outside_the_jail(recorded, tmp_path):
    env, calls = recorded
    result = subprocess.run(  # noqa: S603 (fixed argv)
        ["/bin/bash", str(IN_JAIL), RUN_ID, str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 1
    assert "not in the jail" in result.stderr
    assert not calls.exists()


def test_the_jail_side_binds_the_api_to_the_jails_loopback():
    script = IN_JAIL.read_text()
    assert "HUGIN_BIND_HOST=127.0.0.1" in script
    assert 'BASE_URL="http://127.0.0.1:$PORT"' in script


E2E_DIR = REPO_ROOT / "app" / "frontend" / "e2e"


@pytest.mark.parametrize(
    "setting",
    [
        "preserveOutput: 'failures-only',",
        "trace: 'retain-on-failure',",
        "screenshot: 'only-on-failure',",
        "video: 'off',",
    ],
)
def test_playwright_keeps_pictures_of_the_page_for_a_failed_test_only(setting):
    """A page of the explorer shows case text (review L3, user decision 11 of 2026-12-12):
    a passing test leaves no trace, screenshot or film in var/e2e."""
    assert setting in (E2E_DIR / "playwright.config.ts").read_text()


def test_no_test_takes_a_screenshot_of_its_own():
    """A screenshot a test takes itself would outlive a passing run."""
    found = [path.name for path in E2E_DIR.glob("*.ts") if ".screenshot(" in path.read_text()]
    assert found == []


def test_the_explorer_run_id_is_kept_in_one_file_and_no_doc_pins_a_literal() -> None:
    assert re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{6}", RUN_ID)
    literal = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{6}")
    kept = [
        E2E,
        REPO_ROOT / "deploy" / "devbox" / "README.md",
        REPO_ROOT / "app" / "frontend" / "README.md",
    ]
    rule = REPO_ROOT / ".ai" / "rules" / "testing.md"
    if rule.is_file():  # the public export carries no .ai/
        kept.append(rule)
    assert [p.name for p in kept if literal.search(p.read_text())] == []
