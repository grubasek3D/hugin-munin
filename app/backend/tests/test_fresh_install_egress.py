"""D202: the egress stage of ``scripts/check-fresh-install.sh``, in
``scripts/lib/fresh-install-egress.sh``. A fresh clone has no graph store login, so the stage
leaves out the tests that need the store, names them and says why, and stops when one of them
is no longer an egress test. The real run is ``scripts/check-fresh-install.sh``.
"""

import ast
import os
import subprocess

import pytest

from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

LIB = REPO_ROOT / "scripts" / "lib" / "fresh-install-egress.sh"
SCRIPT = REPO_ROOT / "scripts" / "check-fresh-install.sh"
CANARY = "tests/test_canary.py::test_the_canary_case_through_ingest_on_the_model_is_clean"


@pytest.fixture
def fake_pytest(tmp_path):
    """A pytest on PATH that records its arguments and, for --collect-only, prints ``listed``."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    listed = tmp_path / "listed"
    listed.write_text("")
    fake = bin_dir / "pytest"
    fake.write_text(
        f'#!/bin/bash\necho "$*" >> {calls}\n'
        f'[[ " $* " == *" --collect-only "* ]] && cat {listed}\nexit 0\n'
    )
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:/usr/bin:/bin"}
    return env, calls, listed


def run_stage(env):
    return subprocess.run(  # noqa: S603 (fixed argv, our script)
        ["/bin/bash", "-c", f"set -euo pipefail; source {LIB}; run_egress_stage"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_the_store_test_is_left_out_with_its_reason(fake_pytest):
    env, calls, listed = fake_pytest
    listed.write_text(f"tests/test_a.py::test_x\n{CANARY}\n\n2 tests collected\n")

    result = run_stage(env)

    assert result.returncode == 0, result.stderr
    assert f"left out: {CANARY}" in result.stdout
    assert "NEO4J_PASSWORD" in result.stdout
    runs = calls.read_text().splitlines()
    assert runs == ["--collect-only -qq -m egress", f"-q -m egress --deselect {CANARY}"]


def test_a_test_that_is_no_longer_an_egress_test_stops_the_stage(fake_pytest):
    env, calls, listed = fake_pytest
    listed.write_text("tests/test_a.py::test_x\n")

    result = run_stage(env)

    assert result.returncode == 1
    assert CANARY in result.stderr
    assert calls.read_text().splitlines() == ["--collect-only -qq -m egress"]


def test_a_collected_id_that_starts_with_the_left_out_id_stops_the_stage(fake_pytest):
    """pytest's --deselect is a prefix match: the longer test would be skipped with it."""
    env, calls, listed = fake_pytest
    listed.write_text(f"{CANARY}\n{CANARY}_on_the_twin\n")

    result = run_stage(env)

    assert result.returncode == 1
    assert "2 collected ids start with" in result.stderr
    assert calls.read_text().splitlines() == ["--collect-only -qq -m egress"]


def test_the_left_out_test_exists_and_is_an_egress_test():
    path, name = CANARY.split("::")
    tree = ast.parse((REPO_ROOT / "app" / "backend" / path).read_text())
    (function,) = [
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    marks = {ast.unparse(mark) for mark in function.decorator_list}
    assert "pytest.mark.egress" in marks


def test_the_check_runs_the_stage_and_keeps_the_other_stages():
    text = SCRIPT.read_text()
    assert "run_egress_stage" in text
    assert "\npytest -q -m egress\n" not in text
    for stage in ("python -m hugin ping", "pytest -q -m smoke", "pytest -q -m unit"):
        assert f"\n{stage}\n" in text


def test_no_password_value_in_the_stage_or_the_script():
    for path in (LIB, SCRIPT):
        text = path.read_text()
        assert "NEO4J_PASSWORD=" not in text
        assert "token_urlsafe" not in text
