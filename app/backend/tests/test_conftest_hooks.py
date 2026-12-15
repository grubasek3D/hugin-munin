"""The conftest hook that keeps captured output out of a failed egress test's report."""

from pathlib import Path

import pytest

from tests import conftest, egress_report

pytest_plugins = ["pytester"]
BACKEND = Path(__file__).resolve().parents[1]
ARGS = ("-p", "tests.egress_report")
pytestmark = pytest.mark.unit

_TESTS = """
import logging, pytest

def _fail():
    print("STDOUT-" + "TEXT")
    logging.getLogger("x").warning("LOG-" + "TEXT")
    assert False, "FAILURE-MESSAGE"

@pytest.mark.egress
def test_egress():
    _fail()

def test_plain():
    _fail()
"""


def test_egress_failure_drops_captured_sections_and_keeps_the_message(pytester, monkeypatch):
    pytester.makeini("[pytest]\nmarkers = egress\n")
    monkeypatch.setenv("PYTHONPATH", str(BACKEND))
    pytester.makepyfile(t=_TESTS)
    result = pytester.runpytest_subprocess(*ARGS, "t.py::test_egress")
    out = result.stdout.str()
    assert "FAILURE-MESSAGE" in out
    assert "STDOUT-TEXT" not in out
    assert "LOG-TEXT" not in out


def test_other_failures_keep_captured_output(pytester, monkeypatch):
    pytester.makeini("[pytest]\nmarkers = egress\n")
    monkeypatch.setenv("PYTHONPATH", str(BACKEND))
    pytester.makepyfile(t=_TESTS)
    out = pytester.runpytest_subprocess(*ARGS, "t.py::test_plain").stdout.str()
    assert "STDOUT-TEXT" in out
    assert "LOG-TEXT" in out


_PHASES = """
import logging, pytest

def _noise(phase):
    print("STDOUT-" + phase)
    logging.getLogger("x").warning("LOG-" + phase)

@pytest.fixture
def broken_setup():
    _noise("SETUP")
    raise RuntimeError("SETUP-FAILURE")

@pytest.fixture
def broken_teardown():
    yield
    _noise("TEARDOWN")
    raise RuntimeError("TEARDOWN-FAILURE")

@pytest.mark.egress
def test_setup(broken_setup):
    pass

@pytest.mark.egress
def test_teardown(broken_teardown):
    pass

@pytest.mark.egress
class TestGroup:
    def test_in_class(self):
        _noise("CLASS")
        assert False, "CLASS-FAILURE"

def test_plain_setup(broken_setup):
    pass

def test_plain_teardown(broken_teardown):
    pass
"""


def _run(pytester, monkeypatch, source, *args):
    pytester.makeini("[pytest]\nmarkers = egress\n")
    monkeypatch.setenv("PYTHONPATH", str(BACKEND))
    pytester.makepyfile(t=source)
    return pytester.runpytest_subprocess(*ARGS, *args).stdout.str()


@pytest.mark.parametrize(
    ("test", "phase", "failure"),
    [
        ("test_setup", "SETUP", "SETUP-FAILURE"),
        ("test_teardown", "TEARDOWN", "TEARDOWN-FAILURE"),
        ("TestGroup::test_in_class", "CLASS", "CLASS-FAILURE"),
    ],
)
def test_an_egress_failure_in_any_phase_drops_the_captured_output(
    pytester, monkeypatch, test, phase, failure
):
    out = _run(pytester, monkeypatch, _PHASES, f"t.py::{test}")
    assert failure in out
    assert f"STDOUT-{phase}" not in out
    assert f"LOG-{phase}" not in out


@pytest.mark.parametrize(
    ("test", "phase"), [("test_plain_setup", "SETUP"), ("test_plain_teardown", "TEARDOWN")]
)
def test_a_failure_in_any_phase_of_another_test_keeps_the_captured_output(
    pytester, monkeypatch, test, phase
):
    out = _run(pytester, monkeypatch, _PHASES, f"t.py::{test}")
    assert f"STDOUT-{phase}" in out
    assert f"LOG-{phase}" in out


def test_the_backend_conftest_registers_the_hook():
    """The tests above load the module with ``-p``; the suite gets it through its conftest."""
    assert conftest.pytest_runtest_makereport is egress_report.pytest_runtest_makereport


def test_the_hook_is_active_in_a_session_that_loads_the_backend_conftest(pytester, monkeypatch):
    pytester.makeini("[pytest]\nmarkers = egress\n")
    monkeypatch.setenv("PYTHONPATH", str(BACKEND))
    pytester.makeconftest("from tests.conftest import pytest_runtest_makereport  # noqa: F401\n")
    pytester.makepyfile(t=_TESTS)
    out = pytester.runpytest_subprocess("t.py::test_egress").stdout.str()
    assert "FAILURE-MESSAGE" in out
    assert "STDOUT-TEXT" not in out
