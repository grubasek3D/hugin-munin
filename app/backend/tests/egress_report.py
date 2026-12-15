"""Report hook: no captured output in the report of a failed egress test."""

import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]):
    """Drop the captured log, stdout and stderr from the report of a failed ``egress`` test.

    pytest prints those sections under a failure; in an egress test they can hold the
    canary markers and synthetic case text. The failure message itself is kept. Unit and
    integration tests keep their captured output.
    """
    outcome = yield
    report = outcome.get_result()
    if item.get_closest_marker("egress") is not None:
        report.sections = []
