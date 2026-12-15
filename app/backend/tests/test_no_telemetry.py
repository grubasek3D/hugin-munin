"""D96 and ``data-handling.md``: no telemetry or tracing SDK is installed in the app's
environment. FastAPI is held on 0.141 because 0.142.0 on requires ``opentelemetry-api``; this
test turns red if any such package arrives, by FastAPI or by any other dependency.

It reads the installed distributions (``importlib.metadata``), so it checks what the
interpreter can import, the lock file's view or not.
"""

import re
from importlib import metadata

import pytest

pytestmark = pytest.mark.unit

# Distribution-name prefixes (normalised: lower case, runs of -_. as one -). The SDKs that
# data-handling.md names (sentry, posthog, opentelemetry, datadog) and their kin: tracing and
# observability SDKs that send what the app does to a service.
FORBIDDEN_PREFIXES = (
    "opentelemetry",
    "sentry",
    "posthog",
    "datadog",
    "ddtrace",
    "ddsketch",
    "newrelic",
    "elastic-apm",
    "scout-apm",
    "honeycomb",
    "rollbar",
    "bugsnag",
    "raygun",
    "logfire",
    "langsmith",
    "langfuse",
    "opik",
    "arize",
    "traceloop",
    "openllmetry",
    "helicone",
    "lunary",
    "agentops",
    "wandb",
    "mixpanel",
    "segment-analytics",
    "analytics-python",
    "amplitude",
    "statsig",
)


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def installed() -> set[str]:
    return {_normalise(dist.metadata["Name"]) for dist in metadata.distributions()}


def test_the_environment_is_the_apps():
    """The check sees the real environment, not an empty one."""
    names = installed()
    assert {"fastapi", "uvicorn", "pydantic", "neo4j", "psycopg"} <= names


def test_no_telemetry_package_is_installed():
    found = sorted(n for n in installed() if n.startswith(FORBIDDEN_PREFIXES))
    assert found == []


def test_fastapi_is_held_below_the_release_that_needs_opentelemetry():
    version = tuple(int(part) for part in metadata.version("fastapi").split(".")[:2])
    assert version < (0, 142)


@pytest.mark.parametrize(
    "name", ["opentelemetry-api", "OpenTelemetry_SDK", "sentry-sdk", "ddtrace", "logfire"]
)
def test_the_check_would_see_such_a_package(name):
    assert _normalise(name).startswith(FORBIDDEN_PREFIXES)


class _FakeDist:
    def __init__(self, name):
        self.metadata = {"Name": name}


@pytest.mark.parametrize(
    "name", ["opentelemetry-api", "OpenTelemetry_Sdk", "sentry-sdk", "posthog"]
)
def test_an_installed_telemetry_distribution_would_turn_the_check_red(monkeypatch, name):
    """The metadata the check reads is patched to hold one such distribution: ``installed()``
    (what ``test_no_telemetry_package_is_installed`` reads) then lists it and the filter of
    that test finds it."""
    real = list(metadata.distributions())
    monkeypatch.setattr(metadata, "distributions", lambda: [*real, _FakeDist(name)])
    found = sorted(n for n in installed() if n.startswith(FORBIDDEN_PREFIXES))
    assert found == [_normalise(name)]
