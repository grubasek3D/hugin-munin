"""Shared test setup.

Tracing is pinned off before any test module is imported. Every ``unit`` test runs with the
network blocked: only ``AF_UNIX`` sockets may connect and only IP literals may be resolved.
The block wraps Python-level calls; the egress guard (audit hook) is a separate mechanism
and is tested on its own.
"""

import ipaddress
import os
import socket
from typing import Any

import pytest

from hugin.core import egress
from hugin.core.egress import enforce_no_external_tracing
from tests.egress_report import pytest_runtest_makereport  # noqa: F401  (hook)

enforce_no_external_tracing()


class NetworkInUnitTestError(RuntimeError):
    """A unit test tried to reach the network: fake the call or mark the test ``smoke``.

    Not an ``OSError``, so code under test cannot swallow it as a connection failure.
    """


def _is_ip_literal(host: str | bytes) -> bool:
    try:
        ipaddress.ip_address(host.decode() if isinstance(host, bytes) else host)
    except ValueError:
        return False
    return True


@pytest.fixture(autouse=True)
def _no_network_in_unit_tests(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.node.get_closest_marker("unit") is None:
        return
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def refuse_unless_unix(sock: socket.socket, address: Any) -> None:
        if sock.family != socket.AF_UNIX:
            raise NetworkInUnitTestError(f"unit test tried to connect to {address!r}")

    def connect(self: socket.socket, address: Any) -> None:
        refuse_unless_unix(self, address)
        real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> int:
        refuse_unless_unix(self, address)
        return real_connect_ex(self, address)

    def getaddrinfo(host: str | bytes | None, *args: Any, **kwargs: Any) -> Any:
        if host is not None and not _is_ip_literal(host):
            raise NetworkInUnitTestError(f"unit test tried to resolve {host!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


@pytest.fixture(autouse=True)
def _no_ambient_hugin_settings(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``unit`` test sees no ``HUGIN_`` variable from the shell or the jail (which sets
    several), so settings start from their defaults wherever the suite runs."""
    if request.node.get_closest_marker("unit") is None:
        return
    for name in list(os.environ):
        if name.startswith("HUGIN_"):
            monkeypatch.delenv(name)


@pytest.fixture
def egress_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the test the process-wide egress hook and put back its previous guard afterwards.

    The hook cannot be removed once added; setting ``guard`` to its own value makes
    monkeypatch restore it at teardown, whatever the test installs.
    """
    monkeypatch.setattr(egress._HOOK, "guard", egress._HOOK.guard)
