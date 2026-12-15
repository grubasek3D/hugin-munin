"""In-app egress guard: the tracing kill-switch and the in-process connection recorder.

This is layer 3 of the four in ``.ai/rules/security.md`` section 2. It catches a library
that tries to phone home; it is not the guarantee. The OS jail and the canary test are,
because this layer has two known gaps:

- a connection made outside Python's socket module (a C extension calling libc, a
  subprocess) raises no audit event;
- ``sock.connect(("name", port))`` resolves the name inside the C call before the
  ``socket.connect`` event fires, so that DNS query has left before the hook runs. Code that
  goes through ``getaddrinfo`` first (httpx, asyncio, ``socket.create_connection``) is caught.
"""

import ipaddress
import logging
import os
import socket
import sys
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Self

logger = logging.getLogger(__name__)

type IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

# LangChain and LangSmith read these at import time; an ambient shell export must not win.
# LANGSMITH_TRACING_V2 takes precedence over the others in langsmith (``langsmith/utils.py``),
# so it must be pinned too (decision D163).
_TRACING_FLAGS = (
    "LANGCHAIN_TRACING_V2",
    "LANGSMITH_TRACING_V2",
    "LANGSMITH_TRACING",
    "LANGCHAIN_TRACING",
)
# Pinned whatever allow_tracing says: nothing fetches tokenizers or models at runtime
# (offline from the first launch), and telemetry is banned outright.
_OFFLINE_FLAGS = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "DO_NOT_TRACK": "1",
}

_UNIX_PREFIX = "unix:"
_MAX_PORT = 65535
# The interfaces of this process's network namespace, whoever mounted /sys.
_NET_DEV = Path("/proc/self/net/dev")


class EgressBlocked(Exception):  # noqa: N818 (name fixed by the phase-0 plan and the contract)
    """A connection or name lookup outside the allow-list was refused.

    Deliberately not an ``OSError``: socket libraries read ``OSError`` as "try the next
    address" or "server down", which would disguise a refusal as an outage.
    """

    def __init__(self, event: str, target: str) -> None:
        super().__init__(f"egress refused: {target} ({event}) is not on the allow-list")
        self.event = event
        self.target = target


class NetworkNotIsolatedError(Exception):
    """The process must run with no network, and it has an interface besides loopback."""


def network_interfaces(net_dev: Path | None = None) -> tuple[str, ...]:
    """The interface names in this process's network namespace, sorted."""
    lines = (net_dev or _NET_DEV).read_text().splitlines()[2:]
    return tuple(sorted(line.split(":", 1)[0].strip() for line in lines))


def require_no_network(net_dev: Path | None = None) -> None:
    """Refuse to go on unless loopback is the only interface, that is, the OS jail holds.

    Checked from inside, not assumed: systemd drops ``PrivateNetwork=`` in a user unit with
    only a log line when it cannot set it up.
    """
    interfaces = network_interfaces(net_dev)
    if interfaces != ("lo",):
        raise NetworkNotIsolatedError(
            f"the process must have no network, but its interfaces are: {', '.join(interfaces)}"
        )


def enforce_no_external_tracing(*, allow_tracing: bool = False) -> None:
    """Pin tracing flags off and model downloads offline in this process's environment.

    Call it first on every entry path, before anything is imported that reads these
    variables at import time.
    """
    if not allow_tracing:
        for flag in _TRACING_FLAGS:
            os.environ[flag] = "false"
    os.environ.update(_OFFLINE_FLAGS)


@dataclass(frozen=True, slots=True)
class AllowList:
    """Targets the process may reach, written ``IP:port``, ``[IPv6]:port`` or ``unix:/path``.

    IP literals only: a host name needs a DNS lookup, which is itself egress, and the
    ``socket.connect`` event carries the resolved address, not the name.
    """

    inet: frozenset[tuple[IPAddress, int]] = frozenset()
    unix: frozenset[str] = frozenset()

    @classmethod
    def parse(cls, entries: Iterable[str]) -> Self:
        inet: set[tuple[IPAddress, int]] = set()
        unix: set[str] = set()
        for entry in entries:
            if entry.startswith(_UNIX_PREFIX):
                unix.add(_parse_unix(entry))
            else:
                inet.add(_parse_inet(entry))
        return cls(frozenset(inet), frozenset(unix))

    def permits(self, family: object, address: object) -> bool:
        match family, address:
            case socket.AF_UNIX, (str() | bytes()) as path:
                return os.fsdecode(path) in self.unix
            case ((socket.AF_INET | socket.AF_INET6), (host, int() as port, *_)):
                ip = _ip_literal(host)
                return ip is not None and (ip, port) in self.inet
            case _:
                return False


def _parse_unix(entry: str) -> str:
    path = entry.removeprefix(_UNIX_PREFIX)
    if not PurePosixPath(path).is_absolute():
        raise ValueError(f"allow-list entry {entry!r}: a unix socket path must be absolute")
    return path


def _parse_inet(entry: str) -> tuple[IPAddress, int]:
    host, sep, port_text = entry.rpartition(":")
    bracketed = host.startswith("[") and host.endswith("]")
    ip = _ip_literal(host[1:-1] if bracketed else host)
    if not sep or ip is None:
        raise ValueError(f"allow-list entry {entry!r}: expected IP:port with an IP literal")
    if isinstance(ip, ipaddress.IPv6Address) and not bracketed:
        raise ValueError(f"allow-list entry {entry!r}: write an IPv6 address as [addr]:port")
    if not port_text.isdigit() or not 0 < int(port_text) <= _MAX_PORT:
        raise ValueError(f"allow-list entry {entry!r}: port must be 1-{_MAX_PORT}")
    return ip, int(port_text)


def _ip_literal(host: object) -> IPAddress | None:
    """The address if ``host`` is a numeric IP, else None (a name that needs a lookup)."""
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="replace")
    if not isinstance(host, str):
        return None
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def _describe(family: object, address: object) -> str:
    """The target in allow-list syntax, so a refusal says exactly what was attempted."""
    match family, address:
        case socket.AF_UNIX, (str() | bytes()) as path:
            return _UNIX_PREFIX + os.fsdecode(path)
        case socket.AF_INET6, (host, port, *_):
            return f"[{host}]:{port}"
        case socket.AF_INET, (host, port, *_):
            return f"{host}:{port}"
        case _:
            return f"family {family}: {address!r}"


@dataclass(frozen=True, slots=True)
class EgressAttempt:
    """One connection or name lookup outside the allow-list. Never carries a payload."""

    event: str
    target: str


class EgressGuard:
    """Checks socket audit events against an allow-list and records what falls outside it.

    ``enforce=True`` (the app): refuse with ``EgressBlocked``, record and log.
    ``enforce=False``: record and log only; the OS jail or the unit-test block is what stops
    the connection.

    The canary test runs the app's own startup, so it reads the record of an enforcing guard:
    a refused attempt is recorded all the same, and on the host nothing gets through.
    """

    def __init__(self, allow: AllowList, *, enforce: bool) -> None:
        self.allow = allow
        self.enforce = enforce
        self._violations: list[EgressAttempt] = []
        self._lock = threading.Lock()

    @property
    def violations(self) -> tuple[EgressAttempt, ...]:
        with self._lock:
            return tuple(self._violations)

    def audit(self, event: str, args: tuple[object, ...]) -> None:
        target = self._outside_target(event, args)
        if target is None:
            return
        with self._lock:
            self._violations.append(EgressAttempt(event, target))
        _log_refusal(event, target, enforced=self.enforce)
        if self.enforce:
            raise EgressBlocked(event, target)

    def _outside_target(self, event: str, args: tuple[object, ...]) -> str | None:
        """The target if this event reaches outside the allow-list, else None."""
        match event, args:
            case (("socket.connect" | "socket.sendto" | "socket.sendmsg"), (sock, address)):
                family = getattr(sock, "family", None)
                # sendmsg on a connected socket has no address; its connect was checked.
                if address is None or self.allow.permits(family, address):
                    return None
                return _describe(family, address)
            case (("socket.getaddrinfo" | "socket.gethostbyname"), (host, *_)):
                # A numeric host is parsed locally; a name may reach a DNS server.
                if host is None or _ip_literal(host) is not None:
                    return None
                return f"name:{_text(host)}"
            case (("socket.gethostbyaddr" | "socket.getnameinfo"), (address, *_)):
                # A reverse lookup may query DNS, and the event does not carry its flags.
                return f"reverse:{address!r}"
            case _:
                return None


def _text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("ascii", errors="replace")
    return str(value)


_logging_refusal = threading.local()


def _log_refusal(event: str, target: str, *, enforced: bool) -> None:
    # A log handler that opens a socket would re-enter the hook from here; log once.
    if getattr(_logging_refusal, "active", False):
        return
    _logging_refusal.active = True
    try:
        outcome = "refused" if enforced else "recorded"
        logger.warning("egress %s: %s (%s) is not on the allow-list", outcome, target, event)
    finally:
        _logging_refusal.active = False


class _AuditHook:
    """The process-wide audit hook.

    Audit hooks cannot be removed, so it is added once and dispatches to whichever guard
    was installed last.
    """

    def __init__(self) -> None:
        self.guard: EgressGuard | None = None
        self._added = False
        self._lock = threading.Lock()

    def install(self, guard: EgressGuard) -> None:
        with self._lock:
            self.guard = guard
            if not self._added:
                sys.addaudithook(self)
                self._added = True

    def __call__(self, event: str, args: tuple[object, ...]) -> None:
        # Called for every audit event in the process (open, import, exec): leave fast.
        if not event.startswith("socket."):
            return
        guard = self.guard
        if guard is not None:
            guard.audit(event, args)


_HOOK = _AuditHook()


def install_egress_guard(allow: Iterable[str], *, enforce: bool = True) -> EgressGuard:
    """Check every socket connection and name lookup in this process against ``allow``.

    A later call replaces the guard; the audit hook underneath stays the same one.
    """
    guard = EgressGuard(AllowList.parse(allow), enforce=enforce)
    _HOOK.install(guard)
    return guard
