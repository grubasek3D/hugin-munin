"""Package 0.2: tracing kill-switch, the unit-test network block and the egress guard."""

import _socket
import logging
import os
import socket
import sys
from types import SimpleNamespace

import pytest
from neo4j._sync.io._bolt import _bolt5

from hugin import __main__ as cli
from hugin.core import egress
from hugin.core.config import Settings
from hugin.core.egress import (
    AllowList,
    EgressAttempt,
    EgressBlocked,
    EgressGuard,
    NetworkNotIsolatedError,
    enforce_no_external_tracing,
    install_egress_guard,
    network_interfaces,
    require_no_network,
)
from hugin.core.startup import startup

pytestmark = pytest.mark.unit

TRACING_FLAGS = (
    "LANGCHAIN_TRACING_V2",
    "LANGSMITH_TRACING_V2",
    "LANGSMITH_TRACING",
    "LANGCHAIN_TRACING",
)
OFFLINE_FLAGS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "DO_NOT_TRACK")

SOCKET_PATH = "/run/user/1000/hugin/llm.sock"
ALLOWED = ("127.0.0.1:8081", "[::1]:8081", f"unix:{SOCKET_PATH}")
# Documentation ranges (RFC 5737, RFC 3849). Only ever passed in audit events, never
# connected to: a test that really connects targets loopback.
OUTSIDE = ("192.0.2.10", 443)
OUTSIDE_V6 = ("2001:db8::10", 443, 0, 0)

# The guard reads only ``family`` from the socket in an event.
INET = SimpleNamespace(family=socket.AF_INET)
INET6 = SimpleNamespace(family=socket.AF_INET6)
UNIX = SimpleNamespace(family=socket.AF_UNIX)


def make_guard(*, enforce: bool = True) -> EgressGuard:
    return EgressGuard(AllowList.parse(ALLOWED), enforce=enforce)


# --- Tracing kill-switch -------------------------------------------------------------


@pytest.mark.parametrize("flag", TRACING_FLAGS)
def test_ambient_tracing_flag_is_forced_off(monkeypatch, flag):
    monkeypatch.setenv(flag, "true")
    enforce_no_external_tracing()
    assert os.environ[flag] == "false"


def test_all_four_tracing_flags_are_forced_off_together(monkeypatch):
    for flag in TRACING_FLAGS:
        monkeypatch.setenv(flag, "true")
    enforce_no_external_tracing()
    assert {flag: os.environ[flag] for flag in TRACING_FLAGS} == dict.fromkeys(
        TRACING_FLAGS, "false"
    )
    assert set(egress._TRACING_FLAGS) == set(TRACING_FLAGS)  # the guard lists exactly these four


def test_langsmith_tracing_v2_is_false_after_startup(monkeypatch, egress_hook):
    monkeypatch.setenv("LANGSMITH_TRACING_V2", "true")
    startup(Settings(_env_file=None))
    assert os.environ["LANGSMITH_TRACING_V2"] == "false"


def test_offline_flags_are_pinned(monkeypatch):
    for flag in OFFLINE_FLAGS:
        monkeypatch.setenv(flag, "0")
    enforce_no_external_tracing()
    assert {flag: os.environ[flag] for flag in OFFLINE_FLAGS} == dict.fromkeys(OFFLINE_FLAGS, "1")


def test_allow_tracing_keeps_tracing_flags_but_not_downloads(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    enforce_no_external_tracing(allow_tracing=True)
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_ambient_langsmith_tracing_is_false_after_startup(monkeypatch, egress_hook):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    startup(Settings(_env_file=None))
    assert os.environ["LANGSMITH_TRACING"] == "false"


def test_startup_installs_an_enforcing_guard(egress_hook):
    startup(Settings(_env_file=None, egress_allow=("127.0.0.1:8081",)))
    guard = egress._HOOK.guard
    assert guard is not None
    assert guard.enforce
    assert guard.allow == AllowList.parse(["127.0.0.1:8081"])


# --- Unit-test network block (conftest) ---------------------------------------------
# Targets stay on this host, so a broken block turns these tests red without a packet
# leaving: loopback discard port, and a name that /etc/hosts answers.


def test_tcp_connect_in_a_unit_test_raises():
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock,
        pytest.raises(RuntimeError, match="unit test tried to connect"),
    ):
        sock.connect(("127.0.0.1", 9))


def test_an_ipv6_connect_in_a_unit_test_raises():
    """The block decides by the socket's family, so a stand-in with AF_INET6 shows that it
    refuses IPv6 as well, with no IPv6 socket: the unit suite also runs in the jail, which
    refuses them (deploy/devbox/jail.conf, user decision D200). Called through the class, as
    a socket's own connect is; without the block the real method would refuse the stand-in
    with a TypeError, not this error."""
    with pytest.raises(RuntimeError, match="unit test tried to connect"):
        socket.socket.connect(INET6, ("::1", 9, 0, 0))  # type: ignore[arg-type]


def test_connect_ex_in_a_unit_test_raises():
    with socket.socket() as sock, pytest.raises(RuntimeError, match="unit test tried to connect"):
        sock.connect_ex(("127.0.0.1", 9))


def test_name_lookup_in_a_unit_test_raises():
    with pytest.raises(RuntimeError, match="unit test tried to resolve"):
        socket.getaddrinfo("localhost", 9)


def test_unix_socket_still_connects_in_a_unit_test(tmp_path):
    path = str(tmp_path / "s.sock")
    with socket.socket(socket.AF_UNIX) as server, socket.socket(socket.AF_UNIX) as client:
        server.bind(path)
        server.listen()
        client.connect(path)


# --- Allow-list ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("family", "address"),
    [
        (socket.AF_INET, ("127.0.0.1", 8081)),
        (socket.AF_INET6, ("::1", 8081, 0, 0)),
        (socket.AF_UNIX, SOCKET_PATH),
        (socket.AF_UNIX, SOCKET_PATH.encode()),
    ],
)
def test_allow_list_permits_its_entries(family, address):
    assert AllowList.parse(ALLOWED).permits(family, address)


@pytest.mark.parametrize(
    ("family", "address"),
    [
        (socket.AF_INET, ("127.0.0.1", 8082)),
        (socket.AF_INET, ("127.0.0.2", 8081)),
        (socket.AF_INET, ("localhost", 8081)),
        (socket.AF_INET6, ("::ffff:127.0.0.1", 8081, 0, 0)),
        (socket.AF_UNIX, "/run/user/1000/hugin/other.sock"),
        (socket.AF_UNIX, "\0abstract"),
        (socket.AF_PACKET, ("eth0", 0)),
    ],
)
def test_allow_list_refuses_near_misses(family, address):
    assert not AllowList.parse(ALLOWED).permits(family, address)


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ("localhost:8081", "IP literal"),
        ("127.0.0.1", "IP literal"),
        ("http://127.0.0.1:8081", "IP literal"),
        ("::1:8081", r"\[addr\]:port"),
        ("127.0.0.1:0", "port must be"),
        ("127.0.0.1:70000", "port must be"),
        ("127.0.0.1:http", "port must be"),
        ("unix:relative.sock", "must be absolute"),
        ("unix:", "must be absolute"),
    ],
)
def test_allow_list_rejects_bad_entries(entry, reason):
    with pytest.raises(ValueError, match=reason):
        AllowList.parse([entry])


# --- Guard logic -----------------------------------------------------------------------


def test_connect_outside_the_allow_list_raises_and_is_recorded():
    guard = make_guard()
    with pytest.raises(EgressBlocked, match=r"192\.0\.2\.10:443"):
        guard.audit("socket.connect", (INET, OUTSIDE))
    assert guard.violations == (EgressAttempt("socket.connect", "192.0.2.10:443"),)


@pytest.mark.parametrize(
    ("event", "args"),
    [
        ("socket.connect", (INET, ("127.0.0.1", 8081))),
        ("socket.connect", (INET6, ("::1", 8081, 0, 0))),
        ("socket.connect", (UNIX, SOCKET_PATH)),
        ("socket.sendmsg", (INET, None)),
        ("socket.getaddrinfo", ("127.0.0.1", 8081, 0, 0, 0)),
        ("socket.getaddrinfo", (b"::1", 8081, 0, 0, 0)),
        ("socket.getaddrinfo", (None, 0, 0, 0, 0)),
        ("socket.gethostbyname", ("192.0.2.10",)),
        ("socket.bind", (INET, OUTSIDE)),
        ("open", ("/etc/hosts", "r", 0)),
    ],
)
def test_allowed_and_local_events_pass(event, args):
    guard = make_guard()
    guard.audit(event, args)
    assert guard.violations == ()


@pytest.mark.parametrize(
    ("event", "args", "target"),
    [
        ("socket.connect", (INET6, OUTSIDE_V6), "[2001:db8::10]:443"),
        ("socket.connect", (INET, ("example.org", 80)), "example.org:80"),
        ("socket.connect", (UNIX, "/run/other.sock"), "unix:/run/other.sock"),
        ("socket.sendto", (INET, ("192.0.2.10", 53)), "192.0.2.10:53"),
        ("socket.sendmsg", (INET, ("192.0.2.10", 53)), "192.0.2.10:53"),
        ("socket.getaddrinfo", ("example.org", 443, 0, 0, 0), "name:example.org"),
        ("socket.getaddrinfo", (b"localhost", 8081, 0, 0, 0), "name:localhost"),
        ("socket.gethostbyname", ("example.org",), "name:example.org"),
        ("socket.gethostbyaddr", ("192.0.2.10",), "reverse:'192.0.2.10'"),
        ("socket.getnameinfo", (OUTSIDE,), "reverse:('192.0.2.10', 443)"),
    ],
)
def test_events_outside_the_allow_list_are_refused(event, args, target):
    guard = make_guard()
    with pytest.raises(EgressBlocked):
        guard.audit(event, args)
    assert guard.violations == (EgressAttempt(event, target),)


def test_record_mode_records_without_raising():
    guard = make_guard(enforce=False)
    guard.audit("socket.connect", (INET, OUTSIDE))
    guard.audit("socket.getaddrinfo", ("example.org", 443, 0, 0, 0))
    assert [attempt.target for attempt in guard.violations] == [
        "192.0.2.10:443",
        "name:example.org",
    ]


def test_refusal_is_logged_with_target_and_event(caplog):
    guard = make_guard()
    with caplog.at_level(logging.WARNING, logger="hugin.core.egress"), pytest.raises(EgressBlocked):
        guard.audit("socket.sendto", (INET, OUTSIDE))
    assert caplog.messages == [
        "egress refused: 192.0.2.10:443 (socket.sendto) is not on the allow-list"
    ]


# --- The process-wide audit hook -------------------------------------------------------


def test_hook_refuses_an_outside_connect_event(egress_hook):
    guard = install_egress_guard(ALLOWED)
    with socket.socket() as sock, pytest.raises(EgressBlocked):
        sys.audit("socket.connect", sock, OUTSIDE)
    assert guard.violations == (EgressAttempt("socket.connect", "192.0.2.10:443"),)


def test_hook_aborts_a_real_connect_before_the_syscall(egress_hook):
    guard = install_egress_guard(ALLOWED)
    with socket.socket() as sock, pytest.raises(EgressBlocked):
        # Call the C method to get past the unit-test block, which wraps it in Python.
        # Loopback discard port: had the hook failed, the connect would stay on this host.
        _socket.socket.connect(sock, ("127.0.0.1", 9))
    assert guard.violations == (EgressAttempt("socket.connect", "127.0.0.1:9"),)


def test_hook_is_added_once_and_the_last_guard_wins(egress_hook):
    first = install_egress_guard(ALLOWED, enforce=False)
    second = install_egress_guard(ALLOWED, enforce=False)
    with socket.socket() as sock:
        sys.audit("socket.connect", sock, OUTSIDE)
    assert first.violations == ()
    assert len(second.violations) == 1


# --- The OS jail, checked from inside (package 0.5) ----------------------------------


def fake_net_dev(tmp_path, *names):
    """A /proc/self/net/dev with the two header lines and one line per interface."""
    path = tmp_path / "net-dev"
    header = (
        "Inter-|   Receive                |  Transmit\n"
        " face |bytes    packets errs drop|bytes    packets errs drop\n"
    )
    path.write_text(header + "".join(f"{name:>6}: 0 0 0 0 0 0 0 0\n" for name in names))
    return path


def test_network_interfaces_lists_this_namespace():
    assert "lo" in network_interfaces()


def test_network_interfaces_are_sorted_names(tmp_path):
    assert network_interfaces(fake_net_dev(tmp_path, "wlp0s20f3", "lo")) == ("lo", "wlp0s20f3")


def test_loopback_alone_passes_the_jail_check(tmp_path):
    require_no_network(fake_net_dev(tmp_path, "lo"))


@pytest.mark.parametrize("names", [("lo", "wlp0s20f3"), ("eth0",), ()])
def test_any_other_interface_fails_the_jail_check(tmp_path, names):
    with pytest.raises(NetworkNotIsolatedError, match="must have no network"):
        require_no_network(fake_net_dev(tmp_path, *names))


def test_startup_refuses_when_no_network_is_required_and_there_is_one(
    monkeypatch, tmp_path, egress_hook
):
    monkeypatch.setattr(egress, "_NET_DEV", fake_net_dev(tmp_path, "lo", "wlp0s20f3"))
    with pytest.raises(NetworkNotIsolatedError, match="lo, wlp0s20f3"):
        startup(Settings(_env_file=None, require_no_network=True))


def test_startup_checks_the_jail_only_when_required(monkeypatch, tmp_path, egress_hook):
    monkeypatch.setattr(egress, "_NET_DEV", fake_net_dev(tmp_path, "lo", "wlp0s20f3"))
    startup(Settings(_env_file=None))
    monkeypatch.setattr(egress, "_NET_DEV", fake_net_dev(tmp_path, "lo"))
    startup(Settings(_env_file=None, require_no_network=True))


def _capture_all(monkeypatch, names):
    """Root at DEBUG with a capturing handler; return the records list."""
    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = Capture(level=logging.DEBUG)
    root = logging.getLogger()
    monkeypatch.setattr(root, "level", logging.DEBUG)
    monkeypatch.setattr(root, "handlers", [handler])
    for name in names:
        lg = logging.getLogger(name)
        monkeypatch.setattr(lg, "level", logging.NOTSET)
    return records


def test_startup_drops_neo4j_debug_records_and_keeps_info(monkeypatch, egress_hook):
    records = _capture_all(monkeypatch, ["neo4j", "neo4j.io", "other.lib"])
    startup(Settings(_env_file=None))
    logging.getLogger("neo4j.io").debug("C: RUN secret-parameters")
    logging.getLogger("neo4j.io").info("pool notice")
    assert [r.getMessage() for r in records] == ["pool notice"]


def test_startup_twice_leaves_the_same_neo4j_level(monkeypatch, egress_hook):
    _capture_all(monkeypatch, ["neo4j"])
    startup(Settings(_env_file=None))
    startup(Settings(_env_file=None))
    assert logging.getLogger("neo4j").level == logging.INFO


def test_startup_leaves_other_libraries_debug_alone(monkeypatch, egress_hook):
    records = _capture_all(monkeypatch, ["neo4j", "other.lib"])
    startup(Settings(_env_file=None))
    logging.getLogger("other.lib").debug("kept")
    assert [r.getMessage() for r in records] == ["kept"]


def test_the_driver_logs_its_bolt_messages_under_the_pinned_family():
    """The pin is on ``neo4j``: a driver release that renamed the logger that logs ``C: RUN``
    with its parameters would slip past it."""
    name = _bolt5.log.name
    assert name == "neo4j" or name.startswith("neo4j.")


def test_the_command_line_runs_the_startup_that_pins_the_driver_log():
    assert cli.startup is startup
