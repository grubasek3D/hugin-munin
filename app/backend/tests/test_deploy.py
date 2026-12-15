"""Package 0.5: the jail's configuration and its wrapper, checked without systemd.

What the jail does is checked from inside it (``test_jail.py``, ``egress``); these tests keep
its settings, the offline registry and ``hugin-jail`` from drifting apart.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from hugin.core.config import BACKEND_DIR, REPO_ROOT
from hugin.provider import EmbedderRegistry, Registry, compat_hash

pytestmark = pytest.mark.unit

DEVBOX = REPO_ROOT / "deploy" / "devbox"
WRAPPER = DEVBOX / "hugin-jail"


def jail_settings():
    """``(key, value)`` for every setting in jail.conf, in order."""
    settings = []
    for line in (DEVBOX / "jail.conf").read_text().splitlines():
        if line and not line.startswith(("#", "[")):
            key, _, value = line.partition("=")
            settings.append((key, value))
    return settings


def jail_environment():
    return dict(value.split("=", 1) for key, value in jail_settings() if key == "Environment")


def jail_allow_list():
    return jail_environment()["HUGIN_EGRESS_ALLOW"].split(",")


def jail_model_socket():
    (entry,) = [entry for entry in jail_allow_list() if entry.startswith("unix:")]
    return Path(entry.removeprefix("unix:"))


def bridged_ports():
    """The ports hugin-jail bridges into the jail (its PORTS line)."""
    (line,) = [line for line in WRAPPER.read_text().splitlines() if line.startswith("PORTS=(")]
    return [int(port) for port in line.removeprefix("PORTS=(").removesuffix(")").split()]


@pytest.mark.parametrize(
    "setting",
    [
        ("PrivateNetwork", "yes"),
        ("TemporaryFileSystem", "/run"),
        ("PrivateTmp", "yes"),
        ("ProtectHome", "tmpfs"),
        ("NoNewPrivileges", "yes"),
        ("ProtectSystem", "strict"),
        ("ProtectControlGroups", "yes"),
        ("TemporaryFileSystem", "/dev/shm"),  # noqa: S108 (a tmpfs of the jail's own)
        ("PrivateIPC", "yes"),
        ("PrivateDevices", "yes"),
        ("ProtectKernelTunables", "yes"),
        # User decision 11 of 2026-12-12 (review L5, security audit F7, threat model question
        # 12): the user namespace named, the socket families, no core dumps.
        ("PrivateUsers", "yes"),
        ("SystemCallArchitectures", "native"),
        ("LimitCORE", "0"),
    ],
)
def test_the_jail_keeps_its_walls(setting):
    assert setting in jail_settings()


# The families the jail allows (user decisions 11 of 2026-12-12 and D200; the reason for
# each is next to the setting in jail.conf): the model's socket, the bridges and the API's
# (AF_UNIX), the jail's loopback 127.0.0.1 (AF_INET), ip and iptables in the tests' own
# namespaces (AF_NETLINK). No AF_INET6.
JAIL_FAMILIES = ["AF_UNIX", "AF_INET", "AF_NETLINK"]
# Where the setting is quoted for readers; each quote must be the one in jail.conf.
FAMILIES_QUOTED_IN = (
    "deploy/devbox/README.md",
    "docs/security.md",
    "docs/threat-model.md",
    ".ai/rules/security.md",
)


def test_the_jail_allows_three_socket_families_and_refuses_the_rest():
    """An allow-list, set once: a "~" would turn it into a deny-list, and a second line would
    add to it."""
    (families,) = [value for key, value in jail_settings() if key == "RestrictAddressFamilies"]
    assert families.split() == JAIL_FAMILIES


@pytest.mark.parametrize("relative", FAMILIES_QUOTED_IN)
def test_the_docs_quote_the_jails_socket_families_as_set(relative):
    """Every quote of the setting in these files (in backticks) names the families jail.conf
    sets, so a change to the list cannot leave a reader's copy behind."""
    if relative.startswith(".ai/") and not (REPO_ROOT / ".ai").is_dir():
        pytest.skip("the public export carries no .ai/")
    quotes = (REPO_ROOT / relative).read_text().split("`RestrictAddressFamilies=")[1:]
    assert quotes, f"{relative} does not quote RestrictAddressFamilies="
    assert [quote.split("`", 1)[0].split() for quote in quotes] == [JAIL_FAMILIES] * len(quotes)


def test_the_jail_names_nothing_beside_the_checkout():
    """hugin-jail hides the checkout's parent as a whole (user decision D133), so jail.conf
    names no path there; the one path it hides by name is the resolver's socket directory."""
    text = (DEVBOX / "jail.conf").read_text()
    assert f"{REPO_ROOT.parent}/" not in text
    hidden = [value for key, value in jail_settings() if key == "InaccessiblePaths"]
    assert hidden == ["-/run/systemd/resolve"]


def test_the_jail_writes_nothing_into_the_read_only_tree_by_default():
    """No bytecode files and no pytest cache: every pytest run in the jail gets it without a
    flag. systemd splits Environment= at spaces, so the pytest option has none."""
    environment = jail_environment()
    assert environment["PYTHONDONTWRITEBYTECODE"] == "1"
    assert environment["PYTEST_ADDOPTS"] == "-pno:cacheprovider"


def test_the_jail_makes_no_path_writable_but_through_the_wrapper():
    """The checkout's var/ is the jail's one writable tree, added by hugin-jail at run time."""
    assert not [key for key, _ in jail_settings() if key in ("ReadWritePaths", "BindPaths")]


def test_the_app_checks_the_jail_from_inside():
    assert jail_environment()["HUGIN_REQUIRE_NO_NETWORK"] == "true"


def test_the_jail_has_no_exec_line_that_would_drop_its_network_namespace():
    # An ExecStartPre= made systemd 255 run a user unit in the host network (2026-10-20).
    assert not [key for key, _ in jail_settings() if key.startswith("Exec")]


def test_the_jail_does_not_lean_on_a_user_unit_no_op():
    # IPAddressDeny= is silently ignored in a systemd user unit.
    assert not [key for key, _ in jail_settings() if key.startswith("IPAddress")]


def test_the_model_socket_directory_is_bound_into_the_jail():
    binds = [value for key, value in jail_settings() if key == "BindReadOnlyPaths"]
    assert binds == [f"-%t/home-llm:{jail_model_socket().parent}"]


def test_the_offline_registry_is_the_default_one_with_the_socket_as_address():
    """The same models, only the address differs: going offline is a change of config."""
    tcp = Registry.load(REPO_ROOT / "config" / "models.toml")
    path = REPO_ROOT / jail_environment()["HUGIN_REGISTRY_PATH"]
    offline = Registry.load(path)
    assert list(offline.entries) == list(tcp.entries)
    assert offline.roles == tcp.roles
    no_address = {"socket": None, "endpoint": None}
    for model_id, entry in offline.entries.items():
        assert entry.socket == jail_model_socket()
        assert entry.model_copy(update=no_address) == tcp.entry(model_id).model_copy(
            update=no_address
        )


def test_the_offline_embedder_registry_is_the_default_one_with_the_socket_as_address():
    """The same embedders and identities, only the address differs: the jail embeds through
    the router's socket, which is already on its allow-list."""
    tcp = EmbedderRegistry.load(REPO_ROOT / "config" / "embedders.toml")
    offline = EmbedderRegistry.load(REPO_ROOT / jail_environment()["HUGIN_EMBEDDER_REGISTRY_PATH"])
    assert list(offline.entries) == list(tcp.entries)
    assert offline.roles == tcp.roles
    no_address = {"socket": None, "endpoint": None}
    for embedder_id, entry in offline.entries.items():
        default = tcp.entry(embedder_id)
        assert compat_hash(entry) == compat_hash(default)
        assert entry.placements.keys() == default.placements.keys()
        for name, where in entry.placements.items():
            assert where.socket == jail_model_socket()
            assert where.model_copy(update=no_address) == default.placements[name].model_copy(
                update=no_address
            )
        assert entry.model_copy(update={"placements": {}}) == default.model_copy(
            update={"placements": {}}
        )


# A socat that, as the host side of a bridge, makes the listening unix socket and waits.
FAKE_SOCAT = """#!/usr/bin/env python3
import socket, sys, time
for arg in sys.argv[1:]:
    if arg.startswith("UNIX-LISTEN:"):
        s = socket.socket(socket.AF_UNIX)
        s.bind(arg.split(":", 1)[1].split(",")[0])
        s.listen(1)
time.sleep(30)
"""


@pytest.fixture
def fake_systemd_run(tmp_path):
    """A systemd-run on PATH that records its arguments and the bridge sockets it would bind
    into the jail, and exits with $FAKE_EXIT; a socat that makes the host side's socket."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    args_file = tmp_path / "args"
    seen_file = tmp_path / "bridges"
    fake = bin_dir / "systemd-run"
    fake.write_text(
        "#!/bin/bash\n"
        f'printf "%s\\0" "$@" > {args_file}\n'
        "for a; do case $a in BindReadOnlyPaths=*/run/hugin/ports)\n"
        "  b=${a#*=}; b=${b%%:*};; esac; done\n"
        f'ls "$b" > {seen_file}\n'
        'exit "${FAKE_EXIT:-0}"\n'
    )
    fake.chmod(0o755)
    socat = bin_dir / "socat"
    socat.write_text(FAKE_SOCAT)
    socat.chmod(0o755)
    # The wrapper stops its unit on exit; the fake records the call instead of reaching the
    # user's service manager.
    systemctl = bin_dir / "systemctl"
    systemctl.write_text(f'#!/bin/bash\nprintf "%s\\0" "$@" >> {tmp_path / "systemctl"}\n')
    systemctl.chmod(0o755)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "XDG_RUNTIME_DIR": str(runtime),
        "HUGIN_ACTIVE_MODEL": "some-model",
        "OTHER_TOOL_SETTING": "stays-outside",
    }

    def run(*command, **extra):
        result = subprocess.run(  # noqa: S603 (our wrapper, arguments from the tests)
            [str(WRAPPER), *command],
            env={**env, **extra},
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        args = args_file.read_text().split("\0")[:-1] if args_file.exists() else []
        return result, args

    run.runtime = runtime
    run.seen = seen_file
    return run


def option_values(args, option):
    return [args[i + 1] for i, arg in enumerate(args) if arg == option]


# What hugin-jail adds for the checkout's path (D133, P6): the parent empty and read-only, the
# checkout bound back read-only, var/ writable.
CHECKOUT_PROPERTIES = (
    f"TemporaryFileSystem={REPO_ROOT.parent}:ro",
    f"BindReadOnlyPaths={REPO_ROOT}",
    f"ReadWritePaths={REPO_ROOT}/var",
)
# Host-side records under var/, read-only in the jail (P6; SA2 G4, user decision D137; the
# embedder check's evidence since D151).
HOST_STATE = (
    "var/neo4j",
    "var/supabase-cli",
    "var/fetch",
    "var/check-supabase",
    "var/check-neo4j",
    "var/evidence-0.7",
    "var/check-embed-router",
)


def wrapper_array(name):
    """The words of hugin-jail's array NAME=(...), which may run over more than one line."""
    text = WRAPPER.read_text()
    start = text.index(f"\n{name}=(") + len(name) + 3
    return text[start : text.index(")", start)].split()


def test_the_wrapper_keeps_the_host_side_records_read_only():
    assert wrapper_array("HOST_STATE") == list(HOST_STATE)


def test_the_wrapper_passes_every_jail_setting_with_the_runtime_dir_filled_in(
    fake_systemd_run,
):
    result, args = fake_systemd_run("python", "-m", "hugin", "ping")
    assert result.returncode == 0, result.stderr
    runtime = str(fake_systemd_run.runtime)
    expected = [f"{k}={v}".replace("%t", runtime) for k, v in jail_settings()]
    expected += [*CHECKOUT_PROPERTIES, *(f"ReadOnlyPaths={REPO_ROOT}/{s}" for s in HOST_STATE)]
    props = option_values(args, "-p")
    assert props[:-1] == expected
    assert props[-1].startswith(f"BindReadOnlyPaths={runtime}/hugin-ports.")
    assert props[-1].endswith(":/run/hugin/ports")
    assert {"--user", "--pipe", "--wait"} <= set(args)


def test_the_wrapper_passes_hugin_variables_and_nothing_else(fake_systemd_run):
    _, args = fake_systemd_run("python", "-m", "hugin", "ping")
    jail_path = f"{BACKEND_DIR}/.venv/bin:/usr/local/bin:/usr/bin:/bin"
    assert sorted(option_values(args, "-E")) == ["HUGIN_ACTIVE_MODEL", f"PATH={jail_path}"]


def test_the_wrapper_runs_the_apps_venv_in_app_backend(fake_systemd_run):
    _, args = fake_systemd_run("python", "-m", "hugin", "ping")
    assert f"--working-directory={BACKEND_DIR}" in args
    command = args[args.index("--") + 1 :]
    python = str(BACKEND_DIR / ".venv" / "bin" / "python")
    assert command == ["/bin/bash", str(WRAPPER), "--in-jail", python, "-m", "hugin", "ping"]
    assert Path(python).exists()


def test_the_wrapper_returns_the_commands_exit_status(fake_systemd_run):
    result, _ = fake_systemd_run("python", FAKE_EXIT="3")
    assert result.returncode == 3


def test_the_wrapper_refuses_an_unknown_command(fake_systemd_run):
    result, args = fake_systemd_run("no-such-command")
    assert result.returncode == 127
    assert args == []


def test_the_wrapper_stops_its_named_unit_when_it_exits(fake_systemd_run, tmp_path):
    """A Ctrl-C ends systemd-run --wait but not the unit it started: the exit trap stops it."""
    result, args = fake_systemd_run("python", "-m", "hugin", "ping")
    assert result.returncode == 0, result.stderr
    (unit,) = [arg.removeprefix("--unit=") for arg in args if arg.startswith("--unit=")]
    assert unit.startswith("hugin-jail-")
    stopped = (tmp_path / "systemctl").read_text().split("\0")[:-1]
    assert stopped == ["--user", "stop", f"{unit}.service"]


def test_the_wrapper_is_executable():
    assert os.access(WRAPPER, os.X_OK)


# --- the bridges to the graph store (package 1.3a) and the database (retrieval step 5) ----


def test_every_bridged_port_is_on_the_jails_allow_list_and_nothing_else_on_loopback():
    """The app may connect to a loopback port only if the jail bridges it, and the jail
    bridges only ports the app may connect to."""
    loopback = [entry for entry in jail_allow_list() if entry.startswith("127.0.0.1:")]
    assert sorted(loopback) == sorted(f"127.0.0.1:{port}" for port in bridged_ports())
    assert bridged_ports() == [54630, 54622]


def test_the_bridge_sockets_are_bound_into_the_jail_and_removed_afterwards(fake_systemd_run):
    result, _ = fake_systemd_run("python", "-m", "hugin", "graph-ping")
    assert result.returncode == 0, result.stderr
    # ls lists the sockets in name order.
    assert fake_systemd_run.seen.read_text().split() == sorted(f"{p}.sock" for p in bridged_ports())
    assert list(fake_systemd_run.runtime.iterdir()) == []


def test_the_wrapper_needs_socat(fake_systemd_run, tmp_path):
    (tmp_path / "bin" / "socat").unlink()
    tools = tmp_path / "tools"  # what the wrapper needs before its check, and no socat
    tools.mkdir()
    for tool in ("bash", "dirname"):
        (tools / tool).symlink_to(shutil.which(tool))
    result, args = fake_systemd_run("python", PATH=f"{tmp_path / 'bin'}:{tools}")
    assert result.returncode == 1
    assert "socat not found" in result.stderr
    assert args == []


def test_the_in_jail_part_refuses_to_run_with_a_network():
    # A namespace of the test's own with one interface besides lo: the same on the host and
    # inside the app's jail, where pytest -m unit runs too.
    script = 'ip link add hm-extra type dummy && exec "$@"'
    command = ["unshare", "--map-root-user", "--net", "bash", "-c", script, "bash"]
    result = subprocess.run(  # noqa: S603 (fixed argv)
        [*command, str(WRAPPER), "--in-jail", "true"],
        env={"PATH": "/usr/sbin:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 1
    assert "not in the network jail" in result.stderr


# --- the read-only file system (security audit F1, user decision P6, 2026-11-14) ---------


@pytest.fixture
def checkout(tmp_path):
    """A checkout of the wrapper alone, in a tree the test can open and close; its modes are
    given back at the end so the tree can be removed."""
    root = tmp_path / "checkout"
    here = root / "deploy" / "devbox"
    here.mkdir(parents=True)
    (root / "app" / "backend").mkdir(parents=True)
    (root / "var").mkdir(mode=0o700)
    shutil.copy2(WRAPPER, here / WRAPPER.name)
    yield root
    for path in (root, here, root / "var", *(root / state for state in HOST_STATE)):
        if path.exists() and not path.is_symlink():
            path.chmod(0o755)


def run_inside(checkout):
    """The wrapper's part inside the jail, in a network namespace of the test's own with only
    lo, as the user (not root of the namespace, so the file modes count)."""
    command = ["unshare", "--map-current-user", "--net"]
    wrapper = checkout / "deploy" / "devbox" / WRAPPER.name
    return subprocess.run(  # noqa: S603 (fixed argv)
        [*command, "/bin/bash", str(wrapper), "--in-jail", "true"],
        env={"PATH": "/usr/sbin:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_the_in_jail_part_refuses_to_run_with_a_writable_checkout(checkout):
    result = run_inside(checkout)
    assert result.returncode == 1
    assert "not in the read-only jail" in result.stderr
    assert f"{checkout} is writable" in result.stderr


def test_the_in_jail_part_refuses_to_run_when_var_is_not_writable(checkout):
    for path in (checkout, checkout / "deploy" / "devbox", checkout / "var"):
        path.chmod(0o555)
    result = run_inside(checkout)
    assert result.returncode == 1
    assert f"{checkout}/var is not writable in the jail" in result.stderr


def test_the_in_jail_part_refuses_to_run_when_host_state_is_writable(checkout):
    (checkout / "var" / "neo4j").mkdir()
    for path in (checkout, checkout / "deploy" / "devbox"):
        path.chmod(0o555)
    result = run_inside(checkout)
    assert result.returncode == 1
    assert f"{checkout}/var/neo4j is writable" in result.stderr


def read_only_checkout(checkout):
    """The checkout and each host-side record read-only, var/ writable: as the jail has it."""
    for state in HOST_STATE:
        (checkout / state).mkdir()
        (checkout / state).chmod(0o555)
    for path in (checkout, checkout / "deploy" / "devbox"):
        path.chmod(0o555)


def test_the_in_jail_part_refuses_to_run_when_host_state_is_missing(checkout):
    """A missing host-side record could be made in the jail, writable: hugin-jail makes each
    one before the unit starts, and the part inside refuses to run without it."""
    read_only_checkout(checkout)
    (checkout / "var" / "check-embed-router").rmdir()
    result = run_inside(checkout)
    assert result.returncode == 1
    assert f"{checkout}/var/check-embed-router is missing" in result.stderr


def test_the_in_jail_part_runs_with_the_checkout_alone_in_its_parent(checkout):
    """The positive control of the checks above and below: a read-only checkout and host-side
    records, var/ writable, nothing beside it (pytest's tmp_path holds the checkout alone)."""
    read_only_checkout(checkout)
    result = run_inside(checkout)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("signal", "code"), [("TERM", 143), ("INT", 130), ("HUP", 129)])
def test_a_command_stopped_by_a_signal_from_outside_is_not_a_clean_exit(checkout, signal, code):
    """systemd counts a main process killed by TERM, HUP, INT or PIPE as a clean exit, so a unit
    stopped from outside reported 0 for a suite that never finished (review F2, 2026-11-17).
    The command signals the wrapper, as systemctl stop does, and ends; the wrapper must exit
    with the shell's code for the signal, not die of it."""
    read_only_checkout(checkout)
    wrapper = checkout / "deploy" / "devbox" / WRAPPER.name
    result = subprocess.run(  # noqa: S603 (fixed argv)
        [
            *["unshare", "--map-current-user", "--net", "/bin/bash", str(wrapper), "--in-jail"],
            *["/bin/bash", "-c", f"kill -{signal} $PPID"],
        ],
        env={"PATH": "/usr/sbin:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == code, result.stderr


def test_the_in_jail_part_refuses_to_run_with_anything_beside_the_checkout(checkout):
    """The jail shows the checkout alone in its parent (user decision D133); what is beside
    it is counted, never named."""
    read_only_checkout(checkout)
    (checkout.parent / "another-tree").mkdir()
    (checkout.parent / ".hidden").touch()
    result = run_inside(checkout)
    assert result.returncode == 1
    assert "not in the jail's file system" in result.stderr
    assert f"{checkout.parent} holds 2 entries beside {checkout}" in result.stderr
    assert "another-tree" not in result.stderr
    assert ".hidden" not in result.stderr


@pytest.mark.skipif(not Path("/mnt").is_dir(), reason="no /mnt to bind the checkout on")
@pytest.mark.parametrize("args", [["true"], ["--in-jail", "true"]])
def test_the_wrapper_refuses_a_checkout_directly_under_the_root(checkout, args):
    """Its parent would be / itself, which cannot be hidden. The checkout is bound on /mnt in
    a mount namespace of the test's own (gone with the process), as root of its own user
    namespace."""
    script = 'mount --bind "$1" /mnt && shift && exec /bin/bash /mnt/deploy/devbox/hugin-jail "$@"'
    command = ["unshare", "--map-root-user", "--mount", "bash", "-c", script, "bash"]
    result = subprocess.run(  # noqa: S603 (fixed argv)
        [*command, str(checkout), *args],
        env={"PATH": "/usr/sbin:/usr/bin:/bin", "XDG_RUNTIME_DIR": "/nonexistent"},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 1
    assert "the checkout /mnt is directly under /" in result.stderr


# --- the host-side records exist before the unit starts (SEC2 test, step SEC2b) ------------


def run_wrapper_copy(checkout, tmp_path):
    """The copied wrapper with jail.conf beside it, up to a systemd-run that lists var/ (name,
    mode, type) at the moment the unit would start, and records its arguments."""
    shutil.copy2(DEVBOX / "jail.conf", checkout / "deploy" / "devbox" / "jail.conf")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    seen = tmp_path / "seen"
    args_file = tmp_path / "args"
    fake = bin_dir / "systemd-run"
    fake.write_text(
        "#!/bin/bash\n"
        f'printf "%s\\0" "$@" > {args_file}\n'
        f'cd {checkout} && stat -c "%n %a %F" var/* > {seen}\n'
    )
    fake.chmod(0o755)
    (bin_dir / "socat").write_text(FAKE_SOCAT)
    (bin_dir / "socat").chmod(0o755)
    (bin_dir / "systemctl").write_text("#!/bin/bash\n")
    (bin_dir / "systemctl").chmod(0o755)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    wrapper = checkout / "deploy" / "devbox" / WRAPPER.name
    result = subprocess.run(  # noqa: S603 (our wrapper's copy, fixed argv)
        [str(wrapper), "true"],
        env={"PATH": f"{bin_dir}:/usr/bin:/bin", "XDG_RUNTIME_DIR": str(runtime)},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    args = args_file.read_text().split("\0")[:-1] if args_file.exists() else []
    listed = seen.read_text().splitlines() if seen.exists() else []
    return result, args, listed


def test_the_wrapper_makes_each_missing_host_side_record_before_the_unit_starts(checkout, tmp_path):
    """With ReadOnlyPaths=- systemd skipped a missing one, and a jailed process could make it
    writable (SEC2 test). Made on the host, mode 0700; one that exists keeps its mode."""
    (checkout / "var" / "neo4j").mkdir(mode=0o750)
    (checkout / "var" / "neo4j").chmod(0o750)
    result, args, listed = run_wrapper_copy(checkout, tmp_path)
    assert result.returncode == 0, result.stderr
    expected = {"var/neo4j 750 directory"}
    expected |= {f"{state} 700 directory" for state in HOST_STATE if state != "var/neo4j"}
    assert set(listed) == expected
    read_only = [p for p in option_values(args, "-p") if p.startswith("ReadOnlyPaths=")]
    # No leading -: a path systemd cannot find stops the unit instead of being skipped.
    assert read_only == [f"ReadOnlyPaths={checkout}/{state}" for state in HOST_STATE]


@pytest.mark.parametrize("kind", ["link", "file"])
def test_the_wrapper_refuses_a_host_side_record_that_is_not_a_directory(checkout, tmp_path, kind):
    """A symbolic link there would send the host's tools where it points; a file is not a
    record the jail can be kept off."""
    target = checkout / "var" / "check-embed-router"
    if kind == "link":
        (tmp_path / "elsewhere").mkdir()
        target.symlink_to(tmp_path / "elsewhere")
    else:
        target.touch()
    result, args, _ = run_wrapper_copy(checkout, tmp_path)
    assert result.returncode == 1
    assert f"{target} is" in result.stderr
    assert args == []
