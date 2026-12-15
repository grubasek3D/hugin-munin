"""Package 0.5: the network jail on devbox, checked from inside it; since 2026-11-14 also its
read-only file system (security audit F1, user decision P6); since 2026-11-15 the empty parent
of the checkout (user decision D133) and the devices and kernel tunables (SA2 G2, D135); since
2026-12-12 the user namespace, the socket families and the core limit (user decision 11),
since 2026-12-13 without AF_INET6 (user decision D200).

Runs only in the jail (``deploy/devbox/jail.conf``); outside it every test fails before it
touches the network:

    deploy/devbox/hugin-jail pytest -m egress

The model check needs the jailed router (``home-llm-router-jail.service``).
"""

import errno
import os
import platform
import resource
import signal
import socket
import stat
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import pytest

from hugin.calllog import JsonlCallLog
from hugin.core.config import Settings

pytestmark = pytest.mark.egress

# Local sockets of daemons that would act on the network for a process that reaches them.
# A path-based unix socket crosses network namespaces, so the jail must hide each one.
DAEMON_SOCKETS = (
    "/run/docker.sock",
    "/var/run/docker.sock",
    "/run/dbus/system_bus_socket",
    f"/run/user/{os.getuid()}/bus",
    "/run/avahi-daemon/socket",
    "/run/systemd/resolve/io.systemd.Resolve",
    f"/run/user/{os.getuid()}/gnupg/S.dirmngr",
)


def network_interfaces():
    # /proc/self/net/dev shows this process's network namespace, whoever mounted /sys.
    lines = Path("/proc/self/net/dev").read_text().splitlines()[2:]
    return sorted(line.split(":")[0].strip() for line in lines)


def model_sockets():
    return [
        Path(entry.removeprefix("unix:"))
        for entry in Settings().egress_allow
        if entry.startswith("unix:")
    ]


def bridged_ports():
    """Loopback ports on the allow-list: hugin-jail bridges each one into the jail."""
    return [
        int(entry.rpartition(":")[2])
        for entry in Settings().egress_allow
        if entry.startswith("127.0.0.1:")
    ]


def bridge_sockets():
    return [Path(f"/run/hugin/ports/{port}.sock") for port in bridged_ports()]


@pytest.fixture(autouse=True)
def inside_the_jail():
    """Fail before any probe when the run is not jailed: the probes would reach out."""
    if network_interfaces() != ["lo"]:
        pytest.fail("not in the network jail: run through deploy/devbox/hugin-jail")


def test_the_only_network_interface_is_loopback():
    assert network_interfaces() == ["lo"]


def test_a_tcp_connect_to_an_outside_address_has_no_route():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(5)
        with pytest.raises(OSError, match=rf"^\[Errno {errno.ENETUNREACH}\]"):
            sock.connect(("192.0.2.1", 443))


@pytest.mark.parametrize("address", [("2001:db8::1", 443), ("::1", 8081)])
def test_an_ipv6_connect_is_refused_before_it_starts(address):
    """The jail refuses AF_INET6 sockets (user decision D200), so a connection to an IPv6
    address, outside or loopback, ends at socket(2): the way an app or a library would open
    it, the literal through getaddrinfo, then a socket of the family it gives. Before D200 the
    outside address got a socket and no route (ENETUNREACH)."""
    with pytest.raises(OSError, match=rf"^\[Errno {errno.EAFNOSUPPORT}\]"):
        socket.create_connection(address, timeout=5).close()


def test_the_hosts_loopback_is_not_this_one():
    # Outside the jail the router or its bridge listens here; inside, nothing does.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(5)
        with pytest.raises(ConnectionRefusedError):
            sock.connect(("127.0.0.1", 8081))


@pytest.mark.parametrize("name", ["example.com", f"{socket.gethostname()}.local"])
def test_a_name_lookup_fails(name):
    # The .local name is answered by avahi outside the jail, without any DNS server.
    with pytest.raises(socket.gaierror):
        socket.getaddrinfo(name, 443)


@pytest.mark.parametrize("path", DAEMON_SOCKETS)
def test_daemon_sockets_are_out_of_reach(path):
    with (
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock,
        pytest.raises((FileNotFoundError, PermissionError, ConnectionRefusedError)),
    ):
        sock.connect(path)


def test_systemd_run_cannot_start_a_process_outside_the_jail():
    result = subprocess.run(
        ["/usr/bin/systemd-run", "--user", "--quiet", "--wait", "true"],
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0


def test_the_model_socket_is_the_only_socket_in_reach():
    """No socket under /run, /tmp or /home but the model's and the bridges' to the allowed
    loopback ports: a new daemon socket, a browser's or an ssh-agent's would be one more way
    out."""
    found = []
    for top in ("/run", "/tmp", "/home"):  # noqa: S108 (the jail's own /tmp is checked)
        for directory, _, files in os.walk(top):
            for name in files:
                path = Path(directory, name)
                if stat.S_ISSOCK(path.lstat().st_mode):
                    found.append(path)
    assert set(found) <= set(model_sockets()) | set(bridge_sockets())


def test_the_store_ports_are_bridged_and_nothing_else_on_loopback():
    """The graph store's and the database's ports answer in the jail (a bridge listens whether
    or not its store runs); the jail's own loopback has no other listener but these."""
    assert bridged_ports() == [54630, 54622]
    for path in bridge_sockets():
        assert path.is_socket()
    for port in bridged_ports():
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            pass
    listening = {
        int(line.split()[1].rpartition(":")[2], 16)
        for line in Path("/proc/net/tcp").read_text().splitlines()[1:]
        if line.split()[3] == "0A"
    }
    assert listening == set(bridged_ports())


# --- the read-only file system (security audit F1, user decision P6, 2026-11-14) ---------
# Probes with os.access only: nothing is written outside var/, and the user's .env is never
# opened.


def jail_checkout():
    """The checkout the jail protects, named by hugin-jail's part inside the jail. A fresh
    clone tested in the jail's own /tmp (scripts/check-fresh-install.sh) checks the checkout
    that started the jail, not itself."""
    if "JAIL_CHECKOUT" not in os.environ:
        pytest.fail("JAIL_CHECKOUT is not set: run through deploy/devbox/hugin-jail")
    return Path(os.environ["JAIL_CHECKOUT"])


# Files the host runs later with the network (the git hooks on every commit, the shared
# .venv for the gates and the tools, the jail itself, the scripts), and the trees that hold
# them.
HOST_RUNS = (
    ".",
    ".git/hooks",
    "app/backend",
    "app/backend/.venv",
    "app/backend/.venv/bin",
    "deploy/devbox",
    "scripts",
)
# State under var/ that host-side tools write and read back, or mount into a container, and
# their records (SA2 G4, user decision D137): the browser download's hash list and package
# files, the evidence of the offline checks and, since D151, of the embedder check.
# hugin-jail's HOST_STATE.
HOST_STATE = (
    "var/neo4j",
    "var/supabase-cli",
    "var/fetch",
    "var/check-supabase",
    "var/check-neo4j",
    "var/evidence-0.7",
    "var/check-embed-router",
)


@pytest.mark.parametrize("relative", HOST_RUNS)
def test_what_the_host_runs_is_not_writable(relative):
    path = jail_checkout() / relative
    assert path.exists()
    assert not os.access(path, os.W_OK)


@pytest.mark.parametrize("relative", HOST_STATE)
def test_host_side_state_under_var_is_not_writable(relative):
    assert not os.access(jail_checkout() / relative, os.W_OK)


@pytest.mark.parametrize("relative", HOST_STATE)
def test_host_side_state_is_a_read_only_mount_of_its_own(relative):
    """Each record is there before the unit starts (hugin-jail makes a missing one), so the
    read-only rule always applies: with ReadOnlyPaths=- systemd skipped a missing one and a
    jailed process could make it writable (SEC2 test). A directory, not a link, mounted
    read-only, and nothing can be made in it."""
    path = jail_checkout() / relative
    assert path.is_dir()
    assert not path.is_symlink()
    _, options = mounted_at(path)
    assert "ro" in options
    assert os.statvfs(path).f_flag & os.ST_RDONLY
    with pytest.raises(OSError, match=READ_ONLY):
        tempfile.NamedTemporaryFile(dir=path, prefix=".jail-write-").close()


READ_ONLY = "Read-only file system|Permission denied"
HOST_RUN_FILES = (
    ".git/config",
    ".git/HEAD",
    "deploy/devbox/hugin-jail",
    "deploy/devbox/jail.conf",
    "scripts/egress-run.sh",
    "app/backend/pyproject.toml",
    "app/backend/.venv/bin/pytest",
)


@pytest.mark.parametrize("relative", HOST_RUN_FILES)
def test_the_files_the_host_runs_are_not_writable_themselves(relative):
    """Not only their directories: a file mode of the user's own would otherwise be enough."""
    path = jail_checkout() / relative
    assert path.exists()
    assert not os.access(path, os.W_OK)
    with pytest.raises(OSError, match=READ_ONLY):
        path.open("ab").close()


def test_a_git_hook_cannot_be_opened_for_writing():
    hooks = jail_checkout() / ".git" / "hooks"
    hook = next((path for path in hooks.iterdir() if not path.name.endswith(".sample")), None)
    if hook is None:
        pytest.skip("this checkout has no hook installed")
    with pytest.raises(OSError, match=READ_ONLY):
        hook.open("ab").close()
    with pytest.raises(OSError, match=READ_ONLY):
        (hooks / "pre-push").open("wb").close()


@pytest.mark.parametrize("path", ["/data", "/etc", "/opt", "/usr/local", "/var", "/mnt"])
def test_the_rest_of_the_file_system_is_read_only(path):
    assert not os.access(path, os.W_OK)


def test_nothing_beside_the_checkout_can_be_created():
    with pytest.raises(OSError, match=READ_ONLY):
        (jail_checkout().parent / ".jail-write-probe").touch()


def test_the_users_env_file_is_not_writable():
    # app/backend is read-only too (above), so the file cannot be replaced either.
    assert not os.access(jail_checkout() / "app" / "backend" / ".env", os.W_OK)


def test_var_is_writable():
    var = jail_checkout() / "var"
    assert os.access(var, os.W_OK)
    with tempfile.NamedTemporaryFile(dir=var, prefix=".jail-write-") as probe:
        probe.write(b"ok")


def mounted_at(path):
    """The mount that shows at PATH: the last line of /proc/self/mountinfo for that mount
    point (a later mount over the same point hides the earlier one), as (fstype, options)."""
    found = None
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields, _, rest = line.partition(" - ")
        fields = fields.split()
        if fields[4] == str(path):
            found = (rest.split()[0], set(fields[5].split(",")))
    return found


def test_the_checkout_is_alone_in_its_parent():
    """Whatever the host holds beside the checkout is hidden without a name for it (user
    decision D133): hugin-jail mounts an empty read-only tmpfs on the parent and binds the
    checkout back, so the parent holds the checkout alone and nothing can be made there."""
    checkout = jail_checkout()
    assert list(checkout.parent.iterdir()) == [checkout]
    fstype, options = mounted_at(checkout.parent)
    assert fstype == "tmpfs"
    assert "ro" in options
    assert os.statvfs(checkout.parent).f_flag & os.ST_RDONLY


def test_dev_shm_is_the_jails_own():
    """A tmpfs that the user's service manager mounted for this jail, owned by the user; the
    host's /dev/shm belongs to root and is shared by every process on the machine."""
    shm = Path("/dev/shm").stat()  # noqa: S108 (the jail's own, checked)
    assert shm.st_uid == os.getuid() != 0
    assert not shm.st_mode & stat.S_IWOTH


def test_the_users_control_groups_are_read_only():
    """The jail's own cgroup, and so the user's tree it sits in (the model router's unit
    among them), cannot be written: no freezing, limiting or moving of other services."""
    (line,) = Path("/proc/self/cgroup").read_text().splitlines()
    own = Path("/sys/fs/cgroup", line.split(":", 2)[2].lstrip("/"))
    assert (own / "cgroup.procs").exists()
    assert not os.access(own / "cgroup.procs", os.W_OK)
    assert not os.access(own.parent / "cgroup.procs", os.W_OK)


# Devices the user may open on the host (SA2 G2, user decision D135): the camera, the sound
# card, the GPUs, the hypervisor, the radios' kill switch.
GONE_DEVICES = (
    "video*",
    "media*",
    "snd",
    "nvidia*",
    "dri",
    "kvm",
    "rfkill",
)
# The character devices of the /dev that PrivateDevices= makes; the terminals under /dev/pts
# are the host's (systemd binds devpts in), and the user's stay writable.
PSEUDO_DEVICES = {"null", "zero", "full", "random", "urandom", "tty", "ptmx"}


@pytest.mark.parametrize("pattern", GONE_DEVICES)
def test_the_hosts_devices_are_gone(pattern):
    assert list(Path("/dev").glob(pattern)) == []


def test_dev_holds_the_pseudo_devices_only():
    found = set()
    for directory, dirs, files in os.walk("/dev"):
        if directory == "/dev":
            dirs[:] = [name for name in dirs if name != "pts"]
        for name in files:
            path = Path(directory, name)
            if stat.S_ISCHR(path.lstat().st_mode):
                found.add(name)
    assert found <= PSEUDO_DEVICES
    assert {"null", "urandom"} <= found


def test_the_kernel_tunables_are_read_only():
    """/sys, every file system mounted under it (the FUSE connections among them) and
    /proc/sys cannot be written (ProtectKernelTunables=)."""
    mounts = [
        line.partition(" - ")[0].split()[4]
        for line in Path("/proc/self/mountinfo").read_text().splitlines()
    ]
    under_sys = sorted({m for m in mounts if m == "/sys" or m.startswith("/sys/")})
    directories = [m for m in under_sys if Path(m).is_dir()]
    assert "/sys" in directories
    for mount in [*directories, "/proc/sys"]:
        assert os.statvfs(mount).f_flag & os.ST_RDONLY, mount
    assert not os.access("/sys/class", os.W_OK)


def test_the_ipc_namespace_is_the_jails_own():
    # 4026531839 is the kernel's fixed inode number of the first IPC namespace, the host's.
    assert str(Path("/proc/self/ns/ipc").readlink()) != "ipc:[4026531839]"


# --- the user namespace, the socket families, core dumps (user decision 11, 2026-12-12) ----


def test_the_user_namespace_is_the_jails_own_and_maps_the_user_alone():
    """PrivateUsers= (review L5): the user's own ids mapped to themselves, nothing else, not
    even root. 4026531837 is the kernel's fixed inode number of the first user namespace."""
    assert str(Path("/proc/self/ns/user").readlink()) != "user:[4026531837]"
    assert Path("/proc/self/uid_map").read_text().split() == [str(os.getuid())] * 2 + ["1"]
    assert Path("/proc/self/gid_map").read_text().split() == [str(os.getgid())] * 2 + ["1"]


def processes_outside_the_jail():
    """The user's processes in another control group than this jail's unit: the user's
    session, the model router, the stores' tools. Read from /proc, which the jail shares."""
    own = Path("/proc/self/cgroup").read_text()
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            uid = (entry / "status").read_text().split("\nUid:")[1].split()[0]
            cgroup = (entry / "cgroup").read_text()
        except (FileNotFoundError, ProcessLookupError, IndexError):
            continue  # ended meanwhile, or a kernel thread
        if uid == str(os.getuid()) and cgroup != own:
            found.append(int(entry.name))
    return found


def test_the_users_other_processes_are_out_of_reach():
    """Same user id, another user namespace: the kernel refuses the root, the environment and
    the file descriptors of every process of the user outside the jail (review L5). Through
    /proc/PID/root the session bus, and docker.sock, would be in reach again. The positive
    control: this process's own."""
    assert all(reaches("self", what) for what in PROC_ENTRIES)
    outside = processes_outside_the_jail()
    assert outside, "no process of the user outside the jail to probe"
    reached = [(pid, what) for pid in outside for what in PROC_ENTRIES if reaches(pid, what)]
    assert reached == []


# What of another process the jail must not read: its root and working directory (the ways
# to the daemons' sockets under its /run), its environment, where its open files lead. The
# fd directory itself lists for the same user id; its links are what count.
PROC_ENTRIES = ("root", "cwd", "environ", "fd")


def reaches(pid, what):
    """Whether /proc/PID/WHAT can be read; a process that ended meanwhile is not reached."""
    path = Path(f"/proc/{pid}/{what}")
    try:
        if what == "environ":
            path.read_bytes()
        elif what == "fd":
            return any(link.readlink() for link in path.iterdir())
        else:
            next(path.iterdir(), None)
    except (PermissionError, FileNotFoundError, ProcessLookupError):
        return False
    return True


# Allowed in jail.conf (RestrictAddressFamilies=, user decisions 11 of 2026-12-12 and D200),
# with a socket type each opens with; tests/test_deploy.py pins the setting's text, these
# tests its effect.
ALLOWED_FAMILIES = (
    (socket.AF_UNIX, socket.SOCK_STREAM),
    (socket.AF_INET, socket.SOCK_STREAM),
    (socket.AF_NETLINK, socket.SOCK_RAW),
)
# Refused, and each opens (or fails otherwise) on the host without the filter.
REFUSED_FAMILIES = (
    (socket.AF_INET6, socket.SOCK_STREAM),
    (socket.AF_INET6, socket.SOCK_DGRAM),
    (socket.AF_VSOCK, socket.SOCK_STREAM),
    (socket.AF_ALG, socket.SOCK_SEQPACKET),
    (socket.AF_PACKET, socket.SOCK_RAW),
)
SOCKET_TYPES = (socket.SOCK_STREAM, socket.SOCK_DGRAM, socket.SOCK_SEQPACKET, socket.SOCK_RAW)


@pytest.mark.parametrize(("family", "kind"), ALLOWED_FAMILIES)
def test_the_jails_socket_families_open(family, kind):
    socket.socket(family, kind).close()


@pytest.mark.parametrize(("family", "kind"), REFUSED_FAMILIES)
def test_every_other_socket_family_is_refused(family, kind):
    """EAFNOSUPPORT is systemd's answer; without the filter AF_INET6, AF_VSOCK and AF_ALG
    open on devbox and AF_PACKET fails with EPERM, so the errno tells the filter apart."""
    with pytest.raises(OSError, match=rf"^\[Errno {errno.EAFNOSUPPORT}\]"):
        socket.socket(family, kind).close()


def passes_the_filter(family):
    """Whether socket(2) of FAMILY gets past the jail's filter for one of the socket types:
    it opens, or the kernel refuses it for another reason (EPERM, a type the family lacks).
    The filter answers EAFNOSUPPORT for every type of a family it refuses."""
    for kind in SOCKET_TYPES:
        try:
            socket.socket(family, kind).close()
        except OSError as exc:
            if exc.errno != errno.EAFNOSUPPORT:
                return True
        else:
            return True
    return False


def test_exactly_the_jails_families_pass_the_filter():
    """Every family number, not only the ones named above: the set that gets past socket(2)
    is the allow-list, AF_UNIX, AF_INET and AF_NETLINK, and nothing else (the kernel's
    families end well below 64, and it refuses a number past its last one by itself).

    Only behind the filter: without it, socket(2) of a family whose module is not loaded
    makes the kernel load that module, so the sweep starts after the refused families above
    show the filter is there."""
    refused = [f for f, _ in REFUSED_FAMILIES if not passes_the_filter(f)]
    assert refused == [f for f, _ in REFUSED_FAMILIES], "no family filter in this jail"
    passing = {family for family in range(64) if passes_the_filter(family)}
    assert passing == {family for family, _ in ALLOWED_FAMILIES}


# x86-64 machine code: mov eax, 20 (getpid in the 32-bit table); int 0x80; ret. Run from
# executable memory, it prints the process id where the 32-bit entry is open.
INT80_GETPID = """
import ctypes, mmap
area = mmap.mmap(-1, mmap.PAGESIZE, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
area.write(bytes.fromhex("b814000000cd80c3"))
print(ctypes.CFUNCTYPE(ctypes.c_int)(ctypes.addressof(ctypes.c_char.from_buffer(area)))())
"""


@pytest.mark.skipif(platform.machine() != "x86_64", reason="the 32-bit x86 entry")
def test_a_32_bit_system_call_is_refused():
    """SystemCallArchitectures=native: the socket filter covers the 64-bit table only, and a
    64-bit process can still enter the 32-bit one (int 0x80, socketcall(2)). seccomp ends the
    process instead; outside the jail the probe prints its process id."""
    result = subprocess.run(  # noqa: S603 (fixed argv)
        [sys.executable, "-I", "-c", INT80_GETPID],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == -signal.SIGSYS, (result.returncode, result.stdout)


def test_no_core_dump_and_no_way_to_raise_the_limit():
    assert resource.getrlimit(resource.RLIMIT_CORE) == (0, 0)
    with pytest.raises(ValueError, match="not allowed to raise maximum limit"):
        resource.setrlimit(resource.RLIMIT_CORE, (0, resource.RLIM_INFINITY))


def test_ping_reaches_the_model_over_the_socket(tmp_path):
    (socket_path,) = model_sockets()
    if not socket_path.is_socket():
        pytest.fail(f"no model socket at {socket_path}: start home-llm-router-jail")
    result = subprocess.run(  # noqa: S603 (fixed argv)
        [sys.executable, "-m", "hugin", "ping"],
        env={**os.environ, "HUGIN_CALLLOG_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "diacritics  intact" in result.stdout
    (day_file,) = tmp_path.glob("*.jsonl")
    (call,) = JsonlCallLog(tmp_path).read(date.fromisoformat(day_file.stem))
    assert call.request.endpoint == f"unix:{socket_path}"
    assert call.outcome is not None
    assert call.outcome.status == "ok"
