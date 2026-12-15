"""Package 0.7: the network cut of the hugin_poc stack, checked for real without root.

The rule script runs with the real iptables in a network namespace of the test's own
(``unshare --map-root-user --net``), where it is root. Real packets go between namespaces
that stand in for a stack container on ``br-hugin-poc``, a container on another bridge, and
the outside, with the namespace itself as the host. Nothing reaches the machine's own
network. Each probe runs once with no rules (the positive control: the path is open) and
once with the cut. What the installed unit does on devbox is checked live and logged.
"""

import os
import re
import shutil
import signal
import subprocess
from pathlib import Path

import pytest

from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

DEVBOX = REPO_ROOT / "deploy" / "devbox"
FIREWALL = DEVBOX / "hugin-poc-firewall"
UNIT = DEVBOX / "hugin-poc-firewall.service"
INSTALLER = DEVBOX / "install-hugin-poc-firewall.sh"
NS_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"

# Runs as root of its own user and network namespace. Containers are network namespaces held
# open by a sleep, wired to the host namespace with veth pairs. DOCKER-USER is made the way
# Docker makes it, entered from FORWARD.
TOPOLOGY = r"""
set -euo pipefail
firewall=$1
sysctl -qw net.ipv4.ip_forward=1
ip link set lo up
# 120 s, not longer than the test needs: a holder that nobody kills ends by itself.
spawn() { unshare --net sleep 120 >/dev/null 2>&1 & echo $!; }
ns() { local pid=$1; shift; nsenter -n -t "$pid" "$@"; }
A=$(spawn); B=$(spawn); U=$(spawn)
SERVERS=()
trap 'kill $A $B $U "${SERVERS[@]}" 2>/dev/null || true' EXIT
for _ in $(seq 50); do
  [[ "$(readlink /proc/$A/ns/net)" != "$(readlink /proc/self/ns/net)" &&
     "$(readlink /proc/$U/ns/net)" != "$(readlink /proc/self/ns/net)" &&
     "$(readlink /proc/$B/ns/net)" != "$(readlink /proc/self/ns/net)" ]] && break
  sleep 0.05
done
bridge() { ip link add "$1" type bridge; ip addr add "$2" dev "$1"; ip link set "$1" up; }
wire() {  # bridge|none pid host-side-name address/24 gateway
  ip link add "$3" type veth peer name eth0 netns "$2"
  [[ "$1" == none ]] || ip link set "$3" master "$1"
  ip link set "$3" up
  ns "$2" ip link set lo up
  ns "$2" ip addr add "$4" dev eth0
  ns "$2" ip link set eth0 up
  ns "$2" ip route add default via "$5"
}
bridge br-hugin-poc 10.66.0.1/24
bridge br-other 10.77.0.1/24
wire br-hugin-poc "$A" vA 10.66.0.2/24 10.66.0.1
wire br-other "$B" vB 10.77.0.2/24 10.77.0.1
wire none "$U" vU 10.99.0.2/24 10.99.0.1
ip addr add 10.99.0.1/24 dev vU
iptables -w -N DOCKER-USER
iptables -w -A FORWARD -j DOCKER-USER

serve() {  # pid address port
  # nsenter runs directly as the background job, so $! is the server (after exec) and the
  # trap can kill it; timeout bounds it when the trap does not run. --foreground keeps it in
  # the script's process group, where the group kill of in_namespace reaches it.
  nsenter -n -t "$1" timeout --foreground 120 python3 -I -c "
import socket, threading
def tcp():
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(('$2', $3)); s.listen(16)
    while True: s.accept()[0].close()
def udp():
    s = socket.socket(type=socket.SOCK_DGRAM); s.bind(('$2', $3))
    while True:
        data, peer = s.recvfrom(64); s.sendto(data, peer)
threading.Thread(target=udp, daemon=True).start(); tcp()
" >/dev/null 2>&1 &
  SERVERS+=($!)
}
serve "$A" 10.66.0.2 5432
serve "$U" 10.99.0.2 53
PROBE='
import socket, sys
kind, host, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
s = socket.socket(type=socket.SOCK_STREAM if kind == "tcp" else socket.SOCK_DGRAM)
s.settimeout(1.0)
if kind == "udp":
    # icmp-net-unreachable is a soft error to Linux: a UDP socket sees it only with
    # IP_RECVERR (11), which the socket module of Python 3.12 does not name.
    s.setsockopt(socket.IPPROTO_IP, 11, 1)
try:
    s.connect((host, port))
    if kind == "udp":
        s.send(b"ping"); s.recv(64)
    print("open")
except TimeoutError:
    print("timeout")
except OSError as e:
    print(e.strerror)
'
probe() { python3 -I -c "$PROBE" "$@"; }
# Wait until both servers answer, so the open run measures the path, not the start.
for _ in $(seq 50); do
  [[ "$(ns "$A" python3 -I -c "$PROBE" tcp 10.66.0.2 5432)" == open &&
     "$(ns "$U" python3 -I -c "$PROBE" tcp 10.99.0.2 53)" == open ]] && break
  sleep 0.1
done

run() {
  echo "$1 tcp_out $(ns "$A" python3 -I -c "$PROBE" tcp 10.99.0.2 53)"
  echo "$1 udp_out $(ns "$A" python3 -I -c "$PROBE" udp 10.99.0.2 53)"
  echo "$1 other_bridge_in $(ns "$B" python3 -I -c "$PROBE" tcp 10.66.0.2 5432)"
  echo "$1 outside_in $(ns "$U" python3 -I -c "$PROBE" tcp 10.66.0.2 5432)"
  echo "$1 host_in $(probe tcp 10.66.0.2 5432)"
}
run open
"$firewall" apply >/dev/null
# The rules match the name: a bridge made after them, as Docker makes it at the stack's
# first start, is cut off too.
ip link del br-hugin-poc
bridge br-hugin-poc 10.66.0.1/24
ip link set vA master br-hugin-poc
run cut
iptables -w -n -v -x -L HUGIN-POC | awk 'NR > 2 { print "count", $3, $1 }'
"""


def tool(name: str) -> str:
    path = shutil.which(name, path=NS_PATH)
    if path is None:
        pytest.fail(f"{name} not found: the cut is tested in a namespace of the test's own")
    return path


def in_namespace(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Run a bash script as root of a fresh user and network namespace."""
    command = [tool("unshare"), "--map-root-user", "--net", tool("bash"), "-c", script]
    # A session of its own, so that on a timeout or an interrupt the whole process group (the
    # script, its servers and its sleeps) is killed, not only the shell. The jail forbids a
    # pid namespace with its own /proc, so this is the way that works there too.
    with subprocess.Popen(  # noqa: S603 (fixed programs, arguments from the tests)
        [*command, "bash", *args],
        env={"PATH": NS_PATH},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=60)
        except BaseException:
            os.killpg(process.pid, signal.SIGKILL)
            raise
        return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)


@pytest.fixture(scope="module")
def cut():
    """``{(run, probe): result}`` and the packet count of each rule target, cut run."""
    result = in_namespace(TOPOLOGY, str(FIREWALL))
    assert result.returncode == 0, result.stderr
    probes, counts = {}, {}
    for line in result.stdout.splitlines():
        first, second, third = line.split(" ", 2)
        if first == "count":
            counts[second] = counts.get(second, 0) + int(third)
        else:
            probes[(first, second)] = third
    return probes, counts


PROBES = ["tcp_out", "udp_out", "other_bridge_in", "outside_in", "host_in"]


@pytest.mark.parametrize("probe", PROBES)
def test_every_path_is_open_without_the_cut(cut, probe):
    """The positive control: what the cut closes is a real path."""
    probes, _ = cut
    assert probes[("open", probe)] == "open"


@pytest.mark.parametrize("probe", ["tcp_out", "udp_out"])
def test_the_stack_gets_network_unreachable_going_out(cut, probe):
    """What a container sees with the network off."""
    probes, _ = cut
    assert probes[("cut", probe)] == "Network is unreachable"


@pytest.mark.parametrize("probe", ["other_bridge_in", "outside_in"])
def test_nothing_from_outside_the_bridge_reaches_the_stack(cut, probe):
    probes, _ = cut
    assert probes[("cut", probe)] == "timeout"


def test_the_host_still_reaches_the_stack(cut):
    """docker-proxy connects from the host, outside FORWARD: the published ports stay usable."""
    probes, _ = cut
    assert probes[("cut", "host_in")] == "open"


def test_each_refused_attempt_is_counted_after_its_log_rule(cut):
    _, counts = cut
    assert counts["REJECT"] >= 2  # tcp and udp out
    assert counts["DROP"] >= 2  # one per inbound probe, SYN retries on top
    assert counts["LOG"] >= counts["REJECT"]


DOCKER_USER = """
iptables -w -N DOCKER-USER
iptables -w -A FORWARD -j DOCKER-USER
iptables -w -N DOCKER-LAN-GUARD
iptables -w -A DOCKER-USER -j DOCKER-LAN-GUARD
iptables -w -A DOCKER-USER -j RETURN
"""


def test_apply_is_idempotent_and_leaves_other_rules_alone():
    result = in_namespace(DOCKER_USER + '"$1" apply && "$1" apply && iptables -w -S', str(FIREWALL))
    assert result.returncode == 0, result.stderr
    rules = result.stdout.splitlines()
    assert len([r for r in rules if r.startswith("-A HUGIN-POC ")]) == 4
    jumps = [r for r in rules if r.endswith("-j HUGIN-POC")]
    assert sorted(jumps) == [
        "-A DOCKER-USER -i br-hugin-poc -j HUGIN-POC",
        "-A DOCKER-USER -o br-hugin-poc -j HUGIN-POC",
    ]
    assert "-A DOCKER-USER -j DOCKER-LAN-GUARD" in rules
    # The jumps come before Docker's RETURN, or they would never be reached.
    assert rules.index(jumps[0]) < rules.index("-A DOCKER-USER -j RETURN")
    assert rules.index(jumps[1]) < rules.index("-A DOCKER-USER -j RETURN")


@pytest.mark.parametrize(
    "rule",
    [
        "-i br-hugin-poc ! -o br-hugin-poc -j REJECT --reject-with icmp-net-unreachable",
        "! -i br-hugin-poc -o br-hugin-poc -j DROP",
    ],
)
def test_the_chain_refuses_every_packet_not_only_new_ones(rule):
    """A connection opened before the rules (a Docker restart) is cut too."""
    result = in_namespace(DOCKER_USER + '"$1" apply && iptables -w -S HUGIN-POC', str(FIREWALL))
    assert f"-A HUGIN-POC {rule}" in result.stdout.splitlines()


def test_remove_takes_out_only_its_own_chain_and_jumps():
    script = DOCKER_USER + '"$1" apply >/dev/null && "$1" remove && iptables -w -S'
    result = in_namespace(script, str(FIREWALL))
    assert result.returncode == 0, result.stderr
    assert "HUGIN-POC" not in result.stdout.replace("hugin-poc-firewall: HUGIN-POC removed", "")
    assert "-A DOCKER-USER -j DOCKER-LAN-GUARD" in result.stdout
    assert "-A DOCKER-USER -j RETURN" in result.stdout


def test_apply_refuses_without_docker_user():
    result = in_namespace('"$1" apply', str(FIREWALL))
    assert result.returncode == 1
    assert "no DOCKER-USER chain" in result.stderr
    assert "HUGIN-POC" not in in_namespace('"$1" apply; iptables -w -S', str(FIREWALL)).stdout


def test_the_check_fails_on_a_jump_added_twice():
    script = (
        DOCKER_USER
        + '"$1" apply >/dev/null && iptables -w -I DOCKER-USER -i br-hugin-poc -j HUGIN-POC'
        + ' && "$1" status'
    )
    result = in_namespace(script, str(FIREWALL))
    assert result.returncode == 1
    assert "check failed" in result.stderr


def test_apply_fails_when_it_cannot_leave_the_rules_as_wanted():
    """A jump doubled by hand stays (apply only adds missing ones), so apply must say so."""
    script = (
        DOCKER_USER
        + "iptables -w -N HUGIN-POC"
        + " && iptables -w -I DOCKER-USER -i br-hugin-poc -j HUGIN-POC"
        + " && iptables -w -I DOCKER-USER -i br-hugin-poc -j HUGIN-POC"
        + ' && "$1" apply'
    )
    result = in_namespace(script, str(FIREWALL))
    assert result.returncode == 1
    assert "check failed" in result.stderr


def test_the_check_fails_on_a_missing_rule():
    script = DOCKER_USER + '"$1" apply >/dev/null && iptables -w -D HUGIN-POC 4 && "$1" status'
    result = in_namespace(script, str(FIREWALL))
    assert result.returncode == 1
    assert "3 rules in HUGIN-POC (want 4)" in result.stderr


def test_wait_returns_once_docker_user_exists():
    script = '( sleep 1; iptables -w -N DOCKER-USER ) & "$1" wait && iptables -w -S DOCKER-USER'
    result = in_namespace(script, str(FIREWALL))
    assert result.returncode == 0, result.stderr
    assert "-N DOCKER-USER" in result.stdout


@pytest.mark.parametrize("path", [FIREWALL, INSTALLER])
def test_scripts_refuse_to_run_without_root(path):
    result = subprocess.run(  # noqa: S603 (our script)
        [tool("bash"), str(path), "status"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 1
    assert re.search(r"root|sudo", result.stderr)


def unit_settings():
    settings = []
    for line in UNIT.read_text().splitlines():
        if line and not line.startswith(("#", "[")):
            key, _, value = line.partition("=")
            settings.append((key, value))
    return settings


@pytest.mark.parametrize(
    "setting",
    [
        ("After", "docker.service"),
        ("PartOf", "docker.service"),
        ("WantedBy", "docker.service"),
        ("Type", "oneshot"),
        ("TimeoutStartSec", "180"),
        ("ExecStartPre", "/usr/local/sbin/hugin-poc-firewall wait"),
        ("ExecStart", "/usr/local/sbin/hugin-poc-firewall apply"),
    ],
)
def test_the_unit_waits_for_docker_user_and_follows_docker(setting):
    assert setting in unit_settings()


def test_stopping_the_unit_leaves_the_cut_in_place():
    assert not [key for key, _ in unit_settings() if key == "ExecStop"]


def test_the_installer_installs_the_files_next_to_it():
    text = INSTALLER.read_text()
    for name in ("hugin-poc-firewall", "hugin-poc-firewall.service"):
        assert f'"$here/{name}"' in text
        assert (DEVBOX / name).exists()


@pytest.mark.parametrize("path", [FIREWALL, INSTALLER])
def test_the_scripts_are_executable(path: Path):
    assert os.access(path, os.X_OK)
