"""Step SEC2b: ``scripts/explorer-view.sh``, the explorer in Brave on devbox (user decision
D149), checked with fakes: an explorer API that serves HTTP on the user's unix socket, and a
Brave that records how it was started. Each run is in a network namespace of the test's own
(``unshare --map-root-user --net``, only ``lo``), so the bridge's TCP port never opens on the
machine and nothing reaches its network.

The real run (the API in the jail, the real bridge, curl through it) is checked by hand:
``scripts/explorer-view.sh RUN_ID --no-browser`` (the step's log); Brave itself is the
user's visual check.
"""

import os
import shutil
import signal as signals
import subprocess
from pathlib import Path

import pytest

from hugin.core.config import REPO_ROOT
from tests.api_runs import explorer_run_id

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        not all(shutil.which(tool) for tool in ("unshare", "socat", "ss", "curl", "ip")),
        reason="needs unshare, socat, ss, curl and ip",
    ),
]

VIEW = REPO_ROOT / "scripts" / "explorer-view.sh"
RUN_ID = explorer_run_id()
PORT = 54680
BRAVE_LINE = "BRAVE=/usr/bin/brave-browser\n"

# The API: HTTP on the socket explorer-api.sh's bridge listens on, each request's path and Host
# header recorded; it removes the socket and records the signal that stops it.
FAKE_SERVER = """
import http.server, os, signal, socketserver, sys

sock, record = sys.argv[1], sys.argv[2]


def note(line):
    with open(record, "a") as f:
        f.write(line + "\\n")


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        note(f"GET {self.path} host={self.headers['Host']}")
        body = b'{"status":"ok"}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

    def address_string(self):
        return "unix"


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def stop(signum, frame):
    note(f"stopped {signal.Signals(signum).name}")
    os.unlink(sock)
    os._exit(0)


signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
Server(sock, Handler).serve_forever()
"""

# What the view script runs as scripts/explorer-api.sh RUN_ID --port PORT.
FAKE_API = """#!/bin/bash
echo "$*" >> "$FAKE_RECORD.api-args"
exec python3 -I "$FAKE_SERVER" "$XDG_RUNTIME_DIR/hugin-api-$3.sock" "$FAKE_RECORD"
"""

# Brave: records its pid, its arguments and its profile's mode, writes into the profile, loads
# the page's health through the bridge, then closes by itself or stays until it is stopped.
FAKE_BRAVE = """#!/bin/bash
echo "$$" > "$FAKE_RECORD.brave-pid"
printf '%s\\n' "$@" > "$FAKE_RECORD.brave-args"
for a; do case $a in --user-data-dir=*) profile=${a#*=};; esac; done
stat -c '%a' "$profile" > "$FAKE_RECORD.brave-profile-mode"
touch "$profile/Local State"
curl -s -w ' %{http_code}' "${@: -1}api/health" > "$FAKE_RECORD.brave-saw"
[[ "$FAKE_BRAVE" == close ]] && exit 0
exec sleep 300
"""

# Inside the namespace: lo up, the view script in a process group of its own (so SIGINT is
# not ignored), the page's health through the bridge while it runs, then the stop: Enter, a
# signal, or none (the fake Brave closes by itself).
DRIVER = r"""
set -u
# Enter into a script that has already ended (a refusal) must not end the driver.
trap '' PIPE
view="$1" out="$2" how="$3"
shift 3
ip link set lo up
mkfifo "$out.in"
set -m
"$view" "$@" <"$out.in" >"$out" 2>&1 &
pid=$!
set +m
exec 3>"$out.in"
for _ in $(seq 150); do
  grep -q 'page:' "$out" && break
  kill -0 "$pid" 2>/dev/null || break
  sleep 0.1
done
if [[ "$how" != close ]]; then
  curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:54680/api/health" \
    > "$out.curl"
fi
ss -ltnH 'sport = :54680' | wc -l > "$out.during"
case "$how" in
  enter) echo >&3 || true ;;
  INT | TERM) kill "-$how" "$pid" ;;
esac
wait "$pid"
echo $? > "$out.status"
ss -ltnH 'sport = :54680' | wc -l > "$out.after"
"""


class Run:
    def __init__(self, tmp_path, result):
        self.tmp_path = tmp_path
        self.result = result
        self.out = tmp_path / "out"

    def read(self, suffix=""):
        path = Path(f"{self.out}{suffix}")
        return path.read_text() if path.exists() else ""

    def record(self, suffix=""):
        path = self.tmp_path / f"record{suffix}"
        return path.read_text() if path.exists() else ""

    @property
    def status(self):
        return int(self.read(".status"))


def sweep(tmp_path):
    """Kill whatever still runs from this test's directory (a failed or timed-out run leaves
    the script, the fake API and the bridge's socat behind)."""
    needle = str(tmp_path).encode()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if needle in (proc / "cmdline").read_bytes():
                os.kill(int(proc.name), signals.SIGKILL)
        except OSError:
            continue


@pytest.fixture
def view(tmp_path):
    """A copy of the view script with the fake Brave in place of /usr/bin/brave-browser, the
    fake explorer-api.sh beside it, and a runner in a network namespace of its own."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    text = VIEW.read_text()
    assert text.count(BRAVE_LINE) == 1
    brave = tmp_path / "brave"
    copy = scripts / VIEW.name
    copy.write_text(text.replace(BRAVE_LINE, f"BRAVE={brave}\n"))
    for path, content in ((scripts / "explorer-api.sh", FAKE_API), (brave, FAKE_BRAVE)):
        path.write_text(content)
        path.chmod(0o755)
    copy.chmod(0o755)
    server = tmp_path / "server.py"
    server.write_text(FAKE_SERVER)
    runtime = tmp_path / "runtime"
    runtime.mkdir(mode=0o700)
    env = {
        "PATH": "/usr/sbin:/usr/bin:/bin",
        "XDG_RUNTIME_DIR": str(runtime),
        "FAKE_SERVER": str(server),
        "FAKE_RECORD": str(tmp_path / "record"),
    }

    def run(how, *args, **extra):
        command = ["unshare", "--map-root-user", "--net", "bash", "-c", DRIVER, "driver"]
        try:
            result = subprocess.run(  # noqa: S603 (fixed argv, our scripts)
                [*command, str(copy), str(tmp_path / "out"), how, *args],
                env={**env, **extra},
                capture_output=True,
                text=True,
                check=False,
                timeout=90,
                # A test process started as a background job or under nohup ignores SIGINT,
                # and bash cannot undo that for its children: the script would never see the
                # Ctrl-C the driver sends. Start the driver with the default disposition.
                preexec_fn=lambda: signals.signal(signals.SIGINT, signals.SIG_DFL),
            )
        finally:
            sweep(tmp_path)
        return Run(tmp_path, result)

    run.runtime = runtime
    run.copy = copy
    return run


def assert_nothing_left(view, run):
    assert run.read(".after").strip() == "0", "a listener on 54680 is left"
    assert list(view.runtime.iterdir()) == [], "the socket, the profile or the logs are left"
    assert "stopped SIGINT" in run.record(), "the API was not stopped as a Ctrl-C stops it"


def test_the_bridge_reaches_the_api_on_its_socket_and_enter_stops_everything(view):
    run = view("enter", RUN_ID, "--no-browser")
    assert run.status == 0, run.read()
    assert run.record(".api-args").split() == [RUN_ID, "--port", str(PORT)]
    assert run.read(".curl") == "200"
    assert run.read(".during").strip() == "1"
    # Through the bridge the browser's Host header reaches the API as it was sent: the API's
    # trusted-host check takes 127.0.0.1 with any port.
    assert f"GET /api/health host=127.0.0.1:{PORT}" in run.record()
    output = run.read()
    assert "every local account" in output
    assert "D149" in output
    assert f"page: http://127.0.0.1:{PORT}/" in output
    assert_nothing_left(view, run)


@pytest.mark.parametrize(("signal", "status"), [("INT", 130), ("TERM", 143)])
def test_ctrl_c_or_a_stop_signal_closes_the_bridge_and_stops_the_api(view, signal, status):
    run = view(signal, RUN_ID, "--no-browser")
    assert run.status == status, run.read()
    assert run.read(".curl") == "200"
    assert_nothing_left(view, run)


def test_brave_gets_a_fresh_profile_and_its_closing_stops_everything(view):
    run = view("close", RUN_ID, DISPLAY=":99", FAKE_BRAVE="close")
    assert run.status == 0, run.read()
    assert "Brave closed" in run.read()
    args = run.record(".brave-args").splitlines()
    assert args[-1] == f"http://127.0.0.1:{PORT}/"
    (profile,) = [arg.removeprefix("--user-data-dir=") for arg in args if "user-data-dir" in arg]
    assert Path(profile).parent.parent == view.runtime
    assert Path(profile).parent.name.startswith("hugin-view.")
    assert f"--disk-cache-dir={profile}/cache" in args
    for flag in (
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-sync",
        "--password-store=basic",
        "--disable-background-networking",
        "--disable-component-update",
        "--no-pings",
    ):
        assert flag in args
    assert run.record(".brave-profile-mode").strip() == "700"
    assert run.record(".brave-saw") == '{"status":"ok"} 200'
    assert not Path(profile).exists()
    assert_nothing_left(view, run)


def test_enter_stops_brave_too_and_removes_its_profile(view):
    run = view("enter", RUN_ID, DISPLAY=":99", FAKE_BRAVE="stay")
    assert run.status == 0, run.read()
    pid = int(run.record(".brave-pid"))
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert run.record(".brave-saw").endswith(" 200")
    assert_nothing_left(view, run)


@pytest.mark.parametrize(
    "args", [(), ("latest",), ("../x",), (RUN_ID, "--browser"), (RUN_ID, "--no-browser", "x")]
)
def test_it_refuses_anything_but_a_run_id_and_no_browser(view, args):
    run = view("enter", *args)
    assert run.status == 64
    assert run.record(".api-args") == ""
    assert list(view.runtime.iterdir()) == []


def test_without_a_display_it_starts_nothing(view):
    run = view("enter", RUN_ID)
    assert run.status == 1
    assert "no display" in run.read()
    assert run.record(".api-args") == ""
    assert list(view.runtime.iterdir()) == []


def test_it_refuses_while_another_api_holds_the_socket(view):
    (view.runtime / f"hugin-api-{PORT}.sock").touch()
    run = view("enter", RUN_ID, "--no-browser")
    assert run.status == 1
    assert "exists already" in run.read()
    assert run.record(".api-args") == ""


def test_the_bridge_listens_on_loopback_and_the_command_fits_a_line():
    text = VIEW.read_text()
    assert '"TCP-LISTEN:$PORT,bind=127.0.0.1,reuseaddr,fork"' in text
    assert f"PORT={PORT}" in text
    assert len(f"scripts/explorer-view.sh {RUN_ID} --no-browser") < 65
    assert os.access(VIEW, os.X_OK)
