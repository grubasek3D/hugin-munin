"""Step EX-API: ``hugin-jail --serve PORT``, the jail's one way in, and
``scripts/explorer-api.sh``, checked without systemd (fakes on PATH record each call). Since
2026-11-15 the way in is a unix socket of the user's, mode 0600 (user decision D134, SA2 G1),
and the serving unit has no way to the model and no bridge to the graph store (D136, SA2 G3).

The real bridge is checked by ``scripts/check-explorer-api.sh`` on the host: from inside the
jail neither the host's runtime directory nor the user's service manager is in reach.
"""

import subprocess

import pytest

from hugin.core.config import REPO_ROOT
from tests.api_runs import explorer_run_id
from tests.test_deploy import (
    CHECKOUT_PROPERTIES,
    FAKE_SOCAT,
    WRAPPER,
    jail_model_socket,
    jail_settings,
    option_values,
    wrapper_array,
)

pytestmark = pytest.mark.unit

START = REPO_ROOT / "scripts" / "explorer-api.sh"
API_SOCKET = "/run/hugin/api/api.sock"
RUN_ID = explorer_run_id()


@pytest.fixture
def fakes(tmp_path):
    """systemd-run and systemctl that append their arguments (one call per line, NUL between
    arguments) and check, at the jail's run, that the API's directory exists and list the
    bridge sockets it would bind in; a socat that makes the host side's socket."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    stops = tmp_path / "stops"
    bridges = tmp_path / "bridges"
    run = bin_dir / "systemd-run"
    run.write_text(
        "#!/bin/bash\n"
        f'printf "%s\\0" "$@" >> {calls}; echo >> {calls}\n'
        "for a; do case $a in BindPaths=*:/run/hugin/api) d=${a#*=}; d=${d%%:*};;\n"
        "  BindReadOnlyPaths=*:/run/hugin/ports) b=${a#*=}; b=${b%%:*};; esac; done\n"
        f'[[ -z "$d" || -d "$d" ]] || echo "missing api dir" >> {calls}\n'
        f'[[ -z "$b" ]] || ls "$b" > {bridges}\n'
        'exit "${FAKE_EXIT:-0}"\n'
    )
    run.chmod(0o755)
    systemctl = bin_dir / "systemctl"
    systemctl.write_text(f'#!/bin/bash\nprintf "%s\\0" "$@" >> {stops}; echo >> {stops}\n')
    systemctl.chmod(0o755)
    socat = bin_dir / "socat"
    socat.write_text(FAKE_SOCAT)
    socat.chmod(0o755)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "XDG_RUNTIME_DIR": str(runtime)}

    def call(program, *args, **extra):
        result = subprocess.run(  # noqa: S603 (our scripts, arguments from the tests)
            [str(program), *args],
            env={**env, **extra},
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        return result, _records(calls), _records(stops)

    call.runtime = runtime
    call.bridges = bridges
    return call


def _records(path):
    if not path.exists():
        return []
    return [line.split("\0")[:-1] for line in path.read_text().split("\n") if line]


def serve(fakes, *command, port="54680", **extra):
    return fakes(WRAPPER, "--serve", port, *command, **extra)


def socket_properties(fakes, port="54680"):
    """What the proxy's socket unit gets: a unix socket in the user's runtime directory,
    named by the port, mode 0600, removed when the unit stops."""
    return [
        f"--socket-property=ListenStream={fakes.runtime}/hugin-api-{port}.sock",
        "--socket-property=SocketMode=0600",
        "--socket-property=RemoveOnStop=yes",
    ]


def test_serve_starts_a_socket_activated_proxy_on_a_unix_socket_of_the_users_first(fakes):
    result, calls, _ = serve(fakes, "python", "-m", "hugin", "api")
    assert result.returncode == 0, result.stderr
    proxy, jail = calls
    assert "--unit=hugin-api-bridge-54680" in proxy
    assert [a for a in proxy if a.startswith("--socket-property=")] == socket_properties(fakes)
    assert proxy[proxy.index("--") + 1 :] == ["/usr/lib/systemd/systemd-socket-proxyd", API_SOCKET]
    assert "--wait" not in proxy
    assert "--wait" in jail


def test_the_proxy_has_the_jails_walls_and_only_the_apis_directory(fakes):
    """The checkout's parent is as empty for the proxy as for the jail (D133), and the
    checkout is not bound back: the proxy needs nothing of it."""
    _, (proxy, jail), _ = serve(fakes, "python", "-m", "hugin", "api")
    runtime = str(fakes.runtime)
    walls = [
        f"{k}={v}".replace("%t", runtime)
        for k, v in jail_settings()
        if k not in ("BindReadOnlyPaths", "Environment")
    ]
    props = option_values(proxy, "-p")
    assert props[:-1] == [*walls, f"TemporaryFileSystem={REPO_ROOT.parent}:ro"]
    assert "PrivateNetwork=yes" in props
    assert not any(str(REPO_ROOT) in p for p in props)
    (api_dir,) = [p.split("=", 1)[1].split(":")[0] for p in props if p.startswith("BindRead")]
    assert props[-1] == f"BindReadOnlyPaths={api_dir}:/run/hugin/api"
    assert api_dir.startswith(f"{runtime}/hugin-api.")
    assert not any("/run/hugin/model" in p or p.startswith("Environment=") for p in props)
    assert option_values(proxy, "-E") == []
    # The jail gets the same directory, writable, for its socket.
    assert f"BindPaths={api_dir}:/run/hugin/api" in option_values(jail, "-p")


def test_serve_leaves_the_jail_run_as_without_it_but_the_way_to_the_model(fakes):
    """The jail's own properties, command and variables are those of a plain run, less the
    model router's socket directory (D136)."""
    _, (_, jail), _ = serve(fakes, "python", "-m", "hugin", "api", HUGIN_X="1")
    props = option_values(jail, "-p")
    runtime = str(fakes.runtime)
    plain = [
        f"{k}={v}".replace("%t", runtime)
        for k, v in jail_settings()
        if not (k == "BindReadOnlyPaths" and v.endswith(f":{jail_model_socket().parent}"))
    ]
    assert len(plain) == len(jail_settings()) - 1
    assert props[: len(plain) + len(CHECKOUT_PROPERTIES)] == [*plain, *CHECKOUT_PROPERTIES]
    assert sorted(option_values(jail, "-E"))[0] == "HUGIN_X"
    command = jail[jail.index("--") + 1 :]
    assert command[:3] == ["/bin/bash", str(WRAPPER), "--in-jail"]
    assert command[4:] == ["-m", "hugin", "api"]


def test_the_serving_unit_has_no_way_to_the_model_and_bridges_the_database_alone(fakes):
    """The API lists the store's ready indexes once at start and calls no model (D136, SA2
    G3): no model socket, no Bolt bridge (54630), the Postgres bridge (54622)."""
    result, (_, jail), _ = serve(fakes, "python", "-m", "hugin", "api")
    assert result.returncode == 0, result.stderr
    model_dir = str(jail_model_socket().parent)
    binds = [p for p in option_values(jail, "-p") if p.startswith("Bind")]
    assert binds
    assert not [p for p in binds if model_dir in p]
    assert fakes.bridges.read_text().split() == ["54622.sock"]
    assert wrapper_array("SERVE_PORTS") == ["54622"]
    assert wrapper_array("PORTS") == ["54630", "54622"]


def test_a_plain_run_keeps_the_model_and_both_bridges(fakes):
    result, (jail,), _ = fakes(WRAPPER, "python", "-m", "hugin", "ping")
    assert result.returncode == 0, result.stderr
    model_dir = str(jail_model_socket().parent)
    assert any(p.endswith(f":{model_dir}") for p in option_values(jail, "-p"))
    assert fakes.bridges.read_text().split() == ["54622.sock", "54630.sock"]


def test_the_callers_network_and_allow_list_settings_are_not_passed_into_the_jail(fakes):
    """jail.conf sets HUGIN_REQUIRE_NO_NETWORK and HUGIN_EGRESS_ALLOW; a value in the calling
    shell must not turn the app's network check off or widen its allow-list (security review
    L6, 2026-11-17). Other HUGIN_ variables still win over jail.conf."""
    result, (jail,), _ = fakes(
        WRAPPER,
        "true",
        HUGIN_REQUIRE_NO_NETWORK="false",
        HUGIN_EGRESS_ALLOW="203.0.113.7:443",
        HUGIN_X="1",
    )
    assert result.returncode == 0, result.stderr
    assert [e for e in option_values(jail, "-E") if e.startswith("HUGIN_")] == ["HUGIN_X"]
    assert "HUGIN_REQUIRE_NO_NETWORK of the calling shell is not passed" in result.stderr
    assert "HUGIN_EGRESS_ALLOW of the calling shell is not passed" in result.stderr
    assert "203.0.113.7" not in " ".join(jail)


def test_serve_stops_both_units_and_removes_the_directory_on_exit(fakes):
    result, calls, stops = serve(fakes, "python", FAKE_EXIT="0")
    assert result.returncode == 0
    (unit,) = [a.removeprefix("--unit=") for a in calls[1] if a.startswith("--unit=hugin-jail")]
    assert stops == [
        [
            "--user",
            "stop",
            f"{unit}.service",
            "hugin-api-bridge-54680.socket",
            "hugin-api-bridge-54680.service",
        ]
    ]
    assert list(fakes.runtime.iterdir()) == []


def test_a_proxy_that_does_not_start_stops_nothing_of_another_run(fakes):
    """systemd-run refuses a unit name in use (another --serve on that port): the wrapper fails
    and stops only its own jail unit, which never started."""
    result, calls, stops = serve(fakes, "python", FAKE_EXIT="1")
    assert result.returncode == 1
    assert f"the bridge on {fakes.runtime}/hugin-api-54680.sock did not start" in result.stderr
    assert len(calls) == 1
    assert [a for a in stops[0] if "api-bridge" in a] == []


@pytest.mark.parametrize("port", ["0", "80", "999", "65536", "abc", "5468O", "-1", "054680", ""])
def test_serve_takes_a_port_number_only(fakes, port):
    result, calls, _ = serve(fakes, "python", port=port)
    assert result.returncode == 1
    assert "--serve takes a port" in result.stderr
    assert calls == []


def test_without_serve_there_is_no_way_in(fakes):
    result, calls, _ = fakes(WRAPPER, "python")
    assert result.returncode == 0
    (jail,) = calls
    assert not any("/run/hugin/api" in a or "ListenStream" in a for a in jail)


def test_the_proxy_listens_on_the_users_unix_socket_only():
    """No TCP listener at all (D134): the one listen line names the socket in the user's
    runtime directory, and its mode is 0600."""
    text = WRAPPER.read_text()
    listens = [line for line in text.splitlines() if "ListenStream=" in line]
    assert listens == ['    --socket-property="ListenStream=$way_in" \\']
    assert 'way_in="$XDG_RUNTIME_DIR/hugin-api-$serve.sock"' in text
    assert "--socket-property=SocketMode=0600" in text
    assert "127.0.0.1:$serve" not in text
    assert "0.0.0." + "0" not in text


# --- scripts/explorer-api.sh ---------------------------------------------------------------


def test_the_start_script_serves_the_api_on_54680_by_default(fakes):
    """It prints the socket it serves on, the socket the wrapper's unit listens on, and the
    one way to look at the page (D149); no SSH tunnel (D86 left the rules on 2026-12-12)."""
    result, (proxy, jail), _ = fakes(START, RUN_ID)
    assert result.returncode == 0, result.stderr
    assert socket_properties(fakes)[0] in proxy
    command = jail[jail.index("--") + 1 :]
    assert command[4:] == ["-m", "hugin", "api", "--run", RUN_ID, "--uds", API_SOCKET]
    assert command[3].endswith("/.venv/bin/python")
    way_in = f"{fakes.runtime}/hugin-api-54680.sock"
    assert f"curl --unix-socket {way_in} http://127.0.0.1:54680/api/health" in result.stderr
    assert f"scripts/explorer-view.sh {RUN_ID} instead" in result.stderr
    assert "ssh" not in result.stderr


def test_the_start_script_takes_another_port(fakes):
    result, (proxy, _), _ = fakes(START, RUN_ID, "--port", "54681")
    assert socket_properties(fakes, "54681")[0] in proxy
    assert f"curl --unix-socket {fakes.runtime}/hugin-api-54681.sock " in result.stderr


@pytest.mark.parametrize(
    "args", [(), ("../x",), ("latest",), (RUN_ID, "--port"), (RUN_ID, "--host", "1"), ("a", "b")]
)
def test_the_start_script_refuses_anything_but_a_run_id_and_a_port(fakes, args):
    result, calls, _ = fakes(START, *args)
    assert result.returncode == 64
    assert calls == []


def test_the_socket_path_is_the_one_the_wrapper_binds():
    assert "API_DIR=/run/hugin/api" in WRAPPER.read_text()
    assert f"--uds {API_SOCKET}" in START.read_text()
