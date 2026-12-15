"""Package 0.7: the pinned Supabase CLI, its wrapper, the docker shim, the start wrapper and
the stack's configuration, checked without Docker and without the CLI.

Each script runs from a throwaway copy of the paths it resolves, with fakes in place of the
CLI, ``docker`` and ``systemctl``; the fakes record their arguments. The real start is in the
log of package 0.7 (``scripts/supabase-up.sh``, ``scripts/check-supabase-offline.sh``).
"""

import json
import os
import shutil
import stat
import subprocess
import tomllib
from pathlib import Path

import pytest

from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

TOOLS = REPO_ROOT / "tools" / "supabase"
WRAPPER = TOOLS / "supabase"
PRIVATE_VAR = REPO_ROOT / "scripts" / "lib" / "private-var.sh"
SHIM = TOOLS / "docker-shim" / "docker"
UP = REPO_ROOT / "scripts" / "supabase-up.sh"
NETWORK_LIB = REPO_ROOT / "scripts" / "lib" / "hugin-poc-network.sh"
SUPABASE = REPO_ROOT / "supabase"
NETWORK = "supabase_network_hugin_poc"
DNS = "192.0.2.53"

# Records its arguments (NUL-separated, one call per line) and exits with $FAKE_EXIT.
RECORDER = """#!/bin/bash
printf '%s\\0' "$@" >> "{log}"
echo >> "{log}"
exit "${{FAKE_EXIT:-0}}"
"""


def write_exe(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def recorded(log: Path) -> list[list[str]]:
    """The calls in a recorder log, each as its argument list."""
    out = []
    for entry in log.read_text().split("\n") if log.exists() else []:
        if entry:
            out.append(entry.split("\0")[:-1])
    return out


def run(command, env, timeout=30):
    """Run with a time limit: a script that calls itself would otherwise never return."""
    return subprocess.run(  # noqa: S603 (our scripts, arguments from the tests)
        [str(c) for c in command],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


# --- the pinned CLI ----------------------------------------------------------------------


def test_the_cli_is_pinned_at_an_exact_version_with_a_lock():
    package = json.loads((TOOLS / "package.json").read_text())
    version = package["dependencies"]["supabase"]
    assert version[0].isdigit(), version
    assert version.count(".") == 2, version
    lock = json.loads((TOOLS / "package-lock.json").read_text())
    assert lock["packages"]["node_modules/supabase"]["version"] == version
    assert lock["packages"][""]["dependencies"]["supabase"] == version


def test_npm_runs_no_install_scripts_and_does_not_call_home():
    settings = (TOOLS / ".npmrc").read_text().splitlines()
    for setting in ("ignore-scripts=true", "audit=false", "fund=false", "update-notifier=false"):
        assert setting in settings


# --- the CLI wrapper ---------------------------------------------------------------------

# The fake CLI records its arguments and the environment it got.
FAKE_CLI = """#!/bin/bash
printf '%s\\0' "$@" > "$FAKE_LOG/args"
env -0 > "$FAKE_LOG/env"
exit "${FAKE_EXIT:-0}"
"""


@pytest.fixture
def wrapper(tmp_path):
    repo = tmp_path / "repo"
    tools = repo / "tools" / "supabase"
    tools.mkdir(parents=True)
    shutil.copy2(WRAPPER, tools / "supabase")
    (repo / "scripts" / "lib").mkdir(parents=True)
    shutil.copy2(PRIVATE_VAR, repo / "scripts" / "lib" / PRIVATE_VAR.name)
    write_exe(tools / "node_modules" / ".bin" / "supabase", FAKE_CLI)
    log = tmp_path / "log"
    log.mkdir()
    base = {
        "PATH": "/usr/bin:/bin",
        "FAKE_LOG": str(log),
        "SUPABASE_PROJECT_ID": "other_stack",
        "SUPABASE_WORKDIR": "/data/another-project",
        "SUPABASE_DB_PORT": "54422",
        "OTHER_TOOL_SETTING": "stays",
    }

    def call(*args, **env):
        result = run([tools / "supabase", *args], {**base, **env})
        cli_args = (log / "args").read_text().split("\0")[:-1] if (log / "args").exists() else None
        cli_env = None
        if (log / "env").exists():
            cli_env = dict(e.split("=", 1) for e in (log / "env").read_text().split("\0") if e)
        return result, cli_args, cli_env

    call.repo = repo
    call.tools = tools
    return call


def test_the_wrapper_always_sets_this_repository_as_the_workdir(wrapper):
    result, args, _ = wrapper("status", "-o", "json")
    assert result.returncode == 0, result.stderr
    assert args == ["--workdir", str(wrapper.repo), "status", "-o", "json"]


@pytest.mark.parametrize(
    "arg",
    [
        "--workdir",
        "--workdir=/data/another-project",
        "--all",
        "--project-id",
        "--project-id=other_stack",
    ],
)
def test_the_wrapper_refuses_a_switch_that_reaches_another_stack(wrapper, arg):
    result, args, _ = wrapper("stop", arg, "x")
    assert result.returncode == 1
    assert "refused" in result.stderr or "set by this wrapper" in result.stderr
    assert args is None


def test_the_wrapper_leaves_arguments_after_a_double_dash_alone(wrapper):
    result, args, _ = wrapper("db", "dump", "--", "--all")
    assert result.returncode == 0, result.stderr
    assert args[-2:] == ["--", "--all"]


def test_the_wrapper_drops_the_callers_supabase_variables(wrapper):
    _, _, env = wrapper("status")
    assert "SUPABASE_PROJECT_ID" not in env
    assert "SUPABASE_WORKDIR" not in env
    assert "SUPABASE_DB_PORT" not in env
    assert env["OTHER_TOOL_SETTING"] == "stays"


def test_the_wrapper_switches_the_clis_calls_home_off(wrapper):
    _, _, env = wrapper("status", SUPABASE_TELEMETRY_DISABLED="0", DO_NOT_TRACK="0")
    assert env["SUPABASE_TELEMETRY_DISABLED"] == "1"
    assert env["SUPABASE_NO_UPDATE_NOTIFIER"] == "1"
    assert env["DO_NOT_TRACK"] == "1"


def test_the_clis_state_stays_in_var_readable_by_the_owner_only(wrapper):
    _, _, env = wrapper("status")
    home = wrapper.repo / "var" / "supabase-cli"
    assert env["SUPABASE_HOME"] == str(home)
    assert stat.S_IMODE(home.stat().st_mode) == 0o700


def test_the_wrapper_puts_the_docker_shim_first_on_the_clis_path(wrapper):
    _, _, env = wrapper("status")
    assert env["PATH"].split(":")[0] == str(wrapper.tools / "docker-shim")


def test_the_wrapper_returns_the_clis_exit_status(wrapper):
    result, _, _ = wrapper("status", FAKE_EXIT="3")
    assert result.returncode == 3


def test_the_wrapper_says_how_to_install_a_missing_cli(wrapper):
    (wrapper.tools / "node_modules" / ".bin" / "supabase").unlink()
    result, _, _ = wrapper("status")
    assert result.returncode == 1
    assert "npm ci" in result.stderr


# --- the docker shim ---------------------------------------------------------------------


@pytest.fixture
def shim(tmp_path):
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    shutil.copy2(SHIM, shim_dir / "docker")
    log = tmp_path / "docker.log"
    write_exe(tmp_path / "bin" / "docker", RECORDER.format(log=log))

    def call(*args, path=None):
        env = {"PATH": path or f"{shim_dir}:{tmp_path / 'bin'}:/usr/bin:/bin"}
        result = run([shim_dir / "docker", *args], env)
        return result, recorded(log)

    call.shim_dir = shim_dir
    return call


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["create", "--name", "db", "img"], ["create", "--dns", DNS, "--name", "db", "img"]),
        (["run", "--rm", "img", "sh"], ["run", "--dns", DNS, "--rm", "img", "sh"]),
        (["container", "create", "img"], ["container", "create", "--dns", DNS, "img"]),
        (["container", "run", "img"], ["container", "run", "--dns", DNS, "img"]),
    ],
)
def test_every_container_the_cli_creates_gets_the_dns_server(shim, args, expected):
    result, docker_calls = shim(*args)
    assert result.returncode == 0, result.stderr
    assert docker_calls == [expected]


@pytest.mark.parametrize(
    "args",
    [
        ["start", "42243c66"],
        ["cp", "-", "42243c66:/"],
        ["volume", "create", "--label", "x", "supabase_db_hugin_poc"],
        ["network", "inspect", NETWORK],
        ["image", "inspect", "public.ecr.aws/supabase/postgres"],
        ["inspect", "--format", "{{.Name}}", "create"],
    ],
)
def test_every_other_docker_command_passes_unchanged(shim, args):
    _, docker_calls = shim(*args)
    assert docker_calls == [args]


def test_the_shim_returns_dockers_exit_status(shim):
    env_path = f"{shim.shim_dir}:{shim.shim_dir.parent / 'bin'}:/usr/bin:/bin"
    result = run([shim.shim_dir / "docker", "start", "x"], {"PATH": env_path, "FAKE_EXIT": "5"})
    assert result.returncode == 5


def test_the_shim_never_calls_itself(shim):
    # bash named directly: with only the shim on PATH, env would not find it.
    path = f"{shim.shim_dir}:{shim.shim_dir}"
    result = run(["/bin/bash", shim.shim_dir / "docker", "ps"], {"PATH": path})
    _, docker_calls = shim("version")
    assert result.returncode == 127
    assert "no docker on PATH" in result.stderr
    assert docker_calls == [["version"]]  # only the call made with the real docker on PATH


# --- the start wrapper -------------------------------------------------------------------

# A docker that answers from a JSON state file and records each call. Networks: created by
# `network create` from its options; containers: ``"id": "name|mode|networks|dns|hostips"``.
FAKE_DOCKER = r"""#!/usr/bin/env python3
import json, os, sys
state_path = os.environ["FAKE_STATE"]
state = json.load(open(state_path))
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"] + "/docker", "a") as log:
    log.write("\0".join(args) + "\n")
if args[:2] == ["network", "inspect"]:
    if state.get("network") is None:
        sys.exit(1)
    if "--format" in args:
        print(state["network"])
elif args[:2] == ["network", "create"]:
    opts = dict(a.split("=", 1) for a in args if "=" in a and a.startswith("com.docker"))
    state["network"] = " ".join([
        opts.get("com.docker.network.bridge.name", ""), "false",
        opts.get("com.docker.network.bridge.enable_ip_masquerade", "true"),
        opts.get("com.docker.network.bridge.host_binding_ipv4", ""),
    ])
elif args[:1] == ["ps"]:
    for cid in state["containers"]:
        print(cid)
elif args[:1] == ["inspect"]:
    print(state["containers"][args[-1]])
json.dump(state, open(state_path, "w"))
"""

GOOD = f"/supabase_db_hugin_poc|{NETWORK}|{NETWORK},|{DNS},|127.0.0.1,"
WANT_NETWORK = "br-hugin-poc false false 127.0.0.1"


@pytest.fixture
def up(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy2(UP, repo / "scripts" / "supabase-up.sh")
    shutil.copytree(NETWORK_LIB.parent, repo / "scripts" / "lib")
    log = tmp_path / "log"
    log.mkdir()
    write_exe(repo / "tools" / "supabase" / "supabase", RECORDER.format(log=log / "cli"))
    # The jail records that the command went through it, then runs it as is.
    write_exe(
        repo / "deploy" / "devbox" / "supabase-jail",
        f'#!/bin/bash\necho "${{1##*/}} $2" >> "{log}/jail"\nexec "$@"\n',
    )
    bin_dir = tmp_path / "bin"
    write_exe(bin_dir / "docker", FAKE_DOCKER)
    write_exe(bin_dir / "systemctl", '#!/bin/bash\nexit "${FAKE_ACTIVE:-0}"\n')
    state = tmp_path / "state.json"

    def call(*args, network=WANT_NETWORK, containers=None, active=0, cli_exit=0):
        containers = {"c1": GOOD} if containers is None else containers
        state.write_text(json.dumps({"network": network, "containers": containers}))
        env = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "FAKE_STATE": str(state),
            "FAKE_LOG": str(log),
            "FAKE_ACTIVE": str(active),
            "FAKE_EXIT": str(cli_exit),
        }
        result = run([repo / "scripts" / "supabase-up.sh", *args], env)
        docker_log, cli_log = log / "docker", log / "cli"
        docker_calls = []
        if docker_log.exists():
            docker_calls = [line.split("\0") for line in docker_log.read_text().splitlines()]
        cli_calls = recorded(cli_log)
        docker_log.unlink(missing_ok=True)
        cli_log.unlink(missing_ok=True)
        return result, docker_calls, cli_calls

    return call


def test_the_stack_does_not_start_without_the_firewall_unit(up):
    result, docker_calls, cli_calls = up(active=3)
    assert result.returncode == 1
    assert "hugin-poc-firewall.service is not active" in result.stderr
    assert docker_calls == []
    assert cli_calls == []


def test_a_missing_network_is_created_as_the_cut_needs_it(up):
    result, docker_calls, cli_calls = up(network=None)
    assert result.returncode == 0, result.stderr
    (create,) = [c for c in docker_calls if c[:2] == ["network", "create"]]
    assert create[-1] == NETWORK
    assert "com.docker.network.bridge.name=br-hugin-poc" in create
    assert "com.docker.network.bridge.enable_ip_masquerade=false" in create
    assert "com.docker.network.bridge.host_binding_ipv4=127.0.0.1" in create
    assert cli_calls == [["start", "--network-id", NETWORK]]


def test_the_cli_starts_the_stack_from_its_network_jail(up, tmp_path):
    result, _, cli_calls = up()
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "log" / "jail").read_text().splitlines() == ["supabase start"]
    assert cli_calls == [["start", "--network-id", NETWORK]]


def test_start_arguments_go_to_the_cli_after_the_network(up):
    _, _, cli_calls = up("-x", "edge-runtime")
    assert cli_calls == [["start", "--network-id", NETWORK, "-x", "edge-runtime"]]


@pytest.mark.parametrize(
    "network",
    [
        "br-1f53c665a5cb false false 127.0.0.1",  # a bridge name the rules do not match
        "br-hugin-poc true false 127.0.0.1",  # IPv6, which the cut does not cover
        "br-hugin-poc false  127.0.0.1",  # masquerade on (the default)
        "br-hugin-poc false false ",  # ports on every address
    ],
)
def test_a_network_not_made_by_this_script_is_refused_before_the_start(up, network):
    result, _, cli_calls = up(network=network)
    assert result.returncode == 1
    assert "is not as this script makes it" in result.stderr
    assert cli_calls == []


def test_a_stack_as_the_cut_needs_it_stays_up(up):
    result, _, cli_calls = up(containers={"c1": GOOD, "c2": GOOD.replace("db", "kong")})
    assert result.returncode == 0, result.stderr
    assert "2 containers, all on supabase_network_hugin_poc only" in result.stdout
    assert cli_calls == [["start", "--network-id", NETWORK]]


@pytest.mark.parametrize(
    ("container", "reason"),
    [
        (f"/x|host|host,|{DNS},|", "network mode host"),
        (
            f"/x|{NETWORK}|{NETWORK},bridge,|{DNS},|",
            f"network mode {NETWORK}, networks {NETWORK},bridge",
        ),
        (f"/x|{NETWORK}|{NETWORK},||127.0.0.1,", "DNS '', not 192.0.2.53"),
        (f"/x|{NETWORK}|{NETWORK},|{DNS},|192.0.2.24,::,", "ports on 192.0.2.24,::"),
        (f"/x|{NETWORK}|{NETWORK},|{DNS},|127.0.0.1,::,", "ports on 127.0.0.1,::"),
    ],
)
def test_a_container_not_as_the_cut_needs_it_stops_the_stack(up, container, reason):
    result, _, cli_calls = up(containers={"c1": GOOD, "c2": container})
    assert result.returncode == 1
    assert f"x: {reason}" in result.stderr
    assert cli_calls == [["start", "--network-id", NETWORK], ["stop"]]


def test_a_failed_start_keeps_the_clis_status_and_still_checks(up):
    result, _, cli_calls = up(cli_exit=3)
    assert result.returncode == 3
    assert cli_calls == [["start", "--network-id", NETWORK]]
    result, _, cli_calls = up(cli_exit=3, containers={"c1": f"/x|host|host,|{DNS},|"})
    assert result.returncode == 1
    assert cli_calls[-1] == ["stop"]


def test_the_stack_does_not_come_back_by_itself_at_boot(up):
    result, docker_calls, _ = up(containers={"c1": GOOD, "c2": GOOD.replace("db", "kong")})
    assert result.returncode == 0, result.stderr
    assert ["update", "--restart=no", "c1", "c2"] in docker_calls


def test_a_reported_start_with_no_container_is_a_failure(up):
    result, _, _ = up(containers={})
    assert result.returncode == 1
    assert "no hugin_poc container exists" in result.stderr


# --- the stack's configuration -----------------------------------------------------------


@pytest.fixture(scope="module")
def config():
    return tomllib.loads((SUPABASE / "config.toml").read_text())


def test_the_stack_is_hugin_poc_never_another_stack(config):
    assert config["project_id"] == "hugin_poc"


@pytest.mark.parametrize(
    ("section", "key", "port"),
    [
        ("api", "port", 54621),
        ("db", "port", 54622),
        ("db", "shadow_port", 54620),
        ("db.pooler", "port", 54629),
        ("studio", "port", 54623),
        ("local_smtp", "port", 54624),
        ("analytics", "port", 54627),
    ],
)
def test_the_stack_uses_its_own_546xx_ports(config, section, key, port):
    table = config
    for part in section.split("."):
        table = table[part]
    assert table[key] == port


@pytest.mark.parametrize("section", ["studio", "analytics"])
def test_studio_and_analytics_are_off(config, section):
    assert config[section]["enabled"] is False


def test_no_public_model_key_is_configured(config):
    assert "openai_api_key" not in config["studio"]


def test_the_first_migration_adds_pgvector():
    (migration,) = sorted((SUPABASE / "migrations").glob("*_vector.sql"))
    sql = migration.read_text()
    assert "create extension if not exists vector" in sql


@pytest.mark.parametrize("path", [WRAPPER, SHIM, UP])
def test_the_scripts_are_executable(path):
    assert os.access(path, os.X_OK)


# --- the CLI's network jail --------------------------------------------------------------

JAIL = REPO_ROOT / "deploy" / "devbox" / "supabase-jail"
JAIL_CONF = REPO_ROOT / "deploy" / "devbox" / "supabase-jail.conf"


def jail_settings():
    settings = []
    for line in JAIL_CONF.read_text().splitlines():
        if line and not line.startswith(("#", "[")):
            key, _, value = line.partition("=")
            settings.append((key, value))
    return settings


@pytest.mark.parametrize(
    "setting",
    [
        ("PrivateNetwork", "yes"),
        ("TemporaryFileSystem", "/run"),
        ("PrivateTmp", "yes"),
        ("ProtectHome", "tmpfs"),
        ("NoNewPrivileges", "yes"),
    ],
)
def test_the_clis_jail_keeps_the_apps_walls(setting):
    assert setting in jail_settings()


def test_dockers_socket_is_the_only_path_bound_into_the_clis_jail():
    binds = [(k, v) for k, v in jail_settings() if k.startswith("Bind")]
    assert binds == [("BindPaths", "/run/docker.sock")]


def test_the_clis_jail_has_no_exec_line_and_no_user_unit_no_op():
    # An Exec line drops PrivateNetwork= in a user unit; IPAddressDeny= does nothing there.
    assert not [k for k, _ in jail_settings() if k.startswith(("Exec", "IPAddress"))]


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
def jail(tmp_path):
    bin_dir = tmp_path / "bin"
    args_file = tmp_path / "args"
    write_exe(bin_dir / "systemd-run", f'#!/bin/bash\nprintf "%s\\0" "$@" > {args_file}\n')
    write_exe(bin_dir / "socat", FAKE_SOCAT)
    runtime = tmp_path / "runtime"
    runtime.mkdir()

    def call(*command, **env):
        base = {"PATH": f"{bin_dir}:/usr/bin:/bin", "XDG_RUNTIME_DIR": str(runtime)}
        result = run([JAIL, *command], {**base, **env}, timeout=30)
        args = args_file.read_text().split("\0")[:-1] if args_file.exists() else []
        return result, args

    call.runtime = runtime
    return call


def test_the_clis_jail_passes_its_settings_and_the_bridges(jail):
    result, args = jail("tools/supabase/supabase", "start")
    assert result.returncode == 0, result.stderr
    props = [args[i + 1] for i, a in enumerate(args) if a == "-p"]
    assert props[:-1] == [f"{k}={v}" for k, v in jail_settings()]
    (bind,) = [p for p in props if p.startswith("BindReadOnlyPaths=")]
    assert bind.endswith(":/run/hugin-poc/ports")
    assert {"--user", "--pipe", "--wait"} <= set(args)
    assert f"--working-directory={REPO_ROOT}" in args
    assert args[args.index("--") + 1 :] == [
        "/bin/bash",
        str(JAIL),
        "--in-jail",
        "tools/supabase/supabase",
        "start",
    ]


def test_the_clis_jail_passes_path_and_the_trace_file_only(jail):
    _, args = jail("true", SUPABASE_JAIL_TRACE="/data/x.strace", SUPABASE_PROJECT_ID="other_stack")
    passed = [args[i + 1] for i, a in enumerate(args) if a == "-E"]
    assert passed == ["PATH=/usr/local/bin:/usr/bin:/bin", "SUPABASE_JAIL_TRACE"]


def test_the_bridges_are_removed_when_the_command_ends(jail):
    result, _ = jail("true")
    assert result.returncode == 0, result.stderr
    assert list(jail.runtime.iterdir()) == []


def test_the_in_jail_part_refuses_to_run_with_a_network():
    # A namespace of the test's own with one interface besides lo: the same on the host and
    # inside the app's jail, where pytest -m unit runs too.
    script = 'ip link add hm-extra type dummy && exec "$@"'
    command = ["unshare", "--map-root-user", "--net", "bash", "-c", script, "bash"]
    result = run([*command, JAIL, "--in-jail", "true"], {"PATH": "/usr/sbin:/usr/bin:/bin"})
    assert result.returncode == 1
    assert "not in the network jail" in result.stderr


def test_the_clis_jail_is_executable():
    assert os.access(JAIL, os.X_OK)
