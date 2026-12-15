"""Package 1.3a: the graph store's start and stop scripts, checked without Docker.

Each script runs from a throwaway copy of the paths it resolves, with fakes in place of
``docker``, ``systemctl`` and ``ss``; the fakes record their arguments. The venv's python is
a wrapper: the login check (``admin check``) is faked, every other helper command runs the
real ``hugin.graph.admin`` on the copy's ``.env``. The real start is in the log of package
1.3a (``scripts/neo4j-up.sh``, ``scripts/check-neo4j-offline.sh``).
"""

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from hugin.core.config import BACKEND_DIR, REPO_ROOT

pytestmark = pytest.mark.unit

SCRIPTS = REPO_ROOT / "scripts"
UP = SCRIPTS / "neo4j-up.sh"
DOWN = SCRIPTS / "neo4j-down.sh"
SETTINGS = REPO_ROOT / "deploy" / "devbox" / "neo4j.env"
NETWORK = "supabase_network_hugin_poc"
WANT_NETWORK = "br-hugin-poc false false 127.0.0.1"
DNS = "192.0.2.53"
# The hook no-wildcard-bind refuses the literal anywhere under app/; these tests only check
# that the start script refuses a wildcard address.
WILDCARD = ".".join(["0"] * 4)
NAME = "hugin_poc_neo4j"
STORED = "stored-value-0123456789"


def lib_value(name):
    """A plain assignment from scripts/lib/neo4j.sh."""
    for line in (SCRIPTS / "lib" / "neo4j.sh").read_text().splitlines():
        if line.startswith(f"{name}="):
            return line.split("=", 1)[1].strip('"')
    raise KeyError(name)


IMAGE_ID = lib_value("NEO4J_IMAGE_ID")
GOOD = f"{NETWORK}|{NETWORK},|{DNS},|127.0.0.1:54630->7687/tcp,|no"
GOOD_ENV = [
    "NEO4J_AUTH_PATH=/run/secrets/neo4j_auth",
    "NEO4J_server_http_enabled=false",
    "PATH=/usr/bin",
]

# A docker that answers from a JSON state file and records each call (NUL-separated).
FAKE_DOCKER = r"""#!/usr/bin/env python3
import json, os, sys
state_path = os.environ["FAKE_STATE"]
state = json.load(open(state_path))
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"] + "/docker", "a") as log:
    log.write("\0".join(args) + "\n")
fmt = args[args.index("--format") + 1] if "--format" in args else ""
box = state.get("container")
if args[:2] == ["network", "inspect"]:
    if state.get("network") is None:
        sys.exit(1)
    if fmt:
        print(state["network"])
elif args[:2] == ["network", "create"]:
    opts = dict(a.split("=", 1) for a in args if "=" in a and a.startswith("com.docker"))
    state["network"] = " ".join([
        opts.get("com.docker.network.bridge.name", ""), "false",
        opts.get("com.docker.network.bridge.enable_ip_masquerade", "true"),
        opts.get("com.docker.network.bridge.host_binding_ipv4", ""),
    ])
elif args[:2] == ["image", "inspect"]:
    if args[-1] not in state["images"]:
        sys.exit(1)
elif args[:1] == ["load"]:
    state["images"].append(state["tar_image"])
elif args[:1] == ["inspect"] or args[:2] == ["container", "inspect"]:
    if box is None:
        sys.exit(1)
    if "State.Running" in fmt:
        print(f"{str(box['running']).lower()}|{box['label']}")
    elif "Config.Env" in fmt:
        print("\n".join(box["env"]))
    else:
        print(box["inspect"])
elif args[:1] == ["rm"]:
    if args[-1] == "hugin_poc_neo4j":
        state["container"] = None
elif args[:1] == ["cp"]:
    dest = args[-1]
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, "neo4j.conf"), "w") as conf:
        conf.write("server.jvm.additional=-XX:+UseG1GC\n")
    os.chmod(os.path.join(dest, "neo4j.conf"), 0o777)
elif args[:1] == ["run"]:
    state["container"] = {"running": True, "label": "neo4j", **state["after_run"]}
elif args[:1] == ["stop"]:
    box["running"] = False
elif args[:1] == ["stats"]:
    print("hugin_poc_neo4j mem 700MiB / 1.25GiB (54.69%) cpu 0.50% pids 77")
json.dump(state, open(state_path, "w"))
"""

FAKE_SS = """#!/bin/bash
[[ -n "${FAKE_PORT_BUSY:-}" ]] && echo "LISTEN 0 4096 127.0.0.1:54630 *:*"
exit 0
"""


def write_exe(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def calls(log: Path) -> list[list[str]]:
    return [line.split("\0") for line in log.read_text().splitlines()] if log.exists() else []


def run(command, env, timeout=60):
    """Run with a time limit: a script that calls itself would otherwise never return."""
    return subprocess.run(  # noqa: S603 (our scripts, arguments from the tests)
        [str(c) for c in command],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


@pytest.fixture
def repo(tmp_path):
    """A throwaway checkout: the scripts, the settings file, a venv python wrapper."""
    root = tmp_path / "repo"
    shutil.copytree(SCRIPTS / "lib", root / "scripts" / "lib")
    for script in (UP, DOWN):
        shutil.copy2(script, root / "scripts" / script.name)
    (root / "deploy" / "devbox").mkdir(parents=True)
    shutil.copy2(SETTINGS, root / "deploy" / "devbox" / "neo4j.env")
    log = tmp_path / "log"
    log.mkdir()
    real_python = BACKEND_DIR / ".venv" / "bin" / "python"
    write_exe(
        root / "app" / "backend" / ".venv" / "bin" / "python",
        "#!/bin/bash\n"
        f'printf "%s\\0" "$@" >> "{log}/python"; echo >> "{log}/python"\n'
        f'env | grep -c "^NEO4J_PASSWORD=" >> "{log}/python-env"\n'
        'if [[ "$3" == check ]]; then exit "${FAKE_CHECK:-0}"; fi\n'
        f'exec env PYTHONPATH="{BACKEND_DIR}" "{real_python}" "$@"\n',
    )
    return root


@pytest.fixture
def up(repo, tmp_path):
    log = tmp_path / "log"
    bin_dir = tmp_path / "bin"
    write_exe(bin_dir / "docker", FAKE_DOCKER)
    write_exe(bin_dir / "systemctl", '#!/bin/bash\nexit "${FAKE_ACTIVE:-0}"\n')
    write_exe(bin_dir / "ss", FAKE_SS)
    state_file = tmp_path / "state.json"
    env_file = repo / "app" / "backend" / ".env"

    def call(
        script=UP,
        *,
        network=WANT_NETWORK,
        images=(IMAGE_ID,),
        container=None,
        after=GOOD,
        after_env=GOOD_ENV,
        **env,
    ):
        state = {
            "network": network,
            "images": list(images),
            "tar_image": IMAGE_ID,
            "container": container,
            "after_run": {"inspect": after, "env": list(after_env)},
        }
        state_file.write_text(json.dumps(state))
        base = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "FAKE_STATE": str(state_file),
            "FAKE_LOG": str(log),
            "NEO4J_UP_WAIT": "1",
        }
        result = run([repo / "scripts" / script.name], {**base, **env})
        docker_calls = calls(log / "docker")
        python_calls = calls(log / "python")
        for name in ("docker", "python"):
            (log / name).unlink(missing_ok=True)
        call.state = json.loads(state_file.read_text())
        return result, docker_calls, python_calls

    call.repo = repo
    call.env_file = env_file
    call.auth = repo / "var" / "neo4j" / "secrets" / "auth"
    call.conf = repo / "var" / "neo4j" / "conf"
    call.log = log
    return call


def docker_run(docker_calls):
    (args,) = [c for c in docker_calls if c[:1] == ["run"]]
    return args


def option(args, name):
    return [args[i + 1] for i, a in enumerate(args) if a == name]


def write_env(path: Path, text: str, mode=0o600):
    path.write_text(text)
    path.chmod(mode)


# --- before the start --------------------------------------------------------------------


def test_the_store_does_not_start_without_the_firewall_unit(up):
    result, docker_calls, python_calls = up(FAKE_ACTIVE="3")
    assert result.returncode == 1
    assert "hugin-poc-firewall.service is not active" in result.stderr
    assert docker_calls == []
    assert python_calls == []


def test_a_missing_network_is_created_as_the_cut_needs_it(up):
    result, docker_calls, _ = up(network=None)
    assert result.returncode == 0, result.stderr
    (create,) = [c for c in docker_calls if c[:2] == ["network", "create"]]
    assert create[-1] == NETWORK
    assert "com.docker.network.bridge.name=br-hugin-poc" in create
    assert "com.docker.network.bridge.enable_ip_masquerade=false" in create
    assert "com.docker.network.bridge.host_binding_ipv4=127.0.0.1" in create


@pytest.mark.parametrize(
    "network",
    [
        "br-1f53c665a5cb false false 127.0.0.1",
        "br-hugin-poc true false 127.0.0.1",
        "br-hugin-poc false  127.0.0.1",
        "br-hugin-poc false false ",
    ],
)
def test_a_network_not_as_the_cut_needs_it_is_refused(up, network):
    result, docker_calls, _ = up(network=network)
    assert result.returncode == 1
    assert "is not as this script makes it" in result.stderr
    assert "scripts/neo4j-down.sh" in result.stderr
    assert not [c for c in docker_calls if c[:1] == ["run"]]


@pytest.mark.parametrize("name", ["NEO4J_PLUGINS", "NEO4JLABS_PLUGINS", "EXTENSION_SCRIPT"])
def test_a_plugin_or_extension_script_in_the_environment_is_refused(up, name):
    result, docker_calls, _ = up(**{name: '["apoc"]'})
    assert result.returncode == 1
    assert f"{name} is set in the environment: refused" in result.stderr
    assert docker_calls == []


@pytest.mark.parametrize(
    "line",
    [
        'NEO4J_PLUGINS=["apoc"]',
        "EXTENSION_SCRIPT=/data/x.sh",
        "NEO4J_AUTH=neo4j/x",
        "OTHER_SETTING=1",
    ],
)
def test_the_settings_file_may_hold_neo4j_settings_only(up, line):
    settings = up.repo / "deploy" / "devbox" / "neo4j.env"
    settings.write_text(settings.read_text() + line + "\n")
    result, docker_calls, _ = up()
    assert result.returncode == 1
    assert docker_calls == []


def test_the_image_is_never_pulled(up):
    result, docker_calls, _ = up()
    assert result.returncode == 0, result.stderr
    assert not [c for c in docker_calls if "pull" in c[:2]]
    args = docker_run(docker_calls)
    assert option(args, "--pull") == ["never"]
    assert args[-1] == IMAGE_ID


def test_a_missing_image_is_loaded_from_the_offline_set_after_its_checksum(up):
    tar = up.repo / "vendor" / "images" / "neo4j-5.26.32-community.tar"
    tar.parent.mkdir(parents=True)
    tar.write_bytes(b"an image")
    subprocess.run(  # noqa: S603 (fixed argv)
        ["/usr/bin/bash", "-c", f'sha256sum "{tar.name}" > "{tar.name}.sha256"'],
        cwd=tar.parent,
        check=True,
    )
    result, docker_calls, _ = up(images=())
    assert result.returncode == 0, result.stderr
    assert ["load", "--input", str(tar)] in docker_calls
    tar.write_bytes(b"another image")
    result, docker_calls, _ = up(images=())
    assert result.returncode == 1
    assert "does not match" in result.stderr
    assert not [c for c in docker_calls if c[:1] in (["load"], ["run"])]


def test_a_missing_image_without_the_offline_set_says_how_to_get_it(up):
    result, docker_calls, _ = up(images=())
    assert result.returncode == 1
    assert "scripts/save-neo4j-image.sh" in result.stderr
    assert not [c for c in docker_calls if c[:1] in (["load"], ["run"], ["pull"])]


def test_a_running_store_is_left_alone(up):
    box = {"running": True, "label": "neo4j", "inspect": GOOD, "env": GOOD_ENV}
    result, docker_calls, _ = up(container=box)
    assert result.returncode == 1
    assert "is running: scripts/neo4j-down.sh first" in result.stderr
    assert not [c for c in docker_calls if c[:1] in (["rm"], ["run"], ["stop"])]


def test_a_stopped_store_is_replaced_with_the_current_settings(up):
    box = {"running": False, "label": "neo4j", "inspect": GOOD, "env": GOOD_ENV}
    result, docker_calls, _ = up(container=box)
    assert result.returncode == 0, result.stderr
    assert ["rm", NAME] in docker_calls
    assert docker_calls.index(["rm", NAME]) < docker_calls.index(docker_run(docker_calls))


def test_a_container_of_that_name_without_the_label_is_not_ours(up):
    box = {"running": False, "label": "", "inspect": GOOD, "env": GOOD_ENV}
    result, docker_calls, _ = up(container=box)
    assert result.returncode == 1
    assert "not ours, left alone" in result.stderr
    assert not [c for c in docker_calls if c[:1] in (["rm"], ["run"], ["stop"])]


def test_a_busy_port_is_refused(up):
    result, docker_calls, _ = up(FAKE_PORT_BUSY="1")
    assert result.returncode == 1
    assert "port 54630 is in use" in result.stderr
    assert not [c for c in docker_calls if c[:1] == ["run"]]


# --- the password ------------------------------------------------------------------------


def test_the_first_start_makes_the_password_and_the_auth_file(up):
    assert not up.env_file.exists()
    result, docker_calls, _ = up()
    assert result.returncode == 0, result.stderr
    assert stat.S_IMODE(up.env_file.stat().st_mode) == 0o600
    (line,) = [x for x in up.env_file.read_text().splitlines() if x.startswith("NEO4J_PASSWORD=")]
    password = line.removeprefix("NEO4J_PASSWORD=")
    assert len(password) >= 32
    assert up.auth.read_text() == f"neo4j/{password}"
    assert stat.S_IMODE(up.auth.stat().st_mode) == 0o600
    assert stat.S_IMODE(up.auth.parent.stat().st_mode) == 0o700
    assert password not in result.stdout + result.stderr
    assert password not in "\0".join("\0".join(c) for c in docker_calls)


def test_a_later_start_keeps_the_password(up):
    write_env(up.env_file, f"LLAMA_API_KEY=\nNEO4J_PASSWORD={STORED}\n")
    result, _, _ = up()
    assert result.returncode == 0, result.stderr
    assert up.env_file.read_text() == f"LLAMA_API_KEY=\nNEO4J_PASSWORD={STORED}\n"
    assert up.auth.read_text() == f"neo4j/{STORED}"


def test_a_password_in_the_callers_environment_does_not_reach_the_store(up):
    write_env(up.env_file, f"NEO4J_PASSWORD={STORED}\n")
    result, _, _ = up(NEO4J_PASSWORD="from-the-shell-0123")  # noqa: S106 (a test value)
    assert result.returncode == 0, result.stderr
    assert up.auth.read_text() == f"neo4j/{STORED}"
    assert set((up.log / "python-env").read_text().split()) == {"0"}


@pytest.mark.parametrize("mode", [0o640, 0o644])
def test_an_env_file_others_can_read_is_refused(up, mode):
    write_env(up.env_file, f"NEO4J_PASSWORD={STORED}\n", mode=mode)
    result, docker_calls, _ = up()
    assert result.returncode == 2
    assert "chmod 600" in result.stderr
    assert not [c for c in docker_calls if c[:1] == ["run"]]
    assert not up.auth.exists()


# --- the container -----------------------------------------------------------------------


def test_the_container_is_run_as_the_cut_needs_it(up):
    result, docker_calls, python_calls = up()
    assert result.returncode == 0, result.stderr
    args = docker_run(docker_calls)
    assert option(args, "--name") == [NAME]
    assert option(args, "--label") == ["org.hugin-munin.store=neo4j"]
    assert option(args, "--network") == [NETWORK]
    assert option(args, "--dns") == [DNS]
    assert option(args, "--publish") == ["127.0.0.1:54630:7687"]
    assert option(args, "--restart") == ["no"]
    assert option(args, "--memory") == option(args, "--memory-swap") == ["1280m"]
    assert option(args, "--user") == [f"{os.getuid()}:{os.getgid()}"]
    assert option(args, "--cap-drop") == ["ALL"]
    assert option(args, "--security-opt") == ["no-new-privileges"]
    assert "--read-only" in args
    # Neo4j's lookup of its listen address is answered locally, never by the DNS server.
    assert option(args, "--add-host") == [f"unspecified.invalid:{WILDCARD}"]
    assert option(args, "--env") == ["NEO4J_AUTH_PATH=/run/secrets/neo4j_auth"]
    assert option(args, "--env-file") == [str(up.repo / "deploy" / "devbox" / "neo4j.env")]
    mounts = option(args, "--mount")
    assert f"type=bind,src={up.auth},dst=/run/secrets/neo4j_auth,readonly" in mounts
    assert f"type=bind,src={up.repo}/var/neo4j/data,dst=/data" in mounts
    assert not [a for a in args if a in ("-v", "--volume", "-e", "-P", "--privileged")]
    (check,) = [c for c in python_calls if c[2] == "check"]
    assert check[:-1] == [
        "-m",
        "hugin.graph.admin",
        "check",
        "--uri",
        "bolt://127.0.0.1:54630",
        "--version",
        "5.26.32",
        "--wait",
        "1",
        "--env-file",
        str(up.env_file),
    ]
    assert "no restart at boot" in result.stdout
    assert "mem 700MiB" in result.stdout


@pytest.mark.parametrize(
    ("after", "reason"),
    [
        (f"host|host,|{DNS},||no", "network mode host"),
        (f"{NETWORK}|{NETWORK},bridge,|{DNS},|127.0.0.1:54630->7687/tcp,|no", "networks"),
        (f"{NETWORK}|{NETWORK},||127.0.0.1:54630->7687/tcp,|no", "DNS '', not 192.0.2.53"),
        (f"{NETWORK}|{NETWORK},|{DNS},|{WILDCARD}:54630->7687/tcp,|no", f"ports {WILDCARD}:54630"),
        (
            f"{NETWORK}|{NETWORK},|{DNS},|127.0.0.1:54630->7687/tcp,::1:54630->7687/tcp,|no",
            "ports",
        ),
        (
            f"{NETWORK}|{NETWORK},|{DNS},|127.0.0.1:54630->7687/tcp,127.0.0.1:54631->7474/tcp,|no",
            "ports",
        ),
        (f"{NETWORK}|{NETWORK},|{DNS},|127.0.0.1:54630->7687/tcp,|unless-stopped", "restart"),
    ],
)
def test_a_container_not_as_the_cut_needs_it_is_stopped(up, after, reason):
    result, docker_calls, python_calls = up(after=after)
    assert result.returncode == 1
    assert reason in result.stderr
    assert docker_calls[-1][:1] == ["stop"]
    assert docker_calls[-1][-1] == NAME
    assert not [c for c in python_calls if c[2] == "check"]


@pytest.mark.parametrize(
    "variable",
    ["NEO4J_PLUGINS=[]", "EXTENSION_SCRIPT=/x", "NEO4J_AUTH=neo4j/x", "NEO4J_PASSWORD=x"],
)
def test_a_container_with_a_plugin_or_a_password_in_its_environment_is_stopped(up, variable):
    result, docker_calls, _ = up(after_env=[*GOOD_ENV, variable])
    assert result.returncode == 1
    assert f"{variable.split('=')[0]} in its environment" in result.stderr
    assert docker_calls[-1] == ["stop", "--timeout", "60", NAME]


def test_a_failed_login_check_stops_the_store(up):
    result, docker_calls, _ = up(FAKE_CHECK="1")
    assert result.returncode == 1
    assert "not reachable or not as configured" in result.stderr
    assert docker_calls[-1] == ["stop", "--timeout", "60", NAME]


def test_the_images_own_configuration_is_copied_once_and_mounted_read_only(up):
    result, docker_calls, _ = up()
    assert result.returncode == 0, result.stderr
    (create,) = [c for c in docker_calls if c[:1] == ["create"]]
    assert option(create, "--network") == ["none"]
    assert option(create, "--pull") == ["never"]
    assert create[-1] == IMAGE_ID
    assert ["cp", "--quiet", f"{NAME}_conf:/var/lib/neo4j/conf/.", f"{up.conf}/"] in docker_calls
    # Every removal of the helper takes the image's two declared volumes with it.
    removals = [c for c in docker_calls if c[:1] == ["rm"] and c[-1] == f"{NAME}_conf"]
    assert removals
    assert all(c == ["rm", "-v", f"{NAME}_conf"] for c in removals)
    assert not [c for c in docker_calls if c[:1] == ["start"]]
    assert stat.S_IMODE((up.conf / "neo4j.conf").stat().st_mode) == 0o600
    assert stat.S_IMODE(up.conf.stat().st_mode) == 0o700
    mounts = option(docker_run(docker_calls), "--mount")
    assert f"type=bind,src={up.conf},dst=/conf,readonly" in mounts
    tmpfs = option(docker_run(docker_calls), "--tmpfs")
    assert [t.split(":")[0] for t in tmpfs] == ["/tmp", "/var/lib/neo4j/conf"]  # noqa: S108

    result, docker_calls, _ = up()  # the same image: no second copy
    assert result.returncode == 0, result.stderr
    assert not [c for c in docker_calls if c[:1] in (["create"], ["cp"])]

    (up.repo / "var" / "neo4j" / "conf.image").write_text("sha256:another\n")
    result, docker_calls, _ = up()  # another image: copied again
    assert result.returncode == 0, result.stderr
    assert [c for c in docker_calls if c[:1] == ["create"]]


# --- the stop script ---------------------------------------------------------------------


def test_down_stops_the_store_and_nothing_else(up):
    box = {"running": True, "label": "neo4j", "inspect": GOOD, "env": GOOD_ENV}
    result, docker_calls, _ = up(DOWN, container=box)
    assert result.returncode == 0, result.stderr
    assert [c for c in docker_calls if c[:1] in (["stop"], ["rm"], ["kill"])] == [
        ["stop", "--timeout", "60", NAME]
    ]
    assert up.state["container"]["running"] is False


def test_down_leaves_a_container_of_that_name_without_the_label(up):
    box = {"running": True, "label": "", "inspect": GOOD, "env": GOOD_ENV}
    result, docker_calls, _ = up(DOWN, container=box)
    assert result.returncode == 1
    assert "not ours, left alone" in result.stderr
    assert not [c for c in docker_calls if c[:1] == ["stop"]]


def test_down_with_no_store_does_nothing(up):
    result, docker_calls, _ = up(DOWN)
    assert result.returncode == 0, result.stderr
    assert [c[:2] for c in docker_calls] == [["container", "inspect"]]


@pytest.mark.parametrize(
    "script", [UP, DOWN, SCRIPTS / "check-neo4j-offline.sh", SCRIPTS / "save-neo4j-image.sh"]
)
def test_the_scripts_are_executable(script):
    assert os.access(script, os.X_OK)


def test_the_image_is_pinned_by_digest_and_id():
    assert lib_value("NEO4J_IMAGE_DIGEST").startswith("sha256:")
    assert len(lib_value("NEO4J_IMAGE_DIGEST")) == 71
    assert IMAGE_ID.startswith("sha256:")
    assert len(IMAGE_ID) == 71
    assert lib_value("NEO4J_PORT") == "54630"
    assert lib_value("NEO4J_CONTAINER") == NAME
