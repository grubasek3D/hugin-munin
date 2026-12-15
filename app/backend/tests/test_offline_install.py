"""Package 0.6: the offline set and the install from it, in throwaway checkouts.

The real run is ``scripts/check-fresh-install.sh``: a fresh clone, installed from the set and
started, in the network jail. Here the build runs with a fake Poetry and a fake ``pip
download``; the install runs for real, on a wheel made by the test, in an empty network
namespace (``unshare --net``), so not even a broken script could fetch anything. An audit
hook in every Python process of the install records each name lookup and connection, so a
test can tell that nothing was even tried.
"""

import base64
import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

SCRIPTS = REPO_ROOT / "scripts"
PYTHON = Path(sys.executable).resolve()
PYTHON_VERSION = "{}.{}".format(*sys.version_info[:2])
LOCK = "# a poetry.lock\n"

# Records the arguments, writes the requirements to --output.
FAKE_POETRY = """#!/bin/bash
printf '%s\\0' "$@" > "$FAKE_LOG/poetry"
for arg; do case $arg in --output=*) cp "$FAKE_REQUIREMENTS" "${arg#--output=}";; esac; done
"""

# The dev venv's python: `-m pip download` records its arguments and copies the test's
# wheels to --dest; anything else goes to the real interpreter.
FAKE_DEV_PYTHON = f"""#!/bin/bash
if [[ "$1 $2 $3" == "-m pip download" ]]; then
  printf '%s\\0' "$@" > "$FAKE_LOG/pip"
  for arg; do case $arg in --dest=*) cp "$FAKE_WHEELS"/*.whl "${{arg#--dest=}}";; esac; done
  exit "${{FAKE_PIP_EXIT:-0}}"
fi
exec {PYTHON} "$@"
"""

# sitecustomize.py on PYTHONPATH: venv creation and pip load it, and log every network
# event to $HM_NETWORK_LOG. pip's --isolated ignores PIP_ variables, not PYTHONPATH. Each
# process that loads it also leaves a line in $HM_NETWORK_LOG.processes, the proof that
# an empty network log was watched.
NETWORK_HOOK = """import os, sys

with open(os.environ["HM_NETWORK_LOG"] + ".processes", "a") as processes:
    processes.write(f"{os.getpid()}\\n")

def _record(event, args):
    if event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.connect",
                 "socket.sendto", "socket.sendmsg"}:
        with open(os.environ["HM_NETWORK_LOG"], "a") as log:
            log.write(f"{event} {args[1:]!r}\\n")

sys.addaudithook(_record)
"""


def _record_digest(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def make_wheel(directory: Path, name: str, version: str = "1.0") -> Path:
    """A pure-Python wheel holding one module, ``<name>.py``."""
    dist_info = f"{name}-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    wheel_info = "Wheel-Version: 1.0\nGenerator: hugin-tests\nRoot-Is-Purelib: true\n"
    files = {
        f"{name}.py": b"WHERE = 'offline set'\n",
        f"{dist_info}/METADATA": metadata.encode(),
        f"{dist_info}/WHEEL": f"{wheel_info}Tag: py3-none-any\n".encode(),
    }
    record = [f"{path},sha256={_record_digest(data)},{len(data)}" for path, data in files.items()]
    files[f"{dist_info}/RECORD"] = "".join(
        f"{line}\n" for line in [*record, f"{dist_info}/RECORD,,"]
    ).encode()
    directory.mkdir(parents=True, exist_ok=True)
    wheel = directory / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for path, data in files.items():
            archive.writestr(path, data)
    return wheel


def requirement(name: str, data: bytes, version: str = "1.0") -> str:
    return f"{name}=={version} --hash=sha256:{hashlib.sha256(data).hexdigest()}\n"


def make_checkout(root: Path) -> Path:
    """The scripts and the lock file, where a clone has them."""
    (root / "scripts").mkdir(parents=True)
    for script in ("build-offline-set.sh", "offline-install.sh"):
        shutil.copy2(SCRIPTS / script, root / "scripts" / script)
    backend = root / "app" / "backend"
    backend.mkdir(parents=True)
    (backend / "poetry.lock").write_text(LOCK)
    return root


def make_set(directory: Path, requirements: str, *, lock: str = LOCK) -> Path:
    """An offline set as the build leaves it, around wheels already in ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "requirements.txt").write_text(requirements)
    (directory / "poetry.lock").write_text(lock)
    (directory / "python-version").write_text(f"{PYTHON_VERSION}\n")
    return directory


@pytest.fixture
def run(tmp_path):
    """Run a script of a checkout, with python3 being this interpreter and HOME a temp dir.

    The install runs in an empty network namespace, with the network hook loaded."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "python3").symlink_to(PYTHON)
    home = tmp_path / "home"
    home.mkdir()
    hook_dir = tmp_path / "hook"
    hook_dir.mkdir()
    (hook_dir / "sitecustomize.py").write_text(NETWORK_HOOK)
    unshare = shutil.which("unshare")
    if unshare is None:
        pytest.fail("unshare (util-linux) not found: the install tests run without a network")

    def run(checkout: Path, script: str, *args: str, **env: str):
        command = [str(checkout / "scripts" / script), *args]
        if script == "offline-install.sh":
            command = [unshare, "--map-current-user", "--net", *command]
            env = {
                "PYTHONPATH": str(hook_dir),
                "HM_NETWORK_LOG": str(network_log(tmp_path)),
                **env,
            }
        return subprocess.run(  # noqa: S603 (our scripts, arguments from the tests)
            command,
            env={"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(home), **env},
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )

    return run


@pytest.fixture
def dev_checkout(tmp_path):
    """A checkout with a dev venv (the fake python) and a fake Poetry on PATH."""
    checkout = make_checkout(tmp_path / "dev")
    venv_bin = checkout / "app" / "backend" / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").write_text(FAKE_DEV_PYTHON)
    (venv_bin / "python").chmod(0o755)
    (tmp_path / "bin").mkdir(exist_ok=True)
    (tmp_path / "bin" / "poetry").write_text(FAKE_POETRY)
    (tmp_path / "bin" / "poetry").chmod(0o755)
    (tmp_path / "log").mkdir()
    return checkout


def fake_env(tmp_path, wheels: Path, requirements: str) -> dict[str, str]:
    (tmp_path / "exported.txt").write_text(requirements)
    return {
        "FAKE_LOG": str(tmp_path / "log"),
        "FAKE_WHEELS": str(wheels),
        "FAKE_REQUIREMENTS": str(tmp_path / "exported.txt"),
    }


def logged_args(tmp_path, tool: str) -> list[str]:
    return (tmp_path / "log" / tool).read_text().split("\0")[:-1]


def network_log(tmp_path) -> Path:
    return tmp_path / "network.log"


def network_attempts(tmp_path) -> list[str]:
    """What the install's Python processes tried on the network.

    Fails when no process loaded the hook: then an empty log would prove nothing."""
    processes = network_log(tmp_path).with_name("network.log.processes")
    # The venv's python running pip, and the ones creating the venv (venv, ensurepip).
    assert len(processes.read_text().splitlines()) >= 2
    path = network_log(tmp_path)
    return path.read_text().splitlines() if path.exists() else []


def test_a_set_built_here_installs_in_a_fresh_checkout_with_no_network(tmp_path, run, dev_checkout):
    wheel = make_wheel(tmp_path / "pypi", "hm_probe")
    requirements = requirement("hm-probe", wheel.read_bytes())

    built = run(
        dev_checkout, "build-offline-set.sh", **fake_env(tmp_path, wheel.parent, requirements)
    )
    assert built.returncode == 0, built.stderr
    wheels = dev_checkout / "vendor" / "wheels"
    assert sorted(path.name for path in wheels.iterdir()) == [
        wheel.name,
        "poetry.lock",
        "python-version",
        "requirements.txt",
    ]
    assert (wheels / "requirements.txt").read_text() == requirements
    assert (wheels / "poetry.lock").read_text() == LOCK
    assert (wheels / "python-version").read_text() == f"{PYTHON_VERSION}\n"
    assert not (dev_checkout / "vendor" / "wheels.new").exists()
    poetry_args = logged_args(tmp_path, "poetry")
    assert poetry_args[poetry_args.index("export") :][:2] == ["export", "--with=dev"]
    assert "--without-hashes" not in poetry_args
    assert {"--isolated", "--only-binary=:all:", "--require-hashes"} <= set(
        logged_args(tmp_path, "pip")
    )

    fresh = make_checkout(tmp_path / "fresh")
    installed = run(fresh, "offline-install.sh", str(wheels))
    assert installed.returncode == 0, installed.stderr
    probe = subprocess.run(  # noqa: S603 (the venv the script made)
        [
            fresh / "app" / "backend" / ".venv" / "bin" / "python",
            "-c",
            "import hm_probe; print(hm_probe.WHERE)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.stdout == "offline set\n"
    assert network_attempts(tmp_path) == []


def test_a_package_missing_from_the_set_fails_the_install_and_nothing_is_fetched(tmp_path, run):
    wheel = make_wheel(tmp_path / "set", "hm_probe")
    requirements = requirement("hm-probe", wheel.read_bytes()) + requirement("hm-absent", b"x")
    wheels = make_set(tmp_path / "set", requirements)
    checkout = make_checkout(tmp_path / "checkout")

    result = run(checkout, "offline-install.sh", str(wheels))

    assert result.returncode != 0
    assert "No matching distribution found for hm-absent" in result.stderr
    assert network_attempts(tmp_path) == []
    assert "install failed" in result.stderr
    assert not (checkout / "app" / "backend" / ".venv").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda wheels: (wheels / "requirements.txt").unlink(), "no offline set in"),
        (
            lambda wheels: (wheels / "poetry.lock").write_text("# another lock\n"),
            "another poetry.lock",
        ),
        (
            lambda wheels: (wheels / "python-version").write_text("3.99\n"),
            "the set is for Python 3.99",
        ),
    ],
    ids=["no set", "another lock", "another python"],
)
def test_a_set_that_does_not_fit_the_checkout_is_refused_before_any_install(
    tmp_path, run, change, message
):
    wheel = make_wheel(tmp_path / "set", "hm_probe")
    wheels = make_set(tmp_path / "set", requirement("hm-probe", wheel.read_bytes()))
    change(wheels)
    checkout = make_checkout(tmp_path / "checkout")

    result = run(checkout, "offline-install.sh", str(wheels))

    assert result.returncode == 1
    assert message in result.stderr
    assert not (checkout / "app" / "backend" / ".venv").exists()


def test_an_existing_venv_is_refused_and_left_as_it_was(tmp_path, run):
    wheel = make_wheel(tmp_path / "set", "hm_probe")
    wheels = make_set(tmp_path / "set", requirement("hm-probe", wheel.read_bytes()))
    checkout = make_checkout(tmp_path / "checkout")
    venv = checkout / "app" / "backend" / ".venv"
    venv.mkdir()
    (venv / "kept").write_text("a developer's venv\n")

    result = run(checkout, "offline-install.sh", str(wheels))

    assert result.returncode == 1
    assert "exists: remove it" in result.stderr
    assert [path.name for path in venv.iterdir()] == ["kept"]


def test_a_failed_build_leaves_the_previous_set_in_place(tmp_path, run, dev_checkout):
    wheel = make_wheel(tmp_path / "pypi", "hm_probe")
    previous = make_set(dev_checkout / "vendor" / "wheels", "# the previous set\n")
    env = fake_env(tmp_path, wheel.parent, requirement("hm-probe", wheel.read_bytes()))

    result = run(dev_checkout, "build-offline-set.sh", FAKE_PIP_EXIT="1", **env)

    assert result.returncode != 0
    assert (previous / "requirements.txt").read_text() == "# the previous set\n"
    assert not (dev_checkout / "vendor" / "wheels.new").exists()


@pytest.mark.parametrize(
    "script", ["build-offline-set.sh", "offline-install.sh", "check-fresh-install.sh"]
)
def test_the_scripts_are_executable(script):
    assert (SCRIPTS / script).stat().st_mode & 0o111
