"""``var/`` is the owner's alone (user decision 11 of 2026-12-12, threat model question 13):
made ``0700`` where the app and the scripts make it, refused when group or others may use it.

The app: ``hugin.core.private_dirs``, through which every store's directory is made. The
scripts: ``scripts/lib/private-var.sh``, and ``deploy/devbox/hugin-jail`` on its own.
"""

import os
import re
import shutil
import stat
import subprocess
from datetime import UTC, datetime

import pytest

from hugin.calllog import Body, CallLogError, JsonlCallLog, RequestEntry
from hugin.core import private_dirs
from hugin.core.config import BACKEND_DIR, REPO_ROOT
from hugin.core.private_dirs import OpenDirectoryError, check_var_dir, make_private_dirs

pytestmark = pytest.mark.unit

LIB = REPO_ROOT / "scripts" / "lib" / "private-var.sh"
WRAPPER = REPO_ROOT / "deploy" / "devbox" / "hugin-jail"


def mode_of(path):
    return stat.S_IMODE(path.lstat().st_mode)


@pytest.fixture
def devbox_umask():
    """devbox's umask, under which a plain mkdir makes a directory 0775."""
    old = os.umask(0o002)
    yield
    os.umask(old)


@pytest.fixture
def var_dir(tmp_path, monkeypatch):
    """The app's var/ moved into the test's own directory."""
    var = tmp_path / "checkout" / "var"
    monkeypatch.setattr(private_dirs, "VAR_DIR", var)
    return var


# --- the app ---------------------------------------------------------------------------


def test_every_directory_made_on_the_way_is_0700(var_dir, devbox_umask):
    """Path.mkdir(parents=True) makes the parents 0775 here: that is how var/ came to be open."""
    store = var_dir / "retrieval" / "run"
    make_private_dirs(store)
    for path in (var_dir.parent, var_dir, var_dir / "retrieval", store):
        assert mode_of(path) == 0o700, path


@pytest.mark.parametrize("mode", [0o750, 0o705, 0o775, 0o701])
def test_a_var_open_to_group_or_others_is_refused(var_dir, mode):
    var_dir.mkdir(parents=True)
    var_dir.chmod(mode)
    with pytest.raises(OpenDirectoryError) as refused:
        make_private_dirs(var_dir / "calllog")
    assert refused.value.strerror == (
        f"{var_dir} is open to other users (mode {mode:o}): chmod 700 {var_dir}"
    )
    assert not (var_dir / "calllog").exists()


def test_var_itself_is_checked_too(var_dir):
    var_dir.mkdir(parents=True)
    var_dir.chmod(0o755)
    with pytest.raises(OpenDirectoryError, match="chmod 700"):
        make_private_dirs(var_dir)


@pytest.mark.parametrize("kind", ["link", "file"])
def test_a_var_that_is_not_a_directory_is_refused(var_dir, tmp_path, kind):
    var_dir.parent.mkdir()
    if kind == "link":
        (tmp_path / "elsewhere").mkdir(mode=0o700)
        var_dir.symlink_to(tmp_path / "elsewhere")
    else:
        var_dir.touch()
    with pytest.raises(OpenDirectoryError, match="is not a directory"):
        check_var_dir(var_dir)


def test_a_directory_outside_var_is_made_0700_and_not_checked(var_dir, tmp_path):
    """A test's own store (tmp_path): made the same way; its caller checks what it needs."""
    loose = tmp_path / "loose"
    loose.mkdir()
    loose.chmod(0o775)
    make_private_dirs(loose / "store")
    assert mode_of(loose / "store") == 0o700


async def test_the_call_log_refuses_an_open_var(var_dir):
    var_dir.mkdir(parents=True)
    var_dir.chmod(0o775)
    request = RequestEntry(
        call_id="a" * 32,
        started_at=datetime(2026, 12, 12, 3, 0, tzinfo=UTC),
        model_id="test-model",
        config_version="c" * 64,
        adapter="openai_compat",
        endpoint="http://127.0.0.1:8081/v1",
        body=Body.of(b"{}"),
    )
    with pytest.raises(CallLogError, match=r"is open to other users \(mode 775\): chmod 700"):
        await JsonlCallLog(var_dir / "calllog").append(request)
    assert not (var_dir / "calllog").exists()


def test_no_store_directory_is_made_with_the_umasks_mode():
    """Every directory under hugin/ is made through make_private_dirs or with mode 0o700:
    no mkdir(parents=True) outside it, no mkdir without a mode."""
    found = []
    for path in (BACKEND_DIR / "hugin").rglob("*.py"):
        if path.name == "private_dirs.py":
            continue
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if re.search(r"\.mkdir\(", line) and (
                "parents=True" in line or "mode=0o700" not in line
            ):
                found.append(f"{path.relative_to(BACKEND_DIR)}:{number}")
    assert found == []


# --- the scripts ---------------------------------------------------------------------------


def private_var(checkout):
    return subprocess.run(  # noqa: S603 (fixed argv)
        ["/bin/bash", "-c", 'source "$1" && private_var "$2"', "test-script", LIB, checkout],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
        env={"PATH": "/usr/bin:/bin"},
    )


def test_the_scripts_make_a_missing_var_0700(tmp_path, devbox_umask):
    result = private_var(tmp_path)
    assert result.returncode == 0, result.stderr
    assert mode_of(tmp_path / "var") == 0o700


def test_the_scripts_accept_a_var_of_the_owners_alone(tmp_path):
    (tmp_path / "var").mkdir(mode=0o700)
    assert private_var(tmp_path).returncode == 0


@pytest.mark.parametrize("mode", [0o750, 0o775, 0o2770, 0o701])
def test_the_scripts_refuse_a_var_open_to_others(tmp_path, mode):
    (tmp_path / "var").mkdir()
    (tmp_path / "var").chmod(mode)
    result = private_var(tmp_path)
    assert result.returncode == 1
    var = tmp_path / "var"
    assert result.stderr == (
        f"test-script: {var} is open to other users (mode {mode:o}): chmod 700 {var}\n"
    )


@pytest.mark.parametrize("kind", ["link", "file"])
def test_the_scripts_refuse_a_var_that_is_not_a_directory(tmp_path, kind):
    if kind == "link":
        (tmp_path / "elsewhere").mkdir(mode=0o700)
        (tmp_path / "var").symlink_to(tmp_path / "elsewhere")
    else:
        (tmp_path / "var").touch()
    result = private_var(tmp_path)
    assert result.returncode == 1
    assert "is not a directory" in result.stderr


# Scripts that write under var/ on the host. hugin-jail checks on its own (it is copied alone
# into the tests' checkouts).
WRITERS = (
    "scripts/e2e.sh",
    "scripts/check-embed-router.sh",
    "scripts/check-neo4j-offline.sh",
    "scripts/check-supabase-offline.sh",
    "scripts/fetch-playwright.sh",
    "scripts/fetch-orchestration-probe.sh",
    "scripts/neo4j-up.sh",
    "tools/supabase/supabase",
)


# A mkdir of a path under var/: named outright, or through the variable a script keeps it in.
VAR_WRITE = r"mkdir[^\n]*(\$repo/var|NEO4J_STATE|SUPABASE_HOME|\$out\b)"


@pytest.mark.parametrize("relative", WRITERS)
def test_each_script_that_writes_under_var_checks_it_first(relative):
    text = (REPO_ROOT / relative).read_text()
    check = text.index('private_var "$repo" || exit 1')
    first_write = min(match.start() for match in re.finditer(VAR_WRITE, text))
    assert check < first_write


def test_every_script_that_names_var_is_listed():
    """A new script that writes under var/ joins WRITERS (or says why not)."""
    names = {
        str(path.relative_to(REPO_ROOT))
        for path in [*(REPO_ROOT / "scripts").glob("*.sh"), REPO_ROOT / "tools/supabase/supabase"]
        if re.search(VAR_WRITE, path.read_text())
    }
    assert names <= set(WRITERS)


# The host side of a bridge: makes the listening unix socket and waits (as in test_deploy.py).
FAKE_SOCAT = """#!/usr/bin/env python3
import socket, sys, time
for arg in sys.argv[1:]:
    if arg.startswith("UNIX-LISTEN:"):
        s = socket.socket(socket.AF_UNIX)
        s.bind(arg.split(":", 1)[1].split(",")[0])
        s.listen(1)
time.sleep(30)
"""


def run_wrapper(checkout, tmp_path):
    """The copied hugin-jail with jail.conf beside it, up to a systemd-run that records that
    it ran."""
    here = checkout / "deploy" / "devbox"
    here.mkdir(parents=True)
    shutil.copy2(WRAPPER, here / WRAPPER.name)
    shutil.copy2(WRAPPER.parent / "jail.conf", here / "jail.conf")
    (checkout / "app" / "backend").mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ran = tmp_path / "ran"
    fakes = (("systemd-run", f"#!/bin/bash\ntouch {ran}\n"), ("systemctl", "#!/bin/bash\n"))
    for name, body in fakes:
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    (bin_dir / "socat").write_text(FAKE_SOCAT)
    (bin_dir / "socat").chmod(0o755)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    result = subprocess.run(  # noqa: S603 (our wrapper's copy, fixed argv)
        [str(here / WRAPPER.name), "true"],
        env={"PATH": f"{bin_dir}:/usr/bin:/bin", "XDG_RUNTIME_DIR": str(runtime)},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return result, ran.exists()


def test_the_jail_refuses_an_open_var_before_the_unit_starts(tmp_path):
    checkout = tmp_path / "checkout"
    (checkout / "var").mkdir(parents=True)
    (checkout / "var").chmod(0o775)
    result, ran = run_wrapper(checkout, tmp_path)
    assert result.returncode == 1
    var = checkout / "var"
    assert f"{var} is open to other users (mode 775): chmod 700 {var}" in result.stderr
    assert not ran


def test_the_jail_makes_a_missing_var_0700(tmp_path, devbox_umask):
    checkout = tmp_path / "checkout"
    result, ran = run_wrapper(checkout, tmp_path)
    assert result.returncode == 0, result.stderr
    assert ran
    assert mode_of(checkout / "var") == 0o700
