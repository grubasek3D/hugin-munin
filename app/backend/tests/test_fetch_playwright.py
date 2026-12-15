"""scripts/fetch-playwright.sh (step PW0; user decisions D112, D114, D116, 2026-11-14), on fakes.

The script adds @playwright/test to the explorer's frontend and fetches Chromium's headless
shell into vendor/ms-playwright/. Here ``npm`` and ``npx`` are fakes that record each call and
play the registry, npm's installs and Playwright's installer from fixtures; ``node`` is the
real Node 26 of /opt/node, which the lock checker (scripts/lib/npm-lock-check.cjs) needs. Each
run is a scratch checkout, run as root of a fresh user namespace with a network namespace of
its own: a veth pair and no route, so the script's jail check (no interface but lo) passes and
nothing can reach the network. The checker is also run directly on locks built here and on
the real lock of app/frontend.
"""

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

SCRIPT = REPO_ROOT / "scripts" / "fetch-playwright.sh"
CHECKER = REPO_ROOT / "scripts" / "lib" / "npm-lock-check.cjs"
FRONTEND_ENV = REPO_ROOT / "scripts" / "lib" / "frontend-env.sh"
PRIVATE_VAR = REPO_ROOT / "scripts" / "lib" / "private-var.sh"
NODE = Path("/opt/node/bin/node")
NS_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
REGISTRY = "https://registry.npmjs.org/"
_PIN = re.search(r"^PW_VERSION=(\S+)$", SCRIPT.read_text(), re.MULTILINE)
assert _PIN, "no PW_VERSION= line in the script"
PW_VERSION = _PIN[1]

needs_node = pytest.mark.skipif(
    not NODE.is_file(), reason="Node 26 not in /opt/node (scripts/install-node.sh)"
)

# The fakes record one line per call: tool, working directory, the network interfaces they
# see, the settings the script must give them, then the arguments; fields end with \x1f.
RECORD = r"""record() {
  local ifaces
  ifaces="$(awk -F: 'NR > 2 { gsub(/ /, "", $1); printf "%s ", $1 }' /proc/self/net/dev)"
  printf '%s\x1f' "$1" "$PWD" "$ifaces" "${npm_config_offline-}" \
    "${npm_config_userconfig-}" "${PLAYWRIGHT_BROWSERS_PATH-}" \
    "${PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD-unset}" "${PLAYWRIGHT_DOWNLOAD_HOST-unset}" \
    "${@:2}" >>"$FAKE_DIR/calls"
  echo >>"$FAKE_DIR/calls"
}
"""
# npm view: the fixture's metadata; npm install --package-lock-only: the fixture's new
# package.json and lock; npm ci: node_modules/<key>/package.json from the lock, as npm would
# install it on linux (a package for another os left out).
FAKE_NPM = (
    "#!/bin/bash\n"
    + RECORD
    + r"""record npm "$@"
case "$1" in
  --version) echo 11.20.0 ;;
  view) [[ ! -e "$FAKE_DIR/view.json" ]] || cat "$FAKE_DIR/view.json" ;;
  install)
    cp "$FAKE_DIR/after-package.json" package.json
    cp "$FAKE_DIR/after-lock.json" package-lock.json ;;
  ci)
    rm -rf node_modules
    node -e '
      const fs = require("fs"), path = require("path");
      const lock = JSON.parse(fs.readFileSync("package-lock.json", "utf8"));
      for (const [key, e] of Object.entries(lock.packages)) {
        if (!key || (e.os && !e.os.includes(process.platform))) continue;
        const name = key.slice(key.lastIndexOf("node_modules/") + 13);
        const version = process.env.FAKE_INSTALLED_WRONG === name ? "0.0.1" : e.version;
        fs.mkdirSync(key, { recursive: true });
        fs.writeFileSync(path.join(key, "package.json"),
          JSON.stringify({ name, version, engines: e.engines }));
      }' ;;
  *) echo "fake npm: unexpected $*" >&2; exit 2 ;;
esac
"""
)
# npx --no -- playwright ...: the version, the dry run's text, or an install that makes the
# trees of the dry run (and FAKE_INSTALL_EXTRA's directories) and prints the download lines.
FAKE_NPX = (
    "#!/bin/bash\n"
    + RECORD
    + r"""record npx "$@"
[[ "$1 $2 $3" == "--no -- playwright" ]] || { echo "fake npx: unexpected $*" >&2; exit 2; }
shift 3
b="$PLAYWRIGHT_BROWSERS_PATH"
case "$*" in
  --version) echo "Version $FAKE_PW_VERSION" ;;
  "install --dry-run --only-shell chromium") sed "s|@BROWSERS@|$b|g" "$FAKE_DIR/dry-run.txt" ;;
  "install --only-shell chromium")
    shell="$b/chromium_headless_shell-9001/chrome-headless-shell-linux64"
    mkdir -p "$shell" "$b/ffmpeg-9002" "$b/.links"
    if [[ "${FAKE_NO_EXE:-}" != 1 ]]; then
      printf '#!/bin/sh\nexit 0\n' >"$shell/chrome-headless-shell"
      chmod +x "$shell/chrome-headless-shell"
    fi
    echo resources >"$shell/resources.pak"
    echo ffmpeg >"$b/ffmpeg-9002/ffmpeg-linux"
    echo "$PWD/node_modules/playwright-core" >"$b/.links/0123abcd"
    for extra in ${FAKE_INSTALL_EXTRA:-}; do mkdir -p "$b/$extra"; done
    sed "s|@BROWSERS@|$b|g" "$FAKE_DIR/install-output.txt"
    [[ -z "${FAKE_HOST_WARNING:-}" ]] \
      || echo "Host system is missing dependencies to run browsers." >&2 ;;
  *) echo "fake npx: unexpected $*" >&2; exit 2 ;;
esac
"""
)
DRY_RUN = """browser: chromium-headless-shell version 100.0.0.1
  Install location:    @BROWSERS@/chromium_headless_shell-9001
  Download url:        https://downloads.example.test/shell-linux64.zip
  Download fallback 1: https://mirror.example.test/shell-linux64.zip

browser: ffmpeg
  Install location:    @BROWSERS@/ffmpeg-9002
  Download url:        https://downloads.example.test/ffmpeg-linux.zip

"""
# The same dry run in the format of Playwright 1.65.1 (seen on the registry's release,
# 2026-11-14): the browser's name is in "(playwright NAME vREVISION)", no "browser:" line.
DRY_RUN_1_65 = """Chrome Headless Shell 100.0.0.1 (playwright chromium-headless-shell v9001)
  Install location:    @BROWSERS@/chromium_headless_shell-9001
  Download url:        https://downloads.example.test/shell-linux64.zip

FFmpeg (playwright ffmpeg v9002)
  Install location:    @BROWSERS@/ffmpeg-9002
  Download url:        https://downloads.example.test/ffmpeg-linux.zip
  Download fallback 1: https://mirror.example.test/ffmpeg-linux.zip

"""
FULL_CHROMIUM_1_65 = """Chrome for Testing 100.0.0.1 (playwright chromium v9000)
  Install location:    @BROWSERS@/chromium-9000
  Download url:        https://downloads.example.test/chromium-linux64.zip

"""
FULL_CHROMIUM = """browser: chromium version 100.0.0.1
  Install location:    @BROWSERS@/chromium-9000
  Download url:        https://downloads.example.test/chromium-linux64.zip

"""
INSTALL_OUTPUT = """Downloading Chrome Headless Shell 100.0.0.1 (playwright v9001) \
from https://downloads.example.test/shell-linux64.zip
|■■■■■■■■■■■■■■■■■■■■| 100% of 1 MiB
Chrome Headless Shell 100.0.0.1 (playwright v9001) downloaded to \
@BROWSERS@/chromium_headless_shell-9001
Downloading FFMPEG playwright build v9002 from https://downloads.example.test/ffmpeg-linux.zip
FFMPEG playwright build v9002 downloaded to @BROWSERS@/ffmpeg-9002
"""
# Run a command as root of a fresh user, mount and network namespace: with a veth pair (no
# route out) unless $1 is "lo-only", and with $2, when not empty, bound read-only.
RUNNER = """set -e
ip="$(PATH=/usr/sbin:/sbin:$PATH type -P ip)"
[[ "$1" == lo-only ]] || "$ip" link add hm0 type veth peer name hm1
if [[ -n "$2" ]]; then
  mount --bind "$2" "$2"
  mount -o remount,bind,ro "$2"
fi
shift 2
exec "$@"
"""


def sri(text: str) -> str:
    """A sha512 integrity value in npm's form, made from text (no literal hash in this file)."""
    return "sha512-" + base64.b64encode(hashlib.sha512(text.encode()).digest()).decode()


def entry(name: str, version: str, **extra) -> dict:
    base = name.rsplit("/", 1)[-1]
    return {
        "version": version,
        "resolved": f"{REGISTRY}{name}/-/{base}-{version}.tgz",
        "integrity": sri(f"{name}@{version}"),
        "license": "MIT",
        **extra,
    }


ROOT = {
    "name": "hugin-explorer",
    "version": "0.0.0",
    "dependencies": {"tslib": "^2.3.0"},
    "devDependencies": {"typescript": "~6.0.2"},
}
FSEVENTS = {
    "dev": True,
    "optional": True,
    "os": ["darwin"],
    "hasInstallScript": True,
    "engines": {"node": "^8.16.0 || ^10.6.0 || >=11.0.0"},
}


def before_lock() -> dict:
    return {
        "name": "hugin-explorer",
        "version": "0.0.0",
        "lockfileVersion": 3,
        "requires": True,
        "packages": {
            "": ROOT,
            "node_modules/tslib": entry("tslib", "2.8.1"),
            "node_modules/typescript": entry(
                "typescript", "6.0.3", dev=True, engines={"node": ">=14.17"}
            ),
            "node_modules/fsevents": entry("fsevents", "2.3.3", **FSEVENTS),
        },
    }


def after_lock(version: str = PW_VERSION) -> dict:
    lock = before_lock()
    root = {**ROOT, "devDependencies": {**ROOT["devDependencies"], "@playwright/test": version}}
    engines = {"node": ">=18"}
    lock["packages"] |= {
        "": root,
        "node_modules/@playwright/test": entry(
            "@playwright/test", version, dev=True, engines=engines
        ),
        "node_modules/playwright": entry("playwright", version, dev=True, engines=engines),
        "node_modules/playwright-core": entry(
            "playwright-core", version, dev=True, engines=engines
        ),
        "node_modules/playwright/node_modules/fsevents": entry("fsevents", "2.3.2", **FSEVENTS),
    }
    return lock


def package_json(lock: dict) -> dict:
    return {"name": "hugin-explorer", "version": "0.0.0", "private": True} | {
        key: lock["packages"][""][key] for key in ("dependencies", "devDependencies")
    }


def view(version: str = PW_VERSION, days_old: int = 300, **extra) -> dict:
    published = (datetime.now(UTC) - timedelta(days=days_old)).isoformat()
    return {
        "name": "@playwright/test",
        "version": version,
        "engines": {"node": ">=18"},
        "dist": {"integrity": sri(f"@playwright/test@{version}")},
        "dependencies": {"playwright": version},
        "time": {version: published, "99.0.0": datetime.now(UTC).isoformat()},
        "dist-tags": {"latest": "99.0.0"},
        **extra,
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def tool(name: str) -> str:
    path = shutil.which(name, path=NS_PATH)
    if path is None:
        pytest.fail(f"{name} not found: the script is tested in a namespace of the test's own")
    return path


class Checkout:
    """The script in a scratch checkout, its fakes, and the calls they recorded."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "checkout"
        lib = self.root / "scripts" / "lib"
        lib.mkdir(parents=True)
        self.frontend = self.root / "app" / "frontend"
        self.frontend.mkdir(parents=True)
        (self.root / "vendor").mkdir()
        self.script = self.root / "scripts" / SCRIPT.name
        shutil.copy2(SCRIPT, self.script)
        shutil.copy2(CHECKER, lib / CHECKER.name)
        shutil.copy2(PRIVATE_VAR, lib / PRIVATE_VAR.name)
        self.node_dir = tmp_path / "node"
        (self.node_dir / "bin").mkdir(parents=True)
        env_text = FRONTEND_ENV.read_text()
        assert env_text.count("FRONTEND_NODE=/opt/node\n") == 1
        (lib / FRONTEND_ENV.name).write_text(
            env_text.replace("FRONTEND_NODE=/opt/node\n", f"FRONTEND_NODE={self.node_dir}\n")
        )
        (self.node_dir / "bin" / "node").symlink_to(NODE)
        for name, text in (("npm", FAKE_NPM), ("npx", FAKE_NPX)):
            path = self.node_dir / "bin" / name
            path.write_text(text)
            path.chmod(0o755)
        self.fakes = tmp_path / "fakes"
        self.fakes.mkdir()
        (tmp_path / "tmp").mkdir()
        (tmp_path / "home").mkdir()
        self.tmp_path = tmp_path
        write_json(self.frontend / "package-lock.json", before_lock())
        write_json(self.frontend / "package.json", package_json(before_lock()))
        self.original = {
            name: (self.frontend / name).read_bytes()
            for name in ("package.json", "package-lock.json")
        }
        write_json(self.fakes / "view.json", view())
        write_json(self.fakes / "after-lock.json", after_lock())
        write_json(self.fakes / "after-package.json", package_json(after_lock()))
        (self.fakes / "dry-run.txt").write_text(DRY_RUN)
        (self.fakes / "install-output.txt").write_text(INSTALL_OUTPUT)

    @property
    def browsers(self) -> Path:
        return self.root / "vendor" / "ms-playwright"

    def run(
        self, *args: str, lo_only: bool = False, read_only: Path | None = None, **extra: str
    ) -> subprocess.CompletedProcess[str]:
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.tmp_path / "home"),
            "TMPDIR": str(self.tmp_path / "tmp"),
            "FAKE_DIR": str(self.fakes),
            "FAKE_PW_VERSION": PW_VERSION,
            **extra,
        }
        command = [tool("unshare"), "--map-root-user", "--mount", "--net", tool("bash")]
        return subprocess.run(  # noqa: S603 (our script, arguments from the tests)
            [
                *command,
                "-c",
                RUNNER,
                "bash",
                "lo-only" if lo_only else "veth",
                str(read_only or ""),
                str(self.script),
                *args,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )

    def calls(self, tool_name: str | None = None) -> list[dict]:
        path = self.fakes / "calls"
        found = []
        for line in path.read_text().splitlines() if path.exists() else []:
            name, cwd, ifaces, offline, userconfig, browsers, skip, host, *args = line.split(
                "\x1f"
            )[:-1]
            if tool_name in (None, name):
                found.append(
                    {
                        "tool": name,
                        "cwd": cwd,
                        "ifaces": ifaces.split(),
                        "offline": offline,
                        "userconfig": userconfig,
                        "browsers": browsers,
                        "skip": skip,
                        "host": host,
                        "args": args,
                    }
                )
        return found

    def fetch_dir(self) -> Path:
        return self.root / "var" / "fetch"

    def assert_frontend_unchanged(self) -> None:
        for name, data in self.original.items():
            assert (self.frontend / name).read_bytes() == data, name
        assert not (self.frontend / "node_modules").exists()
        assert not self.browsers.exists()


@pytest.fixture
def checkout(tmp_path):
    return Checkout(tmp_path)


@pytest.fixture
def full_run(checkout):
    """A whole run on the fakes, with a download host of the caller's that must stay out."""
    result = checkout.run(PLAYWRIGHT_DOWNLOAD_HOST="https://elsewhere.example.test")
    assert result.returncode == 0, result.stderr
    return result


@needs_node
def test_a_run_on_fakes_makes_its_calls_in_order_with_the_right_settings(checkout, full_run):
    calls = checkout.calls()
    steps = [(c["tool"], c["args"][:3]) for c in calls]
    assert steps == [
        ("npm", ["view", f"@playwright/test@{PW_VERSION}", "--json"]),
        ("npm", ["--version"]),
        ("npm", ["install", "--package-lock-only", "--save-dev"]),
        ("npm", ["ci", "--ignore-scripts", f"--registry={REGISTRY}"]),
        ("npx", ["--no", "--", "playwright"]),
        ("npx", ["--no", "--", "playwright"]),
        ("npm", ["ci", "--offline", "--ignore-scripts"]),
        ("npx", ["--no", "--", "playwright"]),
    ]
    view_call, _, install, fetch, dry_run, browser, offline_ci, version = calls
    assert f"--registry={REGISTRY}" in view_call["args"]
    assert install["args"] == [
        "install",
        "--package-lock-only",
        "--save-dev",
        "--save-exact",
        "--ignore-scripts",
        "--engine-strict",
        f"--registry={REGISTRY}",
        f"@playwright/test@{PW_VERSION}",
    ]
    assert dry_run["args"][3:] == ["install", "--dry-run", "--only-shell", "chromium"]
    assert browser["args"][3:] == ["install", "--only-shell", "chromium"]
    assert version["args"][3:] == ["--version"]
    for call in calls:
        assert call["cwd"] == str(checkout.frontend)
        assert call["userconfig"] == "/dev/null"
        assert call["browsers"] == str(checkout.browsers)
        assert call["host"] == "unset", "the caller's PLAYWRIGHT_ variables stay out"
        assert "--with-deps" not in call["args"]
    # The network is allowed for the fetch, and the browser's download is not switched off
    # for the installer alone; the offline checks run with no interface but lo.
    for call in (view_call, install, fetch):
        assert call["offline"] == "false"
    assert dry_run["skip"] == "1"
    assert browser["skip"] == "unset"
    for call in (offline_ci, version):
        assert call["offline"] == "true"
        assert call["ifaces"] == ["lo"]
    assert sorted(view_call["ifaces"]) == ["hm0", "hm1", "lo"]
    devdeps = json.loads((checkout.frontend / "package.json").read_text())["devDependencies"]
    assert devdeps["@playwright/test"] == PW_VERSION


@needs_node
def test_a_run_on_fakes_writes_the_list_of_what_was_fetched(checkout, full_run):
    lists = sorted(checkout.fetch_dir().glob("playwright-*.txt"))
    assert len(lists) == 1
    text = lists[0].read_text()
    assert text in full_run.stdout
    stamp = lists[0].name.removeprefix("playwright-").removesuffix(".txt")
    assert re.fullmatch(r"\d{8}T\d{6}Z", stamp)
    for package, version_ in (
        ("@playwright/test", PW_VERSION),
        ("playwright", PW_VERSION),
        ("playwright-core", PW_VERSION),
        ("playwright/node_modules/fsevents", "2.3.2"),
    ):
        name = package.rsplit("node_modules/", 1)[-1]
        integrity = sri(f"{name}@{version_}")
        assert re.search(
            rf"^{re.escape(package)}@{re.escape(version_)} {re.escape(integrity)} {REGISTRY}",
            text,
            re.MULTILINE,
        ), package
    assert "(optional; os darwin; has an install script, not run)" in text
    assert "tslib@" not in text, "only the new entries are listed"
    assert "Download url:        https://downloads.example.test/shell-linux64.zip" in text
    assert "Downloading FFMPEG playwright build v9002 from" in text
    assert "Playwright's host check: no warning" in text
    assert "chromium_headless_shell-9001: 2 files, " in text
    assert "ffmpeg-9002: 1 files, " in text
    exe = "vendor/ms-playwright/chromium_headless_shell-9001/chrome-headless-shell-linux64"
    assert f"headless shell: {exe}/chrome-headless-shell" in text
    assert f"npx playwright --version: Version {PW_VERSION}" in text
    assert "## Offline checks, in an empty network namespace" in text
    assert str(checkout.root) not in text, "paths in the list are relative to the checkout"


@needs_node
def test_a_run_on_fakes_keeps_the_hashes_the_old_files_and_the_installer_s_output(
    checkout, full_run
):
    lists = sorted(checkout.fetch_dir().glob("playwright-*.txt"))
    text = lists[0].read_text()
    stamp = lists[0].name.removeprefix("playwright-").removesuffix(".txt")
    sums = checkout.fetch_dir() / f"playwright-{stamp}.sha256"
    assert len(sums.read_text().splitlines()) == 3
    checked = subprocess.run(  # noqa: S603 (fixed program, a file of the test's own)
        [tool("sha256sum"), "--quiet", "-c", str(sums)],
        cwd=checkout.browsers,
        capture_output=True,
        text=True,
        check=False,
    )
    assert checked.returncode == 0, checked.stdout
    assert hashlib.sha256(sums.read_bytes()).hexdigest() in text
    before = checkout.fetch_dir() / f"playwright-{stamp}.before"
    for name, data in checkout.original.items():
        assert (before / name).read_bytes() == data
    log = (checkout.fetch_dir() / f"playwright-{stamp}.install.log").read_text()
    assert "Downloading Chrome Headless Shell 100.0.0.1" in log


@needs_node
def test_metadata_only_asks_the_registry_and_changes_nothing(checkout):
    result = checkout.run("--metadata")
    assert result.returncode == 0, result.stderr
    assert [c["args"][0] for c in checkout.calls()] == ["view"]
    assert f"@playwright/test@{PW_VERSION}: published " in result.stdout
    assert "registry's latest: 99.0.0" in result.stdout
    assert "younger than" not in result.stdout
    checkout.assert_frontend_unchanged()
    assert not checkout.fetch_dir().exists()


@needs_node
def test_a_release_younger_than_two_weeks_is_noted_not_refused(checkout):
    """D98 took the newest release over a waiting period: the age is for the review."""
    write_json(checkout.fakes / "view.json", view(days_old=3))
    result = checkout.run("--metadata")
    assert result.returncode == 0, result.stderr
    assert "note: younger than 14 days" in result.stdout
    write_json(checkout.fakes / "view.json", view(time={}))
    result = checkout.run("--metadata")
    assert result.returncode == 0, result.stderr
    assert f"@playwright/test@{PW_VERSION}: publish time unknown" in result.stdout


@pytest.mark.parametrize("args", [("--fetch",), ("--metadata", "--metadata")])
def test_a_bad_argument_is_a_usage_error(checkout, args):
    result = checkout.run(*args)
    assert result.returncode == 64
    assert checkout.calls() == []


def test_it_refuses_inside_the_jail(checkout):
    result = checkout.run(JAIL_CHECKOUT=str(checkout.root))
    assert result.returncode == 1
    assert "refusing to run in the jail (JAIL_CHECKOUT is set)" in result.stderr
    assert checkout.calls() == []


def test_it_refuses_in_a_network_namespace_with_only_lo(checkout):
    result = checkout.run(lo_only=True)
    assert result.returncode == 1
    assert "no network interface but lo" in result.stderr
    assert checkout.calls() == []


def test_it_refuses_a_read_only_checkout(checkout):
    result = checkout.run(read_only=checkout.root)
    assert result.returncode == 1
    assert f"{checkout.root} is not writable" in result.stderr
    assert checkout.calls() == []


def test_it_refuses_without_node_26(checkout):
    (checkout.node_dir / "bin" / "node").unlink()
    result = checkout.run()
    assert result.returncode == 1
    assert "node not found: install Node 26" in result.stderr
    fake_18 = checkout.node_dir / "bin" / "node"
    fake_18.write_text("#!/bin/sh\necho v18.19.1\n")
    fake_18.chmod(0o755)
    result = checkout.run()
    assert result.returncode == 1
    assert "is v18.19.1, not Node 26" in result.stderr
    assert checkout.calls() == []


@needs_node
@pytest.mark.parametrize("where", ["package.json", "browsers", ".npmrc"])
def test_it_refuses_when_playwright_or_an_npmrc_is_there_already(checkout, where):
    if where == "package.json":
        write_json(checkout.frontend / "package.json", package_json(after_lock()))
        expected = "@playwright/test is in"
    elif where == "browsers":
        checkout.browsers.mkdir()
        expected = "vendor/ms-playwright exists"
    else:
        (checkout.frontend / ".npmrc").write_text("registry=https://npm.example.test/\n")
        expected = ".npmrc exists"
    result = checkout.run()
    assert result.returncode == 1
    assert expected in result.stderr
    assert checkout.calls() == []


@needs_node
@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        (None, f"@playwright/test@{PW_VERSION} is not on the registry"),
        (view(deprecated="use another release"), "is deprecated: use another release"),
        (view(engines={"node": ">=99"}), 'engines.node ">=99" does not accept v26.'),
        (view(version="1.0.0"), f"not @playwright/test@{PW_VERSION}"),
    ],
)
def test_the_release_is_refused_before_anything_is_fetched(checkout, metadata, expected):
    if metadata is None:
        (checkout.fakes / "view.json").unlink()
    else:
        write_json(checkout.fakes / "view.json", metadata)
    result = checkout.run()
    assert result.returncode == 1
    assert expected in result.stderr
    assert [c["args"][0] for c in checkout.calls()] == ["view"]
    checkout.assert_frontend_unchanged()
    assert not checkout.fetch_dir().exists()


def _telemetry(lock: dict) -> None:
    lock["packages"]["node_modules/@sentry/core"] = entry("@sentry/core", "10.0.0", dev=True)


def _no_integrity(lock: dict) -> None:
    del lock["packages"]["node_modules/playwright-core"]["integrity"]


def _sha1(lock: dict) -> None:
    lock["packages"]["node_modules/playwright-core"]["integrity"] = "sha1-" + "A" * 27 + "="


def _elsewhere(lock: dict) -> None:
    lock["packages"]["node_modules/playwright"]["resolved"] = (
        "https://npm.example.test/playwright/-/playwright.tgz"
    )


def _changed(lock: dict) -> None:
    lock["packages"]["node_modules/tslib"] = entry("tslib", "2.9.0")


def _removed(lock: dict) -> None:
    del lock["packages"]["node_modules/typescript"]


def _engines(lock: dict) -> None:
    lock["packages"]["node_modules/playwright-core"]["engines"] = {"node": ">=99"}


def _bundled(lock: dict) -> None:
    lock["packages"]["node_modules/playwright/node_modules/ws"] = {
        "version": "8.0.0",
        "inBundle": True,
    }


@needs_node
@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (_telemetry, 'node_modules/@sentry/core: "@sentry/core" looks like a telemetry package'),
        (_no_integrity, "node_modules/playwright-core: no sha512 integrity hash"),
        (_sha1, "node_modules/playwright-core: no sha512 integrity hash"),
        (_elsewhere, 'node_modules/playwright: resolved from "https://npm.example.test/'),
        (_changed, "node_modules/tslib: changed from 2.8.1 to 2.9.0"),
        (_removed, "node_modules/typescript: removed from the lock"),
        (_engines, 'node_modules/playwright-core: engines.node ">=99" does not accept'),
        (_bundled, "node_modules/playwright/node_modules/ws: bundled in its parent"),
    ],
)
def test_a_refused_lock_is_put_back_and_kept_for_review(checkout, change, expected):
    lock = after_lock()
    change(lock)
    write_json(checkout.fakes / "after-lock.json", lock)
    result = checkout.run()
    assert result.returncode == 1
    assert f"refused: {expected}" in result.stderr
    assert "the new lock is refused" in result.stderr
    assert "package.json and package-lock.json put back as they were" in result.stderr
    assert [c["args"][0] for c in checkout.calls()] == ["view", "--version", "install"]
    checkout.assert_frontend_unchanged()
    refused = list(checkout.fetch_dir().glob("playwright-*.refused-lock.json"))
    assert len(refused) == 1
    assert json.loads(refused[0].read_text()) == lock


@needs_node
@pytest.mark.parametrize("spec", [f"^{PW_VERSION}", "1.0.0"])
def test_a_dev_dependency_that_is_not_the_exact_pin_is_refused(checkout, spec):
    package = package_json(after_lock())
    package["devDependencies"]["@playwright/test"] = spec
    write_json(checkout.fakes / "after-package.json", package)
    result = checkout.run()
    assert result.returncode == 1
    assert f'devDependencies["@playwright/test"] is "{spec}", not "{PW_VERSION}"' in result.stderr
    checkout.assert_frontend_unchanged()


@needs_node
def test_a_wrong_installed_version_stops_the_run_with_the_way_back(checkout):
    result = checkout.run(FAKE_INSTALLED_WRONG="playwright-core")
    assert result.returncode == 1
    assert "installed playwright-core@0.0.1, the lock says playwright-core@" in result.stderr
    assert "To undo, from the repository root:" in result.stderr
    assert re.search(r"^  b=var/fetch/playwright-\d{8}T\d{6}Z\.before$", result.stderr, re.M)
    assert "  scripts/offline-install-frontend.sh" in result.stderr
    for line in result.stderr.splitlines():
        if line.startswith("  "):
            assert len(line) <= 65, line
    assert checkout.calls("npx") == []


@needs_node
@pytest.mark.parametrize(
    ("dry_run", "expected"),
    [
        (
            DRY_RUN + FULL_CHROMIUM,
            "the dry run lists chromium: only chromium-headless-shell ffmpeg",
        ),
        (DRY_RUN.replace("@BROWSERS@/ffmpeg", "/elsewhere/ffmpeg"), "not under "),
        (
            "browser: ffmpeg" + DRY_RUN.split("browser: ffmpeg")[1],
            "the dry run does not list chromium-headless-shell",
        ),
        ("Browsers to install: chromium-headless-shell\n", "the dry run lists no browser"),
        (
            DRY_RUN_1_65 + FULL_CHROMIUM_1_65,
            "the dry run lists chromium: only chromium-headless-shell ffmpeg",
        ),
    ],
)
def test_the_dry_run_must_list_only_the_headless_shell(checkout, dry_run, expected):
    (checkout.fakes / "dry-run.txt").write_text(dry_run)
    result = checkout.run()
    assert result.returncode == 1
    assert expected in result.stderr
    npx = checkout.calls("npx")
    assert [c["args"][3:5] for c in npx] == [["install", "--dry-run"]]
    assert not checkout.browsers.exists()
    assert "To undo, from the repository root:" in result.stderr


@needs_node
@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        (
            {"FAKE_INSTALL_EXTRA": "chromium-9000"},
            "chromium-9000 was installed but not in the dry run",
        ),
        ({"FAKE_NO_EXE": "1"}, "not one executable named headless_shell chrome-headless-shell"),
        ({"FAKE_PW_VERSION": "0.0.1"}, 'printed "Version 0.0.1", not "Version '),
    ],
)
def test_what_the_installer_left_is_checked(checkout, extra, expected):
    result = checkout.run(**extra)
    assert result.returncode == 1
    assert expected in result.stderr
    assert "To undo, from the repository root:" in result.stderr


@needs_node
def test_the_installer_s_host_warning_goes_into_the_list(checkout):
    result = checkout.run(FAKE_HOST_WARNING="1")
    assert result.returncode == 0, result.stderr
    assert "Playwright's host check: libraries missing on this host" in result.stdout


@needs_node
def test_frontend_env_points_playwright_at_the_repository_and_drops_the_caller_s_settings(
    checkout,
):
    shown = subprocess.run(  # noqa: S603 (fixed programs, the test's own scratch files)
        [
            tool("bash"),
            "-c",
            'repo="$1"; source "$2"; frontend_env || exit 1; env',
            "bash",
            str(checkout.root),
            str(checkout.root / "scripts" / "lib" / FRONTEND_ENV.name),
        ],
        env={
            "PATH": "/usr/bin:/bin",
            "PLAYWRIGHT_DOWNLOAD_HOST": "https://elsewhere.example.test",
            "PLAYWRIGHT_BROWSERS_PATH": "/elsewhere",
            "PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD": "0",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert shown.returncode == 0, shown.stderr
    env = dict(line.split("=", 1) for line in shown.stdout.splitlines() if "=" in line)
    playwright = {key: value for key, value in env.items() if key.startswith("PLAYWRIGHT_")}
    assert playwright == {
        "PLAYWRIGHT_BROWSERS_PATH": str(checkout.root / "vendor" / "ms-playwright"),
        "PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD": "1",
    }


# The checker alone.


def check(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 (fixed program, files of the test's own)
        [str(NODE), str(CHECKER), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
        env={"PATH": "/usr/bin:/bin"},
    )


@needs_node
def test_the_real_lock_with_playwright_added_passes_the_checks(tmp_path):
    """No false alarm on any of the frontend's real packages (431 on 2026-11-14)."""
    frontend = REPO_ROOT / "app" / "frontend"
    real = json.loads((frontend / "package-lock.json").read_text())
    if "node_modules/@playwright/test" in real["packages"]:
        pytest.skip("Playwright is in the lock already")
    added = after_lock()
    lock = json.loads(json.dumps(real))
    lock["packages"][""].setdefault("devDependencies", {})["@playwright/test"] = PW_VERSION
    for key in (
        "node_modules/@playwright/test",
        "node_modules/playwright",
        "node_modules/playwright-core",
        "node_modules/playwright/node_modules/fsevents",
    ):
        lock["packages"][key] = added["packages"][key]
    package = json.loads((frontend / "package.json").read_text())
    package["devDependencies"]["@playwright/test"] = PW_VERSION
    write_json(tmp_path / "after.json", lock)
    write_json(tmp_path / "package.json", package)
    result = check(
        "lock",
        REGISTRY,
        frontend / "package-lock.json",
        tmp_path / "after.json",
        tmp_path / "package.json",
        "@playwright/test",
        PW_VERSION,
    )
    assert result.returncode == 0, result.stderr
    assert len(result.stdout.splitlines()) == 4


@needs_node
@pytest.mark.parametrize(
    ("name", "telemetry"),
    [
        ("@opentelemetry/api", True),
        ("@sentry/browser", True),
        ("posthog-js", True),
        ("dd-trace", True),
        ("@datadog/browser-rum", True),
        ("@microsoft/applicationinsights-web", True),
        ("@microsoft/1ds-core-js", True),
        ("@segment/analytics-node", True),
        ("newrelic", True),
        ("@vercel/analytics", True),
        ("insight", True),
        ("segmented-control", False),
        ("heap", False),
        ("rxjs", False),
        ("@angular/core", False),
        ("playwright-core", False),
    ],
)
def test_telemetry_names_are_told_apart(tmp_path, name, telemetry):
    before = before_lock()
    after = after_lock()
    after["packages"][f"node_modules/{name}"] = entry(name, "1.0.0", dev=True)
    write_json(tmp_path / "before.json", before)
    write_json(tmp_path / "after.json", after)
    write_json(tmp_path / "package.json", package_json(after))
    result = check(
        "lock",
        REGISTRY,
        tmp_path / "before.json",
        tmp_path / "after.json",
        tmp_path / "package.json",
        "@playwright/test",
        PW_VERSION,
    )
    assert (f'"{name}" looks like a telemetry package' in result.stderr) is telemetry
    assert result.returncode == (1 if telemetry else 0), result.stderr


@needs_node
def test_the_checker_s_usage_error(tmp_path):
    assert check("lock", "only-one").returncode == 64
    assert check("unknown").returncode == 64


def test_the_fetch_is_gitignored():
    ignored = subprocess.run(  # noqa: S603 (fixed program and path)
        [tool("git"), "-C", str(REPO_ROOT), "check-ignore", "-q", "vendor/ms-playwright/x"],
        check=False,
        env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1"},
    )
    assert ignored.returncode == 0


@needs_node
def test_a_run_on_fakes_reads_the_dry_run_format_of_playwright_1_65(checkout):
    """1.65.1 names each browser in "(playwright NAME vREVISION)" (monitor, 2026-11-14)."""
    (checkout.fakes / "dry-run.txt").write_text(DRY_RUN_1_65)
    result = checkout.run()
    assert result.returncode == 0, result.stderr
    assert (checkout.browsers / "chromium_headless_shell-9001").is_dir()


FFMPEG_OLD = """browser: ffmpeg
  Install location:    @BROWSERS@/ffmpeg-9002
  Download url:        https://downloads.example.test/ffmpeg-linux.zip

"""
SHELL_NEW = DRY_RUN_1_65.split("FFmpeg (playwright")[0]
STRANGER_LOOKING_LIKE_THE_SHELL = """Old Shell (playwright chromium-headless-shell-old v8000)
  Install location:    @BROWSERS@/chromium_headless_shell-8000
  Download url:        https://downloads.example.test/old-shell.zip

"""


@needs_node
def test_a_dry_run_that_mixes_the_two_formats_is_read(checkout):
    (checkout.fakes / "dry-run.txt").write_text(SHELL_NEW + FFMPEG_OLD)
    result = checkout.run()
    assert result.returncode == 0, result.stderr
    assert (checkout.browsers / "chromium_headless_shell-9001").is_dir()


@needs_node
@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        # A browser line in a format the script does not know, but with its install location:
        # one more location than browsers, so the run stops before it fetches anything.
        (
            "Some Browser 1.0 [pw other r5]\n  Install location:    @BROWSERS@/other-5\n\n",
            "lists 2 browsers but 3 install locations",
        ),
        # A name that only starts like an allowed one is not allowed.
        (STRANGER_LOOKING_LIKE_THE_SHELL, "lists chromium-headless-shell-old: only "),
        # A location that climbs out of the browsers directory through "..".
        (
            "FFmpeg (playwright ffmpeg v9003)\n  Install location:    @BROWSERS@/../outside\n\n",
            "ffmpeg would go to ",
        ),
    ],
)
def test_the_dry_run_with_a_stranger_stops_the_run_before_the_download(checkout, extra, expected):
    (checkout.fakes / "dry-run.txt").write_text(DRY_RUN_1_65 + extra)
    result = checkout.run()
    assert result.returncode == 1
    assert expected in result.stderr
    assert [c["args"][3:5] for c in checkout.calls("npx")] == [["install", "--dry-run"]]
    assert not checkout.browsers.exists()
