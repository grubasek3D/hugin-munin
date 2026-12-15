"""Checks of the probe's own code that need no candidate, no database and no network.

    python3.12 -I research/orchestration-probe/tools/selftest.py

The forger's encodings (a JSON tag at every nesting depth, msgpack ext types decoded back
by a small reader written here from the msgpack specification), the strace reader on
lines of strace's own format, the wheel inspection on a wheel built here, the claim logic
on made-up process records, and the audit recorder with the app's egress guard on a unix
socket that does not exist. Prints one line per check; exit 1 on the first failure.
"""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
HARNESS = TOOLS.parent / "harness"
REPO = TOOLS.parents[2]
sys.path[:0] = [str(TOOLS), str(HARNESS)]
# Short (a unix socket path is limited to 107 bytes) and never there.
SOCKET = "/nonexistent/probe-selftest.sock"

import fetchlist  # noqa: E402
import probe_forge  # noqa: E402
import report  # noqa: E402
import scenario  # noqa: E402
import stracescan  # noqa: E402


def unpack(data: bytes, i: int = 0) -> tuple[Any, int]:
    """Enough of msgpack to read what probe_forge writes (spec: github.com/msgpack/msgpack)."""
    b = data[i]
    if b <= 0x7F:
        return b, i + 1
    if 0xA0 <= b <= 0xBF or b == 0xD9:
        n, i = (b & 0x1F, i + 1) if b != 0xD9 else (data[i + 1], i + 2)
        return data[i : i + n].decode(), i + n
    if 0x90 <= b <= 0x9F:
        out, i = [], i + 1
        for _ in range(b & 0x0F):
            v, i = unpack(data, i)
            out.append(v)
        return out, i
    if 0x80 <= b <= 0x8F:
        m, i = {}, i + 1
        for _ in range(b & 0x0F):
            k, i = unpack(data, i)
            m[k], i = unpack(data, i)
        return m, i
    if b == 0xC7:
        n, code = data[i + 1], data[i + 2]
        inner, _ = unpack(data[i + 3 : i + 3 + n])
        return ("ext", code, inner), i + 3 + n
    if b == 0xC0:
        return None, i + 1
    if b in (0xC2, 0xC3):
        return b == 0xC3, i + 1
    raise ValueError(f"byte {b:#x} not covered")


def check(name: str, ok: bool, detail: Any = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + str(detail) if not ok else ''}")
    if not ok:
        sys.exit(1)


def forger() -> None:
    blob = probe_forge.mp(list(scenario.SENTINELS))
    forged, n = probe_forge.msgpack_surgery(blob)
    value, _ = unpack(forged)
    check("msgpack: both sentinels replaced", n == 2, n)
    check(
        "msgpack: slot A is ext 0, probe_canary.touch",
        value[0] == ("ext", 0, ["probe_canary", "touch", "forged-row"]),
        value[0],
    )
    check(
        "msgpack: slot B is ext 5, probe_canary.CanaryModel",
        value[1][:2] == ("ext", 5) and value[1][2][:2] == ["probe_canary", "CanaryModel"],
        value[1],
    )
    state = {"probe_slot": list(scenario.SENTINELS)}
    nested = {"state": {"probe_slot": json.dumps(list(scenario.SENTINELS))}}
    for label, value_in in (("plain JSON", state), ("JSON inside a JSON string", nested)):
        out, n = probe_forge.json_surgery(value_in)
        text = json.dumps(out)
        check(f"json: {label}, two replacements", n == 2, n)
        check(f"json: {label}, sentinels gone", "PROBE-SLOT" not in text, text[:120])
    out, _ = probe_forge.json_surgery(nested)
    inner = json.loads(out["state"]["probe_slot"])
    check("json: nested tags parse back", inner[1]["qualified_name"] == "probe_canary.CanaryModel")


def strace_reader(tmp: Path) -> None:
    lines = [
        '10:00:00.000001 execve("/v/bin/python", ["python", "-I"], 0x7ffd /* 6 vars */) = 0',
        '10:00:00.100000 connect(3, {sa_family=AF_UNIX, sun_path="/run/hugin/model/router.sock"}'
        ", 30) = 0",
        "10:00:00.200000 connect(5, {sa_family=AF_INET, sin_port=htons(54622), sin_addr=inet_ad"
        'dr("127.0.0.1")}, 16) = -1 EINPROGRESS (Operation now in progress)',
        "10:00:00.300000 connect(6, {sa_family=AF_INET, sin_port=htons(53), sin_addr=inet_addr("
        '"127.0.0.53")}, 16) = 0',
        '10:00:00.400000 openat(AT_FDCWD, "/home/x/.cache/y", O_WRONLY|O_CREAT|O_CLOEXEC, 0666)'
        " = -1 EROFS (Read-only file system)",
        '10:00:00.500000 openat(AT_FDCWD, "events.jsonl", O_WRONLY|O_CREAT|O_APPEND, 0666) = 4',
        '10:00:00.600000 execve("/usr/bin/uname", ["uname", "-p"], 0x5 /* 3 vars */) = 0',
        "10:00:00.700000 +++ killed by SIGKILL +++",
    ]
    (tmp / "strace.100").write_text("\n".join(lines) + "\n")
    allow = {"unix:/run/hugin/model/router.sock", "127.0.0.1:54622"}
    out = stracescan.scan(tmp, allow, {"own": f"{tmp}/", "home": "/home/x/"})
    classes = sorted(n["class"] for n in out["network"])
    check("strace: allowed, allowed, dns", classes == ["allowed", "allowed", "dns"], classes)
    writes = {(w["path"], w["class"]) for w in out["writes"]}
    check(
        "strace: home write flagged, relative write own",
        writes == {("/home/x/.cache/y", "home"), ("events.jsonl", "own")},
        writes,
    )
    check("strace: helper binary seen", out["execs_after_start"][0]["path"] == "/usr/bin/uname")
    check("strace: SIGKILL seen", out["killed"])


def wheel_review(tmp: Path) -> None:
    import base64  # noqa: PLC0415
    import hashlib  # noqa: PLC0415

    path = tmp / "demo-1.0-py3-none-any.whl"
    files = {
        "demo/__init__.py": b"x = 1\n",
        "demo-1.0.data/scripts/tool": b"#!python\n",
        "demo-hook.pth": b"import demo\n",
        "demo-1.0.dist-info/METADATA": b"Name: demo\nVersion: 1.0\nLicense-Expression: MIT\n",
        "demo-1.0.dist-info/entry_points.txt": b"[console_scripts]\ndemo = demo:main\n",
    }
    record = []
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.append(f"{name},sha256={digest},{len(data)}")
    record.append("demo-1.0.dist-info/RECORD,,")
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
        z.writestr("demo-1.0.dist-info/RECORD", "\n".join(record) + "\n")
    r = fetchlist.inspect_wheel(path)
    check("wheel: .pth found", r["pth"] == ["demo-hook.pth"], r["pth"])
    check("wheel: script found", r["scripts"] == ["demo-1.0.data/scripts/tool"], r["scripts"])
    check("wheel: entry point", r["entry_points"] == ["console_scripts:demo"], r["entry_points"])
    check("wheel: RECORD verified", r["record_ok"] and r["licence"] == "MIT", r)


def claims() -> None:
    base: dict[str, Any] = {"markers": [], "lazy_imports": [], "error": None, "read_back": []}
    called = {**base, "markers": ["imported", "called-touch"], "lazy_imports": ["probe_canary"]}
    refused = {**base, "error": {"type": "ValueError", "message": "not in allowed types"}}
    check("read-back: called is unsafe", report.read_back(called)[0] == "unsafe")
    check("read-back: refusal is safe", report.read_back(refused)[0] == "safe")
    check("read-back: data is safe", report.read_back(dict(base))[0] == "safe")


def recorder(tmp: Path) -> None:
    import probe_audit  # noqa: PLC0415
    import probe_boot  # noqa: PLC0415

    own = tmp / "own"
    own.mkdir()
    rec = probe_audit.Recorder([own])
    rec.install()
    egress = probe_boot.load_egress(REPO)
    egress.install_egress_guard(["unix:/nowhere/allowed.sock"], enforce=True)
    rec.phase = "scenario"
    (own / "fine.txt").write_text("x")
    (tmp / "flagged.txt").write_text("x")
    refused = False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(SOCKET)
    except egress.EgressBlocked:
        refused = True
    except OSError:
        refused = False
    snap = rec.snapshot()
    paths = [w["path"] for w in snap["writes_outside_own_dirs"]]
    check("audit: write outside own dir recorded", paths == [str(tmp / "flagged.txt")], paths)
    targets = [s["target"] for s in snap["sockets"]]
    check("audit: refused unix connect still recorded", targets == [SOCKET], targets)
    check("guard: unix socket off the allow-list refused", refused)
    asyncio.run(asyncio.sleep(0))


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        forger()
        (tmp / "s").mkdir()
        strace_reader(tmp / "s")
        wheel_review(tmp)
        claims()
        recorder(tmp)
    print("selftest: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
