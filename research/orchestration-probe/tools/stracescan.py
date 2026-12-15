"""Read one probe process's strace files (``strace -f -ff -tt -s 48``, one file per thread).

    stracescan.py PROC_DIR --allow unix:/path --allow 127.0.0.1:54622   # prints JSON

Standard library only. What it looks for, by the kernel's account (the guard sees only
Python's side):

- network: every ``connect``, ``sendto``, ``sendmsg``, ``sendmmsg`` and ``bind`` with an
  address, classified as allowed, ``dns`` (port 53 or a resolver's socket), ``netlink``,
  ``name-service`` (users and groups), ``loopback-other``, ``remote``, ``dbus`` or
  ``unix-other``, with the result (``0``, or ``-1`` and the errno);
- writes: every open for writing, ``creat``, ``mkdir``, ``rename``, ``unlink``, ``link``,
  ``symlink`` and ``truncate``, classified by where the path is (``own`` is the process's
  directory, relative paths included: the orchestrator starts each process there);
- ``execve`` after the first (a subprocess or helper binary), and a kill by SIGKILL.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Final

LINE: Final = re.compile(
    r"^(?P<t>\d\d:\d\d:\d\d\.\d+) (?P<call>[a-z_0-9]+)\((?P<args>.*)\)"
    r" += (?P<ret>-?\d+|\?|0x[0-9a-f]+)(?: (?P<err>E[A-Z0-9]+))?"
)
FAMILY: Final = re.compile(r"sa_family=(?P<fam>AF_[A-Z0-9]+)")
INET: Final = re.compile(r'sin_port=htons\((?P<port>\d+)\), sin_addr=inet_addr\("(?P<ip>[^"]+)"\)')
INET6: Final = re.compile(
    r'sin6_port=htons\((?P<port>\d+)\).*?inet_pton\(AF_INET6, "(?P<ip>[^"]+)"'
)
UNIX: Final = re.compile(r'sun_path=(?P<abstract>@?)"(?P<path>(?:[^"\\]|\\.)*)"')
QUOTED: Final = re.compile(r'"((?:[^"\\]|\\.)*)"')
DIRFD_PATH: Final = re.compile(
    r'^(?P<dirfd>AT_FDCWD|-?\d+(?:<[^>]*>)?), "(?P<path>(?:[^"\\]|\\.)*)"'
)
WRITE_FLAGS: Final = ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND")
NET_CALLS: Final = ("connect", "sendto", "sendmsg", "sendmmsg", "bind")
PATH_CALLS: Final = (
    "open", "openat", "openat2", "creat", "mkdir", "mkdirat", "rename", "renameat",
    "renameat2", "unlink", "unlinkat", "symlink", "symlinkat", "link", "linkat", "truncate",
)  # fmt: skip
NAME_SERVICE: Final = ("/run/systemd/userdb/", "/var/run/nscd/", "/run/nscd/")
RESOLVERS: Final = (
    "/run/systemd/resolve/", "/run/avahi-daemon/", "/var/run/avahi-daemon/",
)  # fmt: skip
DEVICES: Final = ("/dev/null", "/dev/tty", "/dev/pts/", "/dev/shm/")
DNS_PORT: Final = 53


def _unescape(text: str) -> str:
    return text.encode("latin-1", "backslashreplace").decode("unicode_escape", "replace")


def classify_address(family: str, args: str, allow: set[str]) -> tuple[str, str]:
    """(target in allow-list syntax, class)."""
    if family == "AF_UNIX":
        m = UNIX.search(args)
        path = ("@" if m and m["abstract"] else "") + (_unescape(m["path"]) if m else "?")
        target = f"unix:{path}"
        if target in allow:
            return target, "allowed"
        if path.startswith(RESOLVERS):
            return target, "dns"
        if path.startswith(NAME_SERVICE):
            return target, "name-service"
        if "bus" in path:
            return target, "dbus"
        return target, "unix-other"
    if family in ("AF_INET", "AF_INET6"):
        m = INET.search(args) if family == "AF_INET" else INET6.search(args)
        if m is None:
            return f"{family}:?", "remote"
        ip, port = m["ip"], int(m["port"])
        target = f"{ip}:{port}" if family == "AF_INET" else f"[{ip}]:{port}"
        if target in allow:
            return target, "allowed"
        if port == DNS_PORT:
            return target, "dns"
        if ip.startswith("127.") or ip == "::1":
            return target, "loopback-other"
        return target, "remote"
    if family == "AF_NETLINK":
        return "netlink", "netlink"
    return family, "other-family"


AT_CALLS: Final = ("openat", "openat2", "mkdirat", "unlinkat")
TWO_PATH_CALLS: Final = (
    "rename",
    "renameat",
    "renameat2",
    "link",
    "linkat",
    "symlink",
    "symlinkat",
)


def path_of(call: str, args: str) -> tuple[str, str]:
    """(path, how it is anchored: absolute, cwd, or fd). For a call with two names (rename,
    link, symlink) the new name, the one written."""
    quoted = QUOTED.findall(args)
    if call in TWO_PATH_CALLS:
        if not quoted:
            return "?", "fd"
        path = _unescape(quoted[-1])
        return path, "absolute" if path.startswith("/") else "cwd"
    if call in AT_CALLS:
        m = DIRFD_PATH.match(args)
        if m is None:
            return "?", "fd"
        path = _unescape(m["path"])
        if path.startswith("/"):
            return path, "absolute"
        return path, "cwd" if m["dirfd"] == "AT_FDCWD" else "fd"
    if not quoted:
        return "?", "fd"
    path = _unescape(quoted[0])
    return path, "absolute" if path.startswith("/") else "cwd"


def is_write(call: str, args: str) -> bool:
    if call in ("open", "openat", "openat2"):
        return any(flag in args for flag in WRITE_FLAGS)
    return True


def classify_path(path: str, anchor: str, places: dict[str, str]) -> str:
    if anchor == "cwd":
        return "own"
    if anchor == "fd":
        return "relative-to-fd"
    if path.startswith(DEVICES):
        return "device"
    for name, prefix in places.items():
        if path == prefix.rstrip("/") or path.startswith(prefix):
            return name
    if path.startswith("/proc/"):
        return "procfs"
    return "other"


def scan(proc_dir: Path, allow: set[str], places: dict[str, str]) -> dict[str, Any]:
    files = sorted(proc_dir.glob("strace.*"), key=lambda p: int(p.suffix[1:] or 0))
    network: Counter[tuple[str, str, str, str, str]] = Counter()
    writes: Counter[tuple[str, str, str, str]] = Counter()
    sockets: Counter[str] = Counter()
    execs: list[dict[str, Any]] = []
    killed = False
    for file in files:
        for raw in file.read_text(errors="replace").splitlines():
            if "+++ killed by SIGKILL" in raw:
                killed = True
                continue
            m = LINE.match(raw)
            if m is None:
                continue
            call, args, ret, err = m["call"], m["args"], m["ret"], m["err"] or ""
            if call == "socket":
                sockets[args.split(",")[0] + ("/udp" if "SOCK_DGRAM" in args else "")] += 1
            elif call in NET_CALLS:
                fam = FAMILY.search(args)
                if fam is None:
                    continue  # a send on a connected socket: its connect was counted
                target, cls = classify_address(fam["fam"], args, allow)
                network[(call, fam["fam"], target, cls, err or ret)] += 1
            elif call in PATH_CALLS and is_write(call, args):
                path, anchor = path_of(call, args)
                cls = classify_path(path, anchor, places)
                writes[(call, path, cls, err or ret)] += 1
            elif call in ("execve", "execveat"):
                quoted = QUOTED.findall(args)
                execs.append(
                    {"path": quoted[0] if quoted else "?", "argv": quoted[1:4], "ret": ret}
                )
    return {
        "strace_files": len(files),
        "killed": killed,
        "network": [
            {"call": c, "family": f, "target": t, "class": k, "result": r, "count": n}
            for (c, f, t, k, r), n in sorted(network.items())
        ],
        "writes": [
            {"call": c, "path": p, "class": k, "result": r, "count": n}
            for (c, p, k, r), n in sorted(writes.items())
        ],
        "sockets_created": dict(sorted(sockets.items())),
        "execs_after_start": execs[1:],
        "first_exec": execs[0] if execs else None,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("proc_dir", type=Path)
    p.add_argument("--allow", action="append", default=[])
    a = p.parse_args()
    print(json.dumps(scan(a.proc_dir, set(a.allow), {}), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
