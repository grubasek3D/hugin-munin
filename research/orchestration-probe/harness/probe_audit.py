"""What a library does inside the process, from Python's audit events (PEP 578).

Installed first, before the egress guard and before anything else is imported, so it sees
every event, the guard's refusals included (hooks run in the order they were added, and a
hook that raises stops the ones after it). It records; it never refuses. strace records the
same from the kernel's side, including what C code does outside these events.

Recorded: socket connections, sends and name lookups (allowed or not); files opened for
writing, made, renamed or removed outside the process's own directories; subprocesses and
exec; modules imported after the scenario started (lazy imports at first use); classes
looked up by an unpickler; code compiled or run from strings after the scenario started;
native libraries loaded; URLs opened through urllib or http.client; changes to the
environment (names only); other audit hooks added. Values that could carry case text or a
secret (payloads, environment values, request bodies) are never recorded.
"""

from __future__ import annotations

import os
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Final

_WRITE_FLAGS: Final = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_PATH_EVENTS: Final = {
    "os.mkdir": (0,),
    "os.rename": (0, 1),
    "os.replace": (0, 1),
    "os.remove": (0,),
    "os.rmdir": (0,),
    "os.symlink": (1,),
    "os.link": (1,),
    "os.truncate": (0,),
    "os.chmod": (0,),
    "os.utime": (0,),
    "shutil.copyfile": (1,),
    "shutil.copytree": (1,),
    "shutil.move": (1,),
    "shutil.rmtree": (0,),
    "tempfile.mkstemp": (0,),
    "tempfile.mkdtemp": (0,),
}
_SPAWN_EVENTS: Final = frozenset(
    {
        "subprocess.Popen",
        "os.system",
        "os.exec",
        "os.posix_spawn",
        "os.spawn",
        "os.fork",
        "os.forkpty",
        "pty.spawn",
    }
)
_URL_EVENTS: Final = frozenset(
    {
        "urllib.Request",
        "http.client.connect",
        "webbrowser.open",
        "ftplib.connect",
        "smtplib.connect",
        "imaplib.open",
        "poplib.connect",
        "nntplib.connect",
    }
)
_DEVICES: Final = ("/dev/null", "/dev/tty", "/dev/pts/", "/dev/shm/")
_MAX_ITEMS: Final = 400


class Recorder:
    """The process's audit hook. ``phase`` moves from ``import`` to ``scenario`` once the
    candidate's modules are imported; lazy imports and dynamic code count from there."""

    def __init__(self, own_dirs: list[Path]) -> None:
        self.own = tuple(str(p.resolve()) + os.sep for p in own_dirs)
        self.phase = "start"
        self.sockets: Counter[tuple[str, str, str]] = Counter()
        self.writes: list[dict[str, Any]] = []
        self.spawns: list[dict[str, Any]] = []
        self.lazy_imports: list[str] = []
        self.unpickled: list[str] = []
        self.dynamic_code: Counter[tuple[str, str]] = Counter()
        self.dlopen: list[str] = []
        self.urls: list[str] = []
        self.env_changes: list[str] = []
        self.hooks_added = 0
        self.threads_started: list[str] = []
        self._busy = threading.local()

    def install(self) -> None:
        sys.addaudithook(self)

    def __call__(self, event: str, args: tuple[Any, ...]) -> None:
        if getattr(self._busy, "on", False):
            return
        self._busy.on = True
        try:
            self._record(event, args)
        except Exception:  # noqa: S110 (an audit hook must never break the caller)
            pass
        finally:
            self._busy.on = False

    def _record(self, event: str, args: tuple[Any, ...]) -> None:  # noqa: PLR0912
        if event.startswith("socket."):
            self._socket(event, args)
        elif event == "open":
            self._open(args)
        elif event in _PATH_EVENTS:
            for i in _PATH_EVENTS[event]:
                if i < len(args) and isinstance(args[i], (str, bytes, os.PathLike)):
                    self._write(event, os.fsdecode(args[i]))
        elif event in _SPAWN_EVENTS:
            self._spawn(event, args)
        elif event == "import":
            if self.phase == "scenario" and len(self.lazy_imports) < _MAX_ITEMS:
                self.lazy_imports.append(str(args[0]))
        elif event == "pickle.find_class":
            self.unpickled.append(f"{args[0]}.{args[1]}")
        elif event in ("exec", "compile"):
            self._code(event, args)
        elif event == "ctypes.dlopen":
            self.dlopen.append(str(args[0]))
        elif event in _URL_EVENTS:
            self._url(event, args)
        elif event in ("os.putenv", "os.unsetenv"):
            self.env_changes.append(f"{event}:{os.fsdecode(args[0])}")
        elif event == "sys.addaudithook":
            self.hooks_added += 1
        elif event == "_thread.start_new_thread" and self.phase != "start":
            fn = args[0] if args else None
            self.threads_started.append(getattr(fn, "__qualname__", repr(fn))[:80])

    def _socket(self, event: str, args: tuple[Any, ...]) -> None:
        if event in ("socket.connect", "socket.sendto", "socket.sendmsg", "socket.bind"):
            sock, address = args[0], args[1]
            family = getattr(sock, "family", None)
            name = getattr(family, "name", str(family))
            if address is None:
                return
            if isinstance(address, tuple):
                target = ":".join(str(a) for a in address[:2])
            else:
                target = os.fsdecode(address) if isinstance(address, (str, bytes)) else "?"
            self.sockets[(event, name, target)] += 1
        elif event in ("socket.getaddrinfo", "socket.gethostbyname"):
            self.sockets[(event, "name", str(args[0]))] += 1
        elif event in ("socket.gethostbyaddr", "socket.getnameinfo"):
            self.sockets[(event, "reverse", repr(args[0])[:80])] += 1

    def _open(self, args: tuple[Any, ...]) -> None:
        path, mode, flags = [*args, None, None, None][:3]
        if not isinstance(path, (str, bytes, os.PathLike)):
            return
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and mode is None and bool(flags & _WRITE_FLAGS)
        )
        if writing:
            self._write("open", os.fsdecode(path))

    def _write(self, event: str, path: str) -> None:
        full = os.path.abspath(path)  # noqa: PTH100 (no symlink resolution inside a hook)
        if full.startswith((*self.own, *_DEVICES)):
            return
        if len(self.writes) < _MAX_ITEMS:
            self.writes.append({"event": event, "path": full, "phase": self.phase})

    def _spawn(self, event: str, args: tuple[Any, ...]) -> None:
        if event == "subprocess.Popen":
            what = [os.fsdecode(a) for a in (args[1] or [])][:4] if len(args) > 1 else []
            self.spawns.append({"event": event, "argv": [w[:60] for w in what]})
        elif event in ("os.exec", "os.posix_spawn", "os.spawn"):
            path = args[0] if event != "os.spawn" else args[1]
            self.spawns.append({"event": event, "path": os.fsdecode(path)[:120]})
        else:
            self.spawns.append({"event": event})

    def _code(self, event: str, args: tuple[Any, ...]) -> None:
        if self.phase != "scenario":
            return
        if event == "exec":
            code = args[0]
            filename = getattr(code, "co_filename", "?")
            if filename.endswith(".py"):
                return
            name = getattr(code, "co_name", "?")
        else:
            filename = os.fsdecode(args[1]) if len(args) > 1 and args[1] else "?"
            if filename.endswith(".py"):
                return
            name = "compile"
        caller = sys._getframe(3)
        where = f"{caller.f_code.co_filename}:{caller.f_lineno}" if caller else "?"
        if len(self.dynamic_code) < _MAX_ITEMS:
            self.dynamic_code[(f"{event} {filename} {name}", where)] += 1

    def _url(self, event: str, args: tuple[Any, ...]) -> None:
        if event == "urllib.Request":
            self.urls.append(f"urllib {str(args[0])[:160]}")
        elif event == "http.client.connect":
            self.urls.append(f"http.client {args[1]}:{args[2]}")
        else:
            self.urls.append(f"{event} {str(args[0])[:160]}")

    def snapshot(self) -> dict[str, Any]:
        """Everything recorded, as JSON values."""
        return {
            "sockets": [
                {"event": e, "family": f, "target": t, "count": n}
                for (e, f, t), n in sorted(self.sockets.items())
            ],
            "writes_outside_own_dirs": self.writes,
            "spawns": self.spawns,
            "lazy_imports": sorted(set(self.lazy_imports)),
            "unpickled_classes": self.unpickled,
            "dynamic_code": [
                {"what": what, "caller": caller, "count": n}
                for (what, caller), n in sorted(self.dynamic_code.items())
            ],
            "native_libraries_loaded": self.dlopen,
            "urls": self.urls,
            "environment_changes": self.env_changes,
            "audit_hooks_added": self.hooks_added,
            "threads_started": self.threads_started,
        }
