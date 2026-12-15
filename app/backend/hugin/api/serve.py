"""``python -m hugin api --run RUN_ID [--uds PATH]``: the explorer API.

Runs after ``startup()`` (``hugin.__main__``): the jail check when ``HUGIN_REQUIRE_NO_NETWORK``
is set, tracing pinned off, the ``neo4j`` level pin and DEBUG filter, the egress guard. Then,
before it listens, it reads and checks the case, the key, the procedures and the stored run
(``hugin.api.data``), and refuses to start, exit 2, when the run is not fresh
(``hugin.api.freshness``): the store's ready indexes are listed for that over one database
connection, closed before the server starts. No model or embedder is called.

Where it listens:

- ``--uds PATH``: a unix socket. In the network jail this is the only way in: the jail's
  127.0.0.1 is not the host's, so ``deploy/devbox/hugin-jail --serve PORT`` binds a directory
  for the socket and puts a bridge in front of it from a unix socket of the user's on the host
  (``$XDG_RUNTIME_DIR/hugin-api-PORT.sock``, mode 0600). The command binds the socket itself
  (``bind_socket``), mode 0600 and owned by its user, checked before the server starts, and
  hands it to uvicorn: uvicorn's own bind sets 0666, so outside the jail every local account
  could read the API, which has no login (security review L1, 2026-11-17). A stale socket at
  the path is replaced, any other file there refused; the socket is removed at the end.
- otherwise ``HUGIN_BIND_HOST:HUGIN_BIND_PORT``, refused unless the host is a loopback
  address: a bind beyond loopback is the user's decision (``security.md`` section 3).

Logs: uvicorn's own lines through the root handler that ``hugin.__main__`` configures (so the
``neo4j`` DEBUG filter is on it), the access log with the method, the path and the status.
Paths and query strings hold ids and offsets only, never case text.
"""

import argparse
import os
import re
import socket
import stat
import sys
from contextlib import closing
from pathlib import Path
from typing import Final, TextIO

from hugin.api.data import ExplorerData, ExplorerDataError, ReadyIndexes, load_explorer
from hugin.api.freshness import ReadyIndex, StaleRunError
from hugin.api.run import RUN_ID_PATTERN, RunReadError
from hugin.case.loader import CaseLoadError
from hugin.core.config import Settings
from hugin.eval.key import KeyReadError
from hugin.provider import RegistryError
from hugin.retrieval.procedures import ProcedureError

EXIT_FAILED = 1
EXIT_CONFIG = 2
SOCKET_MODE: Final = 0o600
SOCKET_BACKLOG: Final = 2048  # uvicorn's default


class SocketError(Exception):
    """The unix socket cannot be made private to this user. Names the path only."""


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = commands.add_parser(
        "api", help="the case explorer's read-only API over a stored retrieval run"
    )
    parser.add_argument(
        "--run",
        required=True,
        type=_run_id,
        help="the retrieval sheet's run id (var/retrieval/<run_id>/); it names the case",
    )
    parser.add_argument(
        "--uds",
        type=_socket_path,
        help="listen on this unix socket (the jail's way in) instead of HUGIN_BIND_HOST:PORT",
    )


def run_api(args: argparse.Namespace, settings: Settings, err: TextIO = sys.stderr) -> int:
    """Load, check and serve; the exit status (the server runs until it is stopped)."""
    if args.uds is None and not settings.bind_host.is_loopback:
        print(
            "error: the API binds a loopback address only (HUGIN_BIND_HOST); a bind beyond"
            " loopback is the user's decision (security.md section 3)",
            file=err,
        )
        return EXIT_CONFIG
    data, status = load_or_refuse(settings, args.run, store_ready_indexes(settings), err)
    if data is None:
        return status
    # Imported here: every command builds the parser, and only this one needs the server.
    import uvicorn  # noqa: PLC0415

    from hugin.api.app import create_app  # noqa: PLC0415

    app = create_app(data, frontend_dir=settings.frontend_dist_dir)
    sock, inode = None, 0
    if args.uds is not None:
        try:
            sock = bind_socket(args.uds)
            inode = args.uds.lstat().st_ino
        except (OSError, SocketError) as exc:
            if sock is not None:
                sock.close()
            print(f"error: --uds {args.uds}: {exc}", file=err)
            return EXIT_CONFIG
    where = f"unix socket {args.uds}" if args.uds else f"{settings.bind_host}:{settings.bind_port}"
    frontend = "yes" if (settings.frontend_dist_dir / "index.html").is_file() else "no"
    print(
        f"explorer API: case {data.case_id}, retrieval run {data.run.run_id} (fresh),"
        f" frontend {frontend}, on {where}",
        file=err,
    )
    config = uvicorn.Config(
        app,
        host=str(settings.bind_host),
        port=settings.bind_port,
        log_config=None,
        log_level="info",
        access_log=True,
        proxy_headers=False,
        server_header=False,
        lifespan="off",
        ws="none",
    )
    try:
        uvicorn.Server(config).run(sockets=None if sock is None else [sock])
    finally:
        if sock is not None:
            _release(sock, args.uds, inode)
    return 0


def bind_socket(path: Path) -> socket.socket:
    """A listening unix socket at ``path``, mode 0600 from its birth (``umask``) and owned by
    this process's user, both read back. A stale socket at ``path`` is replaced (as uvicorn's
    own bind does); a file of another kind, a symbolic link included, is refused."""
    try:
        found = path.lstat()
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISSOCK(found.st_mode):
            raise SocketError("exists and is not a socket")
        path.unlink()
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    previous = os.umask(0o177)
    try:
        sock.bind(str(path))
    except OSError:
        sock.close()
        raise
    finally:
        os.umask(previous)
    try:
        _check_private(path)
        sock.listen(SOCKET_BACKLOG)  # a connection waits in the queue until the server runs
    except BaseException:
        sock.close()
        path.unlink(missing_ok=True)
        raise
    return sock


def _check_private(path: Path) -> None:
    made = path.lstat()
    mode = stat.S_IMODE(made.st_mode)
    if not stat.S_ISSOCK(made.st_mode) or mode != SOCKET_MODE or made.st_uid != os.geteuid():
        raise SocketError(f"mode {mode:o}, owner {made.st_uid}: not 0600 and this user's")


def _release(sock: socket.socket, path: Path, inode: int) -> None:
    """Close the socket and remove its file, unless another file took the path since."""
    sock.close()
    try:
        found = path.lstat()
    except OSError:
        return
    if found.st_ino == inode and stat.S_ISSOCK(found.st_mode):
        path.unlink(missing_ok=True)


def load_or_refuse(
    settings: Settings, run_id: str, ready: ReadyIndexes, err: TextIO
) -> tuple[ExplorerData | None, int]:
    """The explorer's data, or None and an exit status with the reason on ``err``."""
    # Only the store imports psycopg (tests/test_retrieval_store.py); its error class comes
    # from there.
    from hugin.retrieval.store import (  # noqa: PLC0415
        DatabaseConfigError,
        DatabaseError,
        RetrievalStoreError,
    )

    try:
        return load_explorer(settings, run_id, ready), 0
    except StaleRunError as exc:
        print(f"error: {exc}", file=err)
        return None, EXIT_CONFIG
    except (
        RunReadError,
        KeyReadError,
        ProcedureError,
        CaseLoadError,
        RegistryError,
        ExplorerDataError,
        DatabaseConfigError,
    ) as exc:
        print(f"error: {exc}", file=err)
        return None, EXIT_CONFIG
    except RetrievalStoreError as exc:
        print(f"error: {exc}", file=err)
        return None, EXIT_FAILED
    except DatabaseError as exc:
        # The class and the SQL state only: the server's message may quote a value.
        state = exc.sqlstate or "no SQL state"
        print(f"error: database: {type(exc).__name__} ({state})", file=err)
        return None, EXIT_FAILED


def store_ready_indexes(settings: Settings) -> ReadyIndexes:
    """The store's ready indexes of an embedder, over one connection as ``hugin_app``."""

    def ready(embedder_id: str) -> list[ReadyIndex]:
        from hugin.retrieval.store import RetrievalStore, connect  # noqa: PLC0415 (psycopg)

        with closing(connect(settings)) as conn:
            rows = RetrievalStore(conn).list_indexes(embedder_id=embedder_id, state="ready")
        return [
            ReadyIndex(row.index_id, row.spec.compat_hash, row.spec.corpus_sha256) for row in rows
        ]

    return ready


def _run_id(value: str) -> str:
    if not re.fullmatch(RUN_ID_PATTERN, value):
        raise argparse.ArgumentTypeError("not a run id of the retrieval sheet")
    return value


def _socket_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise argparse.ArgumentTypeError("an absolute path")
    if not path.parent.is_dir():
        raise argparse.ArgumentTypeError("its directory does not exist")
    return path
