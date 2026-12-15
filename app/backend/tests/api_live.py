"""A real uvicorn server of the explorer app on a unix socket in a temporary directory, and raw
HTTP requests to it (offline: no TCP, no network). The test client normalises paths before the
app sees them; a raw request line reaches the app as a browser or a hostile client sends it.
"""

import asyncio
import logging
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI


@contextmanager
def serving(app: FastAPI, directory: Path) -> Iterator[Path]:
    """Serve ``app`` on ``directory/api.sock`` as the API command does (no log config of
    uvicorn's own, access log on, no proxy headers); stop it on exit."""
    path = directory / "api.sock"
    config = uvicorn.Config(
        app,
        uds=str(path),
        log_config=None,
        log_level="info",
        access_log=True,
        proxy_headers=False,
        server_header=False,
        lifespan="off",
        ws="none",
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    thread = threading.Thread(target=lambda: asyncio.run(server.serve()), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not (server.started and path.exists()):
        if time.monotonic() > deadline:
            raise RuntimeError("the test server did not start")
        time.sleep(0.02)
    try:
        yield path
    finally:
        server.should_exit = True
        thread.join(10)


def raw_get(
    path: Path, target: bytes, *, method: bytes = b"GET", host: bytes = b"127.0.0.1"
) -> tuple[int, bytes]:
    """Send ``method target`` exactly as given; the status and the body."""
    request = b"%s %s HTTP/1.1\r\nHost: %s\r\nConnection: close\r\n\r\n" % (method, target, host)
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(10)
        sock.connect(str(path))
        sock.sendall(request)
        received = b""
        while chunk := sock.recv(65536):
            received += chunk
    head, _, body = received.partition(b"\r\n\r\n")
    status = int(head.split(b" ", 2)[1]) if head else 0
    return status, body


class Records(logging.Handler):
    """Every record of the root logger while a test runs."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def text(self) -> str:
        return "\n".join(f"{r.name}: {r.getMessage()}" for r in self.records)
