"""The phase-0 call log: one append-only JSON-lines file per UTC day, readable by its owner only."""

import asyncio
import os
import stat
import threading
from datetime import date
from pathlib import Path
from typing import Annotated

from pydantic import Field, RootModel, ValidationError

from hugin.calllog.record import (
    CallLogError,
    CallRecord,
    OutcomeEntry,
    RequestEntry,
    pair_entries,
)
from hugin.core.private_dirs import make_private_dirs

_OPEN_FLAGS = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC


class _Line(RootModel[Annotated[RequestEntry | OutcomeEntry, Field(discriminator="entry")]]):
    """One line of a day file: the two kinds of entry, told apart by their ``entry`` field."""


class JsonlCallLog:
    """``<directory>/<YYYY-MM-DD>.jsonl``, the day of the call's start in UTC; one entry per line,
    the request and the outcome of a call in the same file.

    Files are created ``0600`` and the directory ``0700``. An existing day file that group or
    others can read is refused, not repaired, as is a symlink in its place. Each entry is
    one ``write`` on an ``O_APPEND`` descriptor, then ``fsync``, so lines from concurrent
    writers do not interleave and an entry that was stored survives a crash.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._lock = threading.Lock()

    def path_for(self, day: date) -> Path:
        return self.directory / f"{day.isoformat()}.jsonl"

    async def append(self, entry: RequestEntry | OutcomeEntry) -> None:
        line = entry.model_dump_json().encode() + b"\n"
        await asyncio.to_thread(self._write, self.path_for(entry.started_at.date()), line)

    def read(self, day: date) -> list[CallRecord]:
        """The calls of one day, every entry validated, hashes included; empty if none."""
        path = self.path_for(day)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise CallLogError(f"call log {path}: {exc.strerror}") from exc
        entries = []
        # Split on bytes: JSON escapes CR and LF inside strings, but str.splitlines() would
        # also split on U+2028 and similar characters, which JSON leaves as they are.
        for number, line in enumerate(data.split(b"\n"), start=1):
            if not line:
                continue
            try:
                entries.append(_Line.model_validate_json(line).root)
            except ValidationError as exc:
                raise CallLogError(f"call log {path} line {number}: not a valid entry") from exc
        try:
            return pair_entries(entries)
        except CallLogError as exc:
            raise CallLogError(f"call log {path}: {exc}") from exc

    def _write(self, path: Path, line: bytes) -> None:
        with self._lock:
            try:
                make_private_dirs(self.directory)
                fd = os.open(path, _OPEN_FLAGS, 0o600)
            except OSError as exc:
                raise CallLogError(f"call log {path}: {exc.strerror}") from exc
            try:
                if os.fstat(fd).st_mode & (stat.S_IRWXG | stat.S_IRWXO):
                    raise CallLogError(f"call log {path} is open to other users: chmod 600 it")
                written = 0
                while written < len(line):
                    written += os.write(fd, line[written:])
                os.fsync(fd)
            except OSError as exc:
                raise CallLogError(f"call log {path}: {exc.strerror}") from exc
            finally:
                os.close(fd)
