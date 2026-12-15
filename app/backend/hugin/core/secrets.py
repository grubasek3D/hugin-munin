"""Model keys: where they come from is a deployment choice, not code.

A registry entry names its key (``key_ref``); a ``SecretSource`` turns the name into the
value. Locally that is ``EnvSecrets``: the process environment, then ``app/backend/.env``.
A deployment on a hospital server plugs in its secrets service by implementing the same
protocol; the registry and the provider do not change.

``refuse_exposed`` and ``write_private`` are the rules for a tool that writes a secret into
such a file (``hugin.graph.admin``, ``hugin.retrieval.app_role``).
"""

import os
import stat
from pathlib import Path
from typing import Protocol

from dotenv import dotenv_values
from pydantic import SecretStr

from hugin.core.config import ENV_FILE


class SecretSource(Protocol):
    def get(self, name: str) -> SecretStr | None:
        """The secret called ``name``, or None if this source holds no value for it."""
        ...


class SecretFileExposedError(Exception):
    """A secret was found in a file that other users can read."""


class EnvSecrets:
    """The process environment first, then a dotenv file. An empty value counts as unset.

    A value from a file that group or others may read is refused, as ssh refuses such a
    private key: the fix is ``chmod 600``.
    """

    def __init__(self, env_file: Path | None = ENV_FILE) -> None:
        self.env_file = env_file

    def get(self, name: str) -> SecretStr | None:
        value = os.environ.get(name)
        if value:
            return SecretStr(value)
        if self.env_file is None or not self.env_file.is_file():
            return None
        # No interpolation: a key containing "$" stays as written.
        value = dotenv_values(self.env_file, interpolate=False).get(name)
        if not value:
            return None
        if self.env_file.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise SecretFileExposedError(
                f"{name} is set in {self.env_file}, which other users can read: chmod 600 it"
            )
        return SecretStr(value)


_EXPOSED = stat.S_IRWXG | stat.S_IRWXO


def refuse_exposed(path: Path) -> None:
    """``SecretFileExposedError`` if ``path`` exists and group or others may use it."""
    if path.exists() and path.stat().st_mode & _EXPOSED:
        raise SecretFileExposedError(f"{path} can be read by other users: chmod 600 it")


def write_private(path: Path, text: str) -> None:
    """Replace ``path`` in one step with a file only its owner can read, ``text`` written as
    given (no newline translation)."""
    staging = path.with_name(f".{path.name}.{os.getpid()}.new")
    fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        staging.replace(path)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise
