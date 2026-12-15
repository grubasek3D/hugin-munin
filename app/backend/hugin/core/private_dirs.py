"""Directories that only their owner may use: the app's stores under ``var/``.

``var/`` holds the call log, the run records and every run's evidence, and is handled as
sensitive storage. It is the owner's alone (user decision 11 of 2026-12-12, threat model
question 13): made ``0700`` when missing, and refused when group or others may use it. A
directory below it is made ``0700`` too. ``Path.mkdir(parents=True)`` makes the missing
parents with the umask's mode, ``0775`` on devbox, which is how ``var/`` came to be open.

``scripts/lib/private-var.sh`` and ``deploy/devbox/hugin-jail`` do the same for the scripts.
"""

import errno
import stat
from pathlib import Path
from typing import Final

from hugin.core.config import REPO_ROOT

VAR_DIR: Final = REPO_ROOT / "var"
_OPEN: Final = stat.S_IRWXG | stat.S_IRWXO


class OpenDirectoryError(PermissionError):
    """``var/`` is open to other users, or is not a directory. An ``OSError``, so callers that
    report ``strerror`` carry the message as it is."""


def make_private_dirs(directory: Path) -> None:
    """Make ``directory`` and each missing parent, each ``0700``. When ``directory`` is
    ``var/`` or below it, ``var/`` is made first and checked before anything below it is made:
    one that group or others may use is refused."""
    if directory == VAR_DIR or VAR_DIR in directory.parents:
        _make(VAR_DIR)
        check_var_dir(VAR_DIR)
    _make(directory)


def _make(directory: Path) -> None:
    missing = []
    current = directory
    while not current.exists() and current != current.parent:
        missing.append(current)
        current = current.parent
    for path in reversed(missing):
        path.mkdir(mode=0o700, exist_ok=True)


def check_var_dir(var_dir: Path) -> None:
    """``OpenDirectoryError`` unless ``var_dir`` is a directory that only its owner may use."""
    info = var_dir.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise OpenDirectoryError(errno.ENOTDIR, f"{var_dir} is not a directory")
    if info.st_mode & _OPEN:
        mode = f"{stat.S_IMODE(info.st_mode):o}"
        raise OpenDirectoryError(
            errno.EACCES,
            f"{var_dir} is open to other users (mode {mode}): chmod 700 {var_dir}",
        )
