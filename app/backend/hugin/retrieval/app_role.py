"""Give the app's database role ``hugin_app`` a new password and write the app's URL into
``app/backend/.env``; the password is never printed.

    HUGIN_ADMIN_DATABASE_URL=... python -m hugin.retrieval.app_role [--env-file PATH]

``scripts/db-app-password.sh`` runs this with the stack's owner URL taken from the Supabase
CLI for this one run, so neither the shell nor a file holds it. The migration
``*_app_role.sql`` makes the role without a password; this sets one, random (32 bytes,
URL-safe, so the URL needs no escaping), as a SCRAM verifier computed here
(``set_role_password``), logs in as ``hugin_app`` through the app's own ``connect`` with it,
and only then writes the line ``HUGIN_DATABASE_URL=...`` into the dotenv file, as
``hugin.graph.admin`` writes ``NEO4J_PASSWORD`` (user decision 2026-11-12): the one
assignment of the name is replaced in place, or the line is appended; every other line
stays byte for byte; the file is replaced in one step with mode 0600, and a file that group
or others may read is refused. The app's settings then read the line back. Running it again
makes a new password: the old URL stops working.

Everything that can be checked without the server is checked before the password changes:
the owner URL's form, the app's settings in the same file (the egress allow-list comes from
there, as for the app), the file's mode, at most one assignment of the name, and no
``HUGIN_DATABASE_URL`` in the environment, where it would hide the file's line from the app.
Should the file not take the line after the password changed, the old URL no longer works
and nobody knows the new one: run the tool again. Exit status: 0, 1 when the stack refused,
the new login failed or the line was not written and read back, 2 for a configuration error.
"""

import argparse
import os
import re
import secrets
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import SecretStr

from hugin.core.config import (
    ADMIN_DATABASE_URL_NAME,
    DATABASE_URL_NAME,
    ENV_FILE,
    DatabaseTarget,
    Settings,
)
from hugin.core.egress import EgressBlocked
from hugin.core.secrets import SecretFileExposedError, refuse_exposed, write_private
from hugin.retrieval.store import (
    DatabaseConfigError,
    connect,
    connect_admin,
    set_role_password,
)

APP_ROLE = "hugin_app"
EXIT_FAILED = 1
EXIT_CONFIG = 2
_PASSWORD_BYTES = 32
# An assignment line as python-dotenv reads one, `export` and blanks included; a commented
# line is none.
_ASSIGNMENT = re.compile(rf"[ \t]*(?:export[ \t]+)?{DATABASE_URL_NAME}[ \t]*=")


class EnvFileError(ValueError):
    """The dotenv file cannot take the line. Names the file and the problem, no value."""


def app_url(admin: DatabaseTarget, password: SecretStr) -> SecretStr:
    """The app's URL: the admin URL's address and database, the app role and ``password``."""
    return SecretStr(
        f"postgresql://{APP_ROLE}:{password.get_secret_value()}@{admin.address}/{admin.dbname}"
    )


def with_url(text: str, url: SecretStr) -> tuple[str, bool]:
    """``text``, a dotenv file, with its one ``HUGIN_DATABASE_URL`` assignment replaced by
    ``url``'s, or with the assignment appended; every other line as it was, byte for byte.
    True when a line was replaced. ``EnvFileError`` when the name is assigned more than once:
    which one the app reads is not for this tool to choose."""
    line = f"{DATABASE_URL_NAME}={url.get_secret_value()}"
    lines = text.split("\n")
    found = [n for n, old in enumerate(lines) if _ASSIGNMENT.match(old)]
    if len(found) > 1:
        raise EnvFileError(
            f"{DATABASE_URL_NAME} is assigned on {len(found)} lines"
            f" ({', '.join(str(n + 1) for n in found)}): keep one"
        )
    if found:
        (n,) = found
        lines[n] = line + ("\r" if lines[n].endswith("\r") else "")
        return "\n".join(lines), True
    return text + ("" if not text or text.endswith("\n") else "\n") + line + "\n", False


def _read_private(env_file: Path) -> str:
    """The dotenv file's text as stored (no newline translation), "" if it does not exist;
    refused if group or others may read it."""
    refuse_exposed(env_file)
    if not env_file.exists():
        return ""
    try:
        return env_file.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise EnvFileError(f"{env_file} is not UTF-8 text") from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m hugin.retrieval.app_role",
        description=(
            f"Give {APP_ROLE} a new random password and write {DATABASE_URL_NAME} into the"
            f" dotenv file; the owner URL comes from {ADMIN_DATABASE_URL_NAME}."
        ),
    )
    parser.add_argument("--env-file", type=Path, default=ENV_FILE)
    return parser


class _StopError(Exception):
    """The tool stops with ``code``; the message names the problem, never a value."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _prepare(env_file: Path) -> tuple[SecretStr, Settings, SecretStr, SecretStr]:
    """Every check that needs no server: the owner URL, the new password and app URL, and
    the app's settings, all before the password changes."""
    raw = os.environ.get(ADMIN_DATABASE_URL_NAME)
    if not raw:
        message = f"{ADMIN_DATABASE_URL_NAME} is not set (scripts/db-app-password.sh sets it)"
        raise _StopError(EXIT_CONFIG, message)
    if DATABASE_URL_NAME in os.environ:
        raise _StopError(
            EXIT_CONFIG,
            f"{DATABASE_URL_NAME} is set in the environment, where it would hide the line"
            f" this writes into {env_file} from the app: unset it",
        )
    admin_url = SecretStr(raw)
    password = SecretStr(secrets.token_urlsafe(_PASSWORD_BYTES))
    try:
        target = DatabaseTarget.from_url(admin_url, ADMIN_DATABASE_URL_NAME)
        url = app_url(target, password)
        # The file first: its mode, its text, one assignment at most.
        with_url(_read_private(env_file), url)
        # The app's settings from the file the line goes to; the URL in it now is not used,
        # so a broken one does not stop its repair.
        settings = Settings(_env_file=env_file, database_url=None)
    except (ValueError, OSError, SecretFileExposedError) as exc:
        # DatabaseUrlError, EnvFileError and pydantic's ValidationError are ValueErrors; none
        # carries a value (the settings hide their input).
        raise _StopError(EXIT_CONFIG, str(exc)) from None
    return admin_url, settings, password, url


def _set_password(
    admin_url: SecretStr, settings: Settings, password: SecretStr, url: SecretStr
) -> None:
    """Set the role's password as the owner, then log in with it as the app does."""
    try:
        admin = connect_admin(admin_url, settings)
        try:
            set_role_password(admin, APP_ROLE, password)
        finally:
            admin.close()
        connect(settings.model_copy(update={"database_url": url})).close()
    except (DatabaseConfigError, EgressBlocked) as exc:
        raise _StopError(EXIT_CONFIG, str(exc)) from None
    except Exception as exc:  # psycopg's errors too: this module may not import it
        # The server's and libpq's messages name roles and addresses, never a password.
        first = str(exc).splitlines()[0] if str(exc) else ""
        raise _StopError(EXIT_FAILED, f"{type(exc).__name__}: {first}") from None


def _write(env_file: Path, url: SecretStr) -> bool:
    """Write the line, then read it back through the app's settings; True if replaced."""
    try:
        # Read again: the file may have changed while the server worked.
        text, replaced = with_url(_read_private(env_file), url)
        write_private(env_file, text)
        stored = Settings(_env_file=env_file).database_url
    except (ValueError, OSError, SecretFileExposedError) as exc:
        raise _StopError(
            EXIT_FAILED,
            f"{exc}. {APP_ROLE} has a new password that {env_file} does not hold: run this again",
        ) from None
    if stored is None or stored.get_secret_value() != url.get_secret_value():
        raise _StopError(
            EXIT_FAILED,
            f"{DATABASE_URL_NAME} written to {env_file} but not read back: run this again",
        )
    return replaced


def main(argv: Sequence[str] | None = None) -> int:
    env_file: Path = _parser().parse_args(argv).env_file
    try:
        admin_url, settings, password, url = _prepare(env_file)
        _set_password(admin_url, settings, password, url)
        replaced = _write(env_file, url)
    except _StopError as stop:
        print(f"error: {stop}", file=sys.stderr)
        return stop.code
    print(
        f"{APP_ROLE} has a new password and logs in with it; {DATABASE_URL_NAME}"
        f" {'replaced in' if replaced else 'added to'} {env_file} (mode 600)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
