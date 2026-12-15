"""The start script's helper: the store's password and its login check, never printed.

    python -m hugin.graph.admin password  --env-file PATH
    python -m hugin.graph.admin auth-file --env-file PATH --out PATH
    python -m hugin.graph.admin check     --env-file PATH [--uri URI] [--version V] [--wait S]

``password`` makes ``NEO4J_PASSWORD`` in the dotenv file if it has none: random, written
with mode 0600, a file that group or others may read refused (user decision 2026-10-26).
``auth-file`` does the same, then writes the file the container reads at its start
(``neo4j/<password>``, mode 0600 in a 0700 directory). ``check`` logs in and compares the
store with the configuration.
Every value goes through ``EnvSecrets``, the app's own reader, so the rules are the same
for the script and the app; the shell never holds the password. The script runs this
without its caller's ``NEO4J_`` variables, so the file is the one source. Exit status: 0, 1
when the store is not as configured or unreachable, 2 for a configuration error.
"""

import argparse
import re
import secrets
import sys
from collections.abc import Sequence
from pathlib import Path

from hugin.core.config import ENV_FILE
from hugin.core.egress import EgressBlocked, install_egress_guard
from hugin.core.private_dirs import make_private_dirs
from hugin.core.secrets import (
    EnvSecrets,
    SecretFileExposedError,
    refuse_exposed,
    write_private,
)
from hugin.graph.settings import (
    AUTH_NAME,
    DEFAULT_URI,
    NEO4J_USER,
    GraphConfigError,
    GraphSettings,
    parse_uri,
)
from hugin.graph.smoke import GraphCheckError, smoke_check

EXIT_FAILED = 1
EXIT_CONFIG = 2

# 32 random bytes, URL-safe base64: letters, digits, '-' and '_', so no '/' (the image
# splits NEO4J_AUTH on it), no '$' or quote for a dotenv reader to interpret.
_PASSWORD_BYTES = 32
_EMPTY_ASSIGNMENT = re.compile(rf"^{AUTH_NAME}=[ \t]*(?:''|\"\")?[ \t]*$", re.MULTILINE)


def ensure_password(env_file: Path) -> bool:
    """Make ``NEO4J_PASSWORD`` in ``env_file`` unless the secret source has one; True if it
    was made. An empty ``NEO4J_PASSWORD=`` line (as copied from ``.env.example``) is filled
    in; otherwise the line is appended.
    """
    refuse_exposed(env_file)
    if _settings(env_file) is not None:
        return False
    line = f"{AUTH_NAME}={secrets.token_urlsafe(_PASSWORD_BYTES)}"
    text = env_file.read_text(encoding="utf-8") if env_file.exists() else ""
    if _EMPTY_ASSIGNMENT.search(text):
        text = _EMPTY_ASSIGNMENT.sub(line, text, count=1)
    else:
        text += ("" if not text or text.endswith("\n") else "\n") + line + "\n"
    write_private(env_file, text)
    if _settings(env_file) is None:
        raise GraphConfigError(f"{AUTH_NAME} written to {env_file} but not read back")
    return True


def _settings(env_file: Path) -> GraphSettings | None:
    """The checked settings, or None when no password is set."""
    source = EnvSecrets(env_file)
    if source.get(AUTH_NAME) is None:
        return None
    return GraphSettings.from_secrets(source)


def write_auth_file(env_file: Path, out: Path) -> None:
    """The container's ``NEO4J_AUTH`` as a file: ``neo4j/<password>``, 0600 in a 0700
    directory, replaced at each start."""
    settings = _settings(env_file)
    if settings is None:
        raise GraphConfigError(f"{AUTH_NAME} is not set in {env_file}")
    make_private_dirs(out.parent)
    out.parent.chmod(0o700)
    write_private(out, f"{NEO4J_USER}/{settings.password.get_secret_value()}")


def _check(env_file: Path, uri: str, version: str | None, wait: float) -> int:
    settings = _settings(env_file)
    if settings is None:
        raise GraphConfigError(f"{AUTH_NAME} is not set in {env_file}")
    settings = GraphSettings(uri=parse_uri(uri), password=settings.password)
    # The check reaches the store and nothing else; anything more is refused and reported.
    install_egress_guard([settings.address], enforce=True)
    report = smoke_check(settings, wait=wait)
    problems = report.problems(version)
    shown = ", ".join(f"{name}={value}" for name, value in sorted(report.settings.items()))
    print(f"neo4j {report.version} {report.edition} at {settings.uri}, login ok")
    print(f"settings {shown}; fleet settings: {len(report.fleet_settings)}")
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    return EXIT_FAILED if problems else 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m hugin.graph.admin")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in [
        ("password", f"make {AUTH_NAME} in the dotenv file if missing"),
        ("auth-file", "the same, then write the container's auth file"),
        ("check", "log in and compare the store with the configuration"),
    ]:
        command = commands.add_parser(name, help=text)
        command.add_argument("--env-file", type=Path, default=ENV_FILE)
        if name == "auth-file":
            command.add_argument("--out", type=Path, required=True)
        if name == "check":
            command.add_argument("--uri", default=DEFAULT_URI)
            command.add_argument("--version", help="the Neo4j version the image must report")
            command.add_argument("--wait", type=float, default=0.0, help="seconds to retry")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    env_file: Path = args.env_file
    try:
        match args.command:
            case "password":
                made = ensure_password(env_file)
                print(f"{AUTH_NAME} {'created in' if made else 'present in'} {env_file}")
                return 0
            case "auth-file":
                made = ensure_password(env_file)
                print(f"{AUTH_NAME} {'created in' if made else 'present in'} {env_file}")
                write_auth_file(env_file, args.out)
                return 0
            case "check":
                return _check(env_file, args.uri, args.version, args.wait)
            case _:
                raise AssertionError(f"unhandled command {args.command!r}")
    except (GraphConfigError, SecretFileExposedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except (GraphCheckError, EgressBlocked) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
