"""Where the graph store is and how to log in, read through the secret source.

The address is not secret, but it sits next to the password in ``app/backend/.env`` and is
read the same way, so the app, the start script and the jail all take both from one place.
"""

import ipaddress
from dataclasses import dataclass
from typing import Self
from urllib.parse import urlsplit

from pydantic import SecretStr

from hugin.core.secrets import SecretSource

URI_NAME = "NEO4J_URI"
AUTH_NAME = "NEO4J_PASSWORD"
# The image allows only this admin user name.
NEO4J_USER = "neo4j"
# The published Bolt port on devbox (persistence.md); the jail bridges the same port.
DEFAULT_URI = "bolt://127.0.0.1:54630"

_MIN_PASSWORD = 8
_MAX_PORT = 65535


class GraphConfigError(Exception):
    """The store's address or password is missing or not usable. Never carries the value."""


def parse_uri(text: str) -> str:
    """``text`` if it is ``bolt://IP:port``, else ``GraphConfigError``.

    ``bolt`` only: ``neo4j://`` asks the server for a routing table and gets the container's
    own address back, which is not published; ``http`` is the query API, which is off. An IP
    literal only: a host name needs a DNS lookup, and the egress allow-list holds addresses.
    """
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError as exc:
        raise GraphConfigError(f"{URI_NAME} {text!r}: {exc}") from exc
    if parts.scheme != "bolt":
        raise GraphConfigError(f"{URI_NAME} {text!r}: the scheme must be bolt://")
    if parts.username or parts.password or parts.path not in ("", "/") or parts.query:
        raise GraphConfigError(f"{URI_NAME} {text!r}: only bolt://IP:port")
    try:
        ipaddress.ip_address(parts.hostname or "")
    except ValueError as exc:
        raise GraphConfigError(f"{URI_NAME} {text!r}: the host must be an IP literal") from exc
    if port is None or not 0 < port <= _MAX_PORT:
        raise GraphConfigError(f"{URI_NAME} {text!r}: a port is required")
    return text


def check_password(password: SecretStr) -> SecretStr:
    """The rules of the image's entrypoint, checked before a container sees the value.

    It splits ``NEO4J_AUTH`` (``neo4j/<password>``) on ``/``, refuses the default ``neo4j``
    and warns below eight characters.
    """
    value = password.get_secret_value()
    if "/" in value:
        raise GraphConfigError(f"{AUTH_NAME} must not contain '/'")
    if any(c.isspace() for c in value):
        raise GraphConfigError(f"{AUTH_NAME} must not contain whitespace")
    if value == NEO4J_USER or len(value) < _MIN_PASSWORD:
        raise GraphConfigError(f"{AUTH_NAME} must have at least {_MIN_PASSWORD} characters")
    return password


@dataclass(frozen=True, slots=True)
class GraphSettings:
    uri: str
    password: SecretStr

    @classmethod
    def from_secrets(cls, secrets: SecretSource) -> Self:
        uri = secrets.get(URI_NAME)
        password = secrets.get(AUTH_NAME)
        if password is None:
            raise GraphConfigError(
                f"{AUTH_NAME} is not set: scripts/neo4j-up.sh creates it at the first start"
            )
        address = DEFAULT_URI if uri is None else uri.get_secret_value()
        return cls(uri=parse_uri(address), password=check_password(password))

    @property
    def address(self) -> str:
        """The target in allow-list syntax, ``IP:port`` or ``[IPv6]:port``."""
        return urlsplit(self.uri).netloc
