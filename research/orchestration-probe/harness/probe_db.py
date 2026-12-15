"""The probe's Postgres connection, with the app's checks (``hugin/retrieval/store.py``).

libpq connects from C, so the in-process egress guard never sees it: the address is checked
against the allow-list here, before libpq runs, and only an IP literal is taken. A ``PG*``
variable in the environment stops the connection (libpq would read settings from it), TLS
and GSSAPI are off, and a role that is administrative or would log bound values is refused.

Each candidate has its own schema and its own login role (``hugin_probe_<candidate>``),
made by ``tools/dbadmin.py`` from ``migrations/<candidate>.sql``: the tables the library
needs, the least privileges its statements need, no CREATE. The schema is the connection's
only ``search_path`` entry, so statements name tables without a schema.
"""

from __future__ import annotations

import json
import os
import re
import socket
from pathlib import Path
from typing import Any, Final

import psycopg
from hugin_egress import AllowList, EgressBlocked
from psycopg.conninfo import make_conninfo

REQUIRED_LOGGING: Final = {
    "log_parameter_max_length": "0",
    "log_parameter_max_length_on_error": "0",
    "auto_explain.log_parameter_max_length": "0",
    "auto_explain.log_min_duration": "-1",
}
_SESSION: Final = (
    "set log_parameter_max_length_on_error = 0;"
    " set statement_timeout = '30s';"
    " set lock_timeout = '5s'"
)
_CHECK_SESSION: Final = (
    "select r.rolsuper or r.rolcreaterole or r.rolcreatedb or r.rolreplication"
    " or r.rolbypassrls,"
    " array(select current_setting(name, true) from unnest(%s::text[]) with ordinality"
    " as s(name, n) order by n)"
    " from pg_catalog.pg_roles r where r.rolname = current_user"
)
_SCHEMA: Final = re.compile(r"^orch_probe_[a-z]+$")
_LIBPQ_VARIABLE: Final = re.compile(r"^PG[A-Z]+$")


class ProbeDatabaseError(Exception):
    """The probe's database settings are wrong, or the session is not least-privileged."""


def load_settings(path: Path) -> dict[str, Any]:
    """``private/db.json`` of the run (mode 0600, written by tools/dbadmin.py)."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def conninfo(
    settings: dict[str, Any], who: str, allow: AllowList, schema_of: str | None = None
) -> str:
    """libpq's parameters for role ``who`` (a candidate, or ``forger`` with ``schema_of``
    naming the candidate whose schema it opens), checked first."""
    host, port = str(settings["host"]), int(settings["port"])
    if not allow.permits(socket.AF_INET, (host, port)):
        raise EgressBlocked("database.address", f"{host}:{port}")
    if names := sorted(n for n in os.environ if _LIBPQ_VARIABLE.match(n)):
        raise ProbeDatabaseError(f"unset {', '.join(names)}: libpq would read them")
    schema = str(settings["schemas"][schema_of or who])
    if not _SCHEMA.match(schema):
        raise ProbeDatabaseError(f"schema {schema!r} is not a probe schema")
    role = settings["roles"][who]
    return make_conninfo(
        host=host,
        hostaddr=host,
        port=str(port),
        dbname=str(settings["dbname"]),
        user=str(role["user"]),
        password=str(role["password"]),
        sslmode="disable",
        gssencmode="disable",
        connect_timeout="5",
        application_name="hugin-orch-probe",
        client_encoding="UTF8",
        options=f"-c search_path={schema}",
    )


async def connect(
    settings: dict[str, Any],
    who: str,
    allow: AllowList,
    schema_of: str | None = None,
    **kwargs: Any,
) -> psycopg.AsyncConnection[Any]:
    """An autocommit connection as ``hugin_probe_<who>``, checked as the app's is."""
    conn: psycopg.AsyncConnection[Any] = await psycopg.AsyncConnection.connect(
        conninfo(settings, who, allow, schema_of), autocommit=True, **kwargs
    )
    try:
        await conn.execute(_SESSION)
        cur = await conn.execute(_CHECK_SESSION, (list(REQUIRED_LOGGING),))
        row = await cur.fetchone()
        if row is None:
            raise ProbeDatabaseError("the session's role is not in pg_roles")
        admin, values = (row["?column?"], row["array"]) if isinstance(row, dict) else row
        if admin:
            raise ProbeDatabaseError("the probe connects as an administrative role")
        held = dict(zip(REQUIRED_LOGGING, values, strict=True))
        if wrong := [k for k, v in REQUIRED_LOGGING.items() if held[k] != v]:
            raise ProbeDatabaseError(f"the session would log bound values: {', '.join(wrong)}")
    except BaseException:
        await conn.close()
        raise
    return conn
