"""The probe's own corner of the hugin_poc database: schemas, roles, migrations.

    HUGIN_ADMIN_DATABASE_URL=... app/backend/.venv/bin/python -I dbadmin.py setup RUN_DIR
    ... dbadmin.py finish RUN_DIR      # statements per role, roles to NOLOGIN, URL file gone
    ... dbadmin.py drop RUN_DIR        # schemas and roles removed

Runs on the host with the app's venv (psycopg), as the stack's owner, whose URL ``run.sh``
takes from the Supabase CLI for this command only (``scripts/lib/db-admin-url.sh``), as
``scripts/db-app-password.sh`` does. Never touches ``public`` or the app's role: it works on
``orch_probe_<candidate>`` schemas and ``hugin_probe_<candidate>`` roles only.

``setup``: drops the probe's schemas and roles if a run left them, makes one login role per
candidate and the forger (least privilege: no superuser, create, replication or RLS bypass;
the app role's logging settings), gives each a random password (sent as a SCRAM verifier
that libpq computes here, in a transaction the server does not log), makes each schema,
applies ``migrations/<candidate>.sql`` in it in one transaction, checks as each role that it
reaches its tables and cannot create anything, and writes ``RUN_DIR/private/db.json``
(mode 0600: the passwords) and ``RUN_DIR/db/setup.json`` (the grants, no password).

``finish``: what each probe role sent the server (``pg_stat_statements``: statement text
with placeholders, never values) into ``RUN_DIR/db/statements.json``; every probe role to
NOLOGIN; ``private/db.json`` removed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sys
from pathlib import Path
from typing import Any, Final

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

PROBE = Path(__file__).resolve().parents[1]
CANDIDATES: Final = ("plain", "burr", "llamaindex", "langgraph", "langchain")
FORGER: Final = "hugin_probe_forger"
HOST: Final = "127.0.0.1"
PORT: Final = 54622
ADMIN_URL: Final = re.compile(r"^postgresql://postgres:(?P<pw>[^@]+)@127\.0\.0\.1:54622/postgres$")
LOGGING: Final = (
    ("log_parameter_max_length", "0"),
    ("log_parameter_max_length_on_error", "0"),
    ("auto_explain.log_parameter_max_length", "0"),
    ("auto_explain.log_min_duration", "-1"),
)
_ADMIN_SESSION: Final = (
    "set log_parameter_max_length = 0;"
    " set log_parameter_max_length_on_error = 0;"
    " set auto_explain.log_parameter_max_length = 0;"
    " set auto_explain.log_min_duration = -1;"
    " set statement_timeout = '60s';"
    " set lock_timeout = '10s'"
)
_QUIET: Final = (
    "set local log_statement = 'none';"
    " set local log_min_error_statement = 'panic';"
    " set local pg_stat_statements.track_utility = off"
)
_GRANTS: Final = (
    "select grantee, table_schema, table_name, privilege_type"
    " from information_schema.role_table_grants"
    " where grantee like 'hugin\\_probe\\_%' order by 1, 2, 3, 4"
)
_COLUMN_GRANTS: Final = (
    "select grantee, table_schema, table_name, column_name, privilege_type"
    " from information_schema.column_privileges"
    " where grantee like 'hugin\\_probe\\_%' and privilege_type = 'UPDATE' order by 1, 2, 3, 4"
)
_CAN_CREATE: Final = "select has_schema_privilege(current_user, current_schema(), 'CREATE')"
_STATS_SCHEMA: Final = (
    "select n.nspname from pg_catalog.pg_extension e"
    " join pg_catalog.pg_namespace n on n.oid = e.extnamespace"
    " where e.extname = 'pg_stat_statements'"
)
_STATS: Final = (
    "select r.rolname, s.calls, s.query from {}.pg_stat_statements s"
    " join pg_catalog.pg_roles r on r.oid = s.userid"
    " where r.rolname like 'hugin\\_probe\\_%' order by r.rolname, s.calls desc"
)


class AdminError(Exception):
    pass


def role(candidate: str) -> str:
    return f"hugin_probe_{candidate}"


def schema(candidate: str) -> str:
    return f"orch_probe_{candidate}"


def roles() -> list[str]:
    return [role(c) for c in CANDIDATES] + [FORGER]


def admin_connection() -> psycopg.Connection[Any]:
    url = os.environ.get("HUGIN_ADMIN_DATABASE_URL", "")
    m = ADMIN_URL.match(url)
    if m is None:
        raise AdminError("HUGIN_ADMIN_DATABASE_URL is not the hugin_poc stack's owner URL")
    if names := sorted(n for n in os.environ if re.match(r"^PG[A-Z]+$", n)):
        raise AdminError(f"unset {', '.join(names)}: libpq would read them")
    info = make_conninfo(
        host=HOST, hostaddr=HOST, port=str(PORT), dbname="postgres", user="postgres",
        password=m["pw"], sslmode="disable", gssencmode="disable", connect_timeout="5",
        application_name="hugin-orch-probe-admin",
    )  # fmt: skip
    conn = psycopg.connect(info, autocommit=True)
    conn.execute(_ADMIN_SESSION)
    return conn


def set_password(conn: psycopg.Connection[Any], name: str, password: str) -> None:
    verifier = conn.pgconn.encrypt_password(password.encode(), name.encode(), b"scram-sha-256")
    statement = sql.SQL("alter role {} with password {}").format(
        sql.Identifier(name), sql.Literal(verifier.decode("ascii"))
    )
    with conn.transaction():
        conn.execute(_QUIET)
        conn.execute(statement)


def drop(conn: psycopg.Connection[Any]) -> None:
    for c in CANDIDATES:
        conn.execute(sql.SQL("drop schema if exists {} cascade").format(sql.Identifier(schema(c))))
    for name in roles():
        conn.execute(sql.SQL("drop role if exists {}").format(sql.Identifier(name)))


def setup(run_dir: Path) -> dict[str, Any]:
    conn = admin_connection()
    passwords: dict[str, str] = {}
    try:
        drop(conn)
        for name in roles():
            conn.execute(
                sql.SQL(
                    "create role {} login nosuperuser nocreatedb nocreaterole noinherit"
                    " noreplication nobypassrls"
                ).format(sql.Identifier(name))
            )
            for setting, value in LOGGING:
                conn.execute(
                    sql.SQL("alter role {} set {} = {}").format(
                        sql.Identifier(name), sql.SQL(setting), sql.Literal(value)
                    )
                )
            passwords[name] = secrets.token_urlsafe(32)
            set_password(conn, name, passwords[name])
        for c in CANDIDATES:
            ident = sql.Identifier(schema(c))
            conn.execute(sql.SQL("create schema {}").format(ident))
            conn.execute(sql.SQL("revoke all on schema {} from public").format(ident))
            conn.execute(
                sql.SQL("grant usage on schema {} to {}, {}").format(
                    ident, sql.Identifier(role(c)), sql.Identifier(FORGER)
                )
            )
            migration = (PROBE / "migrations" / f"{c}.sql").read_text()
            with conn.transaction():
                conn.execute(sql.SQL("set local search_path to {}").format(ident))
                conn.execute(migration.encode())  # static file, no parameters
        grants = [list(r) for r in conn.execute(_GRANTS).fetchall()]
        column_grants = [list(r) for r in conn.execute(_COLUMN_GRANTS).fetchall()]
    finally:
        conn.close()
    checks = {c: check_role(c, passwords[role(c)]) for c in CANDIDATES}
    private = run_dir / "private"
    private.mkdir(mode=0o700, exist_ok=True)
    settings = {
        "host": HOST,
        "port": PORT,
        "dbname": "postgres",
        "roles": {
            **{c: {"user": role(c), "password": passwords[role(c)]} for c in CANDIDATES},
            "forger": {"user": FORGER, "password": passwords[FORGER]},
        },
        "schemas": {c: schema(c) for c in CANDIDATES},
    }
    fd = os.open(private / "db.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as out:
        json.dump(settings, out)
    return {"schemas": settings["schemas"], "grants": grants, "column_grants": column_grants,
            "role_checks": checks}  # fmt: skip


def check_role(candidate: str, password: str) -> dict[str, Any]:
    info = make_conninfo(
        host=HOST, hostaddr=HOST, port=str(PORT), dbname="postgres", user=role(candidate),
        password=password, sslmode="disable", gssencmode="disable", connect_timeout="5",
        options=f"-c search_path={schema(candidate)}",
    )  # fmt: skip
    with psycopg.connect(info, autocommit=True) as conn:
        can_create = conn.execute(_CAN_CREATE).fetchone()
        tables = conn.execute(
            "select table_name from information_schema.tables where table_schema = current_schema()"
            " order by 1"
        ).fetchall()
    if can_create is None or can_create[0]:
        raise AdminError(f"{role(candidate)} may create objects in its schema")
    return {"can_create": False, "tables_visible": [t[0] for t in tables]}


def finish(run_dir: Path) -> dict[str, Any]:
    conn = admin_connection()
    try:
        row = conn.execute(_STATS_SCHEMA).fetchone()
        statements: list[dict[str, Any]] | str = "pg_stat_statements is not installed"
        if row is not None:
            query = sql.SQL(_STATS).format(sql.Identifier(row[0]))
            statements = [
                {"role": r[0], "calls": r[1], "query": r[2]} for r in conn.execute(query).fetchall()
            ]
        for name in roles():
            conn.execute(sql.SQL("alter role {} nologin").format(sql.Identifier(name)))
    finally:
        conn.close()
    (run_dir / "private" / "db.json").unlink(missing_ok=True)
    return {"statements": statements}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("command", choices=("setup", "finish", "drop"))
    p.add_argument("run_dir", type=Path)
    a = p.parse_args()
    (a.run_dir / "db").mkdir(parents=True, exist_ok=True)
    try:
        if a.command == "setup":
            out = setup(a.run_dir)
            (a.run_dir / "db" / "setup.json").write_text(json.dumps(out, indent=1))
        elif a.command == "finish":
            out = finish(a.run_dir)
            (a.run_dir / "db" / "statements.json").write_text(json.dumps(out, indent=1))
        else:
            conn = admin_connection()
            try:
                drop(conn)
            finally:
                conn.close()
    except (AdminError, psycopg.Error) as exc:
        print(f"dbadmin.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"dbadmin.py {a.command}: done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
