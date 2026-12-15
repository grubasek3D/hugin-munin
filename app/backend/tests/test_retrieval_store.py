"""Retrieval step 5: the migration and the store (design note ``tech/retrieval-v1.md`` section 5).

``unit`` tests need no database: the migrations' text, the connection's settings against a
fake ``psycopg.connect``, the refusals that come before any SQL, every value sent as a
parameter (a recording fake connection), and that only the store imports ``psycopg``. The
database URL's form is tested with the settings (``tests/test_config.py``).

``integration`` tests need the hugin_poc stack (``scripts/supabase-up.sh``), the app's
``HUGIN_DATABASE_URL`` (the role ``hugin_app``) and the stack's owner URL in
``HUGIN_ADMIN_DATABASE_URL``. Meant for the app's jail, where Postgres is reached through the
bridge hugin-jail adds; ``scripts/test-retrieval-store.sh`` takes the owner URL from the
Supabase CLI and runs them there.

The store runs as ``hugin_app``, as in the app. Each test has the owner make a scratch schema of
its own (``it_<hex>``) and apply the retrieval and app-role migrations to it, builds an index of
the ten procedures' clause chunks with seeded vectors, and has the owner drop the schema
afterwards. Some tests read the stack's ``public`` schema, where the CLI applied them, and what
the app role may and may not reach there.
"""

import math
import os
import random
import re
import stat
import subprocess
import sys
import uuid
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from pydantic import SecretStr

from hugin.core.config import (
    ADMIN_DATABASE_URL_NAME,
    BACKEND_DIR,
    REPO_ROOT,
    DatabaseTarget,
    Settings,
)
from hugin.core.egress import EgressBlocked
from hugin.core.startup import startup
from hugin.retrieval import WhitespaceCounter, app_role, clause_chunks, load_procedures
from hugin.retrieval import store as store_module
from hugin.retrieval.store import (
    REQUIRED_LOGGING,
    VECTOR_TABLES,
    CanaryVector,
    DatabaseConfigError,
    IndexMismatchError,
    IndexNotFoundError,
    IndexRow,
    IndexSpec,
    IndexStateError,
    RetrievalStore,
    RetrievalStoreError,
    connect,
    connect_admin,
    embedded_text_sha256,
    libpq_params,
    libpq_variables,
    parse_vector,
    set_role_password,
    text_sha256,
    vector_literal,
)

MIGRATIONS = REPO_ROOT / "supabase" / "migrations"
MIGRATION = MIGRATIONS / "20261027140529_retrieval.sql"
RLS_MIGRATION = MIGRATIONS / "20261027155149_retrieval_rls.sql"
RETRIEVAL_MIGRATIONS = sorted(MIGRATIONS.glob("*_retrieval*.sql"))
APP_ROLE_MIGRATION = MIGRATIONS / "20261112210330_app_role.sql"
OWNER_LOGGING_MIGRATION = MIGRATIONS / "20261112225207_owner_logging.sql"
APP_ROLE = "hugin_app"
PROCEDURES = REPO_ROOT / "testdata" / "procedures"
# The migration's vector table the store tests write into, and the embedder it belongs to: the
# id is read from hugin.retrieval.store.VECTOR_TABLES, never written here.
VECTOR_TABLE = "retrieval_vec_qwen3_06b"
EMBEDDER = next(e for e, table in VECTOR_TABLES.items() if table.name == VECTOR_TABLE)
DIMS = VECTOR_TABLES[EMBEDDER].dims
TABLES = ("retrieval_index", "retrieval_chunk", "retrieval_canary", "retrieval_vec_qwen3_06b")
# A password that must never appear in a message; a marker, not a credential.
PASSWORD = "Hm-pw-7f3a9c"  # noqa: S105  # pragma: allowlist secret


def database_url(user="postgres", password=PASSWORD, host="127.0.0.1", port=54622, db="postgres"):
    userinfo = f"{user}:{password}" if password else user
    return f"postgresql://{userinfo}@{host}:{port}/{db}"


def make_spec(**changes):
    base = {
        "embedder_id": EMBEDDER,
        "compat_hash": "a" * 64,
        "identity": {"id": EMBEDDER, "dimensions": DIMS, "pooling": "last"},
        "query_prefix": "Instruct: find the clause\nQuery: ",
        "chunker": "clause",
        "chunker_params": {"context": "title_section"},
        "corpus_sha256": "b" * 64,
        "placement": "cpu",
        "engine": {"llama_server": "test", "threads": 8},
        "dims": DIMS,
    }
    return IndexSpec(**{**base, **changes})


def ready_row(**changes):
    row = IndexRow(
        index_id=uuid.uuid4(),
        spec=make_spec(),
        state="ready",
        n_chunks=3,
        built_ms=10,
        created_at=None,
    )
    return replace(row, **changes)


def unit_vector(seed, dims=DIMS, near=None, noise=0.0):
    rng = random.Random(seed)  # noqa: S311 (test vectors, not secrets)
    if near is None:
        values = [rng.gauss(0.0, 1.0) for _ in range(dims)]
    else:
        values = [x + noise * rng.gauss(0.0, 1.0) for x in near]
    norm = math.sqrt(sum(x * x for x in values))
    return tuple(x / norm for x in values)


class NoSql:
    """A connection that fails a test the moment the store reaches for it."""

    autocommit = True

    def __getattr__(self, name):
        raise AssertionError(f"the store touched the connection ({name}) before refusing")


def sql_without_comments(path=MIGRATION):
    return "\n".join(line.split("--", 1)[0] for line in path.read_text().splitlines())


def statements(path):
    return [
        " ".join(part.split()) for part in sql_without_comments(path).split(";") if part.strip()
    ]


# --- The migration (unit) ---------------------------------------------------------------------


@pytest.mark.unit
def test_the_migrations_run_after_the_vector_extension_in_order():
    names = sorted(path.name for path in MIGRATIONS.glob("*.sql"))
    assert [path.name for path in RETRIEVAL_MIGRATIONS] == [MIGRATION.name, RLS_MIGRATION.name]
    assert names.index("20261021220242_vector.sql") < names.index(MIGRATION.name)


@pytest.mark.unit
def test_the_migration_creates_the_four_tables_and_only_if_missing():
    text = sql_without_comments()
    created = re.findall(r"create table if not exists public\.(\w+)", text)
    assert sorted(created) == sorted(TABLES)
    creates = re.findall(r"\bcreate\b[^(;]*", text)
    assert creates
    assert all("if not exists" in statement for statement in creates)
    statements = [part.split() for part in text.split(";") if part.strip()]
    assert {words[0] for words in statements} == {"create", "revoke"}


@pytest.mark.unit
def test_the_rls_migration_only_switches_row_level_security_on():
    assert statements(RLS_MIGRATION) == [
        f"alter table public.{name} enable row level security" for name in TABLES
    ]


@pytest.mark.unit
def test_every_retrieval_table_is_revoked_from_the_api_and_under_rls_with_no_policy():
    """For every later migration too: Supabase's default privileges grant each new table in
    public to the Data API roles again (review R6). The retrieval migrations make no policy;
    the app role's own policies are in the app-role migration (tests below)."""
    created, revoked, guarded = set(), set(), set()
    for path in RETRIEVAL_MIGRATIONS:
        for statement in statements(path):
            created |= set(re.findall(r"^create table if not exists public\.(\w+)", statement))
            if statement.startswith("revoke all on table") and statement.endswith(
                "from anon, authenticated, service_role"
            ):
                revoked |= set(re.findall(r"public\.(\w+)", statement))
            guarded |= set(
                re.findall(r"^alter table public\.(\w+) enable row level security$", statement)
            )
            assert "policy" not in statement
    assert created == set(TABLES)
    assert revoked == created
    assert guarded == created


@pytest.mark.unit
def test_every_table_and_vector_reference_is_schema_qualified():
    text = "\n".join(sql_without_comments(path) for path in RETRIEVAL_MIGRATIONS)
    # "vector" only ever after "extensions.": the type and its operator class.
    assert not re.findall(r"(?<![\w.])vector", text)
    # A table only ever after "public."; an index name cannot carry a schema.
    assert set(re.findall(r"(?<![\w.])retrieval_\w+", text)) == {"retrieval_vec_qwen3_06b_hnsw"}


@pytest.mark.unit
@pytest.mark.parametrize(("embedder_id", "table"), list(VECTOR_TABLES.items()))
def test_each_vector_table_has_its_dimension_and_an_hnsw_cosine_index(embedder_id, table):
    text = " ".join(sql_without_comments().split())
    assert f"create table if not exists public.{table.name} (" in text
    assert f"embedding extensions.vector({table.dims}) not null" in text
    assert (
        f"create index if not exists {table.name}_hnsw on public.{table.name}"
        " using hnsw (embedding extensions.vector_cosine_ops)"
        " with (m = 16, ef_construction = 64)"
    ) in text


@pytest.mark.unit
def test_the_api_roles_lose_every_table():
    text = " ".join(sql_without_comments().split())
    tables = ", ".join(f"public.{name}" for name in TABLES)
    assert f"revoke all on table {tables} from anon, authenticated, service_role;" in text


@pytest.mark.unit
def test_the_store_knows_every_vector_table_of_the_migration():
    text = sql_without_comments()
    in_migration = set(re.findall(r"create table if not exists public\.(retrieval_vec_\w+)", text))
    assert in_migration == {table.name for table in VECTOR_TABLES.values()}
    assert VECTOR_TABLES[EMBEDDER].dims == DIMS


# --- The app role's migration (unit; user decisions P2 and P3, 2026-11-12) -------------------


def app_role_statements():
    """The app-role migration without comments: its one ``do`` block, and every other
    statement on one line."""
    text = sql_without_comments(APP_ROLE_MIGRATION)
    (block,) = re.findall(r"do \$\$.*?\$\$;", text, re.DOTALL)
    rest = text.replace(block, "")
    return " ".join(block.split()), [" ".join(s.split()) for s in rest.split(";") if s.strip()]


@pytest.mark.unit
def test_the_app_role_migration_follows_the_retrieval_ones_and_holds_no_password():
    names = sorted(path.name for path in MIGRATIONS.glob("*.sql"))
    assert names.index(APP_ROLE_MIGRATION.name) > names.index(RLS_MIGRATION.name)
    assert "password" not in sql_without_comments(APP_ROLE_MIGRATION).lower()


@pytest.mark.unit
def test_the_app_role_is_made_only_if_missing_and_with_no_power():
    block, statements = app_role_statements()
    assert "if not exists (select from pg_catalog.pg_roles where rolname = 'hugin_app')" in block
    assert (
        "create role hugin_app login nosuperuser nocreatedb nocreaterole noinherit"
        " noreplication nobypassrls;"
    ) in block
    assert "rolname = 'hugin_app' and rolsuper) then raise exception" in block
    assert (
        "alter role hugin_app login nocreatedb nocreaterole noinherit noreplication nobypassrls"
    ) in statements
    # No membership in any role, and no role made a member of it.
    assert not [s for s in statements if re.match(r"grant \w+ to ", s)]


@pytest.mark.unit
def test_the_app_role_gets_the_least_the_store_needs_on_the_four_tables_only():
    _, statements = app_role_statements()
    tables = ", ".join(f"public.{name}" for name in TABLES[1:])
    assert [s for s in statements if s.startswith(("grant", "revoke"))] == [
        "grant usage on schema public, extensions to hugin_app",
        "grant select, insert, delete on table public.retrieval_index to hugin_app",
        "grant update (state, n_chunks, built_ms) on table public.retrieval_index to hugin_app",
        f"grant select, insert on table {tables} to hugin_app",
    ]


@pytest.mark.unit
def test_the_app_role_has_a_policy_on_each_table_and_the_api_roles_still_none():
    _, statements = app_role_statements()
    expected = []
    for name in TABLES:
        expected += [
            f"drop policy if exists hugin_app_all on public.{name}",
            f"create policy hugin_app_all on public.{name} for all to hugin_app"
            " using (true) with check (true)",
        ]
    assert [s for s in statements if "policy" in s] == expected


@pytest.mark.unit
def test_the_app_role_holds_the_logging_settings_the_store_requires():
    """The migration and ``connect`` name the same settings; the database gets the one the
    stack lets its postgres role set (probed 2026-11-12)."""
    _, statements = app_role_statements()
    assert [s for s in statements if s.startswith("alter role hugin_app set")] == [
        f"alter role hugin_app set {name} = {value}" for name, value in REQUIRED_LOGGING.items()
    ]
    assert [s for s in statements if s.startswith("alter database")] == [
        "alter database postgres set log_parameter_max_length_on_error = 0"
    ]
    kinds = {" ".join(s.split()[:2]) for s in statements}
    assert kinds == {
        "alter role",
        "grant usage",
        "grant select,",
        "grant update",
        "drop policy",
        "create policy",
        "alter database",
    }


# The owner's role settings (migration *_owner_logging.sql): the two lengths the stack refuses
# as database settings, and auto_explain off (user decision P3, answer of 2026-11-12).
OWNER_LOGGING = {
    "log_parameter_max_length": "0",
    "auto_explain.log_parameter_max_length": "0",
    "auto_explain.log_min_duration": "-1",
}


@pytest.mark.unit
def test_the_owner_logging_migration_sets_the_owner_role_only_and_follows_the_app_role():
    names = sorted(path.name for path in MIGRATIONS.glob("*.sql"))
    assert names.index(OWNER_LOGGING_MIGRATION.name) > names.index(APP_ROLE_MIGRATION.name)
    text = sql_without_comments(OWNER_LOGGING_MIGRATION)
    statements = [" ".join(s.split()) for s in text.split(";") if s.strip()]
    assert statements == [f"alter role postgres set {n} = {v}" for n, v in OWNER_LOGGING.items()]
    # With the database setting of the app-role migration, the owner holds what the app does.
    _, app_statements = app_role_statements()
    assert "alter database postgres set log_parameter_max_length_on_error = 0" in app_statements
    assert dict(REQUIRED_LOGGING) == {**OWNER_LOGGING, "log_parameter_max_length_on_error": "0"}


@pytest.mark.unit
def test_no_migration_alters_every_role():
    """`alter role all` crashed a backend of this stack (2026-11-12, signal 11)."""
    for path in MIGRATIONS.glob("*.sql"):
        text = " ".join(sql_without_comments(path).lower().split())
        assert "alter role all" not in text, path.name
        assert "alter user all" not in text, path.name


# --- The database URL and the connection (unit) -----------------------------------------------


@pytest.mark.unit
def test_libpq_gets_no_password_when_the_url_has_none():
    target = DatabaseTarget.from_url(SecretStr(database_url(password=None, host="[::1]")))
    params = libpq_params(target)
    assert (params["host"], params["hostaddr"]) == ("::1", "::1")
    assert "password" not in params


@pytest.mark.unit
def test_libpq_accepts_scram_sha_256_only_and_the_bundled_libpq_knows_the_option():
    """Security review L7 (2026-11-17): a server that asks for GSSAPI (krb5 from C, past the
    in-process guard), a clear-text password or nothing is refused by libpq itself."""
    params = libpq_params(DatabaseTarget.from_url(SecretStr(database_url())))
    assert params["require_auth"] == "scram-sha-256"
    assert psycopg.pq.version() >= 160000  # require_auth is libpq 16
    options = psycopg.pq.Conninfo.parse(make_conninfo(**params).encode())
    assert {o.keyword: o.val for o in options}[b"require_auth"] == b"scram-sha-256"


@pytest.mark.unit
def test_connect_refuses_an_unusable_url_as_a_store_error(fake_connect):
    settings = Settings.model_construct(
        database_url=SecretStr(database_url(host="localhost")), egress_allow=()
    )
    with pytest.raises(DatabaseConfigError, match="IP literal") as caught:
        connect(settings)
    assert PASSWORD not in str(caught.value)
    assert fake_connect == []


@pytest.mark.unit
def test_the_example_env_file_allows_the_database_port_and_names_no_password():
    example = (REPO_ROOT / "app" / "backend" / ".env.example").read_text().splitlines()
    (allow,) = [line for line in example if line.startswith("HUGIN_EGRESS_ALLOW=")]
    assert "127.0.0.1:54622" in allow.split("=", 1)[1].split(",")
    (url,) = [line for line in example if "HUGIN_DATABASE_URL=" in line]
    assert url.startswith(
        "# HUGIN_DATABASE_URL=postgresql://hugin_app:<password>@127.0.0.1:54622/postgres"
    )
    assert not [line for line in example if ADMIN_DATABASE_URL_NAME in line]


class FakeConnection:
    """What ``connect`` sees of a server: the session's role is administrative or not, and
    the logging settings it holds, as the class attributes say."""

    autocommit = True
    admin = False
    logging = dict(REQUIRED_LOGGING)

    def __init__(self):
        self.executed = []
        self.params = []
        self.closed = False

    def execute(self, query, params=None):
        self.executed.append(query)
        self.params.append(params)
        if params is None:
            return Rows([])
        (names,) = params
        return Rows([(self.admin, [self.logging.get(name) for name in names])])

    def close(self):
        self.closed = True


class Calls(list):
    """The calls of the fake ``psycopg.connect``; ``connections`` the connections it made."""

    def __init__(self):
        super().__init__()
        self.connections = []


@pytest.fixture
def fake_connect(monkeypatch):
    calls = Calls()

    def fake(conninfo, **kwargs):
        calls.append((conninfo, kwargs))
        calls.connections.append(FakeConnection())
        return calls.connections[-1]

    monkeypatch.setattr(store_module.psycopg, "connect", fake)
    return calls


def settings_for(url=None, allow=("127.0.0.1:54622",)):
    return Settings(
        _env_file=None,
        database_url=None if url is None else SecretStr(url),
        egress_allow=allow,
    )


@pytest.mark.unit
def test_connect_needs_the_url(fake_connect):
    with pytest.raises(DatabaseConfigError, match="HUGIN_DATABASE_URL is not set"):
        connect(settings_for())
    assert fake_connect == []


@pytest.mark.unit
@pytest.mark.parametrize("allow", [(), ("127.0.0.1:54630",), ("127.0.0.2:54622",)])
def test_connect_refuses_an_address_off_the_allow_list(fake_connect, allow):
    with pytest.raises(EgressBlocked, match=r"127\.0\.0\.1:54622"):
        connect(settings_for(database_url(), allow))
    assert fake_connect == []


@pytest.mark.unit
def test_connect_refuses_while_libpq_would_read_a_pg_variable(fake_connect, monkeypatch):
    monkeypatch.setenv("PGSERVICE", "elsewhere")
    monkeypatch.setenv("PGOPTIONS", "-c log_statement=all")
    with pytest.raises(DatabaseConfigError, match="unset PGOPTIONS, PGSERVICE"):
        connect(settings_for(database_url()))
    assert fake_connect == []
    assert libpq_variables({"PGHOST": "x", "PATH": "/bin", "PG": "", "pgpass": ""}) == ["PGHOST"]


@pytest.mark.unit
def test_connect_fixes_every_setting_and_the_session_limits(fake_connect):
    conn = connect(settings_for(database_url(user=APP_ROLE)))
    ((conninfo, kwargs),) = fake_connect
    assert kwargs == {"autocommit": True}
    assert conninfo_to_dict(conninfo) == {
        "host": "127.0.0.1",
        "hostaddr": "127.0.0.1",
        "port": "54622",
        "dbname": "postgres",
        "user": APP_ROLE,
        "password": PASSWORD,
        "sslmode": "disable",
        "gssencmode": "disable",
        "require_auth": "scram-sha-256",  # security review L7
        "connect_timeout": "5",
        "application_name": "hugin",
        "client_encoding": "UTF8",
    }
    session, check = conn.executed
    # Any role may set these; the other logging settings only a superuser may SET, so the
    # app role holds them by its role settings, and connect reads all four back.
    assert "set log_parameter_max_length_on_error = 0" in session
    assert "set log_parameter_max_length = " not in session
    assert "auto_explain" not in session
    assert "set statement_timeout = '30s'" in session
    assert "set lock_timeout = '5s'" in session
    assert "current_setting(name, true)" in check
    assert conn.params[1] == (list(REQUIRED_LOGGING),)
    assert not conn.closed


@pytest.mark.unit
def test_connect_refuses_an_administrative_role(fake_connect, monkeypatch):
    """postgres, the stack's owner, may create roles and bypass RLS: never the app's role."""
    monkeypatch.setattr(FakeConnection, "admin", True)
    with pytest.raises(DatabaseConfigError, match="administrative role") as caught:
        connect(settings_for(database_url()))
    assert PASSWORD not in str(caught.value)
    assert "postgres" not in str(caught.value)
    (conn,) = fake_connect.connections
    assert conn.closed


@pytest.mark.unit
@pytest.mark.parametrize("name", list(REQUIRED_LOGGING))
@pytest.mark.parametrize("held", ["1", "-2", "10s", None])
def test_connect_refuses_a_session_that_would_log_a_bound_value(
    fake_connect, monkeypatch, name, held
):
    monkeypatch.setattr(FakeConnection, "logging", {**REQUIRED_LOGGING, name: held})
    with pytest.raises(DatabaseConfigError, match=rf"bound values \({re.escape(name)} not as"):
        connect(settings_for(database_url(user=APP_ROLE)))
    (conn,) = fake_connect.connections
    assert conn.closed


@pytest.mark.unit
def test_connect_admin_sets_the_logging_settings_itself(fake_connect):
    conn = connect_admin(SecretStr(database_url()), settings_for())
    ((conninfo, kwargs),) = fake_connect
    assert kwargs == {"autocommit": True}
    assert conninfo_to_dict(conninfo)["user"] == "postgres"
    (session,) = conn.executed
    for name, value in REQUIRED_LOGGING.items():
        assert f"set {name} = {value};" in session
    assert "set lock_timeout = '5s'" in session


@pytest.mark.unit
def test_connect_admin_has_the_checks_of_connect_and_names_its_own_variable(fake_connect):
    with pytest.raises(EgressBlocked):
        connect_admin(SecretStr(database_url()), settings_for(allow=()))
    with pytest.raises(DatabaseConfigError, match="HUGIN_ADMIN_DATABASE_URL: the host") as caught:
        connect_admin(SecretStr(database_url(host="localhost")), settings_for())
    assert PASSWORD not in str(caught.value)
    assert fake_connect == []


class PasswordDb:
    """An admin connection that records what it is sent; libpq's verifier is a fixed one."""

    autocommit = True
    VERIFIER = "SCRAM-SHA-256$4096:c2FsdA==$c3RvcmVka2V5:c2VydmVya2V5"  # pragma: allowlist secret

    def __init__(self):
        self.sent = []
        self.encrypted = []
        self.pgconn = self

    def encrypt_password(self, passwd, user, algorithm):
        self.encrypted.append((passwd, user, algorithm))
        return self.VERIFIER.encode()

    @contextmanager
    def transaction(self):
        self.sent.append("begin")
        yield
        self.sent.append("commit")

    def execute(self, query, params=None):
        self.sent.append(query if isinstance(query, str) else query.as_string(None))


@pytest.mark.unit
def test_a_password_reaches_the_server_only_as_a_verifier_in_an_unlogged_statement():
    db = PasswordDb()
    set_role_password(db, APP_ROLE, SecretStr(PASSWORD))
    assert db.encrypted == [(PASSWORD.encode(), APP_ROLE.encode(), b"scram-sha-256")]
    begin, quiet, statement, commit = db.sent
    assert (begin, commit) == ("begin", "commit")
    for setting in (
        "set local log_statement = 'none'",
        "set local log_min_error_statement = 'panic'",
        "set local pg_stat_statements.track_utility = off",
    ):
        assert setting in quiet
    assert statement == f"alter role \"{APP_ROLE}\" with password '{PasswordDb.VERIFIER}'"
    assert not [text for text in db.sent if PASSWORD in text]


@pytest.mark.unit
@pytest.mark.parametrize("role", ["Hugin_app", 'x"; drop role postgres; --', "", "a.b"])
def test_a_password_is_set_only_for_a_plain_role_name(role):
    with pytest.raises(ValueError, match="plain lower-case name"):
        set_role_password(NoSql(), role, SecretStr(PASSWORD))


# --- The owner URL for the scripts (unit) ------------------------------------------------------

SCRIPTS = REPO_ROOT / "scripts"
DB_ADMIN_URL = SCRIPTS / "lib" / "db-admin-url.sh"


def db_admin_url(repo, cli_output):
    """``db_admin_url`` of ``scripts/lib/db-admin-url.sh`` against a fake CLI in ``repo``."""
    cli = repo / "tools" / "supabase" / "supabase"
    cli.parent.mkdir(parents=True)
    cli.write_text(f"#!/bin/sh\ncat <<'END'\n{cli_output}\nEND\n")
    cli.chmod(0o755)
    return subprocess.run(  # noqa: S603 (fixed argv)
        ["/bin/bash", "-c", 'source "$1"; db_admin_url "$2"', "_", str(DB_ADMIN_URL), str(repo)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


@pytest.mark.unit
def test_the_scripts_take_the_owner_url_of_this_stack_only(tmp_path):
    ok = db_admin_url(
        tmp_path / "ok", f'API_URL="http://127.0.0.1:54621"\nDB_URL="{database_url()}"'
    )
    assert (ok.returncode, ok.stdout) == (0, database_url())
    others = [
        database_url(port=54422),  # the other stack on this host
        database_url(host="127.0.0.2"),
        database_url(user="supabase_admin"),
        database_url(db="other_db"),
        "",
    ]
    for n, url in enumerate(others):
        refused = db_admin_url(tmp_path / str(n), f'DB_URL="{url}"')
        assert (refused.returncode, refused.stdout) == (1, ""), url
        assert "is the stack up" in refused.stderr
        assert PASSWORD not in refused.stderr


@pytest.mark.unit
@pytest.mark.parametrize("name", ["db-app-password.sh", "test-retrieval-store.sh"])
def test_the_scripts_pass_the_owner_url_in_the_environment_only(name):
    path = SCRIPTS / name
    assert os.access(path, os.X_OK)
    text = path.read_text()
    assert 'url="$(db_admin_url "$repo")" || exit 2' in text
    assert 'HUGIN_ADMIN_DATABASE_URL="$url" exec ' in text
    assert "echo" not in text


# --- The password tool (unit) ------------------------------------------------------------------

DB_LINE = "HUGIN_DATABASE_URL="
NEW_URL = SecretStr(database_url(user=APP_ROLE))

# A dotenv file as a user's may look: comments, a CRLF line, a key of another tool, the URL
# line to replace, no newline at the end.
ENV_TEXT = (
    "# the app's settings\n"
    "HUGIN_EGRESS_ALLOW=127.0.0.1:8081,127.0.0.1:54622\n"
    "# HUGIN_DATABASE_URL=postgresql://hugin_app:<password>@127.0.0.1:54622/postgres\n"
    f"HUGIN_DATABASE_URL={database_url()}\n"
    "# a line from another editor\r\n"
    "OTHER_TOOL_SETTING='a b'"
)


class ToolConn:
    def __init__(self, events):
        self.events = events

    def close(self):
        self.events.append("closed")


@pytest.fixture
def tool(monkeypatch, tmp_path):
    """``hugin.retrieval.app_role`` with the database faked and a dotenv file of its own:
    ``events`` are what it caused, ``env`` the file (mode 600, ``ENV_TEXT``)."""
    for name in list(os.environ):
        if name.startswith("HUGIN_"):
            monkeypatch.delenv(name)
    env = tmp_path / ".env"
    env.write_bytes(ENV_TEXT.encode())
    env.chmod(0o600)
    events = []

    def admin(url, settings):
        events.append(("admin", url.get_secret_value(), settings.egress_allow))
        return ToolConn(events)

    def password(conn, role, value):
        events.append(("password", role, value.get_secret_value()))

    def login(settings):
        events.append(("login", settings.database_url.get_secret_value()))
        return ToolConn(events)

    monkeypatch.setattr(app_role, "connect_admin", admin)
    monkeypatch.setattr(app_role, "set_role_password", password)
    monkeypatch.setattr(app_role, "connect", login)
    return SimpleNamespace(events=events, env=env, args=["--env-file", str(env)])


@pytest.mark.unit
def test_the_password_tool_needs_the_admin_url(tool, capsys):
    assert app_role.main(tool.args) == app_role.EXIT_CONFIG
    out, err = capsys.readouterr()
    assert out == ""
    assert "HUGIN_ADMIN_DATABASE_URL is not set" in err
    assert tool.events == []
    assert tool.env.read_bytes() == ENV_TEXT.encode()


@pytest.mark.unit
def test_the_password_tool_writes_the_url_into_the_env_file_and_prints_no_password(
    tool, monkeypatch, capsys
):
    monkeypatch.setenv(ADMIN_DATABASE_URL_NAME, database_url())
    assert app_role.main(tool.args) == 0
    out, err = capsys.readouterr()
    # The allow-list came from the same file.
    assert tool.events[0] == ("admin", database_url(), ("127.0.0.1:8081", "127.0.0.1:54622"))
    (_, role, password) = tool.events[1]
    assert role == APP_ROLE
    assert re.fullmatch(r"[A-Za-z0-9_-]{43}", password)
    url = f"postgresql://{APP_ROLE}:{password}@127.0.0.1:54622/postgres"
    assert tool.events[2:] == ["closed", ("login", url), "closed"]
    # The one line replaced in place; every other byte as it was; mode 600.
    expected = ENV_TEXT.replace(f"HUGIN_DATABASE_URL={database_url()}\n", f"{DB_LINE}{url}\n")
    assert tool.env.read_bytes() == expected.encode()
    assert stat.S_IMODE(tool.env.stat().st_mode) == 0o600
    assert Settings(_env_file=tool.env).database_url.get_secret_value() == url
    assert out == (
        f"{APP_ROLE} has a new password and logs in with it;"
        f" HUGIN_DATABASE_URL replaced in {tool.env} (mode 600)\n"
    )
    assert password not in out + err
    assert PASSWORD not in out + err
    assert [p.name for p in tool.env.parent.iterdir()] == [".env"]
    # A second run makes another password and replaces the line again.
    tool.events.clear()
    assert app_role.main(tool.args) == 0
    second = tool.events[1][2]
    assert second != password
    assert tool.env.read_bytes() == expected.replace(password, second).encode()


@pytest.mark.unit
def test_the_password_tool_appends_the_line_when_the_file_has_none(tool, monkeypatch, capsys):
    monkeypatch.setenv(ADMIN_DATABASE_URL_NAME, database_url())
    tool.env.write_bytes(b"HUGIN_EGRESS_ALLOW=127.0.0.1:54622")
    assert app_role.main(tool.args) == 0
    url = tool.events[3][1]
    assert tool.env.read_bytes() == f"HUGIN_EGRESS_ALLOW=127.0.0.1:54622\n{DB_LINE}{url}\n".encode()
    assert "HUGIN_DATABASE_URL added to" in capsys.readouterr().out


@pytest.mark.unit
@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("mode 644", "can be read by other users: chmod 600 it"),
        ("two lines", "HUGIN_DATABASE_URL is assigned on 2 lines (4, 7): keep one"),
        ("environment", "HUGIN_DATABASE_URL is set in the environment, where it would hide"),
        ("not utf-8", "is not UTF-8 text"),
        ("bad setting", "egress_allow"),
    ],
)
def test_the_password_tool_stops_before_the_server_when_the_file_cannot_take_the_line(
    tool, monkeypatch, capsys, change, message
):
    monkeypatch.setenv(ADMIN_DATABASE_URL_NAME, database_url())
    before = ENV_TEXT.encode()
    match change:
        case "mode 644":
            tool.env.chmod(0o644)
        case "two lines":
            before += f"\n{DB_LINE}{database_url()}\n".encode()
        case "environment":
            monkeypatch.setenv("HUGIN_DATABASE_URL", database_url(user=APP_ROLE))
        case "not utf-8":
            before += b"\n# \xff\n"
        case "bad setting":
            before = before.replace(b"127.0.0.1:8081", b"localhost:8081")
    tool.env.write_bytes(before)
    assert app_role.main(tool.args) == app_role.EXIT_CONFIG
    out, err = capsys.readouterr()
    assert out == ""
    assert message in err
    assert PASSWORD not in err
    assert tool.events == []
    assert tool.env.read_bytes() == before


@pytest.mark.unit
def test_the_password_tool_writes_nothing_when_the_new_login_fails(tool, monkeypatch, capsys):
    monkeypatch.setenv(ADMIN_DATABASE_URL_NAME, database_url())

    def refused(settings):
        raise psycopg.OperationalError('password authentication failed for user "hugin_app"')

    monkeypatch.setattr(app_role, "connect", refused)
    assert app_role.main(tool.args) == app_role.EXIT_FAILED
    out, err = capsys.readouterr()
    assert out == ""
    assert "OperationalError: password authentication failed" in err
    assert tool.events[1][2] not in err
    assert tool.env.read_bytes() == ENV_TEXT.encode()


@pytest.mark.unit
def test_the_password_tool_fails_when_the_line_is_not_read_back(tool, monkeypatch, capsys):
    monkeypatch.setenv(ADMIN_DATABASE_URL_NAME, database_url())
    monkeypatch.setattr(app_role, "write_private", lambda *_: None)
    assert app_role.main(tool.args) == app_role.EXIT_FAILED
    out, err = capsys.readouterr()
    assert out == ""
    assert "written to" in err
    assert "not read back: run this again" in err
    assert tool.events[1][2] not in err


@pytest.mark.unit
def test_the_password_tool_refuses_an_admin_url_it_cannot_use(tool, monkeypatch, capsys):
    monkeypatch.setenv(ADMIN_DATABASE_URL_NAME, database_url(host="localhost"))
    assert app_role.main(tool.args) == app_role.EXIT_CONFIG
    out, err = capsys.readouterr()
    assert out == ""
    assert "HUGIN_ADMIN_DATABASE_URL: the host must be an IP literal" in err
    assert PASSWORD not in err
    assert tool.events == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "expected", "replaced"),
    [
        ("A=1\nHUGIN_DATABASE_URL=old\nB=2\n", f"A=1\n{DB_LINE}NEW\nB=2\n", True),
        ("A=1\r\nHUGIN_DATABASE_URL=old\r\nB=2\r\n", f"A=1\r\n{DB_LINE}NEW\r\nB=2\r\n", True),
        ("export HUGIN_DATABASE_URL='old'", f"{DB_LINE}NEW", True),
        ("  HUGIN_DATABASE_URL = old  # note\n", f"{DB_LINE}NEW\n", True),
        ("", f"{DB_LINE}NEW\n", False),
        ("A=1", f"A=1\n{DB_LINE}NEW\n", False),
        (
            "# HUGIN_DATABASE_URL=old\nHUGIN_DATABASE_URL_X=1\n",
            f"# HUGIN_DATABASE_URL=old\nHUGIN_DATABASE_URL_X=1\n{DB_LINE}NEW\n",
            False,
        ),
    ],
)
def test_the_env_line_is_replaced_in_place_or_appended_and_every_other_byte_kept(
    text, expected, replaced
):
    new = NEW_URL.get_secret_value()
    assert app_role.with_url(text, NEW_URL) == (expected.replace("NEW", new), replaced)


@pytest.mark.unit
def test_connect_closes_the_connection_when_the_session_settings_fail(monkeypatch):
    class Refusing(FakeConnection):
        def execute(self, query, params=None):
            raise psycopg.errors.InsufficientPrivilege("permission denied")

    made = []

    def fake(conninfo, **kwargs):
        made.append(Refusing())
        return made[-1]

    monkeypatch.setattr(store_module.psycopg, "connect", fake)
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        connect(settings_for(database_url()))
    assert made[0].closed


# --- Values (unit) ----------------------------------------------------------------------------


@pytest.mark.unit
def test_a_vector_literal_round_trips():
    vector = unit_vector(1, dims=8)
    literal = vector_literal(vector, 8)
    assert literal.startswith("[")
    assert literal.endswith("]")
    assert parse_vector(literal) == vector
    assert parse_vector("[1,-0.5,2e-07]") == (1.0, -0.5, 2e-07)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("vector", "reason"),
    [
        ((1.0, 0.0), "2 dimensions, not 3"),
        ((1.0, math.nan, 0.0), "not finite"),
        ((1.0, math.inf, 0.0), "not finite"),
        ((0.0, 0.0, 0.0), "all zeros"),
        # pgvector stores single precision: its error would carry the value (review R6).
        ((1.0, 1e39, 0.0), "not finite in single precision"),
        ((1.0, -3.5e38, 0.0), "not finite in single precision"),
        ((1e-50, -1e-46, 0.0), "all zeros in single precision"),
    ],
)
def test_a_bad_vector_is_refused_without_its_values(vector, reason):
    with pytest.raises(RetrievalStoreError, match=reason) as caught:
        vector_literal(vector, 3)
    assert not re.search(r"\d\.\d|e[+-]?\d", str(caught.value))


@pytest.mark.unit
def test_the_largest_single_precision_value_is_accepted():
    assert vector_literal((3.4028234e38, 0.0, 0.0), 3).startswith("[3.4028234e+38,")


@pytest.mark.unit
def test_the_embedded_text_hash_covers_the_prefix():
    assert embedded_text_sha256("passage: ", "Tekst") == text_sha256("passage: Tekst")
    assert embedded_text_sha256("", "Tekst") != embedded_text_sha256("passage: ", "Tekst")
    assert re.fullmatch(r"[0-9a-f]{64}", text_sha256("Zażółć"))


# --- Refusals before any SQL (unit) -----------------------------------------------------------


@pytest.mark.unit
def test_the_store_needs_an_autocommit_connection_and_a_plain_schema():
    class Manual:
        autocommit = False

    with pytest.raises(ValueError, match="autocommit"):
        RetrievalStore(Manual())
    for schema in ("Public", "a.b", 'x"; drop', "", "1x"):
        with pytest.raises(ValueError, match="plain lower-case name"):
            RetrievalStore(NoSql(), schema=schema)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("changes", "error", "reason"),
    [
        ({"compat_hash": "f" * 64}, IndexMismatchError, "another embedder configuration"),
        ({"state": "building"}, IndexStateError, "building, not ready"),
        ({"state": "retired"}, IndexStateError, "retired, not ready"),
    ],
)
def test_a_search_on_the_wrong_index_is_refused_before_any_sql(changes, error, reason):
    store = RetrievalStore(NoSql())
    index = ready_row()
    query = unit_vector(1)
    changes = dict(changes)
    compat_hash = changes.pop("compat_hash", index.spec.compat_hash)
    index = replace(index, **changes)
    with pytest.raises(error, match=reason):
        store.search(index, query, compat_hash=compat_hash, k=5)
    with pytest.raises(error, match=reason):
        store.plan(index, query, compat_hash=compat_hash, k=5)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("query", "arguments", "reason"),
    [
        (unit_vector(1, dims=3), {}, "3 dimensions, not 1024"),
        (unit_vector(1), {"k": 0}, "k must be"),
        (unit_vector(1), {"ef_search": 0}, "ef_search must be"),
        (unit_vector(1), {"ef_search": 1001}, "ef_search must be"),
        (unit_vector(1), {"mode": "approximate"}, "mode 'approximate'"),
    ],
)
def test_a_bad_search_is_refused_before_any_sql(query, arguments, reason):
    store = RetrievalStore(NoSql())
    index = ready_row()
    arguments = {"k": 5, **arguments}
    with pytest.raises(RetrievalStoreError, match=reason):
        store.search(index, query, compat_hash=index.spec.compat_hash, **arguments)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"embedder_id": "e5-large"}, "has no vector table"),
        ({"dims": 768}, "768 dimensions, its table has 1024"),
        ({"compat_hash": "A" * 64}, "compat_hash must be"),
        ({"corpus_sha256": "abc"}, "corpus_sha256 must be"),
        ({"chunker": "sentence"}, "chunker 'sentence'"),
        ({"placement": "npu"}, "placement 'npu'"),
    ],
)
def test_a_bad_index_spec_is_refused_before_any_sql(changes, reason):
    with pytest.raises(RetrievalStoreError, match=reason):
        RetrievalStore(NoSql()).create_index(make_spec(**changes))


def clause_chunks_of_case_procedures():
    counter = WhitespaceCounter()
    return [chunk for p in load_procedures(PROCEDURES) for chunk in clause_chunks(p, counter)]


@pytest.mark.unit
def test_a_bad_chunk_batch_is_refused_before_any_sql():
    store = RetrievalStore(NoSql())
    chunks = clause_chunks_of_case_procedures()[:3]
    vectors = [unit_vector(n) for n in range(3)]
    index_id = uuid.uuid4()
    cases = [
        ([], [], "no chunks"),
        (chunks, vectors[:2], "3 chunks but 2 vectors"),
        ([chunks[0], chunks[0]], vectors[:2], "twice"),
        ([replace(chunks[0], char_end=chunks[0].char_end + 1)], vectors[:1], "not the span"),
        ([replace(chunks[0], clause_ids=())], vectors[:1], "clause ids"),
        ([replace(chunks[0], n_tokens=0)], vectors[:1], "n_tokens"),
    ]
    for batch, batch_vectors, reason in cases:
        with pytest.raises(RetrievalStoreError, match=reason):
            store.add_chunks(index_id, batch, batch_vectors, passage_prefix="")


@pytest.mark.unit
def test_the_procedures_give_one_chunk_per_clause_with_unique_keys():
    # The table's key is (index, document, chunk number): the chunkers number per document.
    chunks = clause_chunks_of_case_procedures()
    assert len(chunks) == 125
    assert len({(chunk.doc_code, chunk.chunk_no) for chunk in chunks}) == 125
    assert len({chunk.chunk_no for chunk in chunks}) < 125


# --- Values travel as parameters (unit; review R6) -------------------------------------------


class Rows:
    def __init__(self, rows):
        self.rows = rows

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return self.rows


class RecordingDb:
    """A connection that answers the store's statements as the server would, and records the
    text and the parameters of each one."""

    autocommit = True

    def __init__(self):
        self.statements = []
        self.index_id = uuid.uuid4()

    @contextmanager
    def transaction(self):
        yield

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, query, params=None, prepare=None):
        text = query if isinstance(query, str) else query.as_string(None)
        self.statements.append((text, params))
        return Rows(self.answer(text))

    def executemany(self, query, params_seq):
        text = query.as_string(None)
        self.statements.extend((text, params) for params in params_seq)

    def index_row(self, state, n_chunks=None):
        spec = make_spec()
        return (
            self.index_id,
            spec.embedder_id,
            spec.compat_hash,
            dict(spec.identity),
            spec.query_prefix,
            spec.chunker,
            dict(spec.chunker_params),
            spec.corpus_sha256,
            spec.placement,
            dict(spec.engine),
            spec.dims,
            state,
            n_chunks,
            None if n_chunks is None else 1,
            datetime.now(UTC),
        )

    def answer(self, text):
        # As the server prints a plan: the query vector inline, after the CTE's scan.
        plan = [
            ("  ->  Index Scan using retrieval_vec_qwen3_06b_hnsw on t v",),
            ("        Order By: (embedding <=> '[0.25,-0.5,1e-07]'::vector)",),
            ("        Filter: (index_id = 'a5dd'::uuid)",),
            # As the app role sees it: extensions is not on its search path.
            ("  Order By: (embedding OPERATOR(extensions.<=>) '[0.25,-0.5]'::extensions.vector)",),
        ]
        rules = [
            (text.startswith("explain"), plan),
            (text.startswith("with ranked"), [("ST-PR-01", 0, ["ST-PR-01.1.1"], 0, 10, 0.0)]),
            ("for update" in text, [(EMBEDDER, DIMS, "building")]),
            (text.startswith("select count(*)"), [(3,)]),
            ("set state = 'ready'" in text, [self.index_row("ready", 3)]),
            (text.startswith("insert into") and "returning" in text, [self.index_row("building")]),
            (text.startswith("select compat_hash, state"), [(make_spec().compat_hash, "ready")]),
        ]
        return next((rows for matched, rows in rules if matched), [])


def run_every_statement(db):
    """Build, search and plan through the store on ``db``; the values that must travel as
    parameters only."""
    store = RetrievalStore(db)
    chunks = clause_chunks_of_case_procedures()[:3]
    vectors = [unit_vector(n) for n in range(3)]
    canary = CanaryVector(0, text_sha256("canary"), unit_vector(9))
    query = unit_vector(77)
    index = store.create_index(make_spec())
    store.add_chunks(index.index_id, chunks, vectors, passage_prefix="p: ")
    store.add_canaries(index.index_id, [canary])
    ready = store.mark_ready(index.index_id, built_ms=1)
    args = {"compat_hash": ready.spec.compat_hash, "k": 3}
    for mode in ("hnsw", "exact"):
        store.search(ready, query, mode=mode, **args)
    lines = store.plan(ready, query, **args)
    values = [vector_literal(v, DIMS) for v in [*vectors, canary.vector, query]]
    values += [repr(query[0]), repr(vectors[0][0])]
    values += [chunk.text for chunk in chunks] + [chunk.embed_text for chunk in chunks]
    return values, query, lines


def assert_values_are_parameters(db, values):
    texts = [text for text, _ in db.statements]
    for value in values:
        assert not [text for text in texts if value in text], "a value inlined in a statement"


@pytest.mark.unit
def test_every_value_travels_as_a_parameter():
    """A statement that inlined a vector or a chunk's text would put it into the server's
    error log and pg_stat_statements; the store's statements carry only placeholders."""
    db = RecordingDb()
    values, query, _ = run_every_statement(db)
    assert_values_are_parameters(db, values)
    # The values did reach the server, as parameters.
    params = [repr(sorted(p.items())) if isinstance(p, dict) else repr(p) for _, p in db.statements]
    for value in values[:5]:
        assert any(value in text for text in params)
    searches = [(t, p) for t, p in db.statements if t.startswith("with ranked")]
    assert len(searches) == 2
    assert all(p["query"] == vector_literal(query, DIMS) for _, p in searches)
    assert all("%(query)s" in t for t, _ in searches)


@pytest.mark.unit
def test_the_parameter_check_catches_an_inlined_vector(monkeypatch):
    original = RetrievalStore._begin_search

    def inlining(self, index, literal, k, mode, ef_search):
        statement, params = original(self, index, literal, k, mode, ef_search)
        return sql.SQL("{} /* {} */").format(statement, sql.Literal(literal)), params

    monkeypatch.setattr(RetrievalStore, "_begin_search", inlining)
    db = RecordingDb()
    values, _, _ = run_every_statement(db)
    with pytest.raises(AssertionError, match="inlined"):
        assert_values_are_parameters(db, values)


@pytest.mark.unit
def test_a_plan_carries_no_query_vector():
    _, _, lines = run_every_statement(RecordingDb())
    assert lines[1] == "        Order By: (embedding <=> '[query]'::vector)"
    assert lines[2] == "        Filter: (index_id = 'a5dd'::uuid)"
    assert (
        lines[3] == "  Order By: (embedding OPERATOR(extensions.<=>) '[query]'::extensions.vector)"
    )
    assert not [line for line in lines if re.search(r"\d\.\d|e-\d", line)]


# --- Only the store reaches Postgres (unit; review R6) ---------------------------------------


@pytest.mark.unit
def test_only_the_store_imports_psycopg():
    """libpq connects past the in-process egress guard; only connect() checks the allow-list
    first, so no other module may open a connection of its own."""
    importers = sorted(
        path.relative_to(BACKEND_DIR).as_posix()
        for path in (BACKEND_DIR / "hugin").rglob("*.py")
        if re.search(r"^\s*(import|from)\s+psycopg", path.read_text(), re.MULTILINE)
    )
    assert importers == ["hugin/retrieval/store.py"]


@pytest.mark.unit
def test_the_app_startup_and_the_retrieval_package_load_no_psycopg():
    code = (
        "import sys, hugin.__main__, hugin.retrieval, hugin.core.startup;"
        " print(sorted(m for m in sys.modules if m.startswith('psycopg')))"
    )
    result = subprocess.run(  # noqa: S603 (fixed argv)
        [sys.executable, "-c", code],
        cwd=BACKEND_DIR,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert result.stdout.strip() == "[]"


# --- Live (integration) -----------------------------------------------------------------------


def apply_migration(admin, schema):
    """The retrieval and app-role migrations as written, in order, with their tables and the
    app role's schema grant in ``schema`` instead of ``public``; as the stack's owner."""
    for path in [*RETRIEVAL_MIGRATIONS, APP_ROLE_MIGRATION]:
        text = path.read_text().replace("public.retrieval_", f"{schema}.retrieval_")
        assert "public." not in sql_without_comments(path).replace("public.retrieval_", "")
        if path == APP_ROLE_MIGRATION:
            assert text.count("on schema public,") == 1
            text = text.replace("on schema public,", f"on schema {schema},")
        with admin.transaction():
            admin.execute(text.encode())


class Live:
    """A scratch schema: the store on the app role's connection, the owner's beside it."""

    def __init__(self, conn, admin, schema):
        self.conn = conn
        self.admin = admin
        self.schema = schema
        self.store = RetrievalStore(conn, schema=schema)

    def table(self, name):
        return sql.Identifier(self.schema, name)

    def count(self, name, index_id):
        query = sql.SQL("select count(*) from {} where index_id = %s").format(self.table(name))
        return self.conn.execute(query, (index_id,)).fetchone()[0]


@pytest.fixture
def settings(egress_hook):
    # The app's own startup: in the jail it checks that lo is the only interface and allows
    # the model's socket and the two bridged store ports, nothing else.
    settings = startup()
    if settings.database_url is None:
        pytest.fail("HUGIN_DATABASE_URL is not set: the app role's URL, see .env.example")
    return settings


@pytest.fixture
def connection(settings):
    """The app's connection, as the app role."""
    conn = connect(settings)
    yield conn
    conn.close()


def admin_url():
    url = os.environ.get(ADMIN_DATABASE_URL_NAME)
    if not url:
        pytest.fail(f"{ADMIN_DATABASE_URL_NAME} is not set: run scripts/test-retrieval-store.sh")
    return url


@pytest.fixture
def admin(settings):
    """The stack's owner, for what the app role may not do: schemas, migrations, grants."""
    conn = connect_admin(SecretStr(admin_url()), settings)
    yield conn
    conn.close()


@pytest.fixture
def live(admin, connection):
    schema = f"it_{uuid.uuid4().hex[:12]}"
    admin.execute(sql.SQL("create schema {}").format(sql.Identifier(schema)))
    try:
        apply_migration(admin, schema)
        yield Live(connection, admin, schema)
    finally:
        admin.execute(sql.SQL("drop schema {} cascade").format(sql.Identifier(schema)))


def fresh_session(url):
    """A session as psql opens one: the URL's role and none of the store's SETs."""
    target = DatabaseTarget.from_url(SecretStr(url))
    return psycopg.connect(make_conninfo(**libpq_params(target)), autocommit=True)


@pytest.fixture(scope="module")
def corpus():
    chunks = clause_chunks_of_case_procedures()
    vectors = [unit_vector(seed) for seed in range(len(chunks))]
    return chunks, vectors


def build(live, corpus, **spec_changes):
    chunks, vectors = corpus
    index = live.store.create_index(make_spec(**spec_changes))
    live.store.add_chunks(index.index_id, chunks, vectors, passage_prefix="")
    return live.store.mark_ready(index.index_id, built_ms=123)


@pytest.mark.integration
def test_the_stack_has_the_migrations_applied_by_the_cli(admin):
    """The public schema, as `supabase migration up` left it: the tables, the HNSW index with
    its parameters, no access for the Data API's roles, RLS on with the app role's policy
    only, the migrations recorded."""
    connection = admin
    rows = connection.execute(
        "select tablename from pg_tables where schemaname = 'public'"
        " and tablename like 'retrieval%' order by 1"
    ).fetchall()
    assert [name for (name,) in rows] == sorted(TABLES)
    (definition, options) = connection.execute(
        "select pg_get_indexdef(c.oid), c.reloptions from pg_class c"
        " where c.relname = 'retrieval_vec_qwen3_06b_hnsw'"
    ).fetchone()
    # pg_get_indexdef leaves out a schema on the search path.
    assert re.search(r"USING hnsw \(embedding (extensions\.)?vector_cosine_ops\)", definition)
    assert sorted(options) == ["ef_construction=64", "m=16"]
    for role in ("anon", "authenticated", "service_role"):
        for name in TABLES:
            granted = connection.execute(
                "select has_table_privilege(%s, %s, 'select, insert, update, delete')",
                (role, f"public.{name}"),
            ).fetchone()[0]
            assert not granted, (role, name)
    rls = connection.execute(
        "select c.relname, c.relrowsecurity, c.relforcerowsecurity from pg_class c"
        " join pg_namespace n on n.oid = c.relnamespace"
        " where n.nspname = 'public' and c.relname = any(%s) order by 1",
        (list(TABLES),),
    ).fetchall()
    assert rls == [(name, True, False) for name in sorted(TABLES)]
    policies = connection.execute(
        "select tablename, policyname, roles::text[], cmd, qual, with_check from pg_policies"
        " where schemaname = 'public' and tablename = any(%s) order by 1",
        (list(TABLES),),
    ).fetchall()
    assert policies == [
        (name, "hugin_app_all", [APP_ROLE], "ALL", "true", "true") for name in sorted(TABLES)
    ]
    versions = connection.execute(
        "select version from supabase_migrations.schema_migrations order by version"
    ).fetchall()
    assert ("20261027140529",) in versions
    assert ("20261027155149",) in versions
    assert (APP_ROLE_MIGRATION.name.split("_")[0],) in versions


# The app role's privileges on the four tables (migration *_app_role.sql); the rest are false.
GRANTED = {
    "retrieval_index": {"select", "insert", "delete"},
    "retrieval_chunk": {"select", "insert"},
    "retrieval_canary": {"select", "insert"},
    "retrieval_vec_qwen3_06b": {"select", "insert"},
}
PRIVILEGES = ("select", "insert", "update", "delete", "truncate", "references", "trigger")


@pytest.mark.integration
def test_the_stack_has_the_app_role_as_the_migration_made_it(admin):
    role = admin.execute(
        "select rolsuper, rolinherit, rolcreaterole, rolcreatedb, rolcanlogin, rolreplication,"
        " rolbypassrls from pg_roles where rolname = %s",
        (APP_ROLE,),
    ).fetchone()
    assert role == (False, False, False, False, True, False, False)
    member_of = admin.execute(
        "select count(*) from pg_auth_members where member = %s::regrole", (APP_ROLE,)
    ).fetchone()
    assert member_of == (0,)
    owned = admin.execute(
        "select (select count(*) from pg_class where relowner = %(r)s::regrole)"
        " + (select count(*) from pg_namespace where nspowner = %(r)s::regrole)",
        {"r": APP_ROLE},
    ).fetchone()
    assert owned == (0,)
    for name in TABLES:
        held = {
            privilege
            for privilege in PRIVILEGES
            if admin.execute(
                "select has_table_privilege(%s, %s, %s)", (APP_ROLE, f"public.{name}", privilege)
            ).fetchone()[0]
        }
        assert held == GRANTED[name], name
    columns = admin.execute(
        "select attname from pg_attribute where attrelid = 'public.retrieval_index'::regclass"
        " and attnum > 0 and not attisdropped"
        " and has_column_privilege(%s, attrelid, attnum, 'update') order by attname",
        (APP_ROLE,),
    ).fetchall()
    assert [name for (name,) in columns] == ["built_ms", "n_chunks", "state"]
    (role_settings,) = admin.execute(
        "select setconfig from pg_db_role_setting where setrole = %s::regrole and setdatabase = 0",
        (APP_ROLE,),
    ).fetchone()
    assert sorted(role_settings) == sorted(f"{n}={v}" for n, v in REQUIRED_LOGGING.items())
    (database_settings,) = admin.execute(
        "select setconfig from pg_db_role_setting where setrole = 0"
        " and setdatabase = (select oid from pg_database where datname = current_database())"
    ).fetchone()
    assert "log_parameter_max_length_on_error=0" in database_settings


@pytest.mark.integration
@pytest.mark.parametrize("who", [APP_ROLE, "postgres"])
def test_a_fresh_session_holds_the_logging_settings_without_a_set(settings, who):
    """As psql opens a session, with no SET, both roles hold all four values: the app role
    by its role settings, the owner by its own (migration *_owner_logging.sql) and the
    database's setting of the length on error."""
    url = settings.database_url.get_secret_value() if who == APP_ROLE else admin_url()
    with fresh_session(url) as session:
        assert session.execute("select current_user").fetchone() == (who,)
        held = {
            name: session.execute("select current_setting(%s)", (name,)).fetchone()[0]
            for name in REQUIRED_LOGGING
        }
    assert held == dict(REQUIRED_LOGGING)


@pytest.mark.integration
def test_the_stack_has_the_owner_role_settings_of_its_migration(admin):
    (role_settings,) = admin.execute(
        "select setconfig from pg_db_role_setting"
        " where setrole = 'postgres'::regrole and setdatabase = 0"
    ).fetchone()
    for name, value in OWNER_LOGGING.items():
        assert f"{name}={value}" in role_settings
    versions = admin.execute("select version from supabase_migrations.schema_migrations")
    assert (OWNER_LOGGING_MIGRATION.name.split("_")[0],) in versions.fetchall()


# What the app role is refused, with the store's own tables among them: no truncate, no
# change of a chunk or of an index's spec, no delete of a vector (the cascade does that).
# Not here: create extension. On this stack supautils creates each extension of its
# privileged list (dblink, http, pg_net, postgres_fdw among them) as its superuser for any
# role, the app role included (seen 2026-11-12); the cut stops what they could open.
REFUSED = {
    "read auth.users": "select count(*) from auth.users",
    "read storage.objects": "select count(*) from storage.objects",
    "write storage.objects": "delete from storage.objects",
    "read vault.secrets": "select count(*) from vault.secrets",  # pragma: allowlist secret
    "read the migration history": "select count(*) from supabase_migrations.schema_migrations",
    "create a table": "create table public.it_refused (x int)",
    "create a schema": "create schema it_refused",
    "truncate a table": "truncate public.retrieval_chunk",
    "change a chunk": "update public.retrieval_chunk set text = ''",
    "change an index's spec": "update public.retrieval_index set dims = 1",
    "delete a vector": "delete from public.retrieval_vec_qwen3_06b",
    "become the owner": "set role postgres",
    "log parameters": "set log_parameter_max_length = -1",
    "log parameters in a plan": "set auto_explain.log_parameter_max_length = -1",
    "switch auto_explain on": "set auto_explain.log_min_duration = 0",
    "change its role settings": "alter role hugin_app set log_parameter_max_length = -1",
}


@pytest.mark.integration
@pytest.mark.parametrize("statement", list(REFUSED.values()), ids=list(REFUSED))
def test_the_app_role_is_refused_everything_but_its_tables(connection, statement):
    with pytest.raises(psycopg.errors.InsufficientPrivilege), connection.transaction():
        connection.execute(statement)


@pytest.mark.integration
def test_the_app_role_reaches_its_four_tables_and_creates_nothing(connection):
    """From the role's own view of the catalog: the schemas it may use and create in, and
    every table or view outside the system schemas it may read or change."""
    schemas = connection.execute(
        "select nspname, has_schema_privilege(oid, 'usage'), has_schema_privilege(oid, 'create')"
        " from pg_namespace where nspname !~ '^(pg_toast|pg_temp|it_)'"
    ).fetchall()
    assert sorted(name for name, usage, _ in schemas if usage) == [
        "extensions",
        "information_schema",
        "pg_catalog",
        "public",
    ]
    assert [name for name, _, create in schemas if create] == []
    reachable = connection.execute(
        "select n.nspname || '.' || c.relname from pg_class c"
        " join pg_namespace n on n.oid = c.relnamespace"
        " where c.relkind in ('r', 'p', 'v', 'm', 'f')"
        " and n.nspname not in ('pg_catalog', 'information_schema') and n.nspname !~ '^it_'"
        " and has_table_privilege(c.oid, 'select, insert, update, delete, truncate')"
        " order by 1"
    ).fetchall()
    # pg_stat_statements is readable by PUBLIC: a role without pg_read_all_stats sees the
    # text of its own statements only, which carry placeholders.
    assert [name for (name,) in reachable] == sorted(
        [f"public.{name}" for name in TABLES]
        + ["extensions.pg_stat_statements", "extensions.pg_stat_statements_info"]
    )


@pytest.mark.integration
def test_the_session_logs_no_parameters_and_has_its_limits(connection):
    assert connection.execute("select current_user").fetchone() == (APP_ROLE,)
    for name, value in REQUIRED_LOGGING.items():
        assert connection.execute("select current_setting(%s)", (name,)).fetchone() == (value,)
    assert connection.execute("show statement_timeout").fetchone() == ("30s",)
    assert connection.execute("show lock_timeout").fetchone() == ("5s",)
    # Postgres logs only DDL statements here; a search is never logged by duration either.
    assert connection.execute("show log_statement").fetchone() in {("none",), ("ddl",)}
    assert connection.execute("show log_min_duration_statement").fetchone() == ("-1",)


@pytest.mark.integration
def test_the_migration_applies_twice(live):
    apply_migration(live.admin, live.schema)
    rows = live.admin.execute(
        "select tablename from pg_tables where schemaname = %s order by 1", (live.schema,)
    ).fetchall()
    assert [name for (name,) in rows] == sorted(TABLES)


@pytest.mark.integration
def test_a_build_is_all_or_nothing_per_batch_and_ready_last(live, corpus):
    chunks, vectors = corpus
    index = live.store.create_index(make_spec())
    assert (index.state, index.n_chunks, index.built_ms) == ("building", None, None)
    assert index.spec == make_spec()
    live.store.add_chunks(index.index_id, chunks[:60], vectors[:60], passage_prefix="p: ")

    # A batch that repeats a stored chunk fails as a whole and leaves the build as it was.
    with pytest.raises(RetrievalStoreError, match="stored already"):
        live.store.add_chunks(index.index_id, chunks[59:90], vectors[59:90], passage_prefix="")
    assert live.store.get_index(index.index_id).state == "building"
    assert live.count("retrieval_chunk", index.index_id) == 60
    assert live.count("retrieval_vec_qwen3_06b", index.index_id) == 60

    # A building index is not searchable.
    with pytest.raises(IndexStateError, match="building, not ready"):
        live.store.search(index, vectors[0], compat_hash=index.spec.compat_hash, k=3)

    live.store.add_chunks(index.index_id, chunks[60:], vectors[60:], passage_prefix="p: ")
    canaries = [
        CanaryVector(n, text_sha256(f"canary {n}"), unit_vector(1000 + n)) for n in range(8)
    ]
    live.store.add_canaries(index.index_id, canaries)
    ready = live.store.mark_ready(index.index_id, built_ms=4321)
    assert (ready.state, ready.n_chunks, ready.built_ms) == ("ready", 125, 4321)

    stored = live.conn.execute(
        sql.SQL(
            "select text, embed_sha256, clause_ids from {} where index_id = %s"
            " and doc_code = %s and chunk_no = %s"
        ).format(live.table("retrieval_chunk")),
        (index.index_id, chunks[0].doc_code, chunks[0].chunk_no),
    ).fetchone()
    assert stored == (
        chunks[0].text,
        embedded_text_sha256("p: ", chunks[0].embed_text),
        list(chunks[0].clause_ids),
    )
    read_back = live.store.canaries(index.index_id)
    assert [(c.text_no, c.text_sha256) for c in read_back] == [
        (c.text_no, c.text_sha256) for c in canaries
    ]
    for got, sent in zip(read_back, canaries, strict=True):
        assert max(abs(a - b) for a, b in zip(got.vector, sent.vector, strict=True)) < 1e-6

    # A ready index is never changed.
    with pytest.raises(IndexStateError, match="ready, not building"):
        live.store.add_chunks(index.index_id, chunks[:1], vectors[:1], passage_prefix="")
    with pytest.raises(IndexStateError, match="ready, not building"):
        live.store.add_canaries(index.index_id, canaries[:1])
    with pytest.raises(IndexStateError, match="ready, not building"):
        live.store.mark_ready(index.index_id, built_ms=1)


@pytest.mark.integration
def test_ready_needs_a_vector_for_every_chunk(live, corpus):
    chunks, vectors = corpus
    index = live.store.create_index(make_spec())
    with pytest.raises(IndexStateError, match="0 chunks and 0 vectors"):
        live.store.mark_ready(index.index_id, built_ms=1)
    live.store.add_chunks(index.index_id, chunks[:2], vectors[:2], passage_prefix="")
    # The owner's doing: the app role may not delete a vector.
    live.admin.execute(
        sql.SQL("delete from {} where index_id = %s and chunk_no = 1").format(
            live.table("retrieval_vec_qwen3_06b")
        ),
        (index.index_id,),
    )
    with pytest.raises(IndexStateError, match="2 chunks and 1 vectors"):
        live.store.mark_ready(index.index_id, built_ms=1)
    assert live.store.get_index(index.index_id).state == "building"


@pytest.mark.integration
def test_hnsw_and_the_exact_scan_agree_on_a_known_set(live, corpus):
    chunks, vectors = corpus
    index = build(live, corpus)
    compat = index.spec.compat_hash
    for target in range(0, 125, 7):
        query = unit_vector(5000 + target, near=vectors[target], noise=0.002)
        exact = live.store.search(index, query, compat_hash=compat, k=10, mode="exact")
        wide = live.store.search(index, query, compat_hash=compat, k=10, ef_search=100)
        narrow = live.store.search(index, query, compat_hash=compat, k=10, ef_search=40)
        expected = (chunks[target].doc_code, chunks[target].chunk_no)
        assert (exact[0].doc_code, exact[0].chunk_no) == expected
        assert exact[0].clause_ids == chunks[target].clause_ids
        assert (exact[0].char_start, exact[0].char_end) == (
            chunks[target].char_start,
            chunks[target].char_end,
        )
        assert [(h.doc_code, h.chunk_no) for h in wide] == [(h.doc_code, h.chunk_no) for h in exact]
        assert (narrow[0].doc_code, narrow[0].chunk_no) == expected
        assert [h.distance for h in exact] == sorted(h.distance for h in exact)
        assert exact[0].distance < 0.01
        assert len(exact) == len(wide) == 10


@pytest.mark.integration
def test_each_mode_takes_its_own_path(live, corpus):
    index = build(live, corpus)
    query = corpus[1][3]
    args = {"compat_hash": index.spec.compat_hash, "k": 5}
    # Several rounds in turn: a cached plan of one mode must not carry over to the other.
    for _ in range(7):
        hnsw = "\n".join(live.store.plan(index, query, mode="hnsw", **args))
        exact = "\n".join(live.store.plan(index, query, mode="exact", **args))
        assert "retrieval_vec_qwen3_06b_hnsw" in hnsw
        assert "retrieval_vec_qwen3_06b_hnsw" not in exact
        assert "Seq Scan" in exact
        # The query vector is printed as '[query]', never as numbers. The operator is
        # schema-qualified for the app role, whose search path has no extensions schema.
        assert re.search(r"<=>\)? '\[query\]'", hnsw)
        assert re.search(r"<=>\)? '\[query\]'", exact)
        assert not re.search(r"'\[-?\d", hnsw + exact)
        live.store.search(index, query, mode="hnsw", **args)
        live.store.search(index, query, mode="exact", **args)


@pytest.mark.integration
def test_a_query_from_another_embedder_configuration_is_refused(live, corpus):
    index = build(live, corpus)
    with pytest.raises(IndexMismatchError):
        live.store.search(index, corpus[1][0], compat_hash="c" * 64, k=3)
    # A row object altered in memory does not get past the stored row.
    forged = replace(index, spec=replace(index.spec, compat_hash="c" * 64))
    with pytest.raises(IndexMismatchError, match="stored row"):
        live.store.search(forged, corpus[1][0], compat_hash="c" * 64, k=3)


@pytest.mark.integration
def test_retire_and_delete(live, corpus):
    index = build(live, corpus)
    other = build(live, corpus, chunker="fixed", chunker_params={"size": 64, "overlap": 16})
    with pytest.raises(IndexStateError, match="ready, not building or retired"):
        live.store.delete(index.index_id)
    retired = live.store.retire(index.index_id)
    assert retired.state == "retired"
    # The caller's row still says ready; the stored row decides.
    with pytest.raises(IndexStateError, match="retired, not ready"):
        live.store.search(index, corpus[1][0], compat_hash=index.spec.compat_hash, k=3)
    assert [row.index_id for row in live.store.list_indexes(state="ready")] == [other.index_id]
    assert {row.index_id for row in live.store.list_indexes(embedder_id=EMBEDDER)} == {
        index.index_id,
        other.index_id,
    }
    assert live.store.delete(index.index_id) == 125
    for name in ("retrieval_chunk", "retrieval_vec_qwen3_06b", "retrieval_canary"):
        assert live.count(name, index.index_id) == 0
    with pytest.raises(IndexNotFoundError):
        live.store.get_index(index.index_id)
    assert live.count("retrieval_chunk", other.index_id) == 125


@pytest.mark.integration
def test_a_crashed_build_can_be_deleted(live, corpus):
    chunks, vectors = corpus
    index = live.store.create_index(make_spec())
    live.store.add_chunks(index.index_id, chunks[:5], vectors[:5], passage_prefix="")
    assert live.store.delete(index.index_id) == 5
    with pytest.raises(IndexNotFoundError):
        live.store.retire(index.index_id)


@pytest.mark.integration
def test_rls_gives_the_api_roles_no_row_even_if_a_grant_comes_back(live):
    """With a grant the owner makes in a transaction that is rolled back: anon and
    authenticated see no row (RLS, no policy for them); service_role bypasses RLS by its role
    attribute, so for it the revoke is the guard, which the stack test checks. The app role
    sees the row through its own policy."""
    index = live.store.create_index(make_spec())
    table = live.table("retrieval_index")
    seen = {}
    with live.admin.transaction(force_rollback=True):
        live.admin.execute(
            sql.SQL("grant usage on schema {} to anon, authenticated, service_role").format(
                sql.Identifier(live.schema)
            )
        )
        live.admin.execute(
            sql.SQL("grant select on {} to anon, authenticated, service_role").format(table)
        )
        count = sql.SQL("select count(*) from {} where index_id = %s").format(table)
        for role in ("anon", "authenticated", "service_role"):
            live.admin.execute(sql.SQL("set local role {}").format(sql.Identifier(role)))
            seen[role] = live.admin.execute(count, (index.index_id,)).fetchone()[0]
            live.admin.execute("reset role")
        seen["owner"] = live.admin.execute(count, (index.index_id,)).fetchone()[0]
    seen[APP_ROLE] = live.count("retrieval_index", index.index_id)
    assert seen == {"anon": 0, "authenticated": 0, "service_role": 1, "owner": 1, APP_ROLE: 1}


@pytest.mark.integration
def test_a_locked_index_row_fails_the_call_instead_of_waiting(live, corpus):
    chunks, vectors = corpus
    index = live.store.create_index(make_spec())
    other = connect(Settings())
    try:
        with other.transaction():
            other.execute(
                sql.SQL("select 1 from {} where index_id = %s for update").format(
                    live.table("retrieval_index")
                ),
                (index.index_id,),
            )
            # The session's 5 s, shortened for the test.
            live.conn.execute("set lock_timeout = '200ms'")
            with pytest.raises(psycopg.errors.LockNotAvailable):
                live.store.add_chunks(index.index_id, chunks[:1], vectors[:1], passage_prefix="")
    finally:
        live.conn.execute("set lock_timeout = '5s'")
        other.close()
    assert live.count("retrieval_chunk", index.index_id) == 0
