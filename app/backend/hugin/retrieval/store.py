"""The retrieval store: index builds, chunks and vectors in Postgres (package 1.6, step 5).

Layout (design note ``tech/retrieval-v1.md`` section 5, ``supabase/migrations/*_retrieval.sql``):
one row per index build in ``retrieval_index``, its chunks in ``retrieval_chunk``, their
vectors in the embedder's own table (``VECTOR_TABLES``), and the build's canary vectors in
``retrieval_canary``. A build is ``building`` until ``mark_ready`` finds a vector for every
chunk; a ready index is never changed, only retired; only a building or a retired index is
deleted. A search runs on a ready index, by HNSW with iterative scan or by an exact scan, and
refuses a query vector from an embedder with another compatibility hash before any SQL runs.

Plain ``psycopg``, no ORM (persistence.md). Every statement is a constant of this module; what
is composed into one is the constant column list and two identifiers, the schema and the
vector table's name from ``VECTOR_TABLES``, both checked against a pattern. Values travel as
parameters only. A query vector is a parameter of one ``select`` and is never written. Errors
name ids, states and counts, never a text or a vector.

``connect`` opens the connection from ``HUGIN_DATABASE_URL`` only after the egress allow-list
admits its address: libpq connects from C, so the in-process guard (``hugin.core.egress``)
never sees that connection. The app connects as its own role ``hugin_app`` (migration
``*_app_role.sql``), with privileges on the four tables only; ``connect`` refuses an
administrative role and a session that would log a bound value. ``connect_admin`` opens the
stack's owner role for the integration tests and the password tool only.
"""

import hashlib
import ipaddress
import logging
import math
import os
import re
import socket
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Any, Final, Literal, LiteralString, Protocol
from uuid import UUID

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.errors import UniqueViolation
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb
from pydantic import SecretStr

from hugin.core.config import (
    ADMIN_DATABASE_URL_NAME,
    DATABASE_URL_NAME,
    DatabaseTarget,
    DatabaseUrlError,
    Settings,
)
from hugin.core.egress import AllowList, EgressBlocked
from hugin.retrieval.chunks import Chunk

logger = logging.getLogger(__name__)

type Vector = tuple[float, ...]
type Connection = psycopg.Connection[TupleRow]
type Chunker = Literal["clause", "fixed"]
type Placement = Literal["cpu", "gpu"]
type IndexState = Literal["building", "ready", "retired"]
type SearchMode = Literal["hnsw", "exact"]

_CHUNKERS: Final = ("clause", "fixed")
_PLACEMENTS: Final = ("cpu", "gpu")
_MODES: Final = ("hnsw", "exact")
# pgvector's bounds for hnsw.ef_search.
_EF_SEARCH_MAX: Final = 1000


class RetrievalStoreError(Exception):
    """The store refused an operation. Names ids, states and counts, never a text or vector."""


class DatabaseConfigError(RetrievalStoreError):
    """``HUGIN_DATABASE_URL`` is missing or not usable. Never carries the password."""


class IndexNotFoundError(RetrievalStoreError):
    """No index with this id is stored."""


class IndexStateError(RetrievalStoreError):
    """The index is not in the state the operation needs."""


class IndexMismatchError(RetrievalStoreError):
    """A query vector from an embedder whose compatibility hash is not the index's."""


# psycopg's base error, for callers that may not import psycopg (only this module does): a
# connection that fails, a statement the server refuses. Report its class and ``sqlstate``;
# its message may hold the server's text.
DatabaseError: Final = psycopg.Error


# --- Vector tables -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VectorTable:
    name: str
    dims: int


# Embedder id (the registry entry's ``id``, retrieval-v1 section 4.1) to its table in the
# migration. Fixed here, never taken from input: a new embedder is a migration and a line here.
VECTOR_TABLES: Final[Mapping[str, VectorTable]] = MappingProxyType(
    {"qwen3-embedding-0.6b": VectorTable("retrieval_vec_qwen3_06b", 1024)}
)

_TABLE_NAME = re.compile(r"^retrieval_vec_[a-z0-9_]+$")
_SCHEMA_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _check_vector_tables() -> None:
    for embedder_id, table in VECTOR_TABLES.items():
        if not _TABLE_NAME.match(table.name) or table.dims < 1:
            raise RuntimeError(f"VECTOR_TABLES[{embedder_id!r}] is not a valid table: {table}")


_check_vector_tables()


def _vector_table(embedder_id: str) -> VectorTable:
    try:
        return VECTOR_TABLES[embedder_id]
    except KeyError:
        raise RetrievalStoreError(
            f"embedder {embedder_id!r} has no vector table: that takes a migration and a line"
            " in VECTOR_TABLES"
        ) from None


# --- Values ------------------------------------------------------------------------------------


def text_sha256(text: str) -> str:
    """SHA-256 of ``text`` in UTF-8, as lower-case hex."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def embedded_text_sha256(prefix: str, text: str) -> str:
    """The ``embed_sha256`` of a chunk: the hash of ``prefix + text``, the exact string the
    embedding adapter sends for a passage (retrieval-v1 section 4.2: the adapter adds the
    prefix). Step 4's adapter must build the string the same way, or the hash names another."""
    return text_sha256(prefix + text)


def vector_literal(vector: Sequence[float], dims: int) -> str:
    """``vector`` as pgvector's text form, after its length and values are checked.

    The checks run on the values as pgvector stores them, in single precision, so that no
    value the server would refuse reaches it: its error and its log line would carry the
    value, and a query vector is derived from case text. Messages name no value.
    """
    if len(vector) != dims:
        raise RetrievalStoreError(f"a vector has {len(vector)} dimensions, not {dims}")
    values = [float(value) for value in vector]
    single = struct.unpack(f"{dims}f", struct.pack(f"{dims}f", *values))
    if not all(math.isfinite(value) for value in single):
        raise RetrievalStoreError("a vector holds a value that is not finite in single precision")
    if not any(single):
        # The cosine distance to a zero vector is undefined.
        raise RetrievalStoreError("a vector is all zeros in single precision")
    return "[" + ",".join(repr(value) for value in values) + "]"


def parse_vector(text: str) -> Vector:
    """pgvector's text form back to floats (stored as single precision)."""
    return tuple(
        float(value) for value in text.strip().removeprefix("[").removesuffix("]").split(",")
    )


# --- Rows --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IndexSpec:
    """What a build declares when it starts (the columns of ``retrieval_index``)."""

    embedder_id: str
    compat_hash: str
    identity: Mapping[str, Any]
    query_prefix: str
    chunker: Chunker
    chunker_params: Mapping[str, Any]
    corpus_sha256: str
    placement: Placement
    engine: Mapping[str, Any]
    dims: int


@dataclass(frozen=True, slots=True)
class IndexRow:
    index_id: UUID
    spec: IndexSpec
    state: IndexState
    n_chunks: int | None
    built_ms: int | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class CanaryVector:
    """One canary text's vector from the building placement, keyed by its number and the
    hash of the exact string embedded (``embedded_text_sha256``)."""

    text_no: int
    text_sha256: str
    vector: Vector


@dataclass(frozen=True, slots=True)
class Hit:
    """One ranked chunk. ``distance`` is the cosine distance, 0 for the same direction."""

    doc_code: str
    chunk_no: int
    clause_ids: tuple[str, ...]
    char_start: int
    char_end: int
    distance: float


@dataclass(frozen=True, slots=True)
class StoredChunk:
    """One chunk of an index as stored (``read_chunks``): its key, clauses and span, the
    verbatim slice of the file, and the SHA-256 of the string that was embedded (passage
    prefix included, ``embedded_text_sha256``). Procedure text, never case text."""

    doc_code: str
    chunk_no: int
    clause_ids: tuple[str, ...]
    char_start: int
    char_end: int
    text: str = field(repr=False)
    embed_sha256: str


@dataclass(frozen=True, slots=True)
class IndexSizes:
    """The bytes of one index's rows in each table (``pg_column_size`` of each row, summed)."""

    chunks: int
    vectors: int
    canaries: int


# --- The connection ----------------------------------------------------------------------------


def libpq_params(target: DatabaseTarget) -> dict[str, str]:
    """libpq's parameters: the URL's parts and the fixed settings below."""
    params = {
        "host": str(target.host),
        "hostaddr": str(target.host),
        "port": str(target.port),
        "dbname": target.dbname,
        "user": target.user,
        **_FIXED_PARAMS,
    }
    if target.password is not None:
        params["password"] = target.password.get_secret_value()
    return params


# The stack is on loopback behind its cut (persistence.md) and its server has TLS off, so no
# TLS: libpq would read client certificate files and honour a key log file. GSSAPI would look
# for Kerberos credentials and could ask a KDC on the network. And the one authentication libpq
# accepts is SCRAM-SHA-256 (libpq 16 or later; psycopg-binary bundles 18): a server, or
# anything listening on the port, that asks for GSSAPI, a clear-text password or none at all
# is refused (security review L7, 2026-11-17). Checked read-only on the stack then: the host's
# port reaches Postgres through docker-proxy from the bridge gateway, which pg_hba.conf
# answers with scram-sha-256, and password_encryption is scram-sha-256.
_FIXED_PARAMS: Final = MappingProxyType(
    {
        "sslmode": "disable",
        "gssencmode": "disable",
        "require_auth": "scram-sha-256",
        "connect_timeout": "5",
        "application_name": "hugin",
        "client_encoding": "UTF8",
    }
)

# libpq takes any setting not in the connection string from a PG* variable, among them a
# service file (which can make it query an LDAP server) and server options. The URL is the one
# source, so a PG* variable in the environment stops the connection instead.
_LIBPQ_VARIABLE = re.compile(r"^PG[A-Z_]+$")

# The settings under which Postgres writes a bound value into its log: with a statement it
# logs, with a failing statement, and auto_explain's parameter line. auto_explain also prints
# a plan with the values inlined (a search is an unnamed statement, planned with its values),
# so it is off as a whole. A search sends a vector derived from case text as a parameter.
# The app's role holds these values by `alter role` (migration *_app_role.sql): hugin_app may
# not SET the first and the third, which only a superuser may set (Supabase's postgres role
# through supautils). `connect` reads them back and refuses a session that holds others.
REQUIRED_LOGGING: Final[Mapping[str, str]] = MappingProxyType(
    {
        "log_parameter_max_length": "0",
        "log_parameter_max_length_on_error": "0",
        "auto_explain.log_parameter_max_length": "0",
        "auto_explain.log_min_duration": "-1",
    }
)

# What the app's session sets itself (any role may): the error-parameter length once more,
# and no statement runs or waits for a lock for ever: a build's batch takes well under a
# second, a search milliseconds; a row lock left by a stuck session fails the call instead.
_SESSION_SETTINGS: Final = (
    "set log_parameter_max_length_on_error = 0;"
    " set statement_timeout = '30s';"
    " set lock_timeout = '5s'"
)

# The admin session (tests, the password tool) sets all four itself: SET, not set_config(),
# because Supabase lets its postgres role set them through SET only (supautils). The owner's
# role settings hold the same values since migration *_owner_logging.sql; the session does
# not rely on them.
_ADMIN_SESSION_SETTINGS: Final = (
    "set log_parameter_max_length = 0;"
    " set log_parameter_max_length_on_error = 0;"
    " set auto_explain.log_parameter_max_length = 0;"
    " set auto_explain.log_min_duration = -1;"
    " set statement_timeout = '30s';"
    " set lock_timeout = '5s'"
)

# The session's role and logging, as the server holds them after the role's settings and the
# session's own SETs. A role that may create roles or databases, replicate or bypass RLS is
# an administrative one, the stack's owner postgres among them: never the app's.
_CHECK_SESSION: Final = (
    "select r.rolsuper or r.rolcreaterole or r.rolcreatedb or r.rolreplication"
    " or r.rolbypassrls,"
    " array(select current_setting(name, true) from unnest(%s::text[]) with ordinality"
    " as s(name, n) order by n)"
    " from pg_catalog.pg_roles r where r.rolname = current_user"
)


def check_address(target: DatabaseTarget, allow: AllowList) -> None:
    """Raise ``EgressBlocked`` unless the database's address is on the allow-list."""
    family = socket.AF_INET6 if isinstance(target.host, ipaddress.IPv6Address) else socket.AF_INET
    if not allow.permits(family, (str(target.host), target.port)):
        logger.warning(
            "egress refused: the database at %s is not on the allow-list", target.address
        )
        raise EgressBlocked("database.address", target.address)


def libpq_variables(environ: Mapping[str, str]) -> list[str]:
    """The names in ``environ`` that libpq would read connection settings from."""
    return sorted(name for name in environ if _LIBPQ_VARIABLE.match(name))


def _open(url: SecretStr | None, name: str, settings: Settings, session: str) -> Connection:
    """An autocommit connection to the database ``url`` names, opened only after the
    allow-list admits its address, with ``session`` run on it. ``name`` is the variable the
    URL came from, for messages, which carry no part of the URL."""
    if url is None:
        raise DatabaseConfigError(f"{name} is not set")
    try:
        target = DatabaseTarget.from_url(url, name)
    except DatabaseUrlError as exc:
        raise DatabaseConfigError(str(exc)) from None
    check_address(target, AllowList.parse(settings.egress_allow))
    if names := libpq_variables(os.environ):
        raise DatabaseConfigError(
            f"unset {', '.join(names)}: libpq would take connection settings from them;"
            f" {name} is the one source"
        )
    conn = psycopg.connect(make_conninfo(**libpq_params(target)), autocommit=True)
    try:
        conn.execute(session)
    except BaseException:
        conn.close()
        raise
    return conn


def _check_session(conn: Connection) -> None:
    """Refuse an administrative role, or a session that would log a bound value."""
    row = conn.execute(_CHECK_SESSION, (list(REQUIRED_LOGGING),)).fetchone()
    if row is None:
        raise DatabaseConfigError("the session's role is not in pg_roles")
    admin, values = row
    if admin:
        raise DatabaseConfigError(
            f"{DATABASE_URL_NAME} names an administrative role (it may create roles or"
            " databases, replicate or bypass row-level security): the app connects as"
            " hugin_app (persistence.md)"
        )
    held = dict(zip(REQUIRED_LOGGING, values, strict=True))
    if wrong := [name for name, value in REQUIRED_LOGGING.items() if held[name] != value]:
        raise DatabaseConfigError(
            f"the database session would log bound values ({', '.join(wrong)} not as"
            " required): apply the migration *_app_role.sql and connect as hugin_app"
        )


def connect(settings: Settings) -> Connection:
    """The app's autocommit connection, from ``HUGIN_DATABASE_URL``: opened only after the
    allow-list admits its address, refused for an administrative role and for a session
    whose role does not hold the logging settings of ``REQUIRED_LOGGING``."""
    conn = _open(settings.database_url, DATABASE_URL_NAME, settings, _SESSION_SETTINGS)
    try:
        _check_session(conn)
    except BaseException:
        conn.close()
        raise
    return conn


def connect_admin(url: SecretStr, settings: Settings) -> Connection:
    """An autocommit connection as the stack's owner role, for the integration tests and the
    password tool (``hugin.retrieval.app_role``), never for the app. The same allow-list and
    libpq checks as ``connect``; the session sets the logging settings itself."""
    return _open(url, ADMIN_DATABASE_URL_NAME, settings, _ADMIN_SESSION_SETTINGS)


_ROLE_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


def set_role_password(conn: Connection, role: str, password: SecretStr) -> None:
    """Give ``role`` a new password on an admin connection, without the password reaching the
    server: libpq computes the SCRAM-SHA-256 verifier here (as psql's ``\\password`` does),
    and the statement carries only that. The transaction also keeps the statement out of the
    server's log and ``pg_stat_statements``, which would otherwise record the verifier
    (``log_statement = ddl`` on the stack)."""
    if not _ROLE_NAME.match(role):
        raise ValueError(f"role {role!r} is not a plain lower-case name")
    verifier = conn.pgconn.encrypt_password(
        password.get_secret_value().encode("utf-8"), role.encode("ascii"), b"scram-sha-256"
    )
    statement = sql.SQL("alter role {} with password {}").format(
        sql.Identifier(role), sql.Literal(verifier.decode("ascii"))
    )
    with conn.transaction():
        conn.execute(_QUIET_DDL)
        conn.execute(statement)


# Local to the password's transaction; the stack's postgres role may SET each (supautils).
_QUIET_DDL: Final = (
    "set local log_statement = 'none';"
    " set local log_min_error_statement = 'panic';"
    " set local pg_stat_statements.track_utility = off"
)


# --- Statements --------------------------------------------------------------------------------

_INDEX_COLUMNS: Final = (
    "index_id, embedder_id, compat_hash, identity, query_prefix, chunker, chunker_params,"
    " corpus_sha256, placement, engine, dims, state, n_chunks, built_ms, created_at"
)
_INSERT_INDEX: Final = (
    "insert into {index} (embedder_id, compat_hash, identity, query_prefix, chunker,"
    " chunker_params, corpus_sha256, placement, engine, dims)"
    " values (%(embedder_id)s, %(compat_hash)s, %(identity)s, %(query_prefix)s, %(chunker)s,"
    " %(chunker_params)s, %(corpus_sha256)s, %(placement)s, %(engine)s, %(dims)s)"
    " returning {columns}"
)
_SELECT_INDEX: Final = "select {columns} from {index} where index_id = %s"
_LIST_INDEXES: Final = (
    "select {columns} from {index}"
    " where (%(embedder_id)s::text is null or embedder_id = %(embedder_id)s)"
    " and (%(state)s::text is null or state = %(state)s)"
    " order by created_at, index_id"
)
_LOCK_INDEX: Final = "select embedder_id, dims, state from {index} where index_id = %s for update"
_INSERT_CHUNK: Final = (
    "insert into {chunk} (index_id, doc_code, chunk_no, clause_ids, char_start, char_end,"
    " n_tokens, text, embed_sha256)"
    " values (%(index_id)s, %(doc_code)s, %(chunk_no)s, %(clause_ids)s, %(char_start)s,"
    " %(char_end)s, %(n_tokens)s, %(text)s, %(embed_sha256)s)"
)
_INSERT_VECTOR: Final = (
    "insert into {vec} (index_id, doc_code, chunk_no, embedding)"
    " values (%(index_id)s, %(doc_code)s, %(chunk_no)s, %(embedding)s::extensions.vector)"
)
_INSERT_CANARY: Final = (
    "insert into {canary} (index_id, text_no, text_sha256, embedding)"
    " values (%(index_id)s, %(text_no)s, %(text_sha256)s, %(embedding)s::extensions.vector)"
)
_SELECT_CANARIES: Final = (
    "select text_no, text_sha256, embedding::text from {canary}"
    " where index_id = %s order by text_no"
)
_COUNT_CHUNKS: Final = "select count(*) from {chunk} where index_id = %s"
_COUNT_VECTORS: Final = "select count(*) from {vec} where index_id = %s"
_SET_READY: Final = (
    "update {index} set state = 'ready', n_chunks = %(n_chunks)s, built_ms = %(built_ms)s"
    " where index_id = %(index_id)s returning {columns}"
)
_SET_RETIRED: Final = "update {index} set state = 'retired' where index_id = %s returning {columns}"
_DELETE_INDEX: Final = "delete from {index} where index_id = %s"
_CURRENT: Final = "select compat_hash, state from {index} where index_id = %s"
# The chunks of one index for the lexical side of a search (package 1.9): procedure text only.
_SELECT_CHUNKS: Final = (
    "select doc_code, chunk_no, clause_ids, char_start, char_end, text, embed_sha256"
    " from {chunk} where index_id = %s order by doc_code, chunk_no"
)
# The bytes of one index's rows (each row's datum size, toasted values as stored).
_ROW_BYTES: Final = (
    "select (select coalesce(sum(pg_column_size(c.*)), 0) from {chunk} c"
    " where c.index_id = %(index_id)s),"
    " (select coalesce(sum(pg_column_size(v.*)), 0) from {vec} v"
    " where v.index_id = %(index_id)s),"
    " (select coalesce(sum(pg_column_size(k.*)), 0) from {canary} k"
    " where k.index_id = %(index_id)s)"
)
# The size on disk of each named relation of the schema, all indexes together (NULL if none).
_RELATION_BYTES: Final = (
    "select name, pg_total_relation_size(to_regclass(format('%%I.%%I', %(schema)s::text, name)))"
    " from unnest(%(names)s::text[]) as name"
)

# The HNSW path: iterative scan, so that the filter on index_id cannot starve the result; no
# sequential scan and no sort, so the nearest rows come in the index's own order even where
# the planner would rather sort a few hundred distances (it takes the primary key otherwise,
# seen 2026-10-27). The exact path: no index at all, so every distance is computed and sorted
# (retrieval-v1 section 5.3). ``plan`` shows which path a mode took.
_MODE_SETTINGS: Final[Mapping[str, LiteralString]] = MappingProxyType(
    {
        "hnsw": (
            "select set_config('hnsw.iterative_scan', 'relaxed_order', true),"
            " set_config('hnsw.ef_search', %(ef_search)s, true),"
            " set_config('enable_seqscan', 'off', true),"
            " set_config('enable_sort', 'off', true)"
        ),
        "exact": (
            "select set_config('enable_indexscan', 'off', true),"
            " set_config('enable_bitmapscan', 'off', true)"
        ),
    }
)
# A vector literal as EXPLAIN prints it, quoted, before its cast.
_VECTOR_IN_PLAN = re.compile(r"'\[[^']*\]'")
# Ties go by document and chunk number, in the cut at k as in the result, so both paths agree
# wherever the HNSW scan finds the tied rows. The tie keys sit in the inner order too: without
# them the exact scan's cut among equal distances was arbitrary. They do not cost the HNSW path
# its index: Postgres 17 puts an Incremental Sort (presorted key: the distance) over the HNSW
# Index Scan (EXPLAIN, 2026-11-13). On that path ties are only as certain as the scan: a tied
# row the graph search does not reach, or that relaxed_order returns after the first sorted
# batch of the Incremental Sort, is not in the result.
# relaxed_order may return the nearest rows slightly out of order, so the materialised list is
# sorted again (pgvector's advice). ``+ 0`` keeps that sort: Postgres 17 passes the CTE's order
# up and would otherwise trust it and skip the sort (pgvector's README, "Iterative Index Scans").
_SEARCH: Final = (
    "with ranked as materialized ("
    " select v.doc_code, v.chunk_no,"
    " v.embedding operator(extensions.<=>) %(query)s::extensions.vector as distance"
    " from {vec} v where v.index_id = %(index_id)s"
    " order by v.embedding operator(extensions.<=>) %(query)s::extensions.vector,"
    " v.doc_code, v.chunk_no"
    " limit %(k)s)"
    " select r.doc_code, r.chunk_no, c.clause_ids, c.char_start, c.char_end, r.distance"
    " from ranked r join {chunk} c"
    " on c.index_id = %(index_id)s and c.doc_code = r.doc_code and c.chunk_no = r.chunk_no"
    " order by r.distance + 0, r.doc_code, r.chunk_no"
)


def _index_row(row: TupleRow) -> IndexRow:
    (index_id, embedder_id, compat_hash, identity, query_prefix, chunker, chunker_params) = row[:7]
    (corpus_sha256, placement, engine, dims, state, n_chunks, built_ms, created_at) = row[7:]
    spec = IndexSpec(
        embedder_id=embedder_id,
        compat_hash=compat_hash,
        identity=identity,
        query_prefix=query_prefix,
        chunker=chunker,
        chunker_params=chunker_params,
        corpus_sha256=corpus_sha256,
        placement=placement,
        engine=engine,
        dims=dims,
    )
    return IndexRow(index_id, spec, state, n_chunks, built_ms, created_at)


def _one(row: TupleRow | None) -> TupleRow:
    """The row a ``returning`` statement on a locked or new row gives."""
    if row is None:
        raise RetrievalStoreError("the statement returned no row")
    return row


def _check_spec(spec: IndexSpec) -> None:
    table = _vector_table(spec.embedder_id)
    if spec.dims != table.dims:
        raise RetrievalStoreError(
            f"embedder {spec.embedder_id!r}: {spec.dims} dimensions, its table has {table.dims}"
        )
    for name, value in (("compat_hash", spec.compat_hash), ("corpus_sha256", spec.corpus_sha256)):
        if not _SHA256.match(value):
            raise RetrievalStoreError(f"{name} must be 64 lower-case hex digits")
    if spec.chunker not in _CHUNKERS:
        raise RetrievalStoreError(f"chunker {spec.chunker!r} is not one of {_CHUNKERS}")
    if spec.placement not in _PLACEMENTS:
        raise RetrievalStoreError(f"placement {spec.placement!r} is not one of {_PLACEMENTS}")


def _check_search(
    index: IndexRow,
    query: Sequence[float],
    compat_hash: str,
    k: int,
    mode: SearchMode,
    ef_search: int,
) -> str:
    """The checks a search makes before any SQL; the query as a vector literal."""
    if compat_hash != index.spec.compat_hash:
        raise IndexMismatchError(
            f"index {index.index_id} was built by another embedder configuration than the query's"
        )
    if index.state != "ready":
        raise IndexStateError(f"index {index.index_id} is {index.state}, not ready")
    if mode not in _MODES:
        raise RetrievalStoreError(f"mode {mode!r} is not one of {_MODES}")
    if k < 1:
        raise RetrievalStoreError("k must be >= 1")
    if not 1 <= ef_search <= _EF_SEARCH_MAX:
        raise RetrievalStoreError(f"ef_search must be 1 to {_EF_SEARCH_MAX}")
    _vector_table(index.spec.embedder_id)
    return vector_literal(query, index.spec.dims)


def _check_chunk(chunk: Chunk) -> None:
    where = f"chunk {chunk.doc_code}/{chunk.chunk_no}"
    if chunk.chunk_no < 0 or chunk.n_tokens < 1 or not chunk.clause_ids:
        raise RetrievalStoreError(f"{where}: needs chunk_no >= 0, n_tokens >= 1, clause ids")
    if not 0 <= chunk.char_start < chunk.char_end:
        raise RetrievalStoreError(f"{where}: needs 0 <= char_start < char_end")
    if len(chunk.text) != chunk.char_end - chunk.char_start:
        raise RetrievalStoreError(f"{where}: its text is not the span [char_start, char_end)")


# --- The store ---------------------------------------------------------------------------------


class IndexStore(Protocol):
    """What the index build, the search and the agreement check use of the store
    (``hugin.retrieval.index``, ``search``, ``canary_check``): ``RetrievalStore`` on Postgres,
    or a test double with the same refusals."""

    def create_index(self, spec: IndexSpec) -> IndexRow: ...

    def add_chunks(
        self,
        index_id: UUID,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        *,
        passage_prefix: str,
    ) -> None: ...

    def add_canaries(self, index_id: UUID, canaries: Sequence[CanaryVector]) -> None: ...

    def mark_ready(self, index_id: UUID, *, built_ms: int) -> IndexRow: ...

    def retire(self, index_id: UUID) -> IndexRow: ...

    def delete(self, index_id: UUID) -> int: ...

    def get_index(self, index_id: UUID) -> IndexRow: ...

    def list_indexes(
        self, *, embedder_id: str | None = None, state: IndexState | None = None
    ) -> list[IndexRow]: ...

    def canaries(self, index_id: UUID) -> list[CanaryVector]: ...

    def search(
        self,
        index: IndexRow,
        query: Sequence[float],
        *,
        compat_hash: str,
        k: int,
        mode: SearchMode = "hnsw",
        ef_search: int = 40,
    ) -> list[Hit]: ...


class ChunkSource(Protocol):
    """The chunks of a ready index, for the lexical side of a search (package 1.9):
    ``RetrievalStore``, or a test double."""

    def read_chunks(self, index: IndexRow) -> list[StoredChunk]: ...


class RetrievalStore:
    """The only reader and writer of the retrieval tables. Each method is one transaction.

    ``schema`` is ``public`` for the app; the integration tests apply the migration to a
    scratch schema of their own.
    """

    def __init__(self, conn: Connection, *, schema: str = "public") -> None:
        if not conn.autocommit:
            raise ValueError("the store needs an autocommit connection, as connect() opens")
        if not _SCHEMA_NAME.match(schema):
            raise ValueError(f"schema {schema!r} is not a plain lower-case name")
        self._conn = conn
        self._schema = schema

    def _sql(self, template: LiteralString, vec: str | None = None) -> sql.Composed:
        tables: dict[str, sql.Composable] = {
            name: sql.Identifier(self._schema, f"retrieval_{name}")
            for name in ("index", "chunk", "canary")
        }
        tables["columns"] = sql.SQL(_INDEX_COLUMNS)
        if vec is not None:
            tables["vec"] = sql.Identifier(self._schema, vec)
        return sql.SQL(template).format(**tables)

    # --- Builds ------------------------------------------------------------------------------

    def create_index(self, spec: IndexSpec) -> IndexRow:
        """A new index in state ``building``."""
        _check_spec(spec)
        params = {
            "embedder_id": spec.embedder_id,
            "compat_hash": spec.compat_hash,
            "identity": Jsonb(dict(spec.identity)),
            "query_prefix": spec.query_prefix,
            "chunker": spec.chunker,
            "chunker_params": Jsonb(dict(spec.chunker_params)),
            "corpus_sha256": spec.corpus_sha256,
            "placement": spec.placement,
            "engine": Jsonb(dict(spec.engine)),
            "dims": spec.dims,
        }
        with self._conn.transaction():
            row = self._conn.execute(self._sql(_INSERT_INDEX), params).fetchone()
        return _index_row(_one(row))

    def add_chunks(
        self,
        index_id: UUID,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        *,
        passage_prefix: str,
    ) -> None:
        """Store a batch of chunks with their vectors, all or nothing, in a building index.
        ``passage_prefix`` is the embedder's, for ``embed_sha256``."""
        if not chunks:
            raise RetrievalStoreError("no chunks to add")
        if len(chunks) != len(vectors):
            raise RetrievalStoreError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        keys = {(chunk.doc_code, chunk.chunk_no) for chunk in chunks}
        if len(keys) != len(chunks):
            raise RetrievalStoreError("a chunk appears twice in the batch")
        for chunk in chunks:
            _check_chunk(chunk)
        with self._conn.transaction():
            embedder_id, dims = self._lock(index_id, "building")
            table = _vector_table(embedder_id)
            literals = [vector_literal(vector, dims) for vector in vectors]
            chunk_rows = [
                {
                    "index_id": index_id,
                    "doc_code": chunk.doc_code,
                    "chunk_no": chunk.chunk_no,
                    "clause_ids": list(chunk.clause_ids),
                    "char_start": chunk.char_start,
                    "char_end": chunk.char_end,
                    "n_tokens": chunk.n_tokens,
                    "text": chunk.text,
                    "embed_sha256": embedded_text_sha256(passage_prefix, chunk.embed_text),
                }
                for chunk in chunks
            ]
            vector_rows = [
                {
                    "index_id": index_id,
                    "doc_code": chunk.doc_code,
                    "chunk_no": chunk.chunk_no,
                    "embedding": literal,
                }
                for chunk, literal in zip(chunks, literals, strict=True)
            ]
            try:
                with self._conn.cursor() as cur:
                    cur.executemany(self._sql(_INSERT_CHUNK), chunk_rows)
                    cur.executemany(self._sql(_INSERT_VECTOR, table.name), vector_rows)
            except UniqueViolation as exc:
                raise RetrievalStoreError(
                    f"index {index_id}: a chunk of this batch is stored already"
                ) from exc

    def add_canaries(self, index_id: UUID, canaries: Sequence[CanaryVector]) -> None:
        """Store the canary vectors of a building index, all or nothing."""
        if not canaries:
            raise RetrievalStoreError("no canaries to add")
        if len({canary.text_no for canary in canaries}) != len(canaries):
            raise RetrievalStoreError("a canary number appears twice")
        for canary in canaries:
            if canary.text_no < 0 or not _SHA256.match(canary.text_sha256):
                raise RetrievalStoreError(
                    f"canary {canary.text_no}: needs a number >= 0 and a hash"
                )
        with self._conn.transaction():
            _, dims = self._lock(index_id, "building")
            rows = [
                {
                    "index_id": index_id,
                    "text_no": canary.text_no,
                    "text_sha256": canary.text_sha256,
                    "embedding": vector_literal(canary.vector, dims),
                }
                for canary in canaries
            ]
            try:
                with self._conn.cursor() as cur:
                    cur.executemany(self._sql(_INSERT_CANARY), rows)
            except UniqueViolation as exc:
                raise RetrievalStoreError(f"index {index_id}: a canary is stored already") from exc

    def mark_ready(self, index_id: UUID, *, built_ms: int) -> IndexRow:
        """``building`` to ``ready``, once every chunk has its vector."""
        if built_ms < 0:
            raise RetrievalStoreError("built_ms must be >= 0")
        with self._conn.transaction():
            embedder_id, _ = self._lock(index_id, "building")
            table = _vector_table(embedder_id)
            n_chunks = self._count(self._sql(_COUNT_CHUNKS), index_id)
            n_vectors = self._count(self._sql(_COUNT_VECTORS, table.name), index_id)
            if n_chunks == 0 or n_vectors != n_chunks:
                raise IndexStateError(
                    f"index {index_id} has {n_chunks} chunks and {n_vectors} vectors"
                )
            params = {"index_id": index_id, "n_chunks": n_chunks, "built_ms": built_ms}
            row = self._conn.execute(self._sql(_SET_READY), params).fetchone()
        return _index_row(_one(row))

    def retire(self, index_id: UUID) -> IndexRow:
        """Any state to ``retired``: the search ignores it from now on."""
        with self._conn.transaction():
            self._lock(index_id, "building", "ready", "retired")
            row = self._conn.execute(self._sql(_SET_RETIRED), (index_id,)).fetchone()
        return _index_row(_one(row))

    def delete(self, index_id: UUID) -> int:
        """Remove a building or retired index with its chunks, vectors and canaries; the
        number of chunks removed. A ready index is retired first."""
        with self._conn.transaction():
            self._lock(index_id, "building", "retired")
            n_chunks = self._count(self._sql(_COUNT_CHUNKS), index_id)
            self._conn.execute(self._sql(_DELETE_INDEX), (index_id,))
        return n_chunks

    # --- Reads -------------------------------------------------------------------------------

    def get_index(self, index_id: UUID) -> IndexRow:
        with self._conn.transaction():
            row = self._conn.execute(self._sql(_SELECT_INDEX), (index_id,)).fetchone()
        if row is None:
            raise IndexNotFoundError(f"no index {index_id}")
        return _index_row(row)

    def list_indexes(
        self, *, embedder_id: str | None = None, state: IndexState | None = None
    ) -> list[IndexRow]:
        """Indexes, oldest first, optionally of one embedder or in one state."""
        params = {"embedder_id": embedder_id, "state": state}
        with self._conn.transaction():
            rows = self._conn.execute(self._sql(_LIST_INDEXES), params).fetchall()
        return [_index_row(row) for row in rows]

    def canaries(self, index_id: UUID) -> list[CanaryVector]:
        with self._conn.transaction():
            rows = self._conn.execute(self._sql(_SELECT_CANARIES), (index_id,)).fetchall()
        return [CanaryVector(no, digest, parse_vector(text)) for no, digest, text in rows]

    def sizes(self, index: IndexRow) -> IndexSizes:
        """The bytes of ``index``'s rows: chunks, vectors, canary vectors."""
        table = _vector_table(index.spec.embedder_id)
        with self._conn.transaction():
            row = self._conn.execute(
                self._sql(_ROW_BYTES, table.name), {"index_id": index.index_id}
            ).fetchone()
        chunks, vectors, canaries = _one(row)
        return IndexSizes(int(chunks), int(vectors), int(canaries))

    def relation_sizes(self, embedder_id: str) -> dict[str, int | None]:
        """The size on disk of the shared tables and of ``embedder_id``'s vector table and its
        HNSW index (``<table>_hnsw``), indexes and TOAST included; None for one not found.
        Shared by every index of the embedder: the HNSW graph holds them all."""
        table = _vector_table(embedder_id)
        names = [
            "retrieval_index",
            "retrieval_chunk",
            "retrieval_canary",
            table.name,
            f"{table.name}_hnsw",
        ]
        with self._conn.transaction():
            rows = self._conn.execute(
                _RELATION_BYTES, {"schema": self._schema, "names": names}
            ).fetchall()
        return {name: None if size is None else int(size) for name, size in rows}

    # --- Search ------------------------------------------------------------------------------

    def read_chunks(self, index: IndexRow) -> list[StoredChunk]:
        """Every chunk of a ready index, by document and chunk number (package 1.9: the
        lexical index is built from them). Refused, inside the transaction, unless the stored
        row is ready with ``index``'s compatibility hash, as a search is."""
        with self._conn.transaction():
            current = self._conn.execute(self._sql(_CURRENT), (index.index_id,)).fetchone()
            if current is None:
                raise IndexNotFoundError(f"no index {index.index_id}")
            stored_hash, state = current
            if stored_hash != index.spec.compat_hash:
                raise IndexMismatchError(f"index {index.index_id}: the stored row has another hash")
            if state != "ready":
                raise IndexStateError(f"index {index.index_id} is {state}, not ready")
            rows = self._conn.execute(self._sql(_SELECT_CHUNKS), (index.index_id,)).fetchall()
        return [
            StoredChunk(doc_code, chunk_no, tuple(clause_ids), char_start, char_end, text, digest)
            for doc_code, chunk_no, clause_ids, char_start, char_end, text, digest in rows
        ]

    def search(
        self,
        index: IndexRow,
        query: Sequence[float],
        *,
        compat_hash: str,
        k: int,
        mode: SearchMode = "hnsw",
        ef_search: int = 40,
    ) -> list[Hit]:
        """The ``k`` nearest chunks of a ready index, nearest first.

        ``compat_hash`` is the query embedder's (``EmbedResult.compat_hash`` in step 4): one
        that is not the index's is refused before any SQL runs, and again against the stored
        row. ``mode`` ``exact`` scans every vector; ``hnsw`` uses the index with
        ``ef_search``.
        """
        literal = _check_search(index, query, compat_hash, k, mode, ef_search)
        with self._conn.transaction():
            statement, params = self._begin_search(index, literal, k, mode, ef_search)
            rows = self._conn.execute(statement, params, prepare=False).fetchall()
        return [
            Hit(doc_code, chunk_no, tuple(clause_ids), char_start, char_end, float(distance))
            for doc_code, chunk_no, clause_ids, char_start, char_end, distance in rows
        ]

    def plan(
        self,
        index: IndexRow,
        query: Sequence[float],
        *,
        compat_hash: str,
        k: int,
        mode: SearchMode = "hnsw",
        ef_search: int = 40,
    ) -> list[str]:
        """The server's plan for ``search`` with the same arguments, one line each, so a
        report can show which path a mode really took. The query vector, which the server
        prints inline, is replaced by ``'[query]'``: it is derived from case text."""
        literal = _check_search(index, query, compat_hash, k, mode, ef_search)
        with self._conn.transaction():
            statement, params = self._begin_search(index, literal, k, mode, ef_search)
            explain = sql.SQL("explain (costs off) {}").format(statement)
            rows = self._conn.execute(explain, params, prepare=False).fetchall()
        return [_VECTOR_IN_PLAN.sub("'[query]'", line) for (line,) in rows]

    def _begin_search(
        self, index: IndexRow, literal: str, k: int, mode: SearchMode, ef_search: int
    ) -> tuple[sql.Composed, dict[str, object]]:
        """Inside the search's transaction: check the stored row again, apply the mode's
        settings (local to the transaction); the statement and its parameters.

        The statement is run unprepared (``prepare=False``): a cached generic plan would keep
        the path of the mode it was first planned under.
        """
        current = self._conn.execute(self._sql(_CURRENT), (index.index_id,)).fetchone()
        if current is None:
            raise IndexNotFoundError(f"no index {index.index_id}")
        stored_hash, state = current
        if stored_hash != index.spec.compat_hash:
            raise IndexMismatchError(f"index {index.index_id}: the stored row has another hash")
        if state != "ready":
            raise IndexStateError(f"index {index.index_id} is {state}, not ready")
        settings = {"ef_search": str(ef_search)} if mode == "hnsw" else None
        self._conn.execute(_MODE_SETTINGS[mode], settings)
        table = _vector_table(index.spec.embedder_id)
        params: dict[str, object] = {"query": literal, "index_id": index.index_id, "k": k}
        return self._sql(_SEARCH, table.name), params

    # --- Helpers -----------------------------------------------------------------------------

    def _lock(self, index_id: UUID, *states: IndexState) -> tuple[str, int]:
        """Lock the index row for this transaction; its embedder id and dims, if its state is
        one of ``states``."""
        row = self._conn.execute(self._sql(_LOCK_INDEX), (index_id,)).fetchone()
        if row is None:
            raise IndexNotFoundError(f"no index {index_id}")
        embedder_id, dims, state = row
        if state not in states:
            raise IndexStateError(f"index {index_id} is {state}, not {' or '.join(states)}")
        return embedder_id, dims

    def _count(self, statement: sql.Composed, index_id: UUID) -> int:
        row = self._conn.execute(statement, (index_id,)).fetchone()
        return 0 if row is None else int(row[0])
