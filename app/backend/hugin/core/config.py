"""Application settings, read from ``HUGIN_*`` environment variables and ``app/backend/.env``.

The one place in code for paths, the chat-model and embedder overrides, the bind address, the
egress allow-list and the database URL. No host name, no chat model id and no embedder id
appears in code: the chat model is ``[roles] chat`` in ``config/models.toml``, the embedder
``[roles] retrieval`` in ``config/embedders.toml``.
"""

import ipaddress
from dataclasses import dataclass
from ipaddress import IPv4Address, IPv6Address
from pathlib import Path
from typing import Annotated, Final, Literal, Self
from urllib.parse import unquote, urlsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from hugin.core.egress import AllowList

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parents[1]
ENV_FILE = BACKEND_DIR / ".env"
DATABASE_URL_NAME: Final = "HUGIN_DATABASE_URL"
# The stack's owner role (postgres), for the integration tests and the tool that sets the app
# role's password (hugin.retrieval.app_role), never for the app: not a setting, so the app
# ignores it in the environment and refuses it in .env (an unknown HUGIN_ key). The scripts
# that need it take it from the Supabase CLI for one run (scripts/lib/db-admin-url.sh).
ADMIN_DATABASE_URL_NAME: Final = "HUGIN_ADMIN_DATABASE_URL"


class DatabaseUrlError(ValueError):
    """``HUGIN_DATABASE_URL`` is not usable. Names the problem, never a part of the URL."""


@dataclass(frozen=True, slots=True)
class DatabaseTarget:
    """``HUGIN_DATABASE_URL`` taken apart: an IP literal, a port, one database, a user."""

    host: IPv4Address | IPv6Address
    port: int
    dbname: str
    user: str
    password: SecretStr | None

    @classmethod
    def from_url(cls, url: SecretStr, name: str = DATABASE_URL_NAME) -> Self:
        """``postgresql://USER[:PASSWORD]@IP:PORT/DATABASE`` and nothing after it, or
        ``DatabaseUrlError``. An IP literal only: a host name needs a DNS lookup, and the
        allow-list holds addresses. No query string: every other connection setting is fixed
        by the retrieval store. Messages carry ``name``, the variable the URL came from, and
        no part of the URL."""
        try:
            parts = urlsplit(url.get_secret_value())
            port = parts.port
            host = parts.hostname or ""
        except ValueError:
            raise DatabaseUrlError(f"{name} is not a usable URL") from None
        if parts.scheme not in ("postgresql", "postgres"):
            raise DatabaseUrlError(f"{name}: the scheme must be postgresql://")
        if parts.query or parts.fragment:
            raise DatabaseUrlError(f"{name}: nothing may follow the database name")
        if not parts.username:
            raise DatabaseUrlError(f"{name}: a user name is required")
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            raise DatabaseUrlError(f"{name}: the host must be an IP literal") from None
        if port is None:
            raise DatabaseUrlError(f"{name}: a port is required")
        dbname = unquote(parts.path.removeprefix("/"))
        if not dbname or "/" in dbname:
            raise DatabaseUrlError(f"{name}: one database name is required")
        password = SecretStr(unquote(parts.password)) if parts.password else None
        return cls(ip, port, dbname, unquote(parts.username), password)

    @property
    def address(self) -> str:
        """The target in allow-list syntax, ``IP:port`` or ``[IPv6]:port``."""
        if isinstance(self.host, IPv6Address):
            return f"[{self.host}]:{self.port}"
        return f"{self.host}:{self.port}"


class Settings(BaseSettings):
    """Validated at startup, frozen afterwards. Relative paths resolve against the repo root."""

    model_config = SettingsConfigDict(
        env_prefix="HUGIN_",
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        # From .env only HUGIN_ keys: a model key or another tool's setting may sit next to
        # them, while a HUGIN_ typo still fails as an unknown field.
        dotenv_filtering="match_prefix",
        frozen=True,
        # A validation error never shows the input: a mistyped key in .env would otherwise
        # print its value, the database URL with its password for one (review R6).
        hide_input_in_errors=True,
    )

    registry_path: Path = Path("config/models.toml")
    # An override of the registry's ``[roles] chat`` for one run, nothing else.
    active_model: str | None = Field(default=None, min_length=1)
    calllog_dir: Path = Path("var/calllog")

    # The embedders (design note tech/retrieval-v1.md section 4.1): their registry, an override of
    # its ``[roles] retrieval`` for one run (nothing else), and which of the embedder's
    # placements embeds what (section 4.5): index builds on the GPU preset, queries at
    # interaction time on the CPU preset. Both are the same model file, so an index built on
    # one is searched with queries from the other.
    embedder_registry_path: Path = Path("config/embedders.toml")
    active_embedder: str | None = Field(default=None, min_length=1)
    embed_build_placement: Literal["cpu", "gpu"] = "gpu"
    embed_query_placement: Literal["cpu", "gpu"] = "cpu"

    # The retrieval corpus (the procedure files, ST-*.md) and the agreement canaries of its
    # indexes (design note tech/retrieval-v1.md sections 2 and 4.6).
    procedures_dir: Path = Path("testdata/procedures")
    retrieval_canaries_path: Path = Path("testdata/retrieval/canaries.yaml")

    # The retrieval sheet (section 7): the cases whose answer keys give the queries, the
    # paraphrase query set, and where each run's files go (var/ is sensitive storage).
    cases_dir: Path = Path("testdata/cases")
    retrieval_paraphrases_path: Path = Path("testdata/retrieval/paraphrases.yaml")
    retrieval_runs_dir: Path = Path("var/retrieval")

    # Ingest (design note tech/ingest-v1.md section 9): the run records, one JSON file per run under
    # <ingest_runs_dir>/<case_id>/. Ids, offsets, hashes, counts, codes and call ids only.
    ingest_runs_dir: Path = Path("var/ingest")
    # The value echo measure (hugin.eval.echo): one report per run under <dir>/<case_id>/, ids
    # and counts only.
    echo_runs_dir: Path = Path("var/echo")
    # Score sheet v1 (hugin.eval.score_sheet, plan 1.8): one directory per run, ids and counts.
    score_runs_dir: Path = Path("var/score")
    # Candidate deviations (hugin.deviations.command, package 1.7): one run record per run under
    # <candidates_runs_dir>/<case_id>/. Ids, codes, counts and minutes only.
    candidates_runs_dir: Path = Path("var/candidates")
    # The explorer's built frontend (Angular, scripts/fe npm run build), served by the API at
    # / when it holds an index.html (same origin, no CORS).
    frontend_dist_dir: Path = Path("app/frontend/dist/hugin-explorer/browser")

    # Loopback unless a topology says otherwise (a LAN address behind a reverse proxy).
    bind_host: IPv4Address | IPv6Address = IPv4Address("127.0.0.1")
    bind_port: int = Field(default=8460, ge=1, le=65535)

    # External tracing is opt-in here; an ambient environment variable cannot switch it on.
    allow_tracing: bool = False

    # Topology 1, one machine with no network: startup refuses unless loopback is the only
    # interface. The jail sets it (deploy/devbox/jail.conf), because systemd may drop
    # PrivateNetwork= with only a log line.
    require_no_network: bool = False

    # Comma-separated IP:port, [IPv6]:port or unix:/path. Empty allows nothing, so the app
    # fails closed until the deployment names its model endpoint.
    egress_allow: Annotated[tuple[str, ...], NoDecode] = ()

    # The hugin_poc stack's Postgres (persistence.md): a postgresql:// URL with the app
    # role's name (hugin_app) and password, in the form DatabaseTarget takes. None until the
    # deployment names it; the retrieval store refuses to connect without it, and refuses an
    # administrative role. A secret: never shown, never logged.
    database_url: SecretStr | None = None

    @field_validator(
        "registry_path",
        "embedder_registry_path",
        "calllog_dir",
        "procedures_dir",
        "retrieval_canaries_path",
        "cases_dir",
        "retrieval_paraphrases_path",
        "retrieval_runs_dir",
        "ingest_runs_dir",
        "echo_runs_dir",
        "score_runs_dir",
        "candidates_runs_dir",
        "frontend_dist_dir",
    )
    @classmethod
    def _under_repo_root(cls, value: Path) -> Path:
        return value if value.is_absolute() else REPO_ROOT / value

    @field_validator("egress_allow", mode="before")
    @classmethod
    def _split_entries(cls, value: object) -> object:
        if isinstance(value, str):
            return tuple(entry.strip() for entry in value.split(",") if entry.strip())
        return value

    @field_validator("egress_allow")
    @classmethod
    def _check_entries(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        # A bad entry fails at startup, not at the first connection.
        AllowList.parse(value)
        return value

    @field_validator("database_url")
    @classmethod
    def _check_database_url(cls, value: SecretStr | None) -> SecretStr | None:
        # At startup too; the message names the problem only.
        if value is not None:
            DatabaseTarget.from_url(value)
        return value
