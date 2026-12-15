"""Package 0.2: settings."""

import os
from ipaddress import IPv4Address, IPv6Address

import pytest
from pydantic import SecretStr, ValidationError

from hugin.core.config import REPO_ROOT, DatabaseTarget, DatabaseUrlError, Settings

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _no_ambient_hugin_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith("HUGIN_"):
            monkeypatch.delenv(name)


def test_repo_root_is_the_repository():
    # Files that both the repository and its public export hold (the export has no .ai/).
    assert (REPO_ROOT / "config" / "models.toml").is_file()
    assert (REPO_ROOT / "app" / "backend" / "pyproject.toml").is_file()


def test_defaults():
    settings = Settings(_env_file=None)
    assert settings.registry_path == REPO_ROOT / "config" / "models.toml"
    assert settings.active_model is None
    assert settings.calllog_dir == REPO_ROOT / "var" / "calllog"
    assert settings.bind_host == IPv4Address("127.0.0.1")
    assert settings.bind_port == 8460
    assert settings.allow_tracing is False
    assert settings.require_no_network is False
    assert settings.egress_allow == ()


def test_environment_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("HUGIN_ACTIVE_MODEL", "some-model")
    monkeypatch.setenv("HUGIN_CALLLOG_DIR", str(tmp_path))
    monkeypatch.setenv("HUGIN_REGISTRY_PATH", "config/other.toml")
    monkeypatch.setenv("HUGIN_BIND_HOST", "::1")
    monkeypatch.setenv("HUGIN_BIND_PORT", "9000")
    monkeypatch.setenv("HUGIN_ALLOW_TRACING", "true")
    monkeypatch.setenv("HUGIN_REQUIRE_NO_NETWORK", "true")
    monkeypatch.setenv("HUGIN_EGRESS_ALLOW", "127.0.0.1:8081, unix:/run/user/1000/llm.sock")
    settings = Settings(_env_file=None)
    assert settings.active_model == "some-model"
    assert settings.calllog_dir == tmp_path
    assert settings.registry_path == REPO_ROOT / "config" / "other.toml"
    assert settings.bind_host == IPv6Address("::1")
    assert settings.bind_port == 9000
    assert settings.allow_tracing is True
    assert settings.require_no_network is True
    assert settings.egress_allow == ("127.0.0.1:8081", "unix:/run/user/1000/llm.sock")


def write_dotenv(path, **values):
    # Built from short values: one long "K=V\nK=V" literal trips detect-secrets' entropy check.
    path.write_text("".join(f"{name}={value}\n" for name, value in values.items()))
    return path


def test_dotenv_is_read_and_environment_wins(monkeypatch, tmp_path):
    env_file = write_dotenv(
        tmp_path / ".env", HUGIN_ACTIVE_MODEL="from-dotenv", HUGIN_BIND_PORT="9001"
    )
    monkeypatch.setenv("HUGIN_BIND_PORT", "9002")
    settings = Settings(_env_file=env_file)
    assert settings.active_model == "from-dotenv"
    assert settings.bind_port == 9002


def test_dotenv_typo_is_rejected(tmp_path):
    env_file = write_dotenv(tmp_path / ".env", HUGIN_ACTIV_MODEL="typo")
    with pytest.raises(ValidationError, match="activ_model"):
        Settings(_env_file=env_file)


def test_dotenv_key_without_the_prefix_is_ignored(tmp_path):
    # Another tool's setting or a model key (LLAMA_API_KEY) may share the file.
    env_file = write_dotenv(
        tmp_path / ".env", OTHER_TOOL="x", LLAMA_API_KEY="k", HUGIN_ACTIVE_MODEL="some-model"
    )
    assert Settings(_env_file=env_file).active_model == "some-model"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("HUGIN_BIND_HOST", "localhost"),
        ("HUGIN_BIND_PORT", "0"),
        ("HUGIN_BIND_PORT", "70000"),
        ("HUGIN_ACTIVE_MODEL", ""),
        ("HUGIN_EGRESS_ALLOW", "localhost:8081"),
        ("HUGIN_EGRESS_ALLOW", "127.0.0.1:8081,unix:relative.sock"),
    ],
)
def test_bad_values_fail_at_startup(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_are_frozen():
    settings = Settings(_env_file=None)
    with pytest.raises(ValidationError, match="frozen"):
        settings.active_model = "other"  # type: ignore[misc]


# --- The database URL (retrieval step 5; review R6) ------------------------------------------

# Distinctive parts, so a test can say that no part of the URL is in a message.
DB_USER = "hm_user"
# A marker, not a credential.
DB_PASSWORD = "Hm-pw-7f3a9c"  # noqa: S105  # pragma: allowlist secret
DB_NAME = "hm_db"


def database_url(user=DB_USER, password=DB_PASSWORD, host="127.0.0.1", port=54622, db=DB_NAME):
    userinfo = f"{user}:{password}" if password else user
    return f"postgresql://{userinfo}@{host}:{port}/{db}"


def assert_no_part_of(url, text):
    parts = [DB_USER, DB_PASSWORD, DB_NAME, "54622", "127.0.0.1", "hm-host", "mysql", url]
    shown = [part for part in parts if part in text]
    assert not shown, shown


def test_a_database_url_is_taken_apart():
    url = database_url(password="p%40ss:w")  # noqa: S106 (percent-encoded on purpose)
    target = DatabaseTarget.from_url(SecretStr(url))
    assert (str(target.host), target.port, target.dbname, target.user) == (
        "127.0.0.1",
        54622,
        DB_NAME,
        DB_USER,
    )
    assert target.password.get_secret_value() == "p@ss:w"
    assert target.address == "127.0.0.1:54622"
    assert "p@ss" not in repr(target)


def test_an_ipv6_database_url_and_one_without_a_password():
    target = DatabaseTarget.from_url(SecretStr(database_url(password=None, host="[::1]")))
    assert target.address == "[::1]:54622"
    assert target.password is None


BAD_URLS = [
    (database_url().replace("postgresql://", "mysql://"), "scheme"),
    (database_url() + "?sslmode=require", "nothing may follow"),
    (database_url() + "#x", "nothing may follow"),
    (database_url(host="localhost"), "IP literal"),
    (database_url(host="hm-host.example"), "IP literal"),
    (database_url().replace(":54622", ""), "port is required"),
    (database_url().replace(":54622", ":99999"), "not a usable URL"),
    (database_url(db=""), "one database name"),
    (database_url(db="a/b"), "one database name"),
    (database_url(user=""), "user name"),
]


@pytest.mark.parametrize(("url", "reason"), BAD_URLS)
def test_an_unusable_database_url_is_refused_without_any_part_of_it(url, reason):
    with pytest.raises(DatabaseUrlError, match=reason) as caught:
        DatabaseTarget.from_url(SecretStr(url))
    assert_no_part_of(url, str(caught.value))
    assert caught.value.__cause__ is None


@pytest.mark.parametrize(("url", "reason"), BAD_URLS)
def test_an_unusable_database_url_fails_at_startup_without_any_part_of_it(monkeypatch, url, reason):
    monkeypatch.setenv("HUGIN_DATABASE_URL", url)
    with pytest.raises(ValidationError, match=reason) as caught:
        Settings(_env_file=None)
    assert "database_url" in str(caught.value)
    assert_no_part_of(url, str(caught.value))


def test_a_mistyped_key_in_dotenv_prints_no_part_of_its_value(tmp_path):
    """Review R6: an unknown HUGIN_ key fails as extra_forbidden, and pydantic printed the
    input with it, the start and end of a database URL with its password."""
    url = database_url()
    env_file = write_dotenv(tmp_path / ".env", HUGIN_DATABSE_URL=url)
    with pytest.raises(ValidationError, match="databse_url") as caught:
        Settings(_env_file=env_file)
    assert_no_part_of(url, str(caught.value))
    assert_no_part_of(url, repr(caught.value))


def test_no_settings_error_shows_its_input(monkeypatch):
    monkeypatch.setenv("HUGIN_BIND_PORT", "54622-not-a-port")
    with pytest.raises(ValidationError, match="bind_port") as caught:
        Settings(_env_file=None)
    assert "54622" not in str(caught.value)


def test_the_settings_hold_the_database_url_as_a_secret(monkeypatch):
    assert Settings(_env_file=None).database_url is None
    monkeypatch.setenv("HUGIN_DATABASE_URL", database_url())
    settings = Settings(_env_file=None)
    assert settings.database_url.get_secret_value() == database_url()
    for text in (repr(settings), str(settings.model_dump()), settings.model_dump_json()):
        assert DB_PASSWORD not in text
