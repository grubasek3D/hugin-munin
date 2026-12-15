"""Package 1.3a: the graph store's settings, its password and the smoke check, without a
store. The real login is in the log of package 1.3a (``scripts/neo4j-up.sh``) and in
``tests/test_graph_store.py`` (``integration``)."""

import re
import stat

import pytest
from neo4j.exceptions import AuthError, DatabaseUnavailable, ServiceUnavailable
from pydantic import SecretStr

from hugin import __main__ as cli
from hugin.core.config import REPO_ROOT, Settings
from hugin.core.secrets import EnvSecrets, SecretFileExposedError
from hugin.core.startup import startup
from hugin.graph import (
    DEFAULT_URI,
    REQUIRED_SETTINGS,
    GraphCheckError,
    GraphConfigError,
    GraphSettings,
    StoreReport,
    admin,
    parse_uri,
    smoke,
    smoke_check,
)
from hugin.graph.settings import check_password

pytestmark = pytest.mark.unit

SETTINGS_FILE = REPO_ROOT / "deploy" / "devbox" / "neo4j.env"
STORED = "stored-value-0123456789"


@pytest.fixture(autouse=True)
def _no_ambient_neo4j(monkeypatch):
    for name in ("NEO4J_PASSWORD", "NEO4J_URI"):
        monkeypatch.delenv(name, raising=False)


def env_file(tmp_path, text, mode=0o600):
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)
    return path


def mode_of(path):
    return stat.S_IMODE(path.stat().st_mode)


# --- address and password ----------------------------------------------------------------


@pytest.mark.parametrize("uri", [DEFAULT_URI, "bolt://[::1]:7687", "bolt://172.22.0.5:7687"])
def test_a_bolt_uri_with_an_ip_and_a_port_is_taken(uri):
    assert parse_uri(uri) == uri


@pytest.mark.parametrize(
    ("uri", "reason"),
    [
        ("neo4j://127.0.0.1:54630", "scheme"),  # routing: asks for the container's address
        ("http://127.0.0.1:54631", "scheme"),  # the query API, off
        ("bolt+s://127.0.0.1:54630", "scheme"),
        ("bolt://localhost:54630", "IP literal"),  # a name needs DNS
        ("bolt://127.0.0.1", "port"),
        ("bolt://127.0.0.1:99999", "out of range"),
        ("bolt://user@127.0.0.1:54630", "only bolt://IP:port"),
        ("bolt://127.0.0.1:54630/neo4j", "only bolt://IP:port"),
    ],
)
def test_any_other_address_is_refused(uri, reason):
    with pytest.raises(GraphConfigError, match=reason):
        parse_uri(uri)


@pytest.mark.parametrize(
    "password",
    ["has/slash-0123", "neo4j", "short", "with space 0123", "tab\there-0123"],
)
def test_a_password_the_image_would_mangle_or_refuse_is_refused(password):
    with pytest.raises(GraphConfigError) as caught:
        check_password(SecretStr(password))
    assert password not in str(caught.value)


def test_settings_come_from_the_secret_source(tmp_path):
    path = env_file(tmp_path, f"NEO4J_PASSWORD={STORED}\nNEO4J_URI=bolt://127.0.0.1:7687\n")
    settings = GraphSettings.from_secrets(EnvSecrets(path))
    assert settings.uri == "bolt://127.0.0.1:7687"
    assert settings.password.get_secret_value() == STORED
    assert settings.address == "127.0.0.1:7687"
    assert STORED not in repr(settings)


def test_the_default_address_is_the_published_port(tmp_path):
    settings = GraphSettings.from_secrets(
        EnvSecrets(env_file(tmp_path, f"NEO4J_PASSWORD={STORED}"))
    )
    assert settings.uri == DEFAULT_URI == "bolt://127.0.0.1:54630"


def test_no_password_says_where_it_comes_from(tmp_path):
    with pytest.raises(GraphConfigError, match=r"scripts/neo4j-up\.sh"):
        GraphSettings.from_secrets(EnvSecrets(env_file(tmp_path, "NEO4J_PASSWORD=\n")))


def test_a_password_in_a_file_others_can_read_is_refused(tmp_path):
    path = env_file(tmp_path, f"NEO4J_PASSWORD={STORED}\n", mode=0o644)
    with pytest.raises(SecretFileExposedError, match="chmod 600"):
        GraphSettings.from_secrets(EnvSecrets(path))


# --- the password, made at the first start -----------------------------------------------


def stored_password(path):
    return EnvSecrets(path).get("NEO4J_PASSWORD").get_secret_value()


def test_a_missing_env_file_is_made_with_a_password_readable_by_the_owner_only(tmp_path):
    path = tmp_path / ".env"
    assert admin.ensure_password(path) is True
    assert mode_of(path) == 0o600
    password = stored_password(path)
    assert re.fullmatch(r"[A-Za-z0-9_-]{43}", password)
    check_password(SecretStr(password))


def test_an_empty_line_from_the_example_is_filled_in_and_the_rest_kept(tmp_path):
    text = "# comment\nHUGIN_EGRESS_ALLOW=127.0.0.1:8081\nNEO4J_PASSWORD=\nLLAMA_API_KEY=\n"
    path = env_file(tmp_path, text)
    assert admin.ensure_password(path) is True
    lines = path.read_text().splitlines()
    assert lines[:2] == ["# comment", "HUGIN_EGRESS_ALLOW=127.0.0.1:8081"]
    assert lines[2].startswith("NEO4J_PASSWORD=")
    assert len(lines[2]) > len("NEO4J_PASSWORD=")
    assert lines[3:] == ["LLAMA_API_KEY="]
    assert mode_of(path) == 0o600


def test_without_a_line_the_password_is_appended(tmp_path):
    path = env_file(tmp_path, "LLAMA_API_KEY=")
    assert admin.ensure_password(path) is True
    lines = path.read_text().splitlines()
    assert lines[0] == "LLAMA_API_KEY="
    assert lines[1].startswith("NEO4J_PASSWORD=")
    assert stored_password(path) == lines[1].removeprefix("NEO4J_PASSWORD=")


def test_an_existing_password_is_kept(tmp_path):
    path = env_file(tmp_path, f"NEO4J_PASSWORD={STORED}\n")
    before = path.read_text()
    assert admin.ensure_password(path) is False
    assert path.read_text() == before


def test_each_new_password_is_random(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    admin.ensure_password(first / ".env")
    admin.ensure_password(second / ".env")
    assert stored_password(first / ".env") != stored_password(second / ".env")


@pytest.mark.parametrize("mode", [0o640, 0o604, 0o660])
def test_no_password_is_written_into_a_file_others_can_read(tmp_path, mode):
    path = env_file(tmp_path, "LLAMA_API_KEY=\n", mode=mode)
    with pytest.raises(SecretFileExposedError, match="chmod 600"):
        admin.ensure_password(path)
    assert path.read_text() == "LLAMA_API_KEY=\n"
    assert list(tmp_path.iterdir()) == [path]


def test_the_password_is_never_printed(tmp_path, capsys):
    path = tmp_path / ".env"
    assert admin.main(["password", "--env-file", str(path)]) == 0
    assert admin.main(["password", "--env-file", str(path)]) == 0
    out = capsys.readouterr()
    assert stored_password(path) not in out.out + out.err
    assert "created in" in out.out
    assert "present in" in out.out


# --- the container's auth file -----------------------------------------------------------


def test_the_auth_file_holds_user_and_password_for_the_owner_only(tmp_path):
    path = env_file(tmp_path, f"NEO4J_PASSWORD={STORED}\n")
    out = tmp_path / "neo4j" / "secrets" / "auth"
    admin.write_auth_file(path, out)
    assert out.read_text() == f"neo4j/{STORED}"
    assert mode_of(out) == 0o600
    assert mode_of(out.parent) == 0o700


def test_the_auth_file_is_replaced_and_its_directory_closed(tmp_path):
    out = tmp_path / "secrets" / "auth"
    out.parent.mkdir(mode=0o755)
    out.write_text("neo4j/old-password-0000")
    admin.write_auth_file(env_file(tmp_path, f"NEO4J_PASSWORD={STORED}\n"), out)
    assert out.read_text() == f"neo4j/{STORED}"
    assert mode_of(out.parent) == 0o700
    assert [p.name for p in out.parent.iterdir()] == ["auth"]


def test_no_auth_file_without_a_password(tmp_path):
    out = tmp_path / "secrets" / "auth"
    with pytest.raises(GraphConfigError, match="NEO4J_PASSWORD is not set"):
        admin.write_auth_file(env_file(tmp_path, "NEO4J_PASSWORD=\n"), out)
    assert not out.exists()


def test_the_auth_file_command_makes_the_password_first(tmp_path, capsys):
    out = tmp_path / "secrets" / "auth"
    path = env_file(tmp_path, "NEO4J_PASSWORD=\n")
    assert admin.main(["auth-file", "--env-file", str(path), "--out", str(out)]) == 0
    assert out.read_text() == f"neo4j/{stored_password(path)}"
    printed = capsys.readouterr()
    assert "NEO4J_PASSWORD created in" in printed.out
    assert stored_password(path) not in printed.out + printed.err


def test_no_auth_file_from_a_file_others_can_read(tmp_path, capsys):
    out = tmp_path / "secrets" / "auth"
    path = env_file(tmp_path, f"NEO4J_PASSWORD={STORED}\n", mode=0o644)
    assert admin.main(["auth-file", "--env-file", str(path), "--out", str(out)]) == 2
    assert "chmod 600" in capsys.readouterr().err
    assert not out.exists()


# --- the smoke check ---------------------------------------------------------------------

GOOD = StoreReport(
    version="5.26.32", edition="community", settings=dict(REQUIRED_SETTINGS), fleet_settings=()
)


def test_a_store_as_configured_has_no_problems():
    assert GOOD.problems("5.26.32") == []


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"version": "2026.10.1"}, "version 2026.10.1, want 5.26.32"),
        ({"edition": "enterprise"}, "edition enterprise, want community"),
        ({"fleet_settings": ("dbms.fleet_manager.enabled",)}, "fleet settings present"),
    ],
)
def test_another_image_shows(change, problem):
    report = _replace(GOOD, **change)
    assert any(problem in p for p in report.problems("5.26.32"))


@pytest.mark.parametrize("name", list(REQUIRED_SETTINGS))
def test_each_required_setting_is_checked(name):
    want = REQUIRED_SETTINGS[name]
    wrong = {"false": "true", "OFF": "VERBOSE"}[want]
    report = _replace(GOOD, settings={**REQUIRED_SETTINGS, name: wrong})
    assert report.problems() == [f"{name} = {wrong}, want {want}"]
    report = _replace(GOOD, settings={k: v for k, v in REQUIRED_SETTINGS.items() if k != name})
    assert report.problems() == [f"{name} = None, want {want}"]


def test_the_query_log_is_among_the_required_settings():
    assert REQUIRED_SETTINGS["db.logs.query.enabled"] == "OFF"
    assert REQUIRED_SETTINGS["db.logs.query.parameter_logging_enabled"] == "false"
    assert REQUIRED_SETTINGS["db.logs.query.transaction.enabled"] == "OFF"


def _replace(report, **change):
    fields = {
        "version": report.version,
        "edition": report.edition,
        "settings": report.settings,
        "fleet_settings": report.fleet_settings,
    }
    return StoreReport(**{**fields, **change})


class FakeDriver:
    """Fails ``verify_connectivity`` with the given errors in turn, then answers."""

    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def verify_connectivity(self):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)


@pytest.fixture
def fake_store(monkeypatch):
    def install(errors=()):
        driver = FakeDriver(errors)
        monkeypatch.setattr(smoke, "open_driver", lambda _settings: driver)
        monkeypatch.setattr(smoke, "read_report", lambda _driver: GOOD)
        return driver

    return install


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


SETTINGS = GraphSettings(uri=DEFAULT_URI, password=SecretStr(STORED))


# The Bolt port can answer before the system database is online (review of 1.3a).
@pytest.mark.parametrize("error", [ServiceUnavailable, DatabaseUnavailable])
def test_the_check_waits_while_the_store_starts(fake_store, error):
    driver = fake_store([error("starting")] * 3)
    clock = Clock()
    assert smoke_check(SETTINGS, wait=10, clock=clock, sleep=clock.sleep) == GOOD
    assert driver.calls == 4


def test_the_check_gives_up_after_its_wait(fake_store):
    driver = fake_store([ServiceUnavailable("down")] * 100)
    clock = Clock()
    with pytest.raises(GraphCheckError, match=r"no store at bolt://127\.0\.0\.1:54630 after 5 s"):
        smoke_check(SETTINGS, wait=5, clock=clock, sleep=clock.sleep)
    assert driver.calls == 6


def test_a_refused_login_is_not_retried(fake_store):
    driver = fake_store([AuthError("unauthorized")] * 3)
    clock = Clock()
    with pytest.raises(GraphCheckError, match="another password"):
        smoke_check(SETTINGS, wait=60, clock=clock, sleep=clock.sleep)
    assert driver.calls == 1


def test_the_driver_sends_no_telemetry():
    with smoke.open_driver(SETTINGS) as driver:  # no connection until it is used
        assert driver._pool.pool_config.telemetry_disabled is True


def test_the_admin_check_prints_the_report_and_never_the_password(
    tmp_path, fake_store, egress_hook, capsys
):
    fake_store()
    path = env_file(tmp_path, f"NEO4J_PASSWORD={STORED}\n")
    assert admin.main(["check", "--env-file", str(path), "--version", "5.26.32"]) == 0
    out = capsys.readouterr()
    assert "neo4j 5.26.32 community at bolt://127.0.0.1:54630, login ok" in out.out
    assert "dbms.usage_report.enabled=false" in out.out
    assert STORED not in out.out + out.err


def test_the_admin_check_fails_on_another_version(tmp_path, fake_store, egress_hook, capsys):
    fake_store()
    path = env_file(tmp_path, f"NEO4J_PASSWORD={STORED}\n")
    assert admin.main(["check", "--env-file", str(path), "--version", "5.26.33"]) == 1
    assert "version 5.26.32, want 5.26.33" in capsys.readouterr().err


def test_graph_ping_runs_the_apps_startup_and_the_check(
    tmp_path, fake_store, egress_hook, monkeypatch, capsys
):
    fake_store()
    path = env_file(tmp_path, f"NEO4J_PASSWORD={STORED}\n")
    monkeypatch.setattr(cli, "EnvSecrets", lambda: EnvSecrets(path))
    started = []

    def fake_startup():
        started.append(True)
        return startup(Settings(_env_file=None, egress_allow=("127.0.0.1:54630",)))

    monkeypatch.setattr(cli, "startup", fake_startup)
    assert cli.main(["graph-ping"]) == 0
    assert started == [True]
    out = capsys.readouterr().out
    assert "neo4j 5.26.32 community at bolt://127.0.0.1:54630" in out
    assert "settings    as configured" in out


def test_graph_ping_without_a_password_is_a_config_error(
    tmp_path, egress_hook, monkeypatch, capsys
):
    path = env_file(tmp_path, "")
    monkeypatch.setattr(cli, "EnvSecrets", lambda: EnvSecrets(path))
    monkeypatch.setattr(cli, "startup", lambda: startup(Settings(_env_file=None)))
    assert cli.main(["graph-ping"]) == 2
    assert "NEO4J_PASSWORD is not set" in capsys.readouterr().err


# --- the deployment's settings file ------------------------------------------------------


def settings_file():
    """``{variable: value}`` from deploy/devbox/neo4j.env, as docker --env-file reads it."""
    entries = {}
    for line in SETTINGS_FILE.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            name, _, value = line.partition("=")
            entries[name] = value
    return entries


def setting_name(variable):
    """The entrypoint's rule: drop NEO4J_, '_' becomes '.', then '..' becomes '_'."""
    return variable.removeprefix("NEO4J_").replace("_", ".").replace("..", "_")


def test_the_settings_file_switches_off_everything_the_check_reads_back():
    applied = {setting_name(k): v for k, v in settings_file().items()}
    for name, value in REQUIRED_SETTINGS.items():
        assert applied[name] == value


@pytest.mark.parametrize(
    "name", ["NEO4J_PLUGINS", "NEO4JLABS_PLUGINS", "EXTENSION_SCRIPT", "NEO4J_AUTH"]
)
def test_the_settings_file_asks_for_no_plugin_and_holds_no_password(name):
    assert not [k for k in settings_file() if k == name or k.startswith(f"{name}_")]


def test_the_settings_file_caps_memory():
    applied = {setting_name(k): v for k, v in settings_file().items()}
    assert applied["server.memory.heap.initial_size"] == "512m"
    assert applied["server.memory.heap.max_size"] == "512m"
    assert applied["server.memory.pagecache.size"] == "128m"
    assert applied["dbms.memory.transaction.total.max"] == "256m"
    assert applied["db.memory.transaction.max"] == "128m"
    assert all(k.startswith("NEO4J_") for k in settings_file())


def test_the_example_env_file_names_the_store_with_placeholders_only():
    example = (REPO_ROOT / "app" / "backend" / ".env.example").read_text().splitlines()
    assert "NEO4J_PASSWORD=" in example
    assert f"NEO4J_URI={DEFAULT_URI}" in example
    (allow,) = [line for line in example if line.startswith("HUGIN_EGRESS_ALLOW=")]
    assert "127.0.0.1:54630" in allow.split("=", 1)[1].split(",")
