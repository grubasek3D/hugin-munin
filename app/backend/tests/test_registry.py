"""Package 0.3: the model registry, the config version and the provider factory."""

import os

import pytest
from pydantic import SecretStr

from hugin.calllog import JsonlCallLog
from hugin.core.config import REPO_ROOT, Settings
from hugin.core.egress import EgressBlocked
from hugin.provider import (
    Registry,
    RegistryError,
    config_version,
    open_provider,
    resolve_model_id,
)

pytestmark = pytest.mark.unit

REAL_REGISTRY = REPO_ROOT / "config" / "models.toml"

ENTRY = """
[[models]]
id = "m1"
served_name = "served-m1"
endpoint = "http://127.0.0.1:8081/v1"
context_window = 4096
adapter = "openai_compat"
modes = ["chat", "json_schema"]
"""


@pytest.fixture(autouse=True)
def _no_ambient_hugin_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith("HUGIN_"):
            monkeypatch.delenv(name)


def write_registry(tmp_path, text):
    path = tmp_path / "models.toml"
    path.write_text(text, encoding="utf-8")
    return path


def settings_for(registry, **fields):
    return Settings(_env_file=None, registry_path=registry, **fields)


# --- The committed registry ----------------------------------------------------------


def test_committed_registry_is_the_dev_router_with_the_modes_the_app_needs():
    registry = Registry.load(REAL_REGISTRY)
    assert len(registry.entries) >= 1
    for entry in registry.entries.values():
        assert str(entry.endpoint) == "http://127.0.0.1:8081/v1"
        assert entry.key_ref == "LLAMA_API_KEY"
        assert {"chat", "json_schema"} <= set(entry.modes)


def test_the_chat_role_of_the_committed_registry_names_an_entry():
    registry = Registry.load(REAL_REGISTRY)
    assert registry.role("chat") in registry.entries


def test_the_chat_model_is_the_role_when_nothing_overrides_it():
    settings = Settings(_env_file=None)
    assert settings.registry_path == REAL_REGISTRY
    registry = Registry.load(settings.registry_path)
    assert resolve_model_id(settings, registry) == (registry.role("chat"), "roles.chat")


# --- The overlay: a registry that takes its models from another file ----------------------

OFFLINE_REGISTRY = REPO_ROOT / "config" / "models.offline.toml"
OVERLAY = """
base = "models.toml"

[address]
socket = "/run/llm/router.sock"
"""


def write_overlay(tmp_path, text, base=ENTRY):
    (tmp_path / "models.toml").write_text(base, encoding="utf-8")
    path = tmp_path / "models.offline.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_an_overlay_is_its_base_with_only_the_address_replaced(tmp_path):
    base = Registry.load(write_registry(tmp_path, ENTRY))
    overlay = Registry.load(write_overlay(tmp_path, OVERLAY))
    assert overlay.path == tmp_path / "models.offline.toml"
    assert list(overlay.entries) == list(base.entries)
    for model_id, entry in overlay.entries.items():
        assert entry.endpoint is None
        assert str(entry.socket) == "/run/llm/router.sock"
        rest = {"endpoint", "socket"}
        assert entry.model_dump(exclude=rest) == base.entry(model_id).model_dump(exclude=rest)


def test_an_overlay_can_replace_a_socket_by_an_endpoint(tmp_path):
    base = ENTRY.replace('endpoint = "http://127.0.0.1:8081/v1"', 'socket = "/run/a.sock"')
    text = OVERLAY.replace('socket = "/run/llm/router.sock"', 'endpoint = "http://127.0.0.1:9/v1"')
    entry = Registry.load(write_overlay(tmp_path, text, base)).entry("m1")
    assert entry.socket is None
    assert str(entry.endpoint) == "http://127.0.0.1:9/v1"


def test_the_committed_offline_registry_is_the_dev_one_over_the_socket():
    base = Registry.load(REAL_REGISTRY)
    offline = Registry.load(OFFLINE_REGISTRY)
    assert list(offline.entries) == list(base.entries)
    address = {"endpoint", "socket"}
    for model_id, entry in offline.entries.items():
        assert entry.endpoint is None
        assert str(entry.socket) == "/run/hugin/model/router.sock"
        assert entry.model_dump(exclude=address) == base.entry(model_id).model_dump(exclude=address)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (OVERLAY + ENTRY, "Extra inputs are not permitted"),
        (OVERLAY + "[roles]\nchat = 'm1'\n", "Extra inputs are not permitted"),
        (OVERLAY.replace('"models.toml"', '"sub/models.toml"'), "must be a file name"),
        (OVERLAY.replace('"models.toml"', '"../models.toml"'), "must be a file name"),
        (OVERLAY.replace('"models.toml"', '".."'), "must be a file name"),
        (OVERLAY.replace('"models.toml"', '"absent.toml"'), "No such file"),
        (OVERLAY.replace('socket = "/run/llm/router.sock"', ""), "exactly one of endpoint"),
        (
            OVERLAY + 'endpoint = "http://127.0.0.1:9/v1"\n',
            "exactly one of endpoint and socket",
        ),
        (OVERLAY.replace('"/run/llm/router.sock"', '"run/router.sock"'), "must be absolute"),
        (OVERLAY.replace("[address]", "[address]\ncolour = 'blue'"), "Extra inputs"),
        ('base = "models.toml"\n', "address"),
    ],
)
def test_an_invalid_overlay_is_refused(tmp_path, text, reason):
    with pytest.raises(RegistryError, match=reason):
        Registry.load(write_overlay(tmp_path, text))


def test_an_overlay_of_an_overlay_is_refused(tmp_path):
    base = write_overlay(tmp_path, OVERLAY)
    base.rename(tmp_path / "middle.toml")
    top = tmp_path / "top.toml"
    top.write_text(OVERLAY.replace("models.toml", "middle.toml"), encoding="utf-8")
    with pytest.raises(RegistryError, match="is itself an overlay"):
        Registry.load(top)


# --- Config version ------------------------------------------------------------------


def test_config_version_is_a_stable_sha256():
    model_id = Registry.load(REAL_REGISTRY).role("chat")
    first = config_version(Registry.load(REAL_REGISTRY).entry(model_id))
    again = config_version(Registry.load(REAL_REGISTRY).entry(model_id))
    assert len(first) == 64
    int(first, 16)
    assert first == again


def test_config_version_differs_between_entries():
    registry = Registry.load(REAL_REGISTRY)
    versions = {config_version(entry) for entry in registry.entries.values()}
    assert len(versions) == len(registry.entries)


def test_config_version_follows_any_change_of_the_entry(tmp_path):
    base = config_version(Registry.load(write_registry(tmp_path, ENTRY)).entry("m1"))
    changed = ENTRY.replace("4096", "8192")
    other = config_version(Registry.load(write_registry(tmp_path, changed)).entry("m1"))
    assert base != other


def test_config_version_ignores_order_and_layout_in_the_file(tmp_path):
    base = config_version(Registry.load(write_registry(tmp_path, ENTRY)).entry("m1"))
    reordered = (
        ENTRY.replace('["chat", "json_schema"]', '["json_schema", "chat", "chat"]')
        + "\n# a comment\n"
    )
    assert config_version(Registry.load(write_registry(tmp_path, reordered)).entry("m1")) == base


def test_config_version_counts_a_default_written_out_as_the_same(tmp_path):
    base = config_version(Registry.load(write_registry(tmp_path, ENTRY)).entry("m1"))
    explicit = ENTRY + "read_timeout_s = 300\n"
    assert config_version(Registry.load(write_registry(tmp_path, explicit)).entry("m1")) == base


# --- Invalid registries --------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (ENTRY + "colour = 'blue'\n", "Extra inputs are not permitted"),
        (ENTRY + 'socket = "/run/llm.sock"\n', "exactly one of endpoint and socket"),
        (ENTRY.replace('endpoint = "http://127.0.0.1:8081/v1"\n', ""), "exactly one"),
        (
            ENTRY.replace('endpoint = "http://127.0.0.1:8081/v1"', 'socket = "run/llm.sock"'),
            "must be absolute",
        ),
        (ENTRY.replace("http://", "ftp://"), "URL scheme should be 'http' or 'https'"),
        (ENTRY.replace("http://", "http://sk-test@"), "no credentials"),
        (ENTRY.replace("/v1", "/v1?k=1"), "no query"),
        (ENTRY + 'key_ref = "sk-live-0123"\n', "String should match pattern"),
        (ENTRY.replace("openai_compat", "anthropic"), "Input should be 'openai_compat'"),
        (
            ENTRY.replace('"json_schema"', '"tools"'),
            "Input should be 'chat', 'json_schema' or 'tokenize'",
        ),
        (
            ENTRY.replace('"json_schema"', '"tokenize"').replace("/v1", "/api"),
            "mode tokenize needs an endpoint that ends in /v1",
        ),
        (ENTRY + 'quirks = ["strip_thoughts"]\n', "Input should be 'strip_think'"),
        (ENTRY.replace("4096", "0"), "greater than 0"),
        (ENTRY + "read_timeout_s = 0\n", "greater than 0"),
        (ENTRY + ENTRY, "id 'm1' appears twice"),
        ("models = []\n", "at least 1 item"),
        ("[[models]\n", "Expected"),
    ],
)
def test_invalid_registry_is_refused(tmp_path, text, reason):
    with pytest.raises(RegistryError, match=reason):
        Registry.load(write_registry(tmp_path, text))


def test_missing_registry_is_refused(tmp_path):
    with pytest.raises(RegistryError, match="No such file"):
        Registry.load(tmp_path / "absent.toml")


def test_unknown_model_names_the_known_ones():
    registry = Registry.load(REAL_REGISTRY)
    known = ", ".join(sorted(registry.entries))
    with pytest.raises(RegistryError, match="'gpt-x' is not in") as caught:
        registry.entry("gpt-x")
    assert f"(known: {known})" in str(caught.value)


# --- open_provider -------------------------------------------------------------------


class FakeSecrets:
    """A secret source that records the names asked for."""

    def __init__(self, **values):
        self.values = values
        self.asked = []

    def get(self, name):
        self.asked.append(name)
        value = self.values.get(name)
        return SecretStr(value) if value else None


def open_allowed(model_id=None, secrets=None, **fields):
    settings = settings_for(REAL_REGISTRY, egress_allow=("127.0.0.1:8081",), **fields)
    return open_provider(settings, model_id, secrets=secrets or FakeSecrets())


async def test_open_provider_uses_the_chat_role():
    provider = open_allowed()
    await provider.aclose()
    registry = Registry.load(REAL_REGISTRY)
    entry = registry.entry(registry.role("chat"))
    assert provider.model_id == entry.id
    assert provider.config_version == config_version(entry)
    assert provider.context_window == entry.context_window


TWO_MODELS = ENTRY + ENTRY.replace('"m1"', '"m2"').replace("served-m1", "served-m2")


def two_model_settings(tmp_path, roles="", **fields):
    path = write_registry(tmp_path, roles + TWO_MODELS)
    return settings_for(path, egress_allow=("127.0.0.1:8081",), **fields)


async def test_switching_the_chat_model_by_the_role_is_configuration_only(tmp_path):
    for chosen in ("m1", "m2"):
        settings = two_model_settings(tmp_path, f'[roles]\nchat = "{chosen}"\n')
        provider = open_provider(settings, secrets=FakeSecrets())
        await provider.aclose()
        assert provider.model_id == chosen


async def test_the_environment_overrides_the_role(tmp_path, monkeypatch):
    path = write_registry(tmp_path, '[roles]\nchat = "m1"\n' + TWO_MODELS)
    monkeypatch.setenv("HUGIN_REGISTRY_PATH", str(path))
    monkeypatch.setenv("HUGIN_EGRESS_ALLOW", "127.0.0.1:8081")
    monkeypatch.setenv("HUGIN_ACTIVE_MODEL", "m2")
    settings = Settings(_env_file=None)
    assert resolve_model_id(settings, Registry.load(path)) == ("m2", "HUGIN_ACTIVE_MODEL")
    provider = open_provider(settings, secrets=FakeSecrets())
    await provider.aclose()
    assert provider.model_id == "m2"


async def test_model_argument_overrides_the_environment_and_the_role(tmp_path):
    settings = two_model_settings(tmp_path, '[roles]\nchat = "m1"\n', active_model="m2")
    registry = Registry.load(settings.registry_path)
    assert resolve_model_id(settings, registry, "m1") == ("m1", "--model")
    provider = open_provider(settings, "m1", secrets=FakeSecrets())
    await provider.aclose()
    assert provider.model_id == "m1"


def test_a_registry_without_roles_has_none_and_role_says_so(tmp_path):
    registry = Registry.load(write_registry(tmp_path, TWO_MODELS))
    assert dict(registry.roles) == {}
    with pytest.raises(RegistryError, match=r"\[roles\] chat is not set"):
        registry.role("chat")


def test_no_role_and_no_override_names_both_ways_out(tmp_path):
    settings = two_model_settings(tmp_path)
    with pytest.raises(
        RegistryError, match=r"no chat model: set \[roles\] chat in .*HUGIN_ACTIVE_MODEL"
    ):
        open_provider(settings, secrets=FakeSecrets())


@pytest.mark.parametrize(
    ("roles", "reason"),
    [
        ('[roles]\nchat = "nope"\n', r"\[roles\] chat names 'nope', which is not an entry"),
        ('[roles]\nchatt = "m1"\n', "Extra inputs are not permitted"),
        ('[roles]\nchat = ""\n', "at least 1 character"),
        ("[roles]\nchat = 3\n", "valid string"),
    ],
)
def test_a_bad_role_is_refused_at_load(tmp_path, roles, reason):
    with pytest.raises(RegistryError, match=reason):
        Registry.load(write_registry(tmp_path, roles + TWO_MODELS))


def test_an_unknown_override_is_refused_naming_the_known_ids(tmp_path):
    settings = two_model_settings(tmp_path, '[roles]\nchat = "m1"\n', active_model="m9")
    with pytest.raises(RegistryError, match=r"'m9' is not in .*\(known: m1, m2\)"):
        open_provider(settings, secrets=FakeSecrets())


async def test_an_overlay_carries_the_roles_of_its_base(tmp_path):
    write_registry(tmp_path, '[roles]\nchat = "m2"\n' + TWO_MODELS)
    overlay = tmp_path / "models.offline.toml"
    overlay.write_text(OVERLAY, encoding="utf-8")
    registry = Registry.load(overlay)
    assert registry.role("chat") == "m2"


def test_open_provider_fails_closed_with_an_empty_allow_list():
    with pytest.raises(EgressBlocked, match=r"127\.0\.0\.1:8081"):
        open_provider(settings_for(REAL_REGISTRY), secrets=FakeSecrets())


def test_no_key_is_fetched_for_a_model_outside_the_allow_list():
    secrets = FakeSecrets(LLAMA_API_KEY="test-key")
    with pytest.raises(EgressBlocked):
        open_provider(settings_for(REAL_REGISTRY), secrets=secrets)
    assert secrets.asked == []


def test_open_provider_refuses_an_unknown_model():
    with pytest.raises(RegistryError, match="'nope'"):
        open_allowed("nope")


async def test_key_comes_from_the_secret_source_by_its_reference():
    secrets = FakeSecrets(LLAMA_API_KEY="test-key")
    provider = open_allowed(secrets=secrets)
    await provider.aclose()
    assert secrets.asked == ["LLAMA_API_KEY"]
    assert provider._transport.client.headers["Authorization"] == "Bearer test-key"


async def test_no_value_in_the_source_sends_no_key():
    provider = open_allowed(secrets=FakeSecrets())
    await provider.aclose()
    assert "Authorization" not in provider._transport.client.headers


async def test_default_source_reads_the_environment(monkeypatch):
    # A value in the environment wins over app/backend/.env, so this does not depend on it.
    monkeypatch.setenv("LLAMA_API_KEY", "from-env")
    settings = settings_for(REAL_REGISTRY, egress_allow=("127.0.0.1:8081",))
    provider = open_provider(settings)
    await provider.aclose()
    assert provider._transport.client.headers["Authorization"] == "Bearer from-env"


async def test_entry_without_a_key_ref_asks_for_nothing(tmp_path):
    registry = write_registry(tmp_path, ENTRY)
    secrets = FakeSecrets()
    provider = open_provider(
        settings_for(registry, active_model="m1", egress_allow=("127.0.0.1:8081",)),
        secrets=secrets,
    )
    await provider.aclose()
    assert secrets.asked == []


async def test_calls_go_to_the_call_log_in_the_settings_by_default(tmp_path):
    provider = open_allowed(calllog_dir=tmp_path)
    await provider.aclose()
    assert isinstance(provider._transport.calllog, JsonlCallLog)
    assert provider._transport.calllog.directory == tmp_path
    # Opening a provider writes nothing; the directory appears with the first call.
    assert list(tmp_path.iterdir()) == []


async def test_a_call_log_can_be_passed_in():
    calllog = JsonlCallLog(REPO_ROOT / "never-written")
    settings = settings_for(REAL_REGISTRY, egress_allow=("127.0.0.1:8081",))
    provider = open_provider(settings, secrets=FakeSecrets(), calllog=calllog)
    await provider.aclose()
    assert provider._transport.calllog is calllog
