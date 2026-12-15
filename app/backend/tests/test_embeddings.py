"""Retrieval step 4: the embedder registry, the embedding contract and its adapter on a fake
server, the call-log entries each call leaves, the egress check, the in-process model lock and
the router-backed token counter (design note ``tech/retrieval-v1.md`` sections 4.1 to 4.5 and 6.2).
"""

import asyncio
import base64
import copy
import hashlib
import json
import math
import pickle
import struct
import threading
import time

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from hugin.calllog import CallLogError, pair_entries
from hugin.core.config import REPO_ROOT, Settings
from hugin.core.egress import AllowList, EgressBlocked
from hugin.provider import (
    MODEL_LOCK,
    ChatMessage,
    ChatRequest,
    EmbedderEntry,
    EmbedderRegistry,
    EmbeddingError,
    LLMError,
    ModelEntry,
    ModelLock,
    RegistryError,
    TokenCount,
    compat_hash,
    config_version,
    embedder_in_use,
    open_embedder,
    resolve_embedder_id,
)
from hugin.provider.embeddings import EMBED_OPERATION, OpenAICompatEmbedder
from hugin.provider.openai_compat import OpenAICompatProvider
from hugin.retrieval import RouterTokenCounter, WhitespaceCounter, fixed_chunks, load_procedures
from hugin.retrieval.store import VECTOR_TABLES

pytestmark = pytest.mark.unit

ENDPOINT = "http://127.0.0.1:8081/v1"
ALLOW = AllowList.parse(["127.0.0.1:8081"])
COMPAT = "a" * 64
VERSION = "b" * 64
DIMS = 8
QUERY_PREFIX = "Instruct: find the clause\nQuery:"
REGISTRY = REPO_ROOT / "config" / "embedders.toml"
FETCH_SCRIPT = REPO_ROOT / "scripts" / "fetch-embedders.sh"
# Case-like text: none of it may reach an exception message.
CASE_TEXT = "Pacjent Jan Kowalski, PESEL 00000000000, zgon 03:15"


def placement(**changes):
    fields = {"served_name": "embed-cpu", "endpoint": ENDPOINT, "max_batch": 32}
    fields.update(changes)
    return {key: value for key, value in fields.items() if value is not None}


def entry_fields(**changes):
    fields = {
        "id": "test-embedder",
        "revision": "owner/repo@" + "1" * 40,
        "file_sha256": "2" * 64,
        "quant": "Q8_0",
        "dimensions": DIMS,
        "pooling": "last",
        "normalisation": "l2",
        "passage_prefix": "",
        "max_input_tokens": 512,
        "truncation": "refuse",
        "query_prefix": QUERY_PREFIX,
        "file": "model.gguf",
        "adapter": "openai_compat_embeddings",
        "placements": {"cpu": placement(), "gpu": placement(served_name="embed-gpu")},
    }
    fields.update(changes)
    return fields


def make_entry(**changes):
    return EmbedderEntry.model_validate(entry_fields(**changes))


def vector_for(text, dims=DIMS):
    """A unit vector made from the text's hash, as float32 values: what the fake server
    sends for ``text`` and what the adapter must return for it."""
    digest = hashlib.sha256(text.encode()).digest()
    raw = [byte - 127.5 for byte in digest[:dims]]
    norm = math.sqrt(sum(value * value for value in raw))
    return struct.unpack(f"<{dims}f", struct.pack(f"<{dims}f", *(v / norm for v in raw)))


def b64(values):
    return base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode()


class EmbedServer:
    """A fake router: ``/v1/embeddings`` answers one ``vector_for`` per input in base64, with
    ``usage.prompt_tokens`` one per word; ``/tokenize`` gives one token per word. ``mangle``
    may change the ``data`` list of the n-th embeddings answer (from 0); ``answers`` scripts
    whole responses (or exceptions) per request instead. Keeps every request."""

    def __init__(self, *, mangle=None, answers=None, delay=0.0):
        self.mangle = mangle
        self.answers = list(answers) if answers is not None else None
        self.delay = delay
        self.requests: list[httpx.Request] = []
        self.in_flight = 0
        self.most_in_flight = 0

    async def __call__(self, request):
        self.requests.append(request)
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.answers is not None:
                answer = self.answers.pop(0)
                if isinstance(answer, BaseException):
                    raise answer
                return answer
            body = json.loads(request.content)
            if request.url.path.endswith("/tokenize"):
                return httpx.Response(
                    200, json={"tokens": list(range(len(body["content"].split())))}
                )
            if request.url.path.endswith("/chat/completions"):
                return httpx.Response(
                    200, json={"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}
                )
            data = [
                {"object": "embedding", "index": index, "embedding": b64(vector_for(text))}
                for index, text in enumerate(body["input"])
            ]
            if self.mangle is not None:
                data = self.mangle(len(self.embedding_requests) - 1, data)
            words = sum(len(text.split()) for text in body["input"])
            return httpx.Response(
                200, json={"data": data, "usage": {"prompt_tokens": words, "total_tokens": words}}
            )
        finally:
            self.in_flight -= 1

    @property
    def embedding_requests(self):
        return [r for r in self.requests if r.url.path.endswith("/embeddings")]

    @property
    def bodies(self):
        return [json.loads(request.content) for request in self.requests]


class RecordingCallLog:
    """Keeps every entry in memory; ``refuse`` names the kinds it fails on."""

    def __init__(self, *, refuse=frozenset()):
        self.entries = []
        self.refuse = refuse

    async def append(self, entry):
        if entry.entry in self.refuse:
            raise CallLogError("call log: No space left on device")
        self.entries.append(entry)

    @property
    def calls(self):
        return pair_entries(self.entries)


def make_embedder(server=None, entry=None, *, where="cpu", calllog=None, allow=ALLOW, key=None):
    return OpenAICompatEmbedder(
        entry or make_entry(),
        where,
        compat_hash=COMPAT,
        config_version=VERSION,
        allow=allow,
        calllog=calllog if calllog is not None else RecordingCallLog(),
        api_key=key,
        transport=httpx.MockTransport(server or EmbedServer()),
    )


def error_answer(status, error):
    return httpx.Response(status, json={"error": error})


# --- The registry --------------------------------------------------------------------------


def in_use(path=REGISTRY):
    """The entry of the embedder the registry at ``path`` names in ``[roles] retrieval``."""
    registry = EmbedderRegistry.load(path)
    return registry.entry(registry.role("retrieval"))


def fetch_pin():
    """The pin in scripts/fetch-embedders.sh: repository, commit, file and SHA-256."""
    pin = {}
    for line in FETCH_SCRIPT.read_text().splitlines():
        name, _, value = line.strip().partition("=")
        if name in {"repo", "commit", "file", "sha"} and value.startswith('"'):
            pin[name] = value.split('"')[1]
    return pin


def test_the_embedder_in_use_is_the_file_the_fetch_script_pins():
    """The download's pin and the registry's identity name the same file: the fetch script
    selects it by the registry's ``file`` and checks it against its own SHA-256."""
    entry = in_use()
    pin = fetch_pin()
    assert entry.file == pin["file"]
    assert f"\n  {entry.file})\n" in FETCH_SCRIPT.read_text()
    assert entry.revision == f"{pin['repo']}@{pin['commit']}"
    assert entry.file_sha256 == pin["sha"]
    assert entry.truncation == "refuse"
    # Index builds on one preset, queries on the other (retrieval-v1 section 4.5).
    assert set(entry.placements) == {"cpu", "gpu"}
    served = [where.served_name for where in entry.placements.values()]
    assert len(set(served)) == len(served)


def test_both_placements_reach_the_router_where_the_chat_models_are():
    """No new address, so no new line on the allow-list."""
    embedders = in_use()
    chat = ModelEntry.model_validate(
        __import__("tomllib").loads((REPO_ROOT / "config" / "models.toml").read_text())["models"][0]
    )
    for where in embedders.placements.values():
        assert (where.endpoint, where.socket, where.key_ref) == (chat.endpoint, None, chat.key_ref)


def test_the_settings_name_the_registry_and_both_placements_and_no_embedder():
    settings = Settings(_env_file=None)
    assert settings.embedder_registry_path == REGISTRY
    assert settings.active_embedder is None
    assert (settings.embed_build_placement, settings.embed_query_placement) == ("gpu", "cpu")


def test_the_embedder_in_use_is_the_role_when_nothing_overrides_it():
    settings = Settings(_env_file=None)
    registry = EmbedderRegistry.load(settings.embedder_registry_path)
    role = registry.role("retrieval")
    assert resolve_embedder_id(settings, registry) == (role, "roles.retrieval")
    assert embedder_in_use(settings) == registry.entry(role)


@pytest.mark.parametrize("name", ["embedders.toml", "embedders.offline.toml"])
def test_the_embedder_in_use_has_a_vector_table_of_its_dimensions(name):
    """Its vectors have a table in the migration (a SQL identifier from code, never from
    configuration): a role naming an embedder without one fails here, not at the first build."""
    registry = EmbedderRegistry.load(REPO_ROOT / "config" / name)
    entry = registry.entry(registry.role("retrieval"))
    assert VECTOR_TABLES[entry.id].dims == entry.dimensions


def test_a_relative_registry_path_resolves_against_the_repo_root(monkeypatch):
    monkeypatch.setenv("HUGIN_EMBEDDER_REGISTRY_PATH", "config/embedders.offline.toml")
    monkeypatch.setenv("HUGIN_EMBED_BUILD_PLACEMENT", "cpu")
    settings = Settings(_env_file=None)
    assert settings.embedder_registry_path == REPO_ROOT / "config" / "embedders.offline.toml"
    assert settings.embed_build_placement == "cpu"


def test_a_placement_the_app_does_not_know_fails_at_startup(monkeypatch):
    monkeypatch.setenv("HUGIN_EMBED_QUERY_PLACEMENT", "tpu")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"colour": "blue"}, "Extra inputs"),
        ({"revision": "Qwen3-Embedding-0.6B"}, "revision"),
        ({"revision": "owner/repo@main"}, "revision"),
        ({"file_sha256": "06507C7B" * 8}, "file_sha256"),
        ({"dimensions": 0}, "dimensions"),
        ({"pooling": "max"}, "pooling"),
        ({"normalisation": "l1"}, "normalisation"),
        ({"truncation": "cut"}, "truncation"),
        ({"max_input_tokens": 0}, "max_input_tokens"),
        ({"file": "../models/model.gguf"}, "file"),
        ({"adapter": "openai_compat"}, "adapter"),
        ({"placements": {}}, "placements"),
        ({"placements": {"tpu": placement()}}, "placements"),
        ({"placements": {"cpu": placement(endpoint=None)}}, "exactly one of endpoint and socket"),
        (
            {"placements": {"cpu": placement(socket="/run/router.sock")}},
            "exactly one of endpoint and socket",
        ),
        ({"placements": {"cpu": placement(endpoint=None, socket="router.sock")}}, "absolute"),
        ({"placements": {"cpu": placement(endpoint="http://127.0.0.1:8081")}}, "end in /v1"),
        (
            {"placements": {"cpu": placement(endpoint="http://user:key@127.0.0.1:8081/v1")}},
            "no credentials",
        ),
        ({"placements": {"cpu": placement(endpoint=ENDPOINT + "?key=x")}}, "no credentials"),
        ({"placements": {"cpu": placement(key_ref="sk-123 456")}}, "key_ref"),
        ({"placements": {"cpu": placement(max_batch=0)}}, "max_batch"),
        ({"placements": {"cpu": placement(read_timeout_s=0)}}, "read_timeout_s"),
        ({"placements": {"cpu": placement(served_name="")}}, "served_name"),
    ],
)
def test_an_invalid_entry_is_refused(change, message):
    with pytest.raises(ValidationError, match=message):
        make_entry(**change)


def test_a_socket_placement_is_valid():
    where = make_entry(placements={"cpu": placement(endpoint=None, socket="/run/x.sock")})
    assert str(where.placements["cpu"].socket) == "/run/x.sock"


def write_registry(tmp_path, text):
    path = tmp_path / "embedders.toml"
    path.write_text(text)
    return path


ONE_ENTRY = """
[[embedders]]
id = "e1"
revision = "owner/repo@1111111111111111111111111111111111111111"
file_sha256 = "2222222222222222222222222222222222222222222222222222222222222222"
quant = "Q8_0"
dimensions = 8
pooling = "last"
normalisation = "l2"
max_input_tokens = 512
query_prefix = "Q: "
file = "m.gguf"
adapter = "openai_compat_embeddings"

[embedders.placements.cpu]
served_name = "e1-cpu"
endpoint = "http://127.0.0.1:8081/v1"
"""


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("embedders = []\n", "at least 1 item"),
        ("[[embedders]\n", "embedder registry"),
        (
            ONE_ENTRY
            + ONE_ENTRY.replace("[embedders.placements.cpu]", "[embedders.placements.gpu]"),
            "appears twice",
        ),
    ],
)
def test_a_broken_registry_file_is_a_registry_error(tmp_path, text, message):
    with pytest.raises(RegistryError, match=message):
        EmbedderRegistry.load(write_registry(tmp_path, text))


def test_a_missing_registry_file_is_a_registry_error(tmp_path):
    with pytest.raises(RegistryError, match="embedder registry"):
        EmbedderRegistry.load(tmp_path / "none.toml")


def test_an_unknown_embedder_names_the_known_ones(tmp_path):
    registry = EmbedderRegistry.load(write_registry(tmp_path, ONE_ENTRY))
    with pytest.raises(RegistryError, match=r"'e2' is not in .* \(known: e1\)"):
        registry.entry("e2")


# --- [roles] retrieval: the embedder in use, and its overrides -------------------------------

TWO_ENTRIES = ONE_ENTRY + ONE_ENTRY.replace('id = "e1"', 'id = "e2"').replace(
    '"e1-cpu"', '"e2-cpu"'
)


def roles(retrieval):
    return f'[roles]\nretrieval = "{retrieval}"\n'


def test_the_role_picks_the_embedder_and_an_override_picks_another(tmp_path):
    path = write_registry(tmp_path, roles("e2") + TWO_ENTRIES)
    registry = EmbedderRegistry.load(path)
    assert registry.role("retrieval") == "e2"
    settings = Settings(_env_file=None, embedder_registry_path=path)
    assert resolve_embedder_id(settings, registry) == ("e2", "roles.retrieval")
    assert embedder_in_use(settings).id == "e2"
    override = Settings(_env_file=None, embedder_registry_path=path, active_embedder="e1")
    assert resolve_embedder_id(override, registry) == ("e1", "HUGIN_ACTIVE_EMBEDDER")
    assert embedder_in_use(override).id == "e1"
    assert resolve_embedder_id(override, registry, "e2") == ("e2", "argument")


def test_the_environment_variable_overrides_the_role(tmp_path, monkeypatch):
    path = write_registry(tmp_path, roles("e2") + TWO_ENTRIES)
    monkeypatch.setenv("HUGIN_ACTIVE_EMBEDDER", "e1")
    settings = Settings(_env_file=None, embedder_registry_path=path)
    assert embedder_in_use(settings).id == "e1"


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (roles("e3") + TWO_ENTRIES, r"\[roles\] retrieval names 'e3', which is not an entry"),
        ('[roles]\nretrieval = "e1"\nchat = "e1"\n' + ONE_ENTRY, "Extra inputs"),
        ('[roles]\nretrieval = ""\n' + ONE_ENTRY, "at least 1 character"),
    ],
)
def test_a_role_that_names_no_entry_or_an_unknown_role_is_refused(tmp_path, text, reason):
    with pytest.raises(RegistryError, match=reason):
        EmbedderRegistry.load(write_registry(tmp_path, text))


def test_no_role_and_no_override_is_a_registry_error_naming_both_ways_out(tmp_path):
    path = write_registry(tmp_path, ONE_ENTRY)
    registry = EmbedderRegistry.load(path)
    assert dict(registry.roles) == {}
    settings = Settings(_env_file=None, embedder_registry_path=path)
    with pytest.raises(RegistryError, match=r"\[roles\] retrieval is not set"):
        registry.role("retrieval")
    with pytest.raises(RegistryError, match="no embedder") as refused:
        embedder_in_use(settings)
    assert "[roles] retrieval" in str(refused.value)
    assert "HUGIN_ACTIVE_EMBEDDER" in str(refused.value)


def test_an_override_naming_no_entry_is_refused(tmp_path):
    path = write_registry(tmp_path, roles("e1") + ONE_ENTRY)
    settings = Settings(_env_file=None, embedder_registry_path=path, active_embedder="nope")
    with pytest.raises(RegistryError, match="'nope' is not in"):
        embedder_in_use(settings)


# --- The overlay: a registry that takes its embedders from another file ----------------------
# The rules are the model registry's (hugin.provider.registry.read_overlay, tested in full in
# tests/test_registry.py); here, that the embedder registry applies them to every placement.

OVERLAY = """
base = "embedders.toml"

[address]
socket = "/run/llm/router.sock"
"""
TWO_PLACEMENTS = (
    ONE_ENTRY
    + """
[embedders.placements.gpu]
served_name = "e1-gpu"
endpoint = "http://127.0.0.1:8081/v1"
max_batch = 8
"""
)


def write_overlay(tmp_path, text, base=TWO_PLACEMENTS):
    write_registry(tmp_path, base)
    path = tmp_path / "embedders.offline.toml"
    path.write_text(text)
    return path


def test_an_overlay_is_its_base_with_only_the_address_of_every_placement_replaced(tmp_path):
    base = EmbedderRegistry.load(write_registry(tmp_path, TWO_PLACEMENTS)).entry("e1")
    overlay = EmbedderRegistry.load(write_overlay(tmp_path, OVERLAY))
    assert overlay.path == tmp_path / "embedders.offline.toml"
    assert list(overlay.entries) == ["e1"]
    entry = overlay.entry("e1")
    assert entry.placements.keys() == base.placements.keys() == {"cpu", "gpu"}
    address = {"endpoint", "socket"}
    for name, where in entry.placements.items():
        assert where.endpoint is None
        assert str(where.socket) == "/run/llm/router.sock"
        assert where.model_dump(exclude=address) == base.placements[name].model_dump(
            exclude=address
        )
    assert entry.model_dump(exclude={"placements"}) == base.model_dump(exclude={"placements"})
    assert compat_hash(entry) == compat_hash(base)
    assert config_version(entry) != config_version(base)


def test_an_overlay_can_replace_a_socket_by_an_endpoint(tmp_path):
    base = TWO_PLACEMENTS.replace('endpoint = "http://127.0.0.1:8081/v1"', 'socket = "/run/a.sock"')
    text = OVERLAY.replace('socket = "/run/llm/router.sock"', 'endpoint = "http://127.0.0.1:9/v1"')
    entry = EmbedderRegistry.load(write_overlay(tmp_path, text, base)).entry("e1")
    for where in entry.placements.values():
        assert (where.socket, str(where.endpoint)) == (None, "http://127.0.0.1:9/v1")


def test_an_overlay_carries_the_roles_of_its_base(tmp_path):
    overlay = EmbedderRegistry.load(write_overlay(tmp_path, OVERLAY, roles("e1") + TWO_PLACEMENTS))
    assert dict(overlay.roles) == {"retrieval": "e1"}


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (OVERLAY + ONE_ENTRY, "Extra inputs are not permitted"),
        (OVERLAY + roles("e1"), "Extra inputs are not permitted"),
        (OVERLAY.replace('"embedders.toml"', '"sub/embedders.toml"'), "must be a file name"),
        (OVERLAY.replace('"embedders.toml"', '"absent.toml"'), "No such file"),
        (OVERLAY + 'endpoint = "http://127.0.0.1:9/v1"\n', "exactly one of endpoint and socket"),
        (OVERLAY.replace('"/run/llm/router.sock"', '"run/router.sock"'), "must be absolute"),
    ],
)
def test_an_invalid_overlay_is_refused(tmp_path, text, reason):
    with pytest.raises(RegistryError, match=reason) as refused:
        EmbedderRegistry.load(write_overlay(tmp_path, text))
    assert str(refused.value).startswith("embedder registry ")


def test_an_overlay_of_an_overlay_is_refused(tmp_path):
    middle = write_overlay(tmp_path, OVERLAY)
    top = tmp_path / "top.toml"
    top.write_text(OVERLAY.replace("embedders.toml", middle.name))
    with pytest.raises(RegistryError, match="is itself an overlay"):
        EmbedderRegistry.load(top)


# --- The hashes ----------------------------------------------------------------------------


def test_the_compatibility_hash_ignores_key_order_in_the_file(tmp_path):
    lines = ONE_ENTRY.strip().splitlines()
    head, body, placement_lines = lines[0], lines[1:12], lines[12:]
    reordered = "\n".join([head, *reversed(body), *placement_lines]) + "\n"
    first = EmbedderRegistry.load(write_registry(tmp_path, ONE_ENTRY)).entry("e1")
    path = tmp_path / "again.toml"
    path.write_text(reordered)
    second = EmbedderRegistry.load(path).entry("e1")
    assert compat_hash(first) == compat_hash(second)
    assert config_version(first) == config_version(second)


def test_the_compatibility_hash_is_the_sha256_of_the_identity_alone():
    entry = make_entry()
    canonical = json.dumps(entry.identity(), sort_keys=True, separators=(",", ":"))
    assert compat_hash(entry) == hashlib.sha256(canonical.encode()).hexdigest()
    assert set(entry.identity()) == set(EmbedderEntry.IDENTITY_FIELDS)
    assert "query_prefix" not in entry.identity()


@pytest.mark.parametrize(
    "change",
    [
        {"query_prefix": ""},
        {"file": "renamed.gguf"},
        {"placements": {"cpu": placement(served_name="other", max_batch=4, read_timeout_s=9)}},
        {"placements": {"gpu": placement(endpoint=None, socket="/run/hugin/model/router.sock")}},
    ],
)
def test_the_query_prefix_and_the_serving_do_not_change_the_compatibility_hash(change):
    """A run without the query instruction, another address or another placement needs no
    new index; the config version, which the call log carries, still tells them apart."""
    assert compat_hash(make_entry(**change)) == compat_hash(make_entry())
    assert config_version(make_entry(**change)) != config_version(make_entry())


@pytest.mark.parametrize(
    "change",
    [
        {"file_sha256": "3" * 64},
        {"revision": "owner/repo@" + "4" * 40},
        {"passage_prefix": "passage: "},
        {"dimensions": DIMS * 2},
        {"pooling": "mean"},
        {"normalisation": "none"},
        {"max_input_tokens": 256},
        {"quant": "F16"},
        {"id": "another-embedder"},
    ],
)
def test_anything_that_changes_a_passage_vector_changes_the_compatibility_hash(change):
    assert compat_hash(make_entry(**change)) != compat_hash(make_entry())


def test_both_committed_registries_share_the_identity_and_differ_in_address():
    tcp = in_use()
    offline = in_use(REPO_ROOT / "config" / "embedders.offline.toml")
    assert tcp.id == offline.id
    assert compat_hash(tcp) == compat_hash(offline)
    assert config_version(tcp) != config_version(offline)


# --- open_embedder: placement, egress and the key -------------------------------------------


class FakeSecrets:
    def __init__(self, value=None):
        self.asked: list[str] = []
        self.value = value

    def get(self, name):
        self.asked.append(name)
        return None if self.value is None else SecretStr(self.value)


def settings_for(tmp_path, *, allow=("127.0.0.1:8081",), **fields):
    return Settings(
        _env_file=None,
        embedder_registry_path=REGISTRY,
        egress_allow=allow,
        calllog_dir=tmp_path / "calllog",
        **fields,
    )


@pytest.mark.parametrize("where", ["cpu", "gpu"])
async def test_open_embedder_gives_the_placement_asked_for(tmp_path, where):
    secrets = FakeSecrets("key-from-the-source")
    provider = open_embedder(settings_for(tmp_path), placement=where, secrets=secrets)
    try:
        entry = in_use()
        assert (provider.embedder_id, provider.placement) == (entry.id, where)
        assert provider.compat_hash == compat_hash(entry)
        assert provider.config_version == config_version(entry)
        assert (provider.dimensions, provider.max_input_tokens) == (1024, 512)
        assert provider.prefix("query") == entry.query_prefix
        assert secrets.asked == ["LLAMA_API_KEY"]
        client = provider._transport.client
        assert client.headers["Authorization"] == "Bearer key-from-the-source"
    finally:
        await provider.aclose()


def test_open_embedder_refuses_an_address_off_the_allow_list_before_the_key(tmp_path):
    secrets = FakeSecrets("key")
    with pytest.raises(EgressBlocked, match=r"127\.0\.0\.1:8081"):
        open_embedder(settings_for(tmp_path, allow=()), placement="cpu", secrets=secrets)
    assert secrets.asked == []


def test_open_embedder_refuses_a_placement_the_entry_does_not_list(tmp_path):
    path = write_registry(tmp_path, ONE_ENTRY)
    settings = Settings(
        _env_file=None,
        embedder_registry_path=path,
        active_embedder="e1",
        egress_allow=("127.0.0.1:8081",),
    )
    with pytest.raises(RegistryError, match=r"no placement gpu \(listed: cpu\)"):
        open_embedder(settings, placement="gpu", secrets=FakeSecrets())


def test_open_embedder_refuses_an_unknown_embedder(tmp_path):
    with pytest.raises(RegistryError, match="'e5' is not in"):
        open_embedder(settings_for(tmp_path), placement="cpu", embedder_id="e5")


async def test_no_key_reference_no_key_sent(tmp_path):
    path = write_registry(tmp_path, ONE_ENTRY)
    settings = Settings(
        _env_file=None, embedder_registry_path=path, egress_allow=("127.0.0.1:8081",)
    )
    secrets = FakeSecrets("never")
    provider = open_embedder(settings, placement="cpu", embedder_id="e1", secrets=secrets)
    try:
        assert secrets.asked == []
        assert "Authorization" not in provider._transport.client.headers
    finally:
        await provider.aclose()


def test_the_adapter_itself_refuses_an_address_off_the_allow_list():
    with pytest.raises(EgressBlocked):
        make_embedder(allow=AllowList.parse(["127.0.0.1:9999"]))


async def test_a_hook_refusal_is_raised_and_recorded_as_egress_blocked():
    refusal = EgressBlocked("socket.connect", "127.0.0.1:8081")
    log = RecordingCallLog()
    embedder = make_embedder(
        EmbedServer(answers=[ExceptionGroup("eyeballs", [refusal])]), calllog=log
    )
    with pytest.raises(EgressBlocked):
        await embedder.embed(["tekst"], "passage")
    (call,) = log.calls
    assert (call.outcome.status, call.outcome.error) == ("egress_blocked", str(refusal))
    assert call.outcome.body is None


# --- embed: prefixes, batches, order -------------------------------------------------------


async def test_a_query_gets_the_query_prefix_and_a_passage_the_passage_prefix():
    server = EmbedServer()
    embedder = make_embedder(server, make_entry(passage_prefix="passage: "))
    query = await embedder.embed(["gdzie jest lekarz"], "query")
    passage = await embedder.embed(["Lekarz powiadamia."], "passage")
    assert [body["input"] for body in server.bodies] == [
        [QUERY_PREFIX + "gdzie jest lekarz"],
        ["passage: Lekarz powiadamia."],
    ]
    assert (query.prefix, query.kind) == (QUERY_PREFIX, "query")
    assert (passage.prefix, passage.kind) == ("passage: ", "passage")
    # The vector is the one of the prefixed text: what the store hashes as embedded.
    assert query.vectors == (vector_for(QUERY_PREFIX + "gdzie jest lekarz"),)


async def test_the_body_names_the_served_name_and_asks_for_base64():
    server = EmbedServer()
    await make_embedder(server, where="gpu").embed(["a"], "passage")
    (request,) = server.requests
    assert str(request.url) == ENDPOINT + "/embeddings"
    assert json.loads(request.content) == {
        "model": "embed-gpu",
        "input": ["a"],
        "encoding_format": "base64",
    }


async def test_a_long_list_goes_in_batches_of_max_batch_in_order():
    entry = make_entry(placements={"cpu": placement(max_batch=32)})
    texts = [f"tekst numer {n}" for n in range(70)]
    log = RecordingCallLog()
    result = await make_embedder(server := EmbedServer(), entry, calllog=log).embed(
        texts, "passage"
    )
    assert [len(body["input"]) for body in server.bodies] == [32, 32, 6]
    assert [text for body in server.bodies for text in body["input"]] == texts
    assert result.vectors == tuple(vector_for(text) for text in texts)
    assert result.call_ids == tuple(call.call_id for call in log.calls)
    assert len(result.call_ids) == 3
    assert result.prompt_tokens == 3 * 70
    assert (result.embedder_id, result.compat_hash, result.config_version) == (
        "test-embedder",
        COMPAT,
        VERSION,
    )
    assert result.placement == "cpu"
    assert result.dimensions == DIMS


async def test_answers_out_of_index_order_come_back_in_input_order():
    server = EmbedServer(mangle=lambda _, data: list(reversed(data)))
    texts = ["pierwszy", "drugi", "trzeci"]
    result = await make_embedder(server).embed(texts, "passage")
    assert result.vectors == tuple(vector_for(text) for text in texts)


async def test_the_decimal_form_is_read_too():
    def decimal(_, data):
        for item in data:
            item["embedding"] = list(
                struct.unpack(f"<{DIMS}f", base64.b64decode(item["embedding"]))
            )
        return data

    result = await make_embedder(EmbedServer(mangle=decimal)).embed(["a", "b"], "passage")
    assert result.vectors == (vector_for("a"), vector_for("b"))


async def test_a_norm_within_the_tolerance_passes_and_none_skips_the_check():
    def scaled(factor):
        def mangle(_, data):
            for item in data:
                values = struct.unpack(f"<{DIMS}f", base64.b64decode(item["embedding"]))
                item["embedding"] = b64([value * factor for value in values])
            return data

        return mangle

    await make_embedder(EmbedServer(mangle=scaled(1.0009))).embed(["a"], "passage")
    loose = make_entry(normalisation="none")
    result = await make_embedder(EmbedServer(mangle=scaled(3.0)), loose).embed(["a"], "passage")
    assert math.isclose(math.hypot(*result.vectors[0]), 3.0, rel_tol=1e-5)


# --- embed: the refusals --------------------------------------------------------------------


def drop_last(_, data):
    return data[:-1]


def duplicate_index(_, data):
    data[1]["index"] = 0
    return data


def short_vector(_, data):
    data[1]["embedding"] = b64(vector_for("x", DIMS - 1))
    return data


def with_value(value):
    def mangle(_, data):
        values = list(vector_for("x"))
        values[3] = value
        data[1]["embedding"] = b64(values)
        return data

    return mangle


def off_norm(_, data):
    data[1]["embedding"] = b64([value * 0.99 for value in vector_for("x")])
    return data


def not_base64(_, data):
    data[1]["embedding"] = "***"
    return data


def odd_bytes(_, data):
    data[1]["embedding"] = base64.b64encode(b"\x00" * 7).decode()
    return data


def string_index(_, data):
    data[1]["index"] = "1"
    return data


@pytest.mark.parametrize(
    ("mangle", "kind", "status", "where"),
    [
        (drop_last, "wrong_count", "bad_response", "batch at text 0"),
        (duplicate_index, "wrong_count", "bad_response", "batch at text 0"),
        (short_vector, "wrong_dimensions", "bad_response", "text 1"),
        (with_value(float("nan")), "not_finite", "bad_response", "text 1"),
        (with_value(float("inf")), "not_finite", "bad_response", "text 1"),
        (off_norm, "not_normalised", "bad_response", "text 1"),
        (not_base64, "bad_response", "bad_response", "embedding list"),
        (odd_bytes, "bad_response", "bad_response", "embedding list"),
        (string_index, "bad_response", "bad_response", "embedding list"),
    ],
)
async def test_a_bad_answer_is_refused_and_recorded(mangle, kind, status, where):
    log = RecordingCallLog()
    with pytest.raises(EmbeddingError) as caught:
        await make_embedder(EmbedServer(mangle=mangle), calllog=log).embed(
            [CASE_TEXT, "drugi tekst"], "query"
        )
    assert caught.value.kind == kind
    assert where in str(caught.value)
    (call,) = log.calls
    assert caught.value.call_ids == (call.call_id,)
    assert (call.outcome.status, call.outcome.error) == (status, str(caught.value))
    # The answer is on record; the message names positions, never a text or a value.
    assert call.outcome.body is not None
    assert CASE_TEXT not in str(caught.value)
    assert "nan" not in str(caught.value).lower().replace("not_finite", "")


async def test_the_position_in_a_refusal_counts_from_the_start_of_the_request():
    entry = make_entry(placements={"cpu": placement(max_batch=2)})

    def second_batch_short(number, data):
        if number == 1:
            data[1]["embedding"] = b64(vector_for("x", DIMS - 1))
        return data

    log = RecordingCallLog()
    with pytest.raises(EmbeddingError, match="text 3: 7 dimensions, not 8") as caught:
        await make_embedder(EmbedServer(mangle=second_batch_short), entry, calllog=log).embed(
            ["a", "b", "c", "d", "e"], "passage"
        )
    # The batch before the failed one is named too, in order, the failed one last.
    assert caught.value.call_ids == tuple(call.call_id for call in log.calls)
    assert [call.outcome.status for call in log.calls] == ["ok", "bad_response"]


@pytest.mark.parametrize(
    "answer",
    [
        error_answer(
            400,
            {
                "code": 400,
                "type": "exceed_context_size_error",
                "message": f"the request exceeds the available context size: {CASE_TEXT}",
            },
        ),
        error_answer(
            500,
            {
                "code": 500,
                "type": "server_error",
                "message": "input is too large to process. increase the physical batch size",
            },
        ),
    ],
)
async def test_the_servers_too_long_error_is_input_too_long(answer):
    log = RecordingCallLog()
    with pytest.raises(EmbeddingError) as caught:
        await make_embedder(EmbedServer(answers=[answer]), calllog=log).embed([CASE_TEXT], "query")
    assert (caught.value.kind, caught.value.status) == ("input_too_long", answer.status_code)
    assert CASE_TEXT not in str(caught.value)
    (call,) = log.calls
    assert (call.outcome.status, call.outcome.http_status) == ("http_status", answer.status_code)
    assert call.outcome.error.startswith("input_too_long: ")


async def test_another_error_status_is_http_status_with_the_type_only():
    answer = error_answer(503, {"type": "unavailable_error", "message": f"busy {CASE_TEXT}"})
    with pytest.raises(EmbeddingError) as caught:
        await make_embedder(EmbedServer(answers=[answer])).embed(["a"], "passage")
    assert (caught.value.kind, caught.value.status) == ("http_status", 503)
    assert str(caught.value).startswith("http_status: HTTP 503 (unavailable_error) (call ")
    assert CASE_TEXT not in str(caught.value)


@pytest.mark.parametrize(
    ("failure", "kind", "status"),
    [
        (httpx.ConnectError("refused"), "unreachable", "unreachable"),
        (httpx.ReadTimeout("slow"), "timeout", "timeout"),
    ],
)
async def test_a_transport_failure_is_an_embedding_error(failure, kind, status):
    log = RecordingCallLog()
    with pytest.raises(EmbeddingError) as caught:
        await make_embedder(EmbedServer(answers=[failure]), calllog=log).embed(["a"], "passage")
    assert caught.value.kind == kind
    (call,) = log.calls
    assert caught.value.call_id == call.call_id
    assert call.outcome.status == status


async def test_an_answer_that_is_not_an_embedding_list_is_bad_response():
    answer = httpx.Response(200, content=b"<html>proxy</html>")
    with pytest.raises(EmbeddingError, match="bad_response: not an OpenAI-style embedding list"):
        await make_embedder(EmbedServer(answers=[answer])).embed(["a"], "passage")


@pytest.mark.parametrize(
    ("texts", "message"),
    [
        ([], "nothing to embed"),
        (["a", ""], "text 1 is empty"),
        ("one string", "one string, not a sequence"),
    ],
)
async def test_a_request_with_nothing_to_embed_is_refused_before_any_call(texts, message):
    log = RecordingCallLog()
    server = EmbedServer()
    with pytest.raises(EmbeddingError, match=message) as caught:
        await make_embedder(server, calllog=log).embed(texts, "passage")
    assert caught.value.kind == "bad_request"
    assert (server.requests, log.entries, caught.value.call_ids) == ([], [], ())


async def test_a_lone_surrogate_in_a_later_batch_names_the_batches_before_it():
    entry = make_entry(placements={"cpu": placement(max_batch=1)})
    log = RecordingCallLog()
    with pytest.raises(EmbeddingError) as caught:
        await make_embedder(EmbedServer(), entry, calllog=log).embed(["a", "\ud800"], "passage")
    assert caught.value.kind == "bad_request"
    assert caught.value.call_ids == (log.calls[0].call_id,)
    assert len(log.calls) == 1


# --- The call log ---------------------------------------------------------------------------


async def test_each_batch_is_a_call_in_the_call_log_with_the_bytes_sent_and_received():
    entry = make_entry(placements={"cpu": placement(max_batch=2)})
    log = RecordingCallLog()
    server = EmbedServer()
    result = await make_embedder(server, entry, calllog=log).embed(["a b", "c", "d"], "query")
    assert len(log.calls) == 2
    for call, request in zip(log.calls, server.requests, strict=True):
        assert call.request.model_id == "test-embedder"
        assert call.request.config_version == VERSION
        assert call.request.adapter == "openai_compat_embeddings"
        assert call.request.operation == EMBED_OPERATION
        assert call.request.endpoint == ENDPOINT
        assert call.request.body.raw() == request.content
        assert call.outcome.status == "ok"
        assert call.outcome.http_status == 200
    # The fake counts a token per word of what it was sent, the prefix included.
    words = [len((QUERY_PREFIX + text).split()) for text in ["a b", "c", "d"]]
    assert [call.outcome.prompt_tokens for call in log.calls] == [words[0] + words[1], words[2]]
    assert result.prompt_tokens == sum(words)
    # The query text is in the call log, the store meant for it.
    assert json.loads(log.calls[0].request.body.text)["input"][0] == QUERY_PREFIX + "a b"


async def test_a_request_the_call_log_cannot_hold_is_not_sent():
    server = EmbedServer()
    with pytest.raises(CallLogError):
        await make_embedder(server, calllog=RecordingCallLog(refuse={"request"})).embed(
            ["a"], "passage"
        )
    assert server.requests == []


async def test_an_answer_whose_outcome_cannot_be_stored_is_not_returned():
    server = EmbedServer()
    log = RecordingCallLog(refuse={"outcome"})
    with pytest.raises(CallLogError):
        await make_embedder(server, calllog=log).embed(["a"], "passage")
    assert len(server.requests) == 1


async def test_the_unix_socket_placement_is_named_in_the_call_log():
    entry = make_entry(placements={"cpu": placement(endpoint=None, socket="/run/router.sock")})
    log = RecordingCallLog()
    allow = AllowList.parse(["unix:/run/router.sock"])
    await make_embedder(EmbedServer(), entry, calllog=log, allow=allow).embed(["a"], "passage")
    assert log.calls[0].request.endpoint == "unix:/run/router.sock"


# --- The count with the embedder's tokenizer ------------------------------------------------


async def test_a_count_asks_tokenize_on_the_root_with_the_served_name_in_the_body():
    log = RecordingCallLog()
    server = EmbedServer()
    counted = await make_embedder(server, where="gpu", calllog=log).count_tokens("trzy małe słowa")
    (request,) = server.requests
    assert str(request.url) == "http://127.0.0.1:8081/tokenize"
    assert json.loads(request.content) == {
        "model": "embed-gpu",
        "content": "trzy małe słowa",
        "add_special": False,
    }
    (call,) = log.calls
    assert counted == TokenCount(tokens=3, call_id=call.call_id)
    assert (call.request.operation, call.request.adapter) == (
        "tokenize",
        "openai_compat_embeddings",
    )


async def test_a_failed_count_is_an_embedding_error_with_its_call_id():
    log = RecordingCallLog()
    answer = httpx.Response(200, json={"tokens": ["a"]})
    with pytest.raises(EmbeddingError, match="bad_response: not a /tokenize answer") as caught:
        await make_embedder(EmbedServer(answers=[answer]), calllog=log).count_tokens("x")
    assert caught.value.call_ids == (log.calls[0].call_id,)


# --- The errors survive a copy and a pickle --------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        LLMError("http_status", "HTTP 500", call_ids=("a" * 32, "b" * 32), status=500),
        LLMError("invalid_output", "no answer", call_ids=("c" * 32,)),
        EmbeddingError("not_normalised", "text 3: off", call_ids=("d" * 32,)),
        EmbeddingError("input_too_long", "too long", call_ids=("e" * 32,), status=400),
    ],
    ids=["llm-status", "llm-invalid", "embedding", "embedding-status"],
)
@pytest.mark.parametrize(
    "rebuild",
    [
        copy.copy,
        copy.deepcopy,
        *(
            pytest.param(
                # Bytes this test made a moment before.
                lambda e, p=p: pickle.loads(pickle.dumps(e, protocol=p)),  # noqa: S301
                id=f"pickle{p}",
            )
            for p in range(pickle.HIGHEST_PROTOCOL + 1)
        ),
    ],
)
def test_an_error_keeps_its_kind_ids_and_status_through_copy_and_pickle(error, rebuild):
    again = rebuild(error)
    assert type(again) is type(error)
    assert (again.kind, again.reason, again.call_ids, again.status) == (
        error.kind,
        error.reason,
        error.call_ids,
        error.status,
    )
    assert str(again) == str(error)


# --- The in-process model lock --------------------------------------------------------------


async def test_chat_counts_and_embeddings_of_one_process_never_overlap():
    """Different providers, one lock: the router never sees two calls of this process."""
    server = EmbedServer(delay=0.01)
    transport = httpx.MockTransport(server)
    chat = OpenAICompatProvider(
        ModelEntry(
            id="chat",
            served_name="chat",
            endpoint=ENDPOINT,
            context_window=4096,
            adapter="openai_compat",
            modes=("chat", "tokenize"),
        ),
        config_version=VERSION,
        allow=ALLOW,
        calllog=(log := RecordingCallLog()),
        transport=transport,
    )
    embedder = make_embedder(server, calllog=log)
    request = ChatRequest(messages=(ChatMessage(role="user", content="hej"),))
    await asyncio.gather(
        chat.complete(request),
        chat.count_tokens("hej"),
        embedder.embed(["a", "b"], "passage"),
        embedder.count_tokens("a"),
        embedder.embed(["c"], "query"),
    )
    assert server.most_in_flight == 1
    # Request and outcome of each call stand together: no call starts inside another.
    kinds = [entry.entry for entry in log.entries]
    assert kinds == ["request", "outcome"] * 5
    assert not MODEL_LOCK.locked()


async def test_the_lock_is_released_when_a_call_fails():
    with pytest.raises(EmbeddingError):
        await make_embedder(EmbedServer(answers=[httpx.ConnectError("x")])).embed(["a"], "passage")
    assert not MODEL_LOCK.locked()
    with pytest.raises(CallLogError):
        await make_embedder(calllog=RecordingCallLog(refuse={"outcome"})).embed(["a"], "passage")
    assert not MODEL_LOCK.locked()


async def test_the_lock_waits_for_a_holder_on_another_thread():
    lock = ModelLock(first_poll_s=0.001, max_poll_s=0.005)
    taken = threading.Event()
    release = threading.Event()

    def hold():
        async def inner():
            async with lock:
                taken.set()
                # The release comes from the test's thread: a threading.Event, waited off-loop.
                await asyncio.to_thread(release.wait, 5)

        asyncio.run(inner())

    thread = threading.Thread(target=hold)
    thread.start()
    assert await asyncio.to_thread(taken.wait, 5)
    started = time.perf_counter()
    waiter = asyncio.create_task(lock.__aenter__())
    await asyncio.sleep(0.03)
    assert not waiter.done()
    release.set()
    await asyncio.wait_for(waiter, 5)
    assert time.perf_counter() - started >= 0.03
    await lock.__aexit__(None, None, None)
    thread.join(5)
    assert not lock.locked()


async def test_a_waiter_cancelled_while_waiting_does_not_keep_the_lock():
    lock = ModelLock()
    async with lock:
        waiter = asyncio.create_task(lock.__aenter__())
        await asyncio.sleep(0.01)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
    assert not lock.locked()


def test_the_lock_needs_sane_poll_times():
    with pytest.raises(ValueError, match="first_poll_s"):
        ModelLock(first_poll_s=0.1, max_poll_s=0.01)


# --- The router-backed token counter --------------------------------------------------------


class Opened:
    """Hands out embedders on one fake server and call log, and keeps them to check closing."""

    def __init__(self, server=None, entry=None):
        self.server = server or EmbedServer()
        self.log = RecordingCallLog()
        self.entry = entry
        self.providers = []

    def __call__(self):
        provider = make_embedder(self.server, self.entry, calllog=self.log)
        self.providers.append(provider)
        return provider


def test_the_counter_counts_each_distinct_text_once_and_keeps_every_call_id():
    opened = Opened()
    counter = RouterTokenCounter(opened)
    assert counter.count(["jeden dwa", "trzy", "jeden dwa"]) == [2, 1, 2]
    assert counter.count(["trzy", "cztery pięć sześć"]) == [1, 3]
    assert [body["content"] for body in opened.server.bodies] == [
        "jeden dwa",
        "trzy",
        "cztery pięć sześć",
    ]
    assert counter.call_ids == tuple(call.call_id for call in opened.log.calls)
    assert {call.request.operation for call in opened.log.calls} == {"tokenize"}
    # One provider per count, each closed after its loop.
    assert len(opened.providers) == 2
    assert all(provider._transport.client.is_closed for provider in opened.providers)


def test_a_failed_count_keeps_its_call_id_and_raises():
    server = EmbedServer(
        answers=[
            httpx.Response(200, json={"tokens": [1]}),
            httpx.Response(500, json={"error": {"type": "server_error"}}),
        ]
    )
    opened = Opened(server)
    counter = RouterTokenCounter(opened)
    with pytest.raises(EmbeddingError, match="http_status"):
        counter.count(["a", "b"])
    assert counter.call_ids == tuple(call.call_id for call in opened.log.calls)
    assert len(counter.call_ids) == 2


async def test_the_counter_refuses_to_block_a_running_event_loop():
    counter = RouterTokenCounter(Opened())
    with pytest.raises(RuntimeError, match=r"asyncio\.to_thread"):
        counter.count(["a"])
    # From a worker thread it runs, and the loop stays free.
    assert await asyncio.to_thread(counter.count, ["a b"]) == [2]


def test_the_fixed_chunker_runs_on_the_router_counter():
    """The fake server counts a token per word, as WhitespaceCounter does: same windows."""
    procedure = load_procedures(REPO_ROOT / "testdata" / "procedures")[0]
    counter = RouterTokenCounter(Opened())
    real = fixed_chunks(procedure, counter, size=64, overlap=16)
    fake = fixed_chunks(procedure, WhitespaceCounter(), size=64, overlap=16)
    assert [(c.char_start, c.char_end, c.n_tokens) for c in real] == [
        (c.char_start, c.char_end, c.n_tokens) for c in fake
    ]
    assert len(counter.call_ids) == len(set(counter.call_ids)) > 0


async def test_prompt_tokens_is_none_when_any_batch_reports_no_usage():
    """A partial sum would look complete: one batch without usage makes the total unknown."""
    entry = make_entry(placements={"cpu": placement(max_batch=1)})

    def answer(text, usage):
        body = {"data": [{"object": "embedding", "index": 0, "embedding": b64(vector_for(text))}]}
        return httpx.Response(200, json=body | usage)

    prefixed = [QUERY_PREFIX + "a", QUERY_PREFIX + "b"]
    server = EmbedServer(
        answers=[answer(prefixed[0], {"usage": {"prompt_tokens": 5}}), answer(prefixed[1], {})]
    )
    result = await make_embedder(server, entry).embed(["a", "b"], "query")
    assert len(result.vectors) == 2
    assert result.prompt_tokens is None
