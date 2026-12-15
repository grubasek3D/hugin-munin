"""Packages 0.3 and 0.4: ``python -m hugin ping`` on a fake server, and its call-log record;
retrieval step 4: ``python -m hugin embed-ping`` and its ``--allow-evict`` guard; ingest step 8:
``python -m hugin case-delete`` on an in-memory store (``ingest`` itself is tested in
``tests/test_ingest_run.py``, beside its run); citation checker step C4: ``python -m hugin
check-citations`` on a case a fake-model ingest stored in an in-memory store."""

import asyncio
import hashlib
import io
import json
import os
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from neo4j.exceptions import ServiceUnavailable

from hugin import __main__ as cli
from hugin.calllog import JsonlCallLog
from hugin.case import load_case
from hugin.core import egress
from hugin.core.config import REPO_ROOT, Settings
from hugin.core.startup import startup
from hugin.graph import GraphConfigError
from hugin.ingest.record import RECORD_FORMAT
from hugin.ingest.run import RunResult, ingest
from hugin.provider import (
    ChatResponse,
    EmbedderRegistry,
    LLMError,
    Registry,
    compat_hash,
    config_version,
    resolve_embedder_id,
    resolve_model_id,
)
from hugin.provider.embeddings import OpenAICompatEmbedder
from hugin.provider.openai_compat import OpenAICompatProvider
from tests.graph_cases import rich_case_model
from tests.test_cite_stored import ANSWERS, CASE_ID, STATEMENTS, write_case
from tests.test_ingest_budget import FakeModel, make_provider
from tests.test_ingest_run import CLOCK, FailingStore, MemoryStore

pytestmark = pytest.mark.unit

ALLOWED = ("127.0.0.1:8081",)
COMMITTED_REGISTRY = REPO_ROOT / "config" / "models.toml"
COMMITTED_EMBEDDERS = REPO_ROOT / "config" / "embedders.toml"


def chat_id():
    """The chat model the committed registry names, whatever it is."""
    return Registry.load(COMMITTED_REGISTRY).role("chat")


def other_id():
    """Another entry of the committed registry."""
    return next(i for i in Registry.load(COMMITTED_REGISTRY).entries if i != chat_id())


def embedder():
    """The embedder the committed embedder registry names, whatever it is."""
    registry = EmbedderRegistry.load(COMMITTED_EMBEDDERS)
    return registry.entry(registry.role("retrieval"))


@pytest.fixture(autouse=True)
def calllog_dir(monkeypatch, egress_hook, tmp_path):
    """main() runs the real startup, on settings that ignore the developer's .env and write
    the call log to a temporary directory, which the fixture returns."""
    for name in list(os.environ):
        if name.startswith("HUGIN_"):
            monkeypatch.delenv(name)
    directory = tmp_path / "calllog"
    monkeypatch.setattr(
        cli,
        "startup",
        lambda: startup(Settings(_env_file=None, egress_allow=ALLOWED, calllog_dir=directory)),
    )
    return directory


def logged_calls(directory):
    """Every call in the call log under ``directory``, read back through our reader."""
    log = JsonlCallLog(directory)
    return [
        call
        for path in sorted(directory.glob("*.jsonl"))
        for call in log.read(date.fromisoformat(path.stem))
    ]


def raw_entries(directory):
    """Every line under ``directory`` through plain json, without our models."""
    return [
        json.loads(line)
        for path in sorted(directory.glob("*.jsonl"))
        for line in path.read_bytes().splitlines()
    ]


def fake_open_provider(monkeypatch, answer):
    """Route open_provider to the real adapter on a mock transport."""
    seen = []

    def handler(request):
        seen.append(request)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": answer}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 12},
            },
        )

    def open_fake(settings, model_id=None):
        registry = Registry.load(settings.registry_path)
        entry = registry.entry(resolve_model_id(settings, registry, model_id)[0])
        return OpenAICompatProvider(
            entry,
            config_version=config_version(entry),
            allow=egress.AllowList.parse(settings.egress_allow),
            calllog=JsonlCallLog(settings.calllog_dir),
            transport=httpx.MockTransport(handler),
        )

    monkeypatch.setattr(cli, "open_provider", open_fake)
    return seen


def test_ping_prompt_carries_every_polish_diacritic():
    for letter in "ąćęłńóśźżĄĆĘŁŃÓŚŹŻ":
        assert letter in cli.PING_TEXT
    assert cli.PING_TEXT in cli.PING_PROMPT


def test_ping_prints_answer_call_id_and_metadata(monkeypatch, capsys):
    seen = fake_open_provider(monkeypatch, cli.PING_TEXT)
    assert cli.main(["ping"]) == 0

    out = capsys.readouterr().out
    entry = Registry.load(COMMITTED_REGISTRY).entry(chat_id())
    assert f"model       {chat_id()} (config {config_version(entry)[:12]})" in out
    assert f"answer      {cli.PING_TEXT}" in out
    assert "diacritics  intact" in out
    assert "tokens 40 in, 12 out" in out
    assert len(printed_call_id(out)) == 32
    assert json.loads(seen[0].content)["messages"] == [{"role": "user", "content": cli.PING_PROMPT}]


def test_ping_model_option_picks_the_registry_entry(monkeypatch, capsys):
    seen = fake_open_provider(monkeypatch, cli.PING_TEXT)
    assert cli.main(["ping", "--model", other_id()]) == 0
    assert json.loads(seen[0].content)["model"] == (
        Registry.load(COMMITTED_REGISTRY).entry(other_id()).served_name
    )
    assert other_id() in capsys.readouterr().out


def test_models_prints_the_chat_model_its_source_and_the_embedder(capsys):
    assert cli.main(["models"]) == 0
    lines = capsys.readouterr().out.splitlines()
    registry = Registry.load(COMMITTED_REGISTRY)
    entry = registry.entry(chat_id())
    version = config_version(entry)[:12]
    assert lines[0] == f"registry    {COMMITTED_REGISTRY}"
    assert lines[1] == (
        f"chat        {entry.id} (served {entry.served_name}, config {version}, from roles.chat)"
    )
    e = embedder()
    cpu, gpu = e.placements["cpu"].served_name, e.placements["gpu"].served_name
    compat, embedder_version = compat_hash(e)[:12], config_version(e)[:12]
    assert lines[2] == f"embedders   {COMMITTED_EMBEDDERS}"
    assert lines[3] == (
        f"embedder    {e.id} (cpu {cpu}, gpu {gpu}, compat {compat}, config {embedder_version},"
        " from roles.retrieval)"
    )
    assert len(lines) == 4


def test_models_json_is_one_object_for_scripts(capsys):
    assert cli.main(["models", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    entry = Registry.load(COMMITTED_REGISTRY).entry(chat_id())
    assert report["registry"] == str(COMMITTED_REGISTRY)
    assert report["chat"] == {
        "id": entry.id,
        "served_name": entry.served_name,
        "config_version": config_version(entry)[:12],
        "source": "roles.chat",
    }
    e = embedder()
    assert report["embedder"] == {
        "registry": str(COMMITTED_EMBEDDERS),
        "id": e.id,
        "placements": {name: where.served_name for name, where in e.placements.items()},
        "compat_hash": compat_hash(e)[:12],
        "config_version": config_version(e)[:12],
        "source": "roles.retrieval",
    }
    assert set(report["embedder"]["placements"]) == {"cpu", "gpu"}


def test_models_names_the_environment_as_the_source_of_an_override(monkeypatch, capsys):
    other = other_id()
    monkeypatch.setattr(
        cli,
        "startup",
        lambda: startup(Settings(_env_file=None, egress_allow=ALLOWED, active_model=other)),
    )
    assert cli.main(["models", "--json"]) == 0
    chat = json.loads(capsys.readouterr().out)["chat"]
    assert (chat["id"], chat["source"]) == (other, "HUGIN_ACTIVE_MODEL")


def test_models_refuses_an_unknown_override_with_exit_2(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "startup", lambda: startup(Settings(_env_file=None, active_model="nope"))
    )
    assert cli.main(["models"]) == cli.EXIT_CONFIG
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "'nope' is not in" in captured.err


def test_models_with_no_role_and_no_override_exits_2(monkeypatch, tmp_path, capsys):
    registry = tmp_path / "models.toml"
    registry.write_text(
        """
[[models]]
id = "m1"
served_name = "m1"
endpoint = "http://127.0.0.1:8081/v1"
context_window = 4096
adapter = "openai_compat"
modes = ["chat"]
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        cli, "startup", lambda: startup(Settings(_env_file=None, registry_path=registry))
    )
    assert cli.main(["models"]) == cli.EXIT_CONFIG
    err = capsys.readouterr().err
    assert "no chat model" in err
    assert "[roles] chat" in err
    assert "HUGIN_ACTIVE_MODEL" in err


EMBEDDER_ENTRY = """
[[embedders]]
id = "{id}"
revision = "owner/repo@1111111111111111111111111111111111111111"
file_sha256 = "2222222222222222222222222222222222222222222222222222222222222222"
quant = "Q8_0"
dimensions = 8
pooling = "last"
normalisation = "l2"
max_input_tokens = 512
file = "m.gguf"
adapter = "openai_compat_embeddings"

[embedders.placements.cpu]
served_name = "{id}-cpu"
endpoint = "http://127.0.0.1:8081/v1"
"""


def embedder_settings(monkeypatch, tmp_path, head, **fields):
    """``models`` on the committed model registry and an embedder registry of e1 and e2."""
    registry = tmp_path / "embedders.toml"
    entries = EMBEDDER_ENTRY.format(id="e1") + EMBEDDER_ENTRY.format(id="e2")
    registry.write_text(head + entries, encoding="utf-8")
    settings = Settings(_env_file=None, embedder_registry_path=registry, **fields)
    monkeypatch.setattr(cli, "startup", lambda: startup(settings))
    return registry


def test_models_names_the_role_or_the_environment_as_the_embedder_source(
    monkeypatch, tmp_path, capsys
):
    registry = embedder_settings(monkeypatch, tmp_path, '[roles]\nretrieval = "e2"\n')
    assert cli.main(["models", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)["embedder"]
    assert (report["registry"], report["id"], report["source"]) == (
        str(registry),
        "e2",
        "roles.retrieval",
    )
    assert report["placements"] == {"cpu": "e2-cpu"}

    embedder_settings(monkeypatch, tmp_path, '[roles]\nretrieval = "e2"\n', active_embedder="e1")
    assert cli.main(["models"]) == 0
    assert capsys.readouterr().out.splitlines()[3].startswith("embedder    e1 (cpu e1-cpu, compat ")
    assert cli.main(["models", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)["embedder"]
    assert (report["id"], report["source"]) == ("e1", "HUGIN_ACTIVE_EMBEDDER")


def test_models_refuses_an_unknown_embedder_override_with_exit_2(monkeypatch, tmp_path, capsys):
    embedder_settings(monkeypatch, tmp_path, '[roles]\nretrieval = "e2"\n', active_embedder="nope")
    assert cli.main(["models"]) == cli.EXIT_CONFIG
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "'nope' is not in" in captured.err


def test_models_with_no_embedder_role_and_no_override_exits_2(monkeypatch, tmp_path, capsys):
    embedder_settings(monkeypatch, tmp_path, "")
    assert cli.main(["models"]) == cli.EXIT_CONFIG
    err = capsys.readouterr().err
    assert "no embedder" in err
    assert "[roles] retrieval" in err
    assert "HUGIN_ACTIVE_EMBEDDER" in err


def test_ping_reports_mangled_diacritics(monkeypatch, capsys):
    fake_open_provider(monkeypatch, "Zazolc gesla jazn.")
    assert cli.main(["ping"]) == 0
    assert "diacritics  CHANGED" in capsys.readouterr().out


def test_ping_model_failure_exits_1_with_the_kind_only(monkeypatch, capsys):
    fake_open_provider(monkeypatch, httpx.ConnectError("refused"))
    assert cli.main(["ping"]) == cli.EXIT_FAILED
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: unreachable: ConnectError (call ")


def test_ping_unknown_model_exits_2(capsys):
    assert cli.main(["ping", "--model", "nope"]) == cli.EXIT_CONFIG
    assert "'nope' is not in" in capsys.readouterr().err


def test_ping_outside_the_allow_list_exits_1(monkeypatch, capsys):
    monkeypatch.setattr(cli, "startup", lambda: startup(Settings(_env_file=None)))
    assert cli.main(["ping"]) == cli.EXIT_FAILED
    assert "egress refused: 127.0.0.1:8081" in capsys.readouterr().err


def test_ping_with_a_network_where_none_is_required_exits_2(monkeypatch, tmp_path, capsys):
    net_dev = tmp_path / "net-dev"
    net_dev.write_text("header\nheader\n    lo: 0\n  eth0: 0\n")
    monkeypatch.setattr(egress, "_NET_DEV", net_dev)
    monkeypatch.setattr(
        cli, "startup", lambda: startup(Settings(_env_file=None, require_no_network=True))
    )
    assert cli.main(["ping"]) == cli.EXIT_CONFIG
    assert "must have no network, but its interfaces are: eth0, lo" in capsys.readouterr().err


def test_main_runs_startup_first(monkeypatch, capsys):
    """The real startup installs the enforcing guard before any provider exists."""
    fake_open_provider(monkeypatch, cli.PING_TEXT)
    assert cli.main(["ping"]) == 0
    guard = egress._HOOK.guard
    assert guard is not None
    assert guard.enforce
    assert guard.allow == egress.AllowList.parse(ALLOWED)


def printed_call_id(out):
    return next(line.split()[-1] for line in out.splitlines() if line.startswith("call id"))


def test_ping_leaves_its_call_in_the_call_log(monkeypatch, capsys, calllog_dir):
    """The plan's check: after ping the call is in the file and the hashes recompute
    from the stored text."""
    seen = fake_open_provider(monkeypatch, cli.PING_TEXT)
    assert cli.main(["ping"]) == 0
    out = capsys.readouterr().out
    assert f"call log    {calllog_dir}" in out

    (call,) = logged_calls(calllog_dir)
    assert call.call_id == printed_call_id(out)
    assert call.outcome.status == "ok"
    assert call.request.model_id == chat_id()
    assert call.request.body.raw() == seen[0].content
    assert json.loads(call.request.body.text)["messages"][0]["content"] == cli.PING_PROMPT
    assert cli.PING_TEXT in call.outcome.body.text

    entries = raw_entries(calllog_dir)
    assert [entry["entry"] for entry in entries] == ["request", "outcome"]
    for entry in entries:
        text = entry["body"]["text"]
        assert hashlib.sha256(text.encode()).hexdigest() == entry["body"]["sha256"]


def test_a_failing_ping_leaves_an_outcome_with_the_error(monkeypatch, capsys, calllog_dir):
    fake_open_provider(monkeypatch, httpx.ConnectError("refused"))
    assert cli.main(["ping"]) == cli.EXIT_FAILED
    err = capsys.readouterr().err

    (call,) = logged_calls(calllog_dir)
    assert call.outcome.status == "unreachable"
    assert err == f"error: {call.outcome.error}\n"
    assert call.call_id in err
    assert call.outcome.body is None


def test_ping_with_the_server_down_on_the_real_transport(monkeypatch, capsys, tmp_path):
    """No mock: the real adapter over a unix socket nobody listens on."""
    path = tmp_path / "absent.sock"
    registry = tmp_path / "models.toml"
    registry.write_text(
        f"""
[[models]]
id = "down"
served_name = "down"
socket = "{path}"
context_window = 4096
adapter = "openai_compat"
modes = ["chat"]
""",
        encoding="utf-8",
    )
    directory = tmp_path / "log"
    settings = Settings(
        _env_file=None,
        registry_path=registry,
        active_model="down",
        egress_allow=(f"unix:{path}",),
        calllog_dir=directory,
    )
    monkeypatch.setattr(cli, "startup", lambda: startup(settings))
    assert cli.main(["ping"]) == cli.EXIT_FAILED
    assert "unreachable: ConnectError" in capsys.readouterr().err

    (call,) = logged_calls(directory)
    assert (call.outcome.status, call.request.endpoint) == ("unreachable", f"unix:{path}")


def test_an_unwritable_call_log_stops_the_ping_before_anything_is_sent(
    monkeypatch, capsys, calllog_dir
):
    seen = fake_open_provider(monkeypatch, cli.PING_TEXT)
    calllog_dir.parent.mkdir(parents=True, exist_ok=True)
    calllog_dir.write_text("")  # a file where the directory should be
    assert cli.main(["ping"]) == cli.EXIT_FAILED
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(f"error: call log {calllog_dir}/")
    assert seen == []


def test_an_exposed_call_log_stops_the_ping_before_anything_is_sent(
    monkeypatch, capsys, calllog_dir
):
    """The gap seen live in the first version of 0.4: now nothing leaves."""
    seen = fake_open_provider(monkeypatch, cli.PING_TEXT)
    calllog_dir.mkdir(parents=True)
    today = datetime.now(UTC).date()
    # Today and tomorrow, so the test holds across midnight UTC.
    exposed = [calllog_dir / f"{day.isoformat()}.jsonl" for day in (today, today + timedelta(1))]
    for path in exposed:
        path.write_bytes(b"")
        path.chmod(0o644)
    assert cli.main(["ping"]) == cli.EXIT_FAILED
    assert "chmod 600" in capsys.readouterr().err
    assert seen == []
    assert all(path.read_bytes() == b"" for path in exposed)


def test_print_ping_to_any_stream():
    response = ChatResponse(
        text="x",
        model_id="m",
        config_version="f" * 64,
        finish_reason="stop",
        latency_ms=5,
        call_ids=("a" * 32,),
    )
    out = io.StringIO()
    cli.print_ping(response, Path("/var/calllog"), out)
    assert "tokens ? in, ? out" in out.getvalue()


def test_llm_error_message_has_no_content():
    error = LLMError("http_status", "HTTP 400 (exceed_context_size_error)", call_ids=("b" * 32,))
    assert str(error) == f"http_status: HTTP 400 (exceed_context_size_error) (call {'b' * 32})"


# --- embed-ping and the --allow-evict guard --------------------------------------------------


def fake_open_embedder(monkeypatch, failure=None):
    """Route open_embedder to the real adapter on a mock transport: a unit vector per input,
    three tokens per count, or ``failure`` (a response) for every request."""
    seen = []

    def handler(request):
        seen.append(request)
        if failure is not None:
            return failure
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": [11, 12, 13]})
        body = json.loads(request.content)
        unit = [1.0] + [0.0] * (embedder().dimensions - 1)
        data = [{"index": n, "embedding": unit} for n, _ in enumerate(body["input"])]
        return httpx.Response(200, json={"data": data, "usage": {"prompt_tokens": 21}})

    def open_fake(settings, *, placement, embedder_id=None):
        registry = EmbedderRegistry.load(settings.embedder_registry_path)
        entry = registry.entry(resolve_embedder_id(settings, registry, embedder_id)[0])
        return OpenAICompatEmbedder(
            entry,
            placement,
            compat_hash=compat_hash(entry),
            config_version=config_version(entry),
            allow=egress.AllowList.parse(settings.egress_allow),
            calllog=JsonlCallLog(settings.calllog_dir),
            transport=httpx.MockTransport(handler),
        )

    monkeypatch.setattr(cli, "open_embedder", open_fake)
    return seen


def test_embed_ping_refuses_without_allow_evict_before_reading_any_setting(monkeypatch, capsys):
    seen = fake_open_embedder(monkeypatch)

    def no_startup():
        raise AssertionError("startup ran before the guard")

    monkeypatch.setattr(cli, "startup", no_startup)
    assert cli.main(["embed-ping"]) == cli.EXIT_CONFIG
    err = capsys.readouterr().err
    assert err.startswith("refused: embed-ping calls the embedder on the model router")
    assert "unloads the chat model" in err
    assert "--allow-evict" in err
    assert seen == []


def test_eviction_refused_is_quiet_when_allowed():
    err = io.StringIO()
    assert cli.eviction_refused("retrieval build", allowed=True, err=err) is False
    assert err.getvalue() == ""
    assert cli.eviction_refused("retrieval build", allowed=False, err=err) is True
    assert err.getvalue().startswith("refused: retrieval build calls the embedder")


def test_embed_ping_prints_the_vector_and_leaves_both_calls_in_the_call_log(
    monkeypatch, capsys, calllog_dir
):
    seen = fake_open_embedder(monkeypatch)
    assert cli.main(["embed-ping", "--allow-evict"]) == 0
    out = capsys.readouterr().out
    assert f"embedder    {embedder().id} (cpu, config " in out
    assert f"vector      {embedder().dimensions} dimensions, L2 norm 1.000000" in out
    assert "tokens      3 (the embedder's tokenizer, no special tokens)" in out
    assert f"call log    {calllog_dir}" in out
    assert "latency     " in out
    assert "21 prompt tokens" in out

    embed_call, count_call = logged_calls(calllog_dir)
    assert f"call ids    embed {embed_call.call_id}, count {count_call.call_id}" in out
    assert [call.request.operation for call in (embed_call, count_call)] == ["chat", "tokenize"]
    assert {call.request.adapter for call in (embed_call, count_call)} == {
        "openai_compat_embeddings"
    }
    assert {call.outcome.status for call in (embed_call, count_call)} == {"ok"}
    bodies = [json.loads(request.content) for request in seen]
    # The default placement is the query placement (cpu); the ping text is a passage.
    assert bodies[0]["model"] == bodies[1]["model"] == embedder().placements["cpu"].served_name
    assert bodies[0]["input"] == [cli.PING_TEXT]
    assert bodies[1]["content"] == cli.PING_TEXT


def test_embed_ping_placement_option_picks_the_router_preset(monkeypatch, capsys):
    seen = fake_open_embedder(monkeypatch)
    assert cli.main(["embed-ping", "--placement", "gpu", "--allow-evict"]) == 0
    assert "(gpu, config " in capsys.readouterr().out
    assert {json.loads(request.content)["model"] for request in seen} == {
        embedder().placements["gpu"].served_name
    }


def test_embed_ping_failure_exits_1_with_the_kind_only(monkeypatch, capsys):
    failure = httpx.Response(500, json={"error": {"type": "server_error", "message": "boom"}})
    fake_open_embedder(monkeypatch, failure)
    assert cli.main(["embed-ping", "--allow-evict"]) == cli.EXIT_FAILED
    err = capsys.readouterr().err
    assert err.startswith("error: http_status: HTTP 500 (server_error) (call ")
    assert "boom" not in err


def test_embed_ping_unknown_placement_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as caught:
        cli.main(["embed-ping", "--placement", "tpu", "--allow-evict"])
    assert caught.value.code == 2


# --- Ingest step 8: python -m hugin case-delete (the explicit delete of a stored case, B3) -------


def fake_case_store(monkeypatch, store):
    """Route open_case_store to ``store``, an in-memory twin of CaseStore."""

    @contextmanager
    def opened():
        yield store

    monkeypatch.setattr(cli, "open_case_store", opened)


def stored_case(case_id="case-u1"):
    model = rich_case_model(case_id)
    return model, sum(MemoryStore(model).census(case_id).values())


def test_case_delete_without_yes_counts_by_label_and_deletes_nothing(monkeypatch, capsys):
    model, nodes = stored_case()
    store = MemoryStore(model)
    fake_case_store(monkeypatch, store)
    assert cli.main(["case-delete", "case-u1"]) == 0
    out = capsys.readouterr().out.splitlines()
    census = store.census("case-u1")
    labels = ", ".join(f"{count} {label}" for label, count in census.items())
    assert out == [
        f"case      case-u1: {nodes} nodes ({labels})",
        "nothing deleted: pass --yes to delete these nodes",
    ]
    assert "1 Case" in labels
    assert store.cases == {"case-u1": model}


def test_case_delete_with_yes_deletes_the_case(monkeypatch, capsys):
    model, nodes = stored_case()
    other, _ = stored_case("case-u2")
    store = MemoryStore(model, other)
    fake_case_store(monkeypatch, store)
    assert cli.main(["case-delete", "case-u1", "--yes"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == f"deleted {nodes} nodes of case case-u1"
    assert store.cases == {"case-u2": other}


def test_case_delete_of_a_case_not_stored_exits_1(monkeypatch, capsys):
    fake_case_store(monkeypatch, MemoryStore())
    assert cli.main(["case-delete", "case-u1", "--yes"]) == 1
    assert capsys.readouterr().err == "error: no case case-u1 in the store\n"


def test_case_delete_refuses_what_is_not_a_case_id(monkeypatch, capsys):
    fake_case_store(monkeypatch, MemoryStore())
    with pytest.raises(SystemExit) as exit_:
        cli.main(["case-delete", "../case-u1"])
    assert exit_.value.code == 2
    assert "not a case id" in capsys.readouterr().err


def test_case_delete_without_the_graph_settings_exits_2(monkeypatch, capsys):
    def missing():
        raise GraphConfigError("NEO4J_PASSWORD is not set")

    monkeypatch.setattr(cli, "open_case_store", missing)
    assert cli.main(["case-delete", "case-u1"]) == 2
    assert capsys.readouterr().err == "error: NEO4J_PASSWORD is not set\n"


def test_case_delete_shows_a_driver_error_by_its_class_only(monkeypatch, capsys):
    fake_case_store(monkeypatch, FailingStore(census=ServiceUnavailable("Couldn't connect")))
    assert cli.main(["case-delete", "case-u1", "--yes"]) == 1
    assert capsys.readouterr().err == "error: the store: ServiceUnavailable\n"


# --- Citation checker step C4: python -m hugin check-citations ------------------------------------


class Checked:
    """A synthetic case stored by a fake-model ingest run in a memory store, its run records
    in the settings' ``ingest_runs_dir``; ``main()`` reads both."""

    def __init__(self, tmp_path: Path, store: MemoryStore) -> None:
        self.runs_dir = tmp_path / "ingest"
        self.case_dir = write_case(tmp_path / "cases")
        self.store = store

    def ingest(self, minutes: int = 0) -> RunResult:
        """One run; ``minutes`` after the first run's start (run ids sort by start)."""
        return asyncio.run(
            ingest(
                load_case(self.case_dir),
                make_provider(FakeModel(*ANSWERS)),
                self.store,
                runs_dir=self.runs_dir,
                clock=lambda: CLOCK + timedelta(minutes=minutes),
            )
        )

    def main(self, *options: str) -> int:
        return cli.main(["check-citations", str(self.case_dir), *options])


@pytest.fixture
def checked(monkeypatch, tmp_path) -> Checked:
    store = MemoryStore()
    checked = Checked(tmp_path, store)
    settings = Settings(
        _env_file=None,
        egress_allow=ALLOWED,
        calllog_dir=tmp_path / "calllog",
        ingest_runs_dir=checked.runs_dir,
    )
    monkeypatch.setattr(cli, "startup", lambda: startup(settings))
    fake_case_store(monkeypatch, store)
    return checked


def test_check_citations_passes_a_stored_case_and_exits_0(checked, capsys):
    first = checked.ingest()
    assert first.stored, first.detail
    assert checked.main() == 0
    captured = capsys.readouterr()
    out = captured.out.splitlines()
    run_id = first.record.run_id
    assert out[0] == f"check-citations {CASE_ID}"
    assert out[1].startswith("stored: ")
    assert out[1].endswith(" ok (100.0%); 8 observations, no drift; 3 computed refs, 3 ok")
    assert out[2:] == [
        "notices: none",
        f"run       {run_id}, model test-model, grid-parser-v1, grid-render-v1",
        f"record    {first.path}",
    ]
    assert captured.err == ""


def test_check_citations_reports_a_planted_error_and_exits_1(checked, capsys):
    """An observation edited in the store (check 6) and a citation moved one code point
    (check 3): both named by ids and codes, no text of the case printed."""
    assert checked.ingest().stored
    model = checked.store.cases[CASE_ID]
    first, *rest = model.observations
    fact, *others = model.facts
    span = fact.citations[0]
    moved = span.model_copy(
        update={"char_start": span.char_start + 1, "char_end": span.char_end + 1}
    )
    checked.store.cases[CASE_ID] = model.model_copy(
        update={
            "observations": (first.model_copy(update={"value": first.value + "0"}), *rest),
            "facts": (fact.model_copy(update={"citations": (moved, *fact.citations[1:])}), *others),
        }
    )
    assert checked.main() == 1
    captured = capsys.readouterr()
    assert f"  {fact.fact_id} #1 p1 not_at_offsets" in captured.out.splitlines()
    assert f"  {first.observation_id} #- g1 observation_drift" in captured.out.splitlines()
    assert "; 8 observations, 1 drifted; " in captured.out
    assert captured.err == f"error: case {CASE_ID}: citations below 100% (2 failures)\n"
    texts = {*STATEMENTS, span.quote, first.value, first.parameter}
    assert [t for t in texts if t in captured.out + captured.err] == []


def test_check_citations_takes_the_latest_run_that_stored_the_case(checked, capsys):
    """A later run refused as ``case_exists`` stored nothing: the default is the run that
    stored the case; that later run named by ``--run`` is refused."""
    first = checked.ingest()
    later = checked.ingest(minutes=1)
    assert (first.stored, later.stored) == (True, False)
    assert later.record.run_id > first.record.run_id
    assert checked.main() == 0
    assert capsys.readouterr().out.splitlines()[-1] == f"record    {first.path}"
    assert checked.main("--run", first.record.run_id) == 0
    capsys.readouterr()
    assert checked.main("--run", later.record.run_id) == 1
    assert capsys.readouterr().err == (
        f"error: run {later.record.run_id} did not store case {CASE_ID}\n"
    )


def test_check_citations_of_a_run_without_a_record_exits_1(checked, capsys):
    assert checked.ingest().stored
    run_id = "20200101T000000Z-000000"
    assert checked.main("--run", run_id) == 1
    path = checked.runs_dir / CASE_ID / f"{run_id}.json"
    assert capsys.readouterr().err == f"error: no run record {path}\n"


def test_check_citations_refuses_what_is_not_a_run_id(checked, capsys):
    with pytest.raises(SystemExit) as exit_:
        checked.main("--run", "../20200101T000000Z-000000")
    assert exit_.value.code == 2
    assert "not a run id" in capsys.readouterr().err


def test_check_citations_without_any_run_exits_1(checked, capsys):
    assert checked.main() == 1
    directory = checked.runs_dir / CASE_ID
    assert capsys.readouterr().err == (
        f"error: no record of a run that stored case {CASE_ID} in {directory}\n"
    )


def test_check_citations_stops_at_a_damaged_record_and_prints_none_of_it(checked, capsys):
    """A newer record that does not read is not passed over: the command stops and shows the
    path and the error count, not the file."""
    assert checked.ingest().stored
    damaged = checked.runs_dir / CASE_ID / "20991231T000000Z-ffffff.json"
    damaged.write_text('{"run_id": "Pacjent zgłasza ból"}', encoding="utf-8")
    assert checked.main() == 1
    err = capsys.readouterr().err
    assert err.startswith(f"error: run record {damaged}: not a valid {RECORD_FORMAT} record (")
    assert "Pacjent" not in err


def test_check_citations_of_a_record_of_another_case_exits_1(checked, capsys):
    first = checked.ingest()
    record = first.record.model_copy(update={"case_id": "case-u9"})
    other = checked.runs_dir / CASE_ID / "20991231T000000Z-ffffff.json"
    other.write_text(record.model_dump_json(), encoding="utf-8")
    assert checked.main() == 1
    assert capsys.readouterr().err == (
        "error: the case model or the run record is of another case\n"
    )


def test_check_citations_of_a_case_not_in_the_store_exits_1(checked, capsys):
    assert checked.ingest().stored
    checked.store.delete(CASE_ID)
    assert checked.main() == 1
    assert capsys.readouterr().err == f"error: no case {CASE_ID} in the store\n"


def test_check_citations_of_a_case_that_does_not_load_exits_1(checked, capsys, tmp_path):
    assert cli.main(["check-citations", str(tmp_path / "no-such-case")]) == 1
    assert capsys.readouterr().err.startswith("error: ")


def test_check_citations_without_the_graph_settings_exits_2(checked, monkeypatch, capsys):
    def missing():
        raise GraphConfigError("NEO4J_PASSWORD is not set")

    monkeypatch.setattr(cli, "open_case_store", missing)
    assert checked.main() == 2
    assert capsys.readouterr().err == "error: NEO4J_PASSWORD is not set\n"


class ReadFails(MemoryStore):
    def read(self, case_id: str):
        raise ServiceUnavailable("Couldn't connect to the store's address")


def test_check_citations_shows_a_driver_error_by_its_class_only(checked, monkeypatch, capsys):
    assert checked.ingest().stored
    fake_case_store(monkeypatch, ReadFails())
    assert checked.main() == 1
    assert capsys.readouterr().err == "error: the store: ServiceUnavailable\n"
