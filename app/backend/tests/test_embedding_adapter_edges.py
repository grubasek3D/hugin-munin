"""Edges of the embedding contract, registry, adapter, lock and counter (design note
``tech/retrieval-v1.md`` 4.1 to 4.5, 3.2, 6.2): the rules read from the accepted design, not
from the implementation. Complements ``test_embeddings.py``; same fakes."""

import asyncio
import copy
import json
import logging
import math
import os
import pickle
import subprocess
import sys
import threading

import httpx
import pytest
from pydantic import HttpUrl, SecretStr, ValidationError

from hugin.core.config import BACKEND_DIR, REPO_ROOT
from hugin.core.egress import AllowList, EgressBlocked
from hugin.provider import (
    MODEL_LOCK,
    EmbedderEntry,
    EmbeddingError,
    ModelEntry,
    config_version,
)
from hugin.provider.openai_compat import OpenAICompatProvider
from hugin.retrieval import RouterTokenCounter, WhitespaceCounter, clause_chunks, load_procedures
from hugin.retrieval.store import embedded_text_sha256, text_sha256
from tests.test_embeddings import (
    DIMS,
    ENDPOINT,
    QUERY_PREFIX,
    VERSION,
    EmbedServer,
    Opened,
    RecordingCallLog,
    b64,
    error_answer,
    make_embedder,
    make_entry,
    placement,
    vector_for,
)

pytestmark = pytest.mark.unit

MARKER = "ZNACZNIK-ZAPYTANIA-7731"


# --- The kind is the adapter's business ------------------------------------------------------


@pytest.mark.parametrize("kind", ["document", "Query", "", None])
async def test_a_kind_other_than_passage_or_query_is_refused_before_any_call(kind):
    """The caller cannot choose a prefix of its own: a kind the adapter does not know is a
    refusal in the contract's own error, not a TypeError from the prefix sum."""
    server, log = EmbedServer(), RecordingCallLog()
    with pytest.raises(EmbeddingError) as caught:
        await make_embedder(server, calllog=log).embed(["a"], kind)
    assert caught.value.kind == "bad_request"
    assert (server.requests, log.entries) == ([], [])


async def test_a_count_carries_no_prefix_whatever_the_entry_says():
    server = EmbedServer()
    await make_embedder(
        server, make_entry(passage_prefix="passage: ", query_prefix="Q: ")
    ).count_tokens("tekst")
    assert json.loads(server.requests[0].content)["content"] == "tekst"


# --- Batches and order ------------------------------------------------------------------------


@pytest.mark.parametrize("max_batch", [1, 3, 32])
@pytest.mark.parametrize("count", [1, 2, 3, 4, 31, 32, 33, 64, 65])
async def test_order_and_batch_sizes_hold_at_every_boundary(max_batch, count):
    entry = make_entry(placements={"cpu": placement(max_batch=max_batch)})
    texts = [f"tekst {n}" for n in range(count)]
    server, log = EmbedServer(), RecordingCallLog()
    result = await make_embedder(server, entry, calllog=log).embed(texts, "query")
    sizes = [len(body["input"]) for body in server.bodies]
    assert sizes == [max_batch] * (count // max_batch) + (
        [count % max_batch] * (count % max_batch > 0)
    )
    assert [t for body in server.bodies for t in body["input"]] == [QUERY_PREFIX + t for t in texts]
    assert result.vectors == tuple(vector_for(QUERY_PREFIX + t) for t in texts)
    assert result.call_ids == tuple(call.call_id for call in log.calls)
    assert len(set(result.call_ids)) == len(sizes)


async def test_a_batch_answered_in_reverse_is_put_back_in_input_order_across_batches():
    entry = make_entry(placements={"cpu": placement(max_batch=2)})
    texts = ["a", "b", "c", "d", "e"]
    server = EmbedServer(mangle=lambda _, data: list(reversed(data)))
    result = await make_embedder(server, entry).embed(texts, "passage")
    assert result.vectors == tuple(vector_for(t) for t in texts)


async def test_two_equal_texts_give_two_vectors():
    result = await make_embedder().embed(["ten sam", "ten sam"], "passage")
    assert len(result.vectors) == 2


# --- The refusals of 4.2 ----------------------------------------------------------------------


def with_data(data):
    return lambda _, __: data


def one_vector(values):
    return {"index": 0, "embedding": b64(values)}


@pytest.mark.parametrize(
    ("mangle", "kind"),
    [
        (with_data([]), "wrong_count"),
        (lambda _, d: [*d, dict(d[0], index=2)], "wrong_count"),
        (lambda _, d: [dict(d[0], index=0), dict(d[1], index=2)], "wrong_count"),
        (lambda _, d: [dict(d[0], index=1), dict(d[1], index=2)], "wrong_count"),
        (lambda _, d: [dict(d[0], index=-1), d[1]], "bad_response"),
        (lambda _, d: [dict(d[0], index=1.0), d[1]], "bad_response"),
        (lambda _, d: [dict(d[0], index=True), d[1]], "bad_response"),
        (lambda _, d: [{"index": 0}, d[1]], "bad_response"),
        (
            lambda _, d: [d[0], dict(d[1], embedding=b64(vector_for("x", DIMS + 1)))],
            "wrong_dimensions",
        ),
        (lambda _, d: [d[0], dict(d[1], embedding=b64([]))], "wrong_dimensions"),
        (lambda _, d: [d[0], dict(d[1], embedding=[0.0] * DIMS)], "not_normalised"),
        (lambda _, d: [d[0], dict(d[1], embedding=b64([float("nan")] * DIMS))], "not_finite"),
        (
            lambda _, d: [d[0], dict(d[1], embedding=b64([-math.inf] + [0.0] * (DIMS - 1)))],
            "not_finite",
        ),
    ],
)
async def test_each_malformed_answer_has_its_own_kind(mangle, kind):
    log = RecordingCallLog()
    with pytest.raises(EmbeddingError) as caught:
        await make_embedder(EmbedServer(mangle=mangle), calllog=log).embed(["a", "b"], "passage")
    assert caught.value.kind == kind
    assert caught.value.call_ids == tuple(call.call_id for call in log.calls)


def scaled(factor):
    def mangle(_, data):
        data[1]["embedding"] = b64([value * factor for value in vector_for("x")])
        return data

    return mangle


@pytest.mark.parametrize(
    ("factor", "accepted"),
    [(1.0005, True), (0.9995, True), (1.002, False), (0.998, False), (0.5, False), (2.0, False)],
)
async def test_the_norm_tolerance_is_a_thousandth_either_side_of_one(factor, accepted):
    run = make_embedder(EmbedServer(mangle=scaled(factor))).embed(["a", "b"], "passage")
    if accepted:
        assert len((await run).vectors) == 2
    else:
        with pytest.raises(EmbeddingError) as caught:
            await run
        assert caught.value.kind == "not_normalised"


async def test_the_norm_of_every_vector_is_checked_not_only_the_first_or_last():
    def middle(_, data):
        data[1]["embedding"] = b64([value * 3 for value in vector_for("x")])
        return data

    with pytest.raises(EmbeddingError, match="text 1") as caught:
        await make_embedder(EmbedServer(mangle=middle)).embed(["a", "b", "c"], "passage")
    assert caught.value.kind == "not_normalised"


async def test_an_entry_with_no_normalisation_accepts_what_the_server_sends():
    def long_vectors(_, data):
        for item in data:
            item["embedding"] = b64([5.0] + [0.0] * (DIMS - 1))
        return data

    entry = make_entry(normalisation="none")
    result = await make_embedder(EmbedServer(mangle=long_vectors), entry).embed(["a"], "passage")
    assert result.vectors[0][0] == 5.0


@pytest.mark.parametrize(
    "answer",
    [
        error_answer(
            400, {"type": "exceed_context_size_error", "message": "x", "n_prompt_tokens": 7680}
        ),
        error_answer(
            400, {"type": "invalid_request_error", "message": "input is too large to process"}
        ),
        error_answer(
            413, {"type": "x", "message": "the request exceeds the available context size"}
        ),
    ],
)
async def test_the_servers_input_too_large_error_is_input_too_long_with_its_status(answer):
    with pytest.raises(EmbeddingError) as caught:
        await make_embedder(EmbedServer(answers=[answer])).embed(["a"], "passage")
    assert caught.value.kind == "input_too_long"
    assert caught.value.status == answer.status_code


@pytest.mark.parametrize(
    ("kind", "answer"),
    [
        (
            "input_too_long",
            error_answer(400, {"type": "exceed_context_size_error", "message": "m"}),
        ),
        ("http_status", error_answer(503, {"type": "unavailable_error", "message": "m"})),
        ("timeout", httpx.ReadTimeout("slow")),
        ("unreachable", httpx.ConnectError("refused")),
        ("bad_response", httpx.Response(200, content=b"nonsense")),
        ("wrong_count", httpx.Response(200, json={"data": []})),
    ],
)
async def test_an_error_in_a_later_batch_names_the_batch_before_it_and_the_failed_one_last(
    kind, answer
):
    """P10 for embeddings: the error carries every call's id, in order, the failed one last."""
    entry = make_entry(placements={"cpu": placement(max_batch=1)})
    good = httpx.Response(
        200, json={"data": [{"index": 0, "embedding": b64(vector_for("a"))}], "usage": {}}
    )
    log = RecordingCallLog()
    server = EmbedServer(answers=[good, answer])
    with pytest.raises(EmbeddingError) as caught:
        await make_embedder(server, entry, calllog=log).embed(["a", "b"], "passage")
    assert caught.value.kind == kind
    assert len(caught.value.call_ids) == 2
    assert caught.value.call_ids == tuple(call.call_id for call in log.calls)
    assert caught.value.call_id == log.calls[-1].call_id
    assert log.calls[0].outcome.status == "ok"
    # The id is in the message the app prints.
    assert caught.value.call_ids[-1] in str(caught.value)


async def test_the_error_kept_from_a_real_failed_call_survives_copy_and_pickle():
    """The transport sets ``call_ids`` after the error is built; a rebuild must keep them."""
    with pytest.raises(EmbeddingError) as caught:
        await make_embedder(
            EmbedServer(answers=[error_answer(500, {"type": "server_error", "message": "m"})])
        ).embed(["a"], "passage")
    error = caught.value
    assert error.call_ids
    assert error.status == 500
    for again in (copy.copy(error), copy.deepcopy(error), pickle.loads(pickle.dumps(error))):  # noqa: S301
        assert (again.kind, again.call_ids, again.status) == (error.kind, error.call_ids, 500)
        assert str(again) == str(error)


# --- The call log: before the send ------------------------------------------------------------


class OrderLog(RecordingCallLog):
    """Notes how many requests the server had seen when each entry was stored."""

    def __init__(self, server):
        super().__init__()
        self.server = server
        self.seen: list[tuple[str, int]] = []

    async def append(self, entry):
        self.seen.append((entry.entry, len(self.server.requests)))
        await super().append(entry)


async def test_every_request_entry_is_stored_before_its_request_is_sent():
    server = EmbedServer()
    log = OrderLog(server)
    entry = make_entry(placements={"cpu": placement(max_batch=2)})
    embedder = make_embedder(server, entry, calllog=log)
    await embedder.embed(["a", "b", "c"], "passage")
    await embedder.count_tokens("d")
    # Batch 1: request stored with 0 requests seen, outcome with 1; and so on.
    assert log.seen == [
        ("request", 0),
        ("outcome", 1),
        ("request", 1),
        ("outcome", 2),
        ("request", 2),
        ("outcome", 3),
    ]


async def test_the_request_entry_holds_the_bytes_sent_and_the_outcome_those_received():
    server, log = EmbedServer(), RecordingCallLog()
    await make_embedder(server, calllog=log).embed([MARKER], "query")
    (call,) = log.calls
    assert MARKER in call.request.body.text
    assert call.request.body.raw() == server.requests[0].content
    assert call.outcome.body is not None
    assert json.loads(call.outcome.body.text)["data"][0]["embedding"]


# --- Egress, as for chat ----------------------------------------------------------------------


def chat_provider(allow):
    return OpenAICompatProvider(
        ModelEntry(
            id="chat",
            served_name="chat",
            endpoint=ENDPOINT,
            context_window=4096,
            adapter="openai_compat",
            modes=("chat",),
        ),
        config_version=VERSION,
        allow=allow,
        calllog=RecordingCallLog(),
        transport=httpx.MockTransport(EmbedServer()),
    )


@pytest.mark.parametrize("allow", [["127.0.0.1:9999"], ["10.0.0.1:8081"], ["unix:/run/x.sock"], []])
def test_an_address_off_the_allow_list_is_refused_for_the_embedder_as_for_chat(allow):
    allowed = AllowList.parse(allow)
    with pytest.raises(EgressBlocked) as chat:
        chat_provider(allowed)
    with pytest.raises(EgressBlocked) as embed:
        make_embedder(allow=allowed)
    assert (embed.value.event, embed.value.target) == (chat.value.event, chat.value.target)


def test_a_socket_address_off_the_allow_list_is_refused():
    entry = make_entry(placements={"cpu": placement(endpoint=None, socket="/run/router.sock")})
    with pytest.raises(EgressBlocked):
        make_embedder(entry=entry, allow=AllowList.parse(["unix:/run/other.sock"]))
    make_embedder(entry=entry, allow=AllowList.parse(["unix:/run/router.sock"]))


async def test_an_address_off_the_allow_list_leaves_no_call_log_entry_and_no_request():
    log, server = RecordingCallLog(), EmbedServer()
    with pytest.raises(EgressBlocked):
        make_embedder(server, calllog=log, allow=AllowList.parse([]))
    assert (log.entries, server.requests) == ([], [])


# --- A query's text, and the key, stay out of everything but the call log -------------------


def leaks(caught, caplog, capfd):
    """Every place a text could surface: the error, its chain, the logs, the streams."""
    out, err = capfd.readouterr()
    error = caught.value
    seen = [str(error), repr(error), repr(error.args), caplog.text, out, err]
    cause = error.__cause__
    while cause is not None:
        seen.append(str(cause))
        cause = cause.__cause__
    return [text for text in seen if MARKER in text]


@pytest.mark.parametrize(
    "answer",
    [
        error_answer(
            400, {"type": "exceed_context_size_error", "message": f"input {MARKER} too large"}
        ),
        error_answer(500, {"type": "server_error", "message": f"failed on {MARKER}"}),
        httpx.Response(200, json={"data": [], "echo": MARKER}),
        httpx.Response(200, json={"data": [{"index": 0, "embedding": MARKER}]}),
    ],
)
async def test_a_query_echoed_by_the_server_or_a_transport_error_reaches_no_error_and_no_log(
    answer, caplog, capfd
):
    caplog.set_level(logging.DEBUG)
    log = RecordingCallLog()
    with pytest.raises(EmbeddingError) as caught:
        await make_embedder(EmbedServer(answers=[answer]), calllog=log).embed([MARKER], "query")
    assert leaks(caught, caplog, capfd) == []
    assert MARKER in log.calls[0].request.body.text


async def test_a_query_that_goes_well_reaches_no_application_log(caplog, capfd):
    caplog.set_level(logging.DEBUG)
    embedder = make_embedder()
    await embedder.embed([MARKER], "query")
    await embedder.count_tokens(MARKER)
    out, err = capfd.readouterr()
    assert MARKER not in caplog.text + out + err
    assert "model call" in caplog.text  # the log names the call, not the content


async def test_a_refused_vector_names_a_position_never_the_query(caplog, capfd):
    caplog.set_level(logging.DEBUG)
    with pytest.raises(EmbeddingError) as caught:
        await make_embedder(EmbedServer(mangle=scaled(2.0))).embed(["x", MARKER], "query")
    assert leaks(caught, caplog, capfd) == []


async def test_an_empty_or_surrogate_text_refusal_does_not_quote_the_text(caplog, capfd):
    caplog.set_level(logging.DEBUG)
    with pytest.raises(EmbeddingError) as caught:
        await make_embedder().embed([MARKER + "\ud800"], "query")
    assert leaks(caught, caplog, capfd) == []


async def test_the_key_is_in_the_header_only():
    secret = "sk-test-0123456789"  # noqa: S105  # pragma: allowlist secret
    server, log = EmbedServer(), RecordingCallLog()
    embedder = make_embedder(server, calllog=log, key=SecretStr(secret))
    await embedder.embed(["a"], "passage")
    await embedder.count_tokens("a")
    assert all(r.headers["Authorization"] == f"Bearer {secret}" for r in server.requests)
    dumped = "".join(entry.model_dump_json() for entry in log.entries)
    assert secret not in dumped
    assert secret not in repr(embedder.__dict__)


# --- The registry -----------------------------------------------------------------------------


def every_field(entry):
    """(label, entry with that one field changed): identity, query side and serving."""
    changes = {
        "id": "other",
        "revision": "owner/other@" + "9" * 40,
        "file_sha256": "9" * 64,
        "quant": "F16",
        "dimensions": 16,
        "pooling": "mean",
        "normalisation": "none",
        "passage_prefix": "p: ",
        "max_input_tokens": 100,
        "query_prefix": "other: ",
        "file": "other.gguf",
    }
    for name, value in changes.items():
        yield name, entry.model_copy(update={name: value})
    for field, value in {
        "served_name": "renamed",
        "key_ref": "OTHER_KEY",
        "max_batch": 7,
        "connect_timeout_s": 9.0,
        "read_timeout_s": 9.0,
        "endpoint": HttpUrl("http://127.0.0.1:9000/v1"),
    }.items():
        where = entry.placements["cpu"].model_copy(update={field: value})
        yield (
            f"cpu.{field}",
            entry.model_copy(update={"placements": {**entry.placements, "cpu": where}}),
        )
    gpu = entry.placements["gpu"].model_copy(update={"served_name": "renamed"})
    yield (
        "gpu.served_name",
        entry.model_copy(update={"placements": {**entry.placements, "gpu": gpu}}),
    )
    yield "no gpu", entry.model_copy(update={"placements": {"cpu": entry.placements["cpu"]}})


def test_the_config_version_moves_with_every_single_field():
    entry = make_entry()
    base = config_version(entry)
    versions = {label: config_version(changed) for label, changed in every_field(entry)}
    assert base not in versions.values(), [k for k, v in versions.items() if v == base]
    assert len(set(versions.values())) == len(versions)


def test_the_config_version_ignores_the_order_the_placements_were_written_in():
    forward = make_entry(placements={"cpu": placement(), "gpu": placement(served_name="g")})
    backward = make_entry(placements={"gpu": placement(served_name="g"), "cpu": placement()})
    assert config_version(forward) == config_version(backward)


def test_an_entry_is_frozen():
    entry = make_entry()
    with pytest.raises(ValidationError):
        entry.dimensions = 5
    with pytest.raises(ValidationError):
        entry.placements["cpu"].max_batch = 5


def test_the_embedder_entry_is_the_one_type_the_registry_validates():
    assert EmbedderEntry.model_config["extra"] == "forbid"
    assert EmbedderEntry.model_config["frozen"] is True


# --- The in-process lock ----------------------------------------------------------------------


class SlowOutcomeLog(RecordingCallLog):
    """The outcome entry takes a while to store: a second call must still wait for it."""

    async def append(self, entry):
        if entry.entry == "outcome":
            await asyncio.sleep(0.02)
        await super().append(entry)


async def test_the_lock_is_held_until_the_outcome_is_stored():
    server, log = EmbedServer(), SlowOutcomeLog()
    first, second = (
        make_embedder(server, calllog=log),
        make_embedder(server, make_entry(), where="gpu", calllog=log),
    )
    await asyncio.gather(first.embed(["a"], "passage"), second.count_tokens("b"))
    assert [entry.entry for entry in log.entries] == ["request", "outcome"] * 2


async def test_the_cpu_and_the_gpu_placement_share_one_lock():
    server = EmbedServer(delay=0.01)
    cpu, gpu = make_embedder(server, where="cpu"), make_embedder(server, where="gpu")
    await asyncio.gather(
        cpu.embed(["a"], "passage"), gpu.embed(["b"], "passage"), cpu.embed(["c"], "query")
    )
    assert server.most_in_flight == 1


async def test_a_call_cancelled_in_flight_is_recorded_and_frees_the_lock():
    server, log = EmbedServer(delay=5), RecordingCallLog()
    task = asyncio.create_task(make_embedder(server, calllog=log).embed(["a"], "passage"))
    await asyncio.sleep(0.05)
    assert MODEL_LOCK.locked()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not MODEL_LOCK.locked()
    (call,) = log.calls
    assert call.outcome.status == "cancelled"


async def test_a_counter_on_another_thread_waits_for_an_embedding_in_flight():
    server = EmbedServer(delay=0.05)
    opened = Opened(server)
    counter = RouterTokenCounter(opened)
    embedding = asyncio.create_task(make_embedder(server).embed(["a"], "passage"))
    await asyncio.sleep(0.01)
    assert await asyncio.to_thread(counter.count, ["jeden dwa"]) == [2]
    await embedding
    assert server.most_in_flight == 1
    kinds = [r.url.path for r in server.requests]
    assert kinds == ["/v1/embeddings", "/tokenize"]


async def test_two_threads_counting_at_once_never_overlap_on_the_router():
    server = EmbedServer(delay=0.01)
    results = []

    def count(words):
        results.append(RouterTokenCounter(Opened(server)).count([words]))

    threads = [threading.Thread(target=count, args=(f"{'w ' * n}",)) for n in (1, 2, 3, 4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        await asyncio.to_thread(thread.join, 10)
    assert sorted(results) == [[1], [2], [3], [4]]
    assert server.most_in_flight == 1


# --- The real counter -------------------------------------------------------------------------


def test_the_counter_gives_one_count_per_text_in_the_order_asked():
    opened = Opened()
    texts = ["a b c", "x", "d e", "x", "f g h i"]
    assert RouterTokenCounter(opened).count(texts) == [3, 1, 2, 1, 4]


def test_an_empty_list_is_counted_without_opening_a_provider_or_a_call():
    opened = Opened()
    assert RouterTokenCounter(opened).count([]) == []
    assert opened.providers == []
    assert opened.log.entries == []


def test_every_count_is_a_logged_call_whose_id_the_counter_keeps():
    opened = Opened()
    counter = RouterTokenCounter(opened)
    counter.count(["a", "b c"])
    ids = [call.call_id for call in opened.log.calls]
    assert list(counter.call_ids) == ids
    assert len(ids) == 2
    assert {call.request.operation for call in opened.log.calls} == {"tokenize"}
    assert {call.request.model_id for call in opened.log.calls} == {"test-embedder"}


def test_the_counter_counts_with_the_served_name_of_the_placement_it_was_opened_on():
    server = EmbedServer()
    counter = RouterTokenCounter(lambda: make_embedder(server, where="gpu"))
    counter.count(["a"])
    assert json.loads(server.requests[0].content)["model"] == "embed-gpu"


def test_a_server_that_counts_no_tokens_in_a_non_empty_text_is_not_believed():
    """TokenCounter promises a positive count for any non-empty text; a chunker that takes a
    zero for a word would put the whole document in one window. The counter must refuse."""
    server = EmbedServer(answers=[httpx.Response(200, json={"tokens": []})])
    with pytest.raises(EmbeddingError):
        RouterTokenCounter(Opened(server)).count(["niepusty tekst"])


def test_a_provider_that_cannot_be_opened_is_the_counters_error_too():
    def refuse():
        raise EgressBlocked("provider.address", "10.0.0.1:1")

    with pytest.raises(EgressBlocked):
        RouterTokenCounter(refuse).count(["a"])


def test_counts_made_before_a_failure_are_kept_and_not_asked_again():
    server = EmbedServer(
        answers=[
            httpx.Response(200, json={"tokens": [1, 2]}),
            httpx.Response(500, json={"error": {"type": "server_error"}}),
            httpx.Response(200, json={"tokens": [1, 2, 3]}),
        ]
    )
    counter = RouterTokenCounter(Opened(server))
    with pytest.raises(EmbeddingError):
        counter.count(["a", "b"])
    assert counter.count(["a", "b"]) == [2, 3]
    assert [json.loads(r.content)["content"] for r in server.requests] == ["a", "b", "b"]


# --- The guard --------------------------------------------------------------------------------


def run_cli(*args, env=None):
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "hugin", *args],
        cwd=BACKEND_DIR,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, **(env or {})},
        check=False,
    )


def test_embed_ping_without_the_flag_refuses_even_when_the_configuration_is_broken():
    done = run_cli(
        "embed-ping",
        env={
            "HUGIN_EMBEDDER_REGISTRY_PATH": "/nonexistent/x.toml",
            "HUGIN_EMBED_BUILD_PLACEMENT": "tpu",
        },
    )
    assert done.returncode != 0
    assert done.stderr.startswith("refused:")
    assert "--allow-evict" in done.stderr


def test_the_environment_does_not_stand_in_for_the_flag():
    done = run_cli("embed-ping", env={"HUGIN_ALLOW_EVICT": "1"})
    assert done.returncode != 0
    assert done.stderr.startswith("refused:")


def test_the_flag_is_listed_in_the_help():
    assert "--allow-evict" in run_cli("embed-ping", "--help").stdout


def test_the_chat_ping_needs_no_flag():
    assert "--allow-evict" not in run_cli("ping", "--help").stdout


# --- Where this meets the store ---------------------------------------------------------------


@pytest.mark.parametrize("passage_prefix", ["", "passage: "])
async def test_the_string_sent_for_a_passage_is_the_one_the_store_hashes(passage_prefix):
    """Every chunk of the corpus, text as written (Polish letters, line breaks): the string in
    the request hashes to the chunk's ``embed_sha256``."""

    chunks = [
        chunk
        for procedure in load_procedures(REPO_ROOT / "testdata" / "procedures")
        for chunk in clause_chunks(procedure, WhitespaceCounter())
    ]
    texts = [chunk.embed_text for chunk in chunks]
    server = EmbedServer()
    entry = make_entry(passage_prefix=passage_prefix)
    result = await make_embedder(server, entry).embed(texts, "passage")
    sent = [text for body in server.bodies for text in body["input"]]
    assert [text_sha256(text) for text in sent] == [
        embedded_text_sha256(passage_prefix, text) for text in texts
    ]
    assert len(result.vectors) == len(texts) > 0
