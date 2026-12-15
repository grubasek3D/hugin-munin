"""Second edges of the embedding adapter: an unknown kind of any type, a zero token count for
text that only looks empty, and the total of tokens when batches report usage unevenly."""

import logging

import httpx
import pytest

from hugin.provider import EmbeddingError
from hugin.retrieval import RouterTokenCounter
from tests.test_embeddings import (
    QUERY_PREFIX,
    EmbedServer,
    Opened,
    RecordingCallLog,
    b64,
    make_embedder,
    make_entry,
    placement,
    vector_for,
)

pytestmark = pytest.mark.unit


class Shout(str):
    """A str subclass that is not equal to either kind."""


class Passage(str):
    """A str subclass that is equal to a kind: it is that kind."""


@pytest.mark.parametrize(
    "kind",
    [0, 1, 1.5, True, b"passage", ["passage"], ("query",), object(), Shout("PASSAGE"), "passage "],
)
async def test_a_kind_of_any_other_type_or_spelling_is_a_bad_request_before_any_call(kind):
    server, log = EmbedServer(), RecordingCallLog()
    with pytest.raises(EmbeddingError) as caught:
        await make_embedder(server, calllog=log).embed(["a"], kind)
    assert caught.value.kind == "bad_request"
    assert (server.requests, log.entries) == ([], [])


async def test_a_str_subclass_equal_to_a_kind_gets_that_kinds_prefix():
    server = EmbedServer()
    await make_embedder(server).embed(["a"], Passage("query"))
    assert server.bodies[0]["input"] == [QUERY_PREFIX + "a"]


async def test_a_refused_kind_does_not_hold_the_model_lock():
    embedder = make_embedder(EmbedServer())
    with pytest.raises(EmbeddingError):
        await embedder.embed(["a"], "document")
    assert len((await embedder.embed(["a"], "query")).vectors) == 1


@pytest.mark.parametrize("text", [" ", "\n\t ", "\u200b", "\u00a0", "\ufeff", "\u2063"])
def test_zero_tokens_for_text_that_only_looks_empty_is_refused_naming_the_call(text, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    server = EmbedServer(answers=[httpx.Response(200, json={"tokens": []})])
    opened = Opened(server)
    with pytest.raises(EmbeddingError) as caught:
        RouterTokenCounter(opened).count([text])
    error = caught.value
    assert error.kind == "bad_response"
    (call,) = opened.log.calls
    assert error.call_ids == (call.call_id,)
    assert call.call_id in str(error)
    out, err = capfd.readouterr()
    for place in (str(error), repr(error), repr(error.args), caplog.text, out, err):
        assert repr(text) not in place
        if not text.isspace():  # plain whitespace is in every message; invisible marks are not
            assert text not in place


def test_the_refusal_of_a_zero_count_names_neither_a_text_nor_its_marker(caplog, capfd):
    marker = "ZNACZNIK-LICZNIKA-5519"
    server = EmbedServer(answers=[httpx.Response(200, json={"tokens": [], "echo": marker})])
    with pytest.raises(EmbeddingError) as caught:
        RouterTokenCounter(Opened(server)).count([marker])
    out, err = capfd.readouterr()
    assert marker not in f"{caught.value!s}{caught.value!r}{caplog.text}{out}{err}"


def test_a_refused_zero_is_not_cached_and_the_text_is_asked_again():
    server = EmbedServer(
        answers=[
            httpx.Response(200, json={"tokens": []}),
            httpx.Response(200, json={"tokens": [1, 2]}),
        ]
    )
    opened = Opened(server)
    counter = RouterTokenCounter(opened)
    with pytest.raises(EmbeddingError):
        counter.count(["\u200b"])
    assert counter.count(["\u200b"]) == [2]
    assert len(counter.call_ids) == 2


def test_a_zero_in_the_middle_of_a_list_keeps_the_counts_before_it_and_every_id():
    server = EmbedServer(
        answers=[
            httpx.Response(200, json={"tokens": [1]}),
            httpx.Response(200, json={"tokens": []}),
        ]
    )
    opened = Opened(server)
    counter = RouterTokenCounter(opened)
    with pytest.raises(EmbeddingError):
        counter.count(["a", " ", "c"])
    assert len(counter.call_ids) == 2
    assert len(server.requests) == 2
    assert [call.call_id for call in opened.log.calls] == list(counter.call_ids)


def test_one_token_is_enough_for_whitespace():
    server = EmbedServer(answers=[httpx.Response(200, json={"tokens": [7]})])
    assert RouterTokenCounter(Opened(server)).count([" "]) == [1]


def usage_batches(usages):
    """One answer per usage: a number is ``prompt_tokens``, None is a missing ``usage``."""
    entry = make_entry(placements={"cpu": placement(max_batch=1)})
    answers = []
    for number, usage in enumerate(usages):
        text = QUERY_PREFIX + str(number)
        body = {"data": [{"object": "embedding", "index": 0, "embedding": b64(vector_for(text))}]}
        if usage is not None:
            body["usage"] = {"prompt_tokens": usage}
        answers.append(httpx.Response(200, json=body))
    texts = [str(number) for number in range(len(usages))]
    return make_embedder(EmbedServer(answers=answers), entry), texts


@pytest.mark.parametrize(
    ("usages", "total"),
    [
        ([4], 4),
        ([4, 5, 6], 15),
        ([0, 0], 0),
        ([None], None),
        ([None, None], None),
        ([None, 5], None),
        ([5, None], None),
        ([5, None, 6], None),
        ([5, 6, None], None),
    ],
)
async def test_the_total_of_tokens_is_the_sum_or_unknown_never_partial(usages, total):
    embedder, texts = usage_batches(usages)
    result = await embedder.embed(texts, "query")
    assert len(result.vectors) == len(usages)
    assert result.prompt_tokens == total


async def test_an_empty_usage_object_counts_as_unreported():
    entry = make_entry(placements={"cpu": placement(max_batch=1)})
    texts = ["a", "b"]
    answers = [
        httpx.Response(
            200,
            json={
                "data": [
                    {
                        "object": "embedding",
                        "index": 0,
                        "embedding": b64(vector_for(QUERY_PREFIX + t)),
                    }
                ],
                "usage": usage,
            },
        )
        for t, usage in zip(texts, [{"prompt_tokens": 3}, {}], strict=True)
    ]
    result = await make_embedder(EmbedServer(answers=answers), entry).embed(texts, "query")
    assert result.prompt_tokens is None
