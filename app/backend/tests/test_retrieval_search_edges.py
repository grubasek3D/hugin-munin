"""Edge cases of the retrieval index build, search and commands that the step's own tests leave
open (design note ``tech/retrieval-v1.md`` sections 4.3, 5.4, 9 step 6). Offline: ``unit``."""

import asyncio

import httpx
import pytest

from hugin import __main__ as cli
from hugin.provider import EmbeddingError
from hugin.retrieval import WhitespaceCounter, load_procedures
from hugin.retrieval.canaries import load_canaries
from hugin.retrieval.index import VARIANTS, build_variant, chunk_corpus
from hugin.retrieval.search import Retriever
from hugin.retrieval.store import IndexMismatchError
from tests.retrieval_fakes import FakeEmbedder, FakeStore
from tests.test_embeddings import EmbedServer, make_embedder
from tests.test_retrieval_index import (
    CANARIES,
    PROCEDURES,
    clause_chunks,
    clause_spec,
    fake_embedder,
)

MARKER = "QRYMARK-7f3a9c"


@pytest.fixture(scope="module")
def procedures():
    return load_procedures(PROCEDURES)


@pytest.fixture(scope="module")
def canaries():
    return load_canaries(CANARIES)


@pytest.mark.unit
@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v.name)
def test_chunking_the_corpus_twice_gives_the_same_chunks(procedures, variant):
    """A rebuild of the same variant gives the same chunks (section 5.4: nothing in a build
    depends on the clock or on the order of earlier builds)."""
    a = chunk_corpus(procedures, variant, WhitespaceCounter(), max_input_tokens=512)
    b = chunk_corpus(list(procedures), variant, WhitespaceCounter(), max_input_tokens=512)
    assert a == b


@pytest.mark.unit
def test_a_re_index_that_fails_leaves_the_old_ready_index_ready(procedures, canaries):
    store = FakeStore()
    good = fake_embedder()
    old = asyncio.run(
        build_variant(
            store, good, clause_spec(good, procedures), lambda: clause_chunks(procedures), canaries
        )
    )
    failing = fake_embedder(fail_on_call=1)
    with pytest.raises(EmbeddingError):
        asyncio.run(
            build_variant(
                store,
                failing,
                clause_spec(failing, procedures, engine={"build": "b2"}),
                lambda: clause_chunks(procedures),
                canaries,
            )
        )
    assert store.get_index(old.index.index_id).state == "ready"
    states = sorted(row.state for row in store.rows.values())
    assert states == ["building", "ready"]


@pytest.mark.unit
def test_an_embedding_failure_carries_no_query_text():
    """A server that echoes the input in its error must not put the query into the exception
    (a query is derived from case text: the call log is the only place for it)."""
    echo = httpx.Response(
        400, json={"error": {"type": "exceed_context_size_error", "message": f"input {MARKER}"}}
    )
    embedder = make_embedder(EmbedServer(answers=[echo]))
    with pytest.raises(EmbeddingError) as caught:
        asyncio.run(embedder.embed([f"statement {MARKER}"], "query"))
    exc = caught.value
    chain = []
    while exc is not None:
        chain.append(f"{exc!s} {exc!r} {exc.args}")
        exc = exc.__cause__ or exc.__context__
    assert MARKER not in " ".join(chain)


@pytest.mark.unit
def test_a_refused_query_text_is_never_sent_and_not_in_the_error(procedures, canaries):
    store = FakeStore()
    built = fake_embedder()
    outcome = asyncio.run(
        build_variant(
            store,
            built,
            clause_spec(built, procedures),
            lambda: clause_chunks(procedures),
            canaries,
        )
    )
    other = FakeEmbedder(compat_hash="e" * 64)
    with pytest.raises(IndexMismatchError) as caught:
        asyncio.run(Retriever(store, other).query(outcome.index, [f"statement {MARKER}"]))
    assert other.calls == []
    assert MARKER not in str(caught.value)


@pytest.mark.unit
@pytest.mark.parametrize(
    "argv",
    [
        ["retrieval", "retire"],
        ["retrieval", "retire", "--stale", "--index", "00000000-0000-0000-0000-000000000000"],
        ["retrieval", "retire", "--index", "not-a-uuid"],
        ["retrieval", "build", "--variant", "fixed-999-1", "--allow-evict"],
        ["retrieval"],
    ],
)
def test_the_retrieval_commands_refuse_malformed_arguments(argv, capsys):
    with pytest.raises(SystemExit) as caught:
        cli._parser().parse_args(argv)
    assert caught.value.code == 2
    capsys.readouterr()
