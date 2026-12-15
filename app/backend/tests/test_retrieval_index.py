"""Retrieval step 6: the canaries, the index build and re-index, the search with its refusal,
the agreement check and the ``retrieval`` commands (design note ``tech/retrieval-v1.md`` sections
4.4 to 4.6, 5.2 to 5.4, 9 step 6).

``unit`` tests run on ``tests/retrieval_fakes.py`` (an embedder with no server, a store in
memory with the real store's refusals) and on the adapter behind an ``httpx.MockTransport``.
The ``integration`` tests at the end run the same build, search and check on Postgres as
``hugin_app`` in a scratch schema, and the database half of the canary test; run them in the
jail with ``scripts/test-retrieval-store.sh -q tests/test_retrieval_index.py``.
"""

import asyncio
import io
import json
import logging
import re
import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from psycopg import sql
from pydantic import SecretStr

from hugin import __main__ as cli
from hugin.calllog import JsonlCallLog
from hugin.core.config import REPO_ROOT, Settings
from hugin.core.startup import startup
from hugin.provider import EmbeddingError, compat_hash
from hugin.provider.embeddings import ENGINE_ARGS, OpenAICompatEmbedder
from hugin.retrieval import WhitespaceCounter, load_procedures
from hugin.retrieval import commands as commands_module
from hugin.retrieval.canaries import CanaryError, embed_canaries, load_canaries
from hugin.retrieval.canary_check import (
    AGREEMENT_LEVEL,
    MARGIN,
    MEASURED_WORST,
    ORDER_TOP,
    AgreementError,
    check_agreement,
    compare,
    cosine,
    require_agreement,
)
from hugin.retrieval.index import (
    BUILD_BATCH,
    VARIANTS,
    build_index,
    build_variant,
    chunk_corpus,
    corpus_sha256,
    index_spec,
    same_spec,
    variant_named,
    variant_of,
)
from hugin.retrieval.search import Retriever, check_embedder, check_queries
from hugin.retrieval.store import (
    IndexMismatchError,
    IndexStateError,
    RetrievalStoreError,
    connect,
    connect_admin,
    embedded_text_sha256,
)
from tests.retrieval_fakes import (
    DIMS,
    EMBEDDER,
    ENGINE,
    QUERY_PREFIX,
    FakeEmbedder,
    FakeStore,
    unit_vector,
)
from tests.test_embeddings import (
    ALLOW,
    EmbedServer,
    RecordingCallLog,
    b64,
    make_embedder,
    make_entry,
)
from tests.test_retrieval_store import TABLES, Live, admin_url, apply_migration

CANARIES = REPO_ROOT / "testdata" / "retrieval" / "canaries.yaml"
PROCEDURES = REPO_ROOT / "testdata" / "procedures"
CASES = REPO_ROOT / "testdata" / "cases"
PARAPHRASES = REPO_ROOT / "testdata" / "retrieval" / "paraphrases.yaml"
N_CLAUSES = 125


@pytest.fixture(scope="module")
def procedures():
    return load_procedures(PROCEDURES)


@pytest.fixture(scope="module")
def canaries():
    return load_canaries(CANARIES)


def fake_entry(**changes):
    """A registry entry whose compatibility hash the fake embedder then carries."""
    return make_entry(id=EMBEDDER, dimensions=DIMS, query_prefix=QUERY_PREFIX, **changes)


def fake_embedder(entry=None, **changes):
    entry = entry or fake_entry()
    return FakeEmbedder(compat_hash=compat_hash(entry), **changes)


def clause_spec(embedder, procedures, *, variant="clause-title_section", engine=ENGINE):
    return index_spec(
        fake_entry(), embedder, variant_named(variant), corpus_sha256(procedures), engine
    )


def clause_chunks(procedures, variant="clause-title_section"):
    return chunk_corpus(
        procedures, variant_named(variant), WhitespaceCounter(), max_input_tokens=512
    )


def build(store, embedder, procedures, canaries, variant="clause-title_section", **kw):
    spec = clause_spec(embedder, procedures, variant=variant)
    chunks = clause_chunks(procedures, variant)
    return asyncio.run(build_index(store, embedder, spec, chunks, canaries, **kw))


# --- The canaries ------------------------------------------------------------------------------


@pytest.mark.unit
def test_the_canary_file_holds_four_clause_texts_and_four_queries_numbered_in_order(canaries):
    assert [canary.number for canary in canaries] == list(range(8))
    assert [canary.kind for canary in canaries] == ["passage"] * 4 + ["query"] * 4


@pytest.mark.unit
def test_each_clause_canary_is_its_source_clause_verbatim(canaries, procedures):
    bodies = {clause.id: clause.body for p in procedures for clause in p.clauses}
    for canary in canaries:
        if canary.kind == "passage":
            assert bodies[canary.source] == canary.text, canary.number


@pytest.mark.unit
def test_no_query_canary_comes_from_a_case_or_the_paraphrase_set(canaries):
    """Section 4.6: invented sentences, none from a case. A case's sources and key, and the
    paraphrase queries, must not hold any of them, nor any of their clauses."""
    texts = [path.read_text(encoding="utf-8") for path in CASES.rglob("*") if path.is_file()]
    texts.append(PARAPHRASES.read_text(encoding="utf-8"))
    for canary in canaries:
        if canary.kind == "query":
            for part in re.split(r"[,.]\s*", canary.text):
                if len(part) > 15:
                    assert not [t for t in texts if part in t], (canary.number, part)


CANARY_ROWS = [
    {"number": n, "kind": "passage", "source": f"X.{n}", "text": f"clause {n}"} for n in range(4)
] + [{"number": n, "kind": "query", "text": f"query {n}"} for n in range(4, 8)]


def write_canaries(tmp_path, rows):
    path = tmp_path / "canaries.yaml"
    path.write_text(json.dumps({"canaries": rows}), encoding="utf-8")
    return path


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (CANARY_ROWS[:7], "of kind query, not 4"),
        (CANARY_ROWS[1:] + CANARY_ROWS[:1], "numbered"),
        ([{**CANARY_ROWS[0], "source": None}, *CANARY_ROWS[1:]], "names its source"),
        ([*CANARY_ROWS[:4], {**CANARY_ROWS[4], "source": "X.9"}, *CANARY_ROWS[5:]], "source"),
        ([*CANARY_ROWS[:7], {**CANARY_ROWS[7], "text": "query 6"}], "same text"),
        ([*CANARY_ROWS[:7], {**CANARY_ROWS[7], "text": " query 7"}], "white space"),
        ([*CANARY_ROWS[:7], {**CANARY_ROWS[7], "kind": "other"}], "kind"),
        ([*CANARY_ROWS[:7], {**CANARY_ROWS[7], "extra": 1}], "extra"),
    ],
)
def test_a_canary_file_that_is_not_what_section_4_6_asks_for_is_refused(tmp_path, rows, message):
    with pytest.raises(CanaryError, match=message):
        load_canaries(write_canaries(tmp_path, rows))


@pytest.mark.unit
def test_a_missing_huge_or_broken_canary_file_is_refused(tmp_path):
    with pytest.raises(CanaryError, match="canary file"):
        load_canaries(tmp_path / "none.yaml")
    huge = tmp_path / "huge.yaml"
    huge.write_text("#" * 70_000)
    with pytest.raises(CanaryError, match="over"):
        load_canaries(huge)
    broken = tmp_path / "broken.yaml"
    broken.write_text("canaries: [\n")
    with pytest.raises(CanaryError, match="canary file"):
        load_canaries(broken)


@pytest.mark.unit
async def test_canary_vectors_carry_the_hash_of_the_string_embedded_prefix_included(canaries):
    embedder = FakeEmbedder()
    vectors = await embed_canaries(embedder, canaries)
    assert [vector.text_no for vector in vectors] == list(range(8))
    assert [kind for kind, _ in embedder.calls] == ["passage", "query"]
    for canary, vector in zip(canaries, vectors, strict=True):
        assert vector.text_sha256 == embedded_text_sha256(embedder.prefix(canary.kind), canary.text)
    assert vectors[4].text_sha256 != embedded_text_sha256("", canaries[4].text)


# --- The engine as the server reports it -------------------------------------------------------

ROUTER_ARGS = [
    "--embeddings", "--host", "127.0.0.1", "--port", "41234", "--alias", "embed-cpu",
    "--model", "/somewhere/model.gguf", "--api-key", "not-recorded", "--pooling", "last",
    "--threads", "8", "--device", "none", "--flash-attn", "on", "--n-gpu-layers", "0",
]  # fmt: skip


def describing_server(models=None, props=None):
    """A fake router whose GETs answer ``/props`` and ``/v1/models``."""
    server = EmbedServer()
    plain = server.__call__

    async def answer(request):
        if request.method == "GET":
            server.requests.append(request)
        if request.method == "GET" and request.url.path == "/props":
            return props or httpx.Response(200, json={"build_info": "b10470-34af94cd9"})
        if request.method == "GET" and request.url.path == "/v1/models":
            return models or httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "other", "status": {"value": "loaded", "args": ["--threads", "2"]}},
                        {"id": "embed-cpu", "status": {"value": "sleeping", "args": ROUTER_ARGS}},
                    ]
                },
            )
        return await plain(request)

    return server, answer


@pytest.mark.unit
async def test_the_engine_is_the_servers_build_and_the_presets_arguments_of_the_allow_list():
    server, answer = describing_server()
    calllog = RecordingCallLog()
    embedder = make_embedder(answer, calllog=calllog)
    engine = await embedder.engine()
    await embedder.aclose()
    assert engine == {
        "build": "b10470-34af94cd9",
        "served_name": "embed-cpu",
        "args": {
            "--embeddings": True,
            "--pooling": "last",
            "--threads": "8",
            "--device": "none",
            "--flash-attn": "on",
            "--n-gpu-layers": "0",
        },
    }
    assert set(engine["args"]) <= ENGINE_ARGS
    assert "not-recorded" not in json.dumps(engine)
    assert "/somewhere" not in json.dumps(engine)
    # Two reads with no body: no text sent, no model call in the call log.
    assert [(r.method, r.url.path, r.content) for r in server.requests] == [
        ("GET", "/props", b""),
        ("GET", "/v1/models", b""),
    ]
    assert calllog.entries == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("models", "props", "kind"),
    [
        (httpx.Response(200, json={"data": [{"id": "other"}]}), None, "bad_response"),
        (None, httpx.Response(200, json={"role": "router"}), "bad_response"),
        (None, httpx.Response(200, text="not json"), "bad_response"),
        (None, httpx.Response(500, json={"error": {"type": "server_error"}}), "http_status"),
    ],
)
async def test_an_engine_the_server_does_not_describe_is_an_embedding_error(models, props, kind):
    _, answer = describing_server(models, props)
    embedder = make_embedder(answer)
    with pytest.raises(EmbeddingError) as caught:
        await embedder.engine()
    await embedder.aclose()
    assert caught.value.kind == kind


@pytest.mark.unit
async def test_a_plain_server_that_lists_no_arguments_gives_an_engine_without_them():
    models = httpx.Response(200, json={"data": [{"id": "embed-cpu"}]})
    _, answer = describing_server(models)
    embedder = make_embedder(answer)
    engine = await embedder.engine()
    await embedder.aclose()
    assert engine["args"] == {}


# --- Variants, corpus, spec --------------------------------------------------------------------


@pytest.mark.unit
def test_the_four_variants_of_the_decision():
    assert [(v.name, v.chunker, dict(v.params)) for v in VARIANTS] == [
        ("clause-title_section", "clause", {"context": "title_section"}),
        ("clause-none", "clause", {"context": "none"}),
        ("fixed-64-16", "fixed", {"size": 64, "overlap": 16}),
        ("fixed-128-32", "fixed", {"size": 128, "overlap": 32}),
    ]
    with pytest.raises(ValueError, match="no chunker variant"):
        variant_named("fixed-256-64")


@pytest.mark.unit
def test_the_corpus_hash_follows_every_file_and_not_their_order(procedures):
    digest = corpus_sha256(procedures)
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert corpus_sha256(list(reversed(procedures))) == digest
    changed = [replace(procedures[0], text=procedures[0].text + " "), *procedures[1:]]
    assert corpus_sha256(changed) != digest
    assert corpus_sha256(procedures[1:]) != digest


@pytest.mark.unit
@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v.name)
def test_each_variant_chunks_the_whole_corpus_with_unique_keys(procedures, variant):
    chunks = chunk_corpus(procedures, variant, WhitespaceCounter(), max_input_tokens=512)
    keys = {(chunk.doc_code, chunk.chunk_no) for chunk in chunks}
    assert len(keys) == len(chunks)
    assert {chunk.doc_code for chunk in chunks} == {p.code for p in procedures}
    if variant.chunker == "clause":
        assert len(chunks) == N_CLAUSES
    else:
        assert max(chunk.n_tokens for chunk in chunks) <= variant.params["size"]


@pytest.mark.unit
def test_the_spec_records_identity_query_prefix_variant_corpus_placement_and_engine(procedures):
    entry = fake_entry()
    embedder = fake_embedder(entry)
    spec = clause_spec(embedder, procedures, variant="fixed-64-16")
    assert spec.embedder_id == EMBEDDER
    assert spec.compat_hash == compat_hash(entry)
    assert spec.identity == entry.identity()
    assert spec.query_prefix == QUERY_PREFIX
    assert (spec.chunker, dict(spec.chunker_params)) == ("fixed", {"size": 64, "overlap": 16})
    assert spec.corpus_sha256 == corpus_sha256(procedures)
    assert (spec.placement, dict(spec.engine), spec.dims) == ("gpu", ENGINE, DIMS)
    assert variant_of(spec) == variant_named("fixed-64-16")


@pytest.mark.unit
def test_the_spec_refuses_an_entry_that_is_not_the_embedders(procedures):
    embedder = fake_embedder(fake_entry(file_sha256="9" * 64))
    with pytest.raises(IndexMismatchError, match="not the configuration"):
        clause_spec(embedder, procedures)


@pytest.mark.unit
def test_two_specs_are_the_same_build_only_when_every_field_is(procedures):
    spec = clause_spec(fake_embedder(), procedures)
    assert same_spec(spec, replace(spec, engine=json.loads(json.dumps(dict(spec.engine)))))
    for change in (
        {"engine": {**ENGINE, "build": "b2"}},
        {"corpus_sha256": "e" * 64},
        {"placement": "cpu"},
        {"query_prefix": "other"},
        {"chunker_params": {"context": "none"}},
        {"compat_hash": "f" * 64},
    ):
        assert not same_spec(spec, replace(spec, **change)), change


# --- The build ---------------------------------------------------------------------------------


class Clock:
    def __init__(self, step=0.25):
        self.now = 0.0
        self.step = step

    def __call__(self):
        self.now += self.step
        return self.now


@pytest.mark.unit
def test_a_build_stores_chunks_vectors_and_canaries_in_batches_and_is_ready_last(
    procedures, canaries
):
    store, embedder = FakeStore(), fake_embedder()
    row = build(store, embedder, procedures, canaries, clock=Clock())
    batches = -(-N_CLAUSES // BUILD_BATCH)
    assert store.calls == [
        "create_index",
        *["add_chunks"] * batches,
        "add_canaries",
        "mark_ready",
    ]
    assert [kind for kind, _ in embedder.calls] == ["passage"] * batches + ["passage", "query"]
    assert (row.state, row.n_chunks, row.built_ms) == ("ready", N_CLAUSES, 250)
    assert [c.text_no for c in store.canaries(row.index_id)] == list(range(8))
    stored = store.chunks[row.index_id]
    chunk, _, digest = stored[("ST-PR-01", 0)]
    assert digest == embedded_text_sha256("", chunk.embed_text)


@pytest.mark.unit
def test_a_build_that_fails_half_way_stays_building(procedures, canaries):
    store, embedder = FakeStore(), fake_embedder(fail_on_call=2)
    with pytest.raises(EmbeddingError):
        build(store, embedder, procedures, canaries)
    (row,) = store.rows.values()
    assert row.state == "building"
    assert len(store.chunks[row.index_id]) == 2 * BUILD_BATCH
    assert store.list_indexes(state="ready") == []


@pytest.mark.unit
@pytest.mark.parametrize("answer", [{"answer_placement": "cpu"}, {"answer_compat": "f" * 64}])
def test_a_build_refuses_vectors_from_another_placement_or_configuration(
    procedures, canaries, answer
):
    store, embedder = FakeStore(), fake_embedder(**answer)
    with pytest.raises(IndexMismatchError, match="another configuration or placement"):
        build(store, embedder, procedures, canaries)
    (row,) = store.rows.values()
    assert row.state == "building"
    assert store.chunks[row.index_id] == {}


@pytest.mark.unit
def test_a_build_of_nothing_is_refused(procedures, canaries):
    store, embedder = FakeStore(), fake_embedder()
    spec = clause_spec(embedder, procedures)
    with pytest.raises(RetrievalStoreError, match="no chunks"):
        asyncio.run(build_index(store, embedder, spec, [], canaries))
    assert store.calls == []


def build_variant_now(store, embedder, procedures, canaries, *, engine=ENGINE, rebuild=False):
    made = []

    def make_chunks():
        made.append(1)
        return clause_chunks(procedures)

    spec = clause_spec(embedder, procedures, engine=engine)
    outcome = asyncio.run(
        build_variant(store, embedder, spec, make_chunks, canaries, rebuild=rebuild)
    )
    return outcome, len(made)


@pytest.mark.unit
def test_re_index_keeps_a_same_spec_index_and_retires_the_old_one_of_a_new_spec(
    procedures, canaries
):
    store, embedder = FakeStore(), fake_embedder()
    first, made = build_variant_now(store, embedder, procedures, canaries)
    assert (first.built, first.retired, made) == (True, (), 1)

    same, made = build_variant_now(store, embedder, procedures, canaries)
    assert (same.built, same.index.index_id, made) == (False, first.index.index_id, 0)

    newer, _ = build_variant_now(store, embedder, procedures, canaries, engine={"build": "b2"})
    assert newer.built
    assert newer.retired == (first.index.index_id,)
    assert store.get_index(first.index.index_id).state == "retired"

    again, _ = build_variant_now(
        store, embedder, procedures, canaries, engine={"build": "b2"}, rebuild=True
    )
    assert again.built
    assert again.retired == (newer.index.index_id,)
    ready = store.list_indexes(state="ready")
    assert [row.index_id for row in ready] == [again.index.index_id]
    # Nothing is deleted: the old indexes are kept until deleted explicitly.
    assert len(store.rows) == 3


@pytest.mark.unit
def test_re_index_leaves_the_other_variants_and_building_indexes_alone(procedures, canaries):
    store, embedder = FakeStore(), fake_embedder()
    other = build(store, embedder, procedures, canaries, variant="clause-none")
    crashed = store.create_index(clause_spec(embedder, procedures))
    build_variant_now(store, embedder, procedures, canaries)
    build_variant_now(store, embedder, procedures, canaries, engine={"build": "b2"})
    assert store.get_index(other.index_id).state == "ready"
    assert store.get_index(crashed.index_id).state == "building"


# --- The search --------------------------------------------------------------------------------


class NoStore:
    """A store that fails the test the moment it is used."""

    def __getattr__(self, name):
        pytest.fail(f"the store was reached ({name}) before the refusal")


async def query_result(embedder, texts=("a query",)):
    return await embedder.embed(list(texts), "query")


@pytest.fixture
def ready_index(procedures, canaries):
    store, embedder = FakeStore(), fake_embedder()
    row = build(store, embedder, procedures, canaries)
    return store, embedder, row


@pytest.mark.unit
@pytest.mark.parametrize(
    ("other", "message"),
    [
        ({"compat_hash": "f" * 64}, "another embedder configuration"),
        ({"embedder_id": "another-embedder"}, "another embedder configuration"),
        ({"dims": 8}, "dimensions"),
    ],
)
async def test_a_query_from_another_configuration_is_refused_before_any_sql(
    ready_index, other, message
):
    _, embedder, row = ready_index
    entry = fake_entry()
    stranger = FakeEmbedder(**{"compat_hash": compat_hash(entry), **other})
    queries = await query_result(stranger)
    with pytest.raises(IndexMismatchError, match=message):
        Retriever(NoStore(), embedder).search(row, queries)
    # And before the model call, when the embedder itself is the stranger.
    with pytest.raises(IndexMismatchError, match=message):
        await Retriever(NoStore(), stranger).embed(row, ["a query"])
    assert len(stranger.calls) == 1


@pytest.mark.unit
async def test_passages_are_not_queries_and_a_building_index_is_not_searched(ready_index):
    _, embedder, row = ready_index
    passages = await embedder.embed(["a passage"], "passage")
    with pytest.raises(IndexMismatchError, match="passages, not queries"):
        check_queries(row, passages)
    queries = await query_result(embedder)
    building = replace(row, state="building")
    with pytest.raises(IndexStateError, match="not ready"):
        Retriever(NoStore(), embedder).search(building, queries)
    with pytest.raises(IndexStateError, match="not ready"):
        await Retriever(NoStore(), embedder).embed(building, ["a query"])
    check_embedder(row, embedder)


@pytest.mark.unit
async def test_the_store_checks_the_stored_row_again(ready_index):
    store, embedder, row = ready_index
    store.retire(row.index_id)
    with pytest.raises(IndexStateError, match="retired"):
        await Retriever(store, embedder).query(row, ["a query"])


@pytest.mark.unit
async def test_a_query_finds_its_chunk_first_and_k_caps_the_list(ready_index, procedures):
    store, embedder, row = ready_index
    chunk = clause_chunks(procedures)[40]
    retriever = Retriever(store, embedder)
    (hits,) = await retriever.query(row, [chunk.embed_text], k=5)
    assert (hits[0].doc_code, hits[0].chunk_no) == (chunk.doc_code, chunk.chunk_no)
    assert hits[0].distance == pytest.approx(0.0, abs=1e-6)
    assert len(hits) == 5
    assert [hit.distance for hit in hits] == sorted(hit.distance for hit in hits)
    (everything,) = await retriever.query(row, ["x"], k=N_CLAUSES + 50, mode="exact")
    assert len(everything) == N_CLAUSES
    assert store.search_args[-1][4:] == ("exact", 40)


@pytest.mark.unit
async def test_several_queries_give_one_list_each_in_order(ready_index, procedures):
    store, embedder, row = ready_index
    chunks = clause_chunks(procedures)
    texts = [chunks[3].embed_text, chunks[90].embed_text]
    lists = await Retriever(store, embedder).query(row, texts, k=1, ef_search=100)
    assert [(h[0].doc_code, h[0].chunk_no) for h in lists] == [
        (chunks[3].doc_code, chunks[3].chunk_no),
        (chunks[90].doc_code, chunks[90].chunk_no),
    ]
    assert [args[4:] for args in store.search_args] == [("hnsw", 100)] * 2


QUERY_TEXT = "Pacjentka z kanarkiem HM-QUERY-7c1e upadła o 03:15"


@pytest.mark.unit
async def test_a_query_text_reaches_only_the_embedder(ready_index, caplog):
    """The store gets vectors only; nothing is logged with the text, and a refusal does not
    carry it."""
    store, embedder, row = ready_index
    caplog.set_level(logging.DEBUG)
    await Retriever(store, embedder).query(row, [QUERY_TEXT], k=3)
    assert embedder.calls[-1] == ("query", (QUERY_TEXT,))
    for args in store.search_args:
        assert QUERY_TEXT not in repr(args)
    assert QUERY_TEXT not in caplog.text
    stranger = FakeEmbedder(compat_hash="f" * 64)
    with pytest.raises(IndexMismatchError) as refused:
        await Retriever(store, stranger).query(row, [QUERY_TEXT])
    assert QUERY_TEXT not in str(refused.value)
    assert stranger.calls == []


# --- The agreement check -----------------------------------------------------------------------


@pytest.mark.unit
def test_cosine():
    assert cosine([1.0, 0.0], [2.0, 0.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 3.0]) == pytest.approx(0.0)
    assert cosine([1.0, 1.0], [-1.0, -1.0]) == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="dimensions"):
        cosine([1.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="zero"):
        cosine([0.0, 0.0], [1.0, 0.0])


@pytest.mark.unit
def test_the_level_is_a_margin_under_the_measured_worst():
    assert MEASURED_WORST - MARGIN - 1e-4 < AGREEMENT_LEVEL <= MEASURED_WORST - MARGIN
    assert ORDER_TOP == 3


@pytest.mark.unit
async def test_the_same_vectors_on_another_placement_agree(ready_index, canaries):
    store, built_by, row = ready_index
    checker = FakeEmbedder(compat_hash=built_by.compat_hash, placement="cpu")
    (report,) = await check_agreement(store, checker, canaries)
    assert report.index.index_id == row.index_id
    assert report.placement == "cpu"
    assert report.min_cosine == pytest.approx(1.0)
    assert report.passed
    assert [c.kind for c in report.cosines] == ["passage"] * 4 + ["query"] * 4
    assert [o.no for o in report.orders] == [4, 5, 6, 7]
    assert all(len(o.built) == ORDER_TOP for o in report.orders)
    assert report.same_order == 4
    require_agreement([report])
    # One embedding request per kind, for any number of indexes.
    assert [kind for kind, _ in checker.calls] == ["passage", "query"]


@pytest.mark.unit
async def test_a_placement_that_drifts_is_refused_below_the_level(ready_index, canaries):
    store, built_by, row = ready_index
    checker = FakeEmbedder(compat_hash=built_by.compat_hash, placement="cpu", noise=0.08)
    (report,) = await check_agreement(store, checker, canaries)
    assert report.min_cosine < AGREEMENT_LEVEL
    assert not report.passed
    with pytest.raises(AgreementError, match=str(row.index_id)) as refused:
        require_agreement([report])
    assert f"{report.min_cosine:.6f}" in str(refused.value)


@pytest.mark.unit
async def test_the_level_is_inclusive(ready_index, canaries):
    store, built_by, _ = ready_index
    checker = FakeEmbedder(compat_hash=built_by.compat_hash, placement="cpu", noise=0.01)
    (report,) = await check_agreement(store, checker, canaries)
    (at_level,) = await check_agreement(store, checker, canaries, level=report.min_cosine)
    assert at_level.passed
    (above,) = await check_agreement(store, checker, canaries, level=report.min_cosine + 1e-9)
    assert not above.passed


@pytest.mark.unit
async def test_a_changed_canary_is_not_compared(ready_index, canaries):
    store, built_by, row = ready_index
    changed = [*canaries[:5], canaries[5].model_copy(update={"text": "inna treść"}), *canaries[6:]]
    with pytest.raises(AgreementError, match="canaries 5 are not the texts"):
        await check_agreement(store, built_by, changed)
    fewer = canaries[:7]
    checked = await embed_canaries(built_by, fewer)
    with pytest.raises(AgreementError, match="canaries 7 are not"):
        compare(store, row, checked, fewer, placement="cpu")


@pytest.mark.unit
async def test_another_query_prefix_is_a_changed_canary(ready_index, canaries):
    store, built_by, _ = ready_index
    checker = FakeEmbedder(compat_hash=built_by.compat_hash, query_prefix="Query: ")
    with pytest.raises(AgreementError, match="canaries 4, 5, 6, 7 are not"):
        await check_agreement(store, checker, canaries)


@pytest.mark.unit
async def test_the_check_needs_a_ready_index_with_canaries_of_its_configuration(
    procedures, canaries
):
    store, embedder = FakeStore(), fake_embedder()
    with pytest.raises(AgreementError, match="no ready index"):
        await check_agreement(store, embedder, canaries)
    spec = clause_spec(embedder, procedures)
    row = await build_index(store, embedder, spec, clause_chunks(procedures), [])
    with pytest.raises(AgreementError, match="no canary vectors"):
        await check_agreement(store, embedder, canaries)
    stranger = FakeEmbedder(compat_hash="f" * 64)
    with pytest.raises(IndexMismatchError):
        await check_agreement(store, stranger, canaries, indexes=[row])
    assert stranger.calls == []


# --- The commands ------------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("command", ["build", "check"])
def test_the_commands_that_embed_refuse_without_allow_evict(command, capsys, monkeypatch):
    monkeypatch.setattr(cli, "startup", lambda: pytest.fail("settings were read"))
    assert cli.main(["retrieval", command]) == cli.EXIT_CONFIG
    assert f"refused: retrieval {command} calls the embedder" in capsys.readouterr().err


@pytest.mark.unit
@pytest.mark.parametrize(
    "argv", [["retire", "--stale", "--allow-evict"], ["list", "--allow-evict"]]
)
def test_the_commands_that_embed_nothing_take_no_allow_evict(argv):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["retrieval", *argv])
    assert stopped.value.code == 2


class Commands:
    """``retrieval`` commands run on a fake store and fake embedders, the corpus and the
    canaries of the repository, the registry entry the fake embedders carry."""

    def __init__(self, monkeypatch, tmp_path, capsys, *, check_noise=0.0):
        self.store = FakeStore()
        self.capsys = capsys
        self.embedders = []
        entry = fake_entry()
        registry = tmp_path / "embedders.toml"
        registry.write_text(_toml_entry(entry), encoding="utf-8")
        self.settings = Settings(
            _env_file=None,
            embedder_registry_path=registry,
            active_embedder=EMBEDDER,
            database_url=None,
            calllog_dir=tmp_path / "calllog",
        )

        def open_fake(settings, *, placement, **_):
            noise = check_noise if placement == settings.embed_query_placement else 0.0
            embedder = FakeEmbedder(
                compat_hash=compat_hash(entry), placement=placement, noise=noise
            )
            self.embedders.append(embedder)
            return embedder

        monkeypatch.setattr(commands_module, "connect", lambda _settings: _Conn())
        monkeypatch.setattr(commands_module, "RetrievalStore", lambda _conn: self.store)
        monkeypatch.setattr(commands_module, "open_embedder", open_fake)

    def run(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        args = cli._parser().parse_args(["retrieval", *argv])
        code = commands_module.run(args, self.settings, out, err)
        return code, out.getvalue(), err.getvalue()


class _Conn:
    def close(self):
        pass


def _toml_entry(entry):
    data = entry.model_dump(mode="json")
    lines = ["[[embedders]]"]
    for key, value in data.items():
        if key != "placements":
            lines.append(f"{key} = {json.dumps(value, ensure_ascii=False)}")
    for name, where in data["placements"].items():
        lines.append(f"[embedders.placements.{name}]")
        lines += [
            f"{key} = {json.dumps(value)}" for key, value in where.items() if value is not None
        ]
    return "\n".join(lines) + "\n"


@pytest.fixture
def commands(monkeypatch, tmp_path, capsys):
    return Commands(monkeypatch, tmp_path, capsys)


@pytest.mark.unit
def test_build_builds_the_four_variants_once_and_names_no_text(commands, procedures):
    code, out, _ = commands.run("build", "--allow-evict")
    assert code == 0
    ready = commands.store.list_indexes(state="ready")
    assert sorted(variant_of(row.spec).name for row in ready) == sorted(v.name for v in VARIANTS)
    assert all(dict(row.spec.engine) == ENGINE and row.spec.placement == "gpu" for row in ready)
    assert "b1-test" in out
    # Counted and embedded on the build placement only.
    assert {embedder.placement for embedder in commands.embedders} == {"gpu"}
    texts = [clause.body for p in procedures for clause in p.clauses]
    assert not [text for text in texts if text in out]

    code, out, _ = commands.run("build", "--allow-evict", "--variant", "fixed-64-16")
    assert code == 0
    assert "up to date" in out
    assert len(commands.store.rows) == 4


@pytest.mark.unit
def test_check_passes_or_refuses_and_says_so(monkeypatch, tmp_path, capsys):
    good = Commands(monkeypatch, tmp_path, capsys)
    good.run("build", "--allow-evict", "--variant", "clause-none")
    code, out, _ = good.run("check", "--allow-evict")
    assert code == 0
    assert "1 of 1 indexes at or above" in out
    assert {e.placement for e in good.embedders[-1:]} == {"cpu"}

    drifting = Commands(monkeypatch, tmp_path, capsys, check_noise=0.08)
    drifting.run("build", "--allow-evict", "--variant", "clause-none")
    code, out, _ = drifting.run("check", "--allow-evict")
    assert code == commands_module.EXIT_FAILED
    assert "REFUSED" in out


@pytest.mark.unit
def test_check_without_an_index_fails(commands):
    code, _, err = commands.run("check", "--allow-evict")
    assert code == commands_module.EXIT_FAILED
    assert "no ready index" in err


@pytest.mark.unit
def test_retire_retires_deletes_and_clears_crashed_builds_only(commands, procedures):
    commands.run("build", "--allow-evict", "--variant", "clause-none")
    (row,) = commands.store.list_indexes(state="ready")
    store = commands.store
    old = store.create_index(row.spec)
    store.rows[old.index_id] = replace(old, created_at=datetime.now(UTC) - timedelta(hours=2))
    recent = store.create_index(row.spec)
    store.rows[recent.index_id] = replace(recent, created_at=datetime.now(UTC))

    code, out, _ = commands.run("retire", "--stale")
    assert code == 0
    assert str(old.index_id) in out
    assert old.index_id not in store.rows
    assert store.get_index(recent.index_id).state == "building"
    assert store.get_index(row.index_id).state == "ready"

    code, _, err = commands.run("retire", "--delete", str(row.index_id))
    assert code == commands_module.EXIT_FAILED
    assert "ready" in err

    assert commands.run("retire", "--index", str(row.index_id))[0] == 0
    assert store.get_index(row.index_id).state == "retired"
    assert commands.run("retire", "--delete", str(row.index_id))[0] == 0
    assert row.index_id not in store.rows

    code, _, err = commands.run("retire", "--index", str(uuid.uuid4()))
    assert code == commands_module.EXIT_FAILED
    assert "no index" in err


@pytest.mark.unit
def test_list_shows_the_ready_indexes_with_counts_and_sizes_and_no_text(commands, procedures):
    commands.run("build", "--allow-evict", "--variant", "clause-none")
    (row,) = commands.store.list_indexes(state="ready")
    code, out, _ = commands.run("list")
    assert code == 0
    assert str(row.index_id) in out
    assert f"{N_CLAUSES} chunks" in out
    assert "KiB" in out
    assert "1 indexes" in out
    texts = [clause.body for p in procedures for clause in p.clauses]
    assert not [text for text in texts if text in out]


@pytest.mark.unit
def test_the_commands_report_a_missing_database_url_as_configuration(monkeypatch):
    settings = Settings(_env_file=None, database_url=None)
    args = cli._parser().parse_args(["retrieval", "list"])
    err = io.StringIO()
    assert commands_module.run(args, settings, io.StringIO(), err) == commands_module.EXIT_CONFIG
    assert "HUGIN_DATABASE_URL is not set" in err.getvalue()


# --- Live (integration) -----------------------------------------------------------------------
#
# Postgres as hugin_app in a scratch schema, as tests/test_retrieval_store.py does, with the
# owner's URL from scripts/test-retrieval-store.sh. The embedder is the fake one, or the real
# adapter behind a mock transport; no model is called.


@pytest.fixture
def settings(egress_hook):
    settings = startup()
    if settings.database_url is None:
        pytest.fail("HUGIN_DATABASE_URL is not set: the app role's URL, see .env.example")
    return settings


@pytest.fixture
def connection(settings):
    conn = connect(settings)
    yield conn
    conn.close()


@pytest.fixture
def admin(settings):
    conn = connect_admin(SecretStr(admin_url()), settings)
    yield conn
    conn.close()


@pytest.fixture
def live(admin, connection):
    schema = f"it_{uuid.uuid4().hex[:12]}"
    admin.execute(sql.SQL("create schema {}").format(sql.Identifier(schema)))
    try:
        apply_migration(admin, schema)
        yield Live(connection, admin, schema)
    finally:
        admin.execute(sql.SQL("drop schema {} cascade").format(sql.Identifier(schema)))


async def live_build(live, embedder, procedures, canaries, variant="clause-title_section"):
    spec = clause_spec(embedder, procedures, variant=variant)
    chunks = clause_chunks(procedures, variant)
    return await build_index(live.store, embedder, spec, chunks, canaries)


@pytest.mark.integration
async def test_a_build_on_postgres_holds_every_chunk_vector_and_canary(live, procedures, canaries):
    row = await live_build(live, fake_embedder(), procedures, canaries)
    assert (row.state, row.n_chunks) == ("ready", N_CLAUSES)
    assert live.count("retrieval_chunk", row.index_id) == N_CLAUSES
    assert live.count("retrieval_vec_qwen3_06b", row.index_id) == N_CLAUSES
    assert [c.text_no for c in live.store.canaries(row.index_id)] == list(range(8))
    stored = live.store.get_index(row.index_id)
    assert dict(stored.spec.engine) == ENGINE
    assert stored.spec.query_prefix == QUERY_PREFIX
    sizes = live.store.sizes(stored)
    assert sizes.vectors > N_CLAUSES * 4 * DIMS
    assert sizes.chunks > 0
    assert sizes.canaries > 8 * 4 * DIMS
    on_disk = live.store.relation_sizes(EMBEDDER)
    assert on_disk["retrieval_vec_qwen3_06b_hnsw"] > 0


@pytest.mark.integration
async def test_a_failed_build_on_postgres_stays_building_with_its_first_batches(
    live, procedures, canaries
):
    with pytest.raises(EmbeddingError):
        await live_build(live, fake_embedder(fail_on_call=1), procedures, canaries)
    (row,) = live.store.list_indexes()
    assert row.state == "building"
    assert live.count("retrieval_chunk", row.index_id) == BUILD_BATCH
    assert live.store.delete(row.index_id) == BUILD_BATCH


@pytest.mark.integration
async def test_hnsw_and_the_exact_scan_agree_and_k_over_the_index_gives_every_chunk(
    live, procedures, canaries
):
    embedder = fake_embedder()
    row = await live_build(live, embedder, procedures, canaries)
    chunks = clause_chunks(procedures)
    texts = [chunks[n].embed_text for n in (0, 17, 64, 124)] + ["Pacjent upadł w nocy."]
    retriever = Retriever(live.store, embedder)
    queries = await retriever.embed(row, texts)
    hnsw = retriever.search(row, queries, k=10)
    exact = retriever.search(row, queries, k=10, mode="exact")
    keys = [[(hit.doc_code, hit.chunk_no) for hit in hits] for hits in hnsw]
    assert keys == [[(hit.doc_code, hit.chunk_no) for hit in hits] for hits in exact]
    for n, number in enumerate((0, 17, 64, 124)):
        assert keys[n][0] == (chunks[number].doc_code, chunks[number].chunk_no)
    (everything,) = retriever.search(row, await retriever.embed(row, ["x"]), k=500, mode="exact")
    assert len(everything) == N_CLAUSES
    assert [hit.distance for hit in everything] == sorted(hit.distance for hit in everything)


@pytest.mark.integration
async def test_another_configuration_is_refused_on_postgres_before_any_sql(
    live, procedures, canaries
):
    row = await live_build(live, fake_embedder(), procedures, canaries)
    stranger = FakeEmbedder(compat_hash="f" * 64)
    queries = await stranger.embed(["a query"], "query")
    with pytest.raises(IndexMismatchError):
        Retriever(live.store, stranger).search(row, queries)


@pytest.mark.integration
async def test_the_agreement_check_on_postgres_passes_the_same_and_refuses_a_drift(
    live, procedures, canaries
):
    built_by = fake_embedder()
    row = await live_build(live, built_by, procedures, canaries)
    other = await live_build(live, built_by, procedures, canaries, variant="fixed-64-16")
    same = FakeEmbedder(compat_hash=built_by.compat_hash, placement="cpu")
    reports = await check_agreement(live.store, same, canaries)
    assert [r.index.index_id for r in reports] == [row.index_id, other.index_id]
    assert all(r.passed and r.same_order == 4 for r in reports)
    drift = FakeEmbedder(compat_hash=built_by.compat_hash, placement="cpu", noise=0.08)
    reports = await check_agreement(live.store, drift, canaries)
    assert not any(r.passed for r in reports)
    with pytest.raises(AgreementError):
        require_agreement(reports)


@pytest.mark.integration
async def test_re_index_on_postgres_retires_the_old_index_and_keeps_it(live, procedures, canaries):
    embedder = fake_embedder()

    async def variant_build(engine):
        spec = clause_spec(embedder, procedures, engine=engine)
        return await build_variant(
            live.store, embedder, spec, lambda: clause_chunks(procedures), canaries
        )

    first = await variant_build(ENGINE)
    same = await variant_build(ENGINE)
    assert (same.built, same.index.index_id) == (False, first.index.index_id)
    newer = await variant_build({**ENGINE, "build": "b2"})
    assert newer.retired == (first.index.index_id,)
    assert live.store.get_index(first.index.index_id).state == "retired"
    assert live.count("retrieval_chunk", first.index.index_id) == N_CLAUSES
    assert live.store.delete(first.index.index_id) == N_CLAUSES
    assert [r.index_id for r in live.store.list_indexes()] == [newer.index.index_id]


QUERY_DIMS_ENTRY = {"id": EMBEDDER, "dimensions": DIMS, "query_prefix": QUERY_PREFIX}


def thousand_dim_server(request):
    """A router answering /v1/embeddings with a 1 024-dimension unit vector per input."""
    body = json.loads(request.content)
    data = [
        {"index": n, "embedding": b64(unit_vector(text))} for n, text in enumerate(body["input"])
    ]
    return httpx.Response(200, json={"data": data, "usage": {"prompt_tokens": 1}})


@pytest.mark.integration
async def test_a_query_marker_reaches_the_call_log_and_no_table(
    live, procedures, canaries, tmp_path, caplog
):
    """The canary test's database half (design note retrieval-v1 section 4.3): a query with a
    marker made for this run goes through the real adapter into the search; the call log
    holds the marker (the positive control), and no row of the four tables, in the scratch
    schema or in public, nor the app role's statements in pg_stat_statements, does."""
    entry = make_entry(**QUERY_DIMS_ENTRY)
    built_by = FakeEmbedder(compat_hash=compat_hash(entry))
    row = await live_build(live, built_by, procedures, canaries)
    marker = f"HM-CANARY-{uuid.uuid4()}"
    calllog_dir = tmp_path / "calllog"
    adapter = OpenAICompatEmbedder(
        entry,
        "cpu",
        compat_hash=compat_hash(entry),
        config_version="b" * 64,
        allow=ALLOW,
        calllog=JsonlCallLog(calllog_dir),
        transport=httpx.MockTransport(thousand_dim_server),
    )
    caplog.set_level(logging.DEBUG)
    try:
        hits = await Retriever(live.store, adapter).query(
            row, [f"Pacjent {marker} upadł o 03:15"], k=5
        )
    finally:
        await adapter.aclose()
    assert len(hits[0]) == 5
    logged = "".join(path.read_text() for path in calllog_dir.rglob("*") if path.is_file())
    assert marker in logged
    assert marker not in caplog.text
    for schema in (live.schema, "public"):
        for table in TABLES:
            name = sql.Identifier(schema, table)
            rows = live.admin.execute(sql.SQL("select t::text from {} t").format(name)).fetchall()
            assert not [text for (text,) in rows if marker in text], (schema, table)
    statements = live.conn.execute("select query from extensions.pg_stat_statements").fetchall()
    assert not [query for (query,) in statements if marker in query]
