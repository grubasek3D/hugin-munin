"""The built retrieval indexes, read only (design note ``tech/retrieval-v1.md``
sections 5.2 to 5.4, 6, 9 step 6), and the search edge cases the in-memory double cannot show.

The ``integration`` tests that begin ``test_built_`` read the four indexes in ``public`` as
``hugin_app`` (the shared HNSW table holds all four); they change nothing and call no model. They
need the indexes built (``python -m hugin retrieval build --allow-evict``) and run in the jail:
``deploy/devbox/hugin-jail .venv/bin/pytest -m integration tests/test_retrieval_built_indexes.py``.
The tie test builds in a scratch schema and needs the owner URL: run the module with
``scripts/test-retrieval-store.sh -q tests/test_retrieval_built_indexes.py``.
"""

import math
from dataclasses import replace

import pytest
from psycopg import sql
from pydantic import SecretStr

from hugin.core.config import REPO_ROOT
from hugin.core.startup import startup
from hugin.provider import compat_hash, embedder_in_use
from hugin.retrieval import WhitespaceCounter, load_procedures
from hugin.retrieval.canaries import load_canaries
from hugin.retrieval.chunks import Chunk
from hugin.retrieval.index import VARIANTS, chunk_corpus, corpus_sha256, variant_of
from hugin.retrieval.store import (
    CanaryVector,
    IndexSpec,
    RetrievalStore,
    connect,
    connect_admin,
    embedded_text_sha256,
)
from tests.test_retrieval_store import Live, admin_url, apply_migration

PROCEDURES = REPO_ROOT / "testdata" / "procedures"
CANARIES = REPO_ROOT / "testdata" / "retrieval" / "canaries.yaml"
N_CLAUSES = 125


@pytest.fixture(scope="module")
def procedures():
    return {p.code: p for p in load_procedures(PROCEDURES)}


@pytest.fixture
def settings(egress_hook):
    settings = startup()
    if settings.database_url is None:
        pytest.fail("HUGIN_DATABASE_URL is not set: the app role's URL, see .env.example")
    return settings


@pytest.fixture
def conn(settings):
    connection = connect(settings)
    yield connection
    connection.close()


@pytest.fixture
def store(conn):
    return RetrievalStore(conn)


@pytest.fixture
def entry(settings):
    return embedder_in_use(settings)


@pytest.fixture
def built(store, entry):
    """The ready index of each variant, by variant name; exactly one each."""
    found = {}
    for row in store.list_indexes(embedder_id=entry.id, state="ready"):
        variant = variant_of(row.spec)
        assert variant is not None, f"index {row.index_id} has parameters of no variant"
        assert variant.name not in found, f"two ready indexes of {variant.name}"
        found[variant.name] = row
    assert set(found) == {variant.name for variant in VARIANTS}
    return found


def stored_chunks(conn, index_id):
    return conn.execute(
        "select doc_code, chunk_no, clause_ids, char_start, char_end, n_tokens, text, embed_sha256"
        " from retrieval_chunk where index_id = %s order by doc_code, chunk_no",
        (index_id,),
    ).fetchall()


@pytest.mark.integration
def test_built_each_index_records_what_made_it(built, entry, procedures):
    corpus = corpus_sha256(list(procedures.values()))
    for name, row in built.items():
        spec = row.spec
        assert spec.embedder_id == entry.id, name
        assert spec.compat_hash == compat_hash(entry), name
        assert dict(spec.identity) == dict(entry.identity()), name
        assert spec.query_prefix == entry.query_prefix, name
        assert spec.corpus_sha256 == corpus, name
        assert spec.dims == entry.dimensions == 1024, name
        assert spec.placement in {"cpu", "gpu"}, name
        assert spec.engine.get("build"), name
        assert row.built_ms, name
        # The model path and a key never enter the engine record.
        assert "/" not in str(spec.engine.get("args", "")), name


@pytest.mark.integration
def test_built_chunks_are_slices_of_the_files_under_the_cap(built, conn, procedures, entry):
    # The registry's input cap of the embedder in use, less the end-of-text token.
    cap = entry.max_input_tokens - 1
    for name, row in built.items():
        chunks = stored_chunks(conn, row.index_id)
        assert len(chunks) == row.n_chunks, name
        assert len({(c[0], c[1]) for c in chunks}) == len(chunks), name
        for doc_code, chunk_no, clause_ids, start, end, n_tokens, text, digest in chunks:
            where = f"{name} {doc_code}/{chunk_no}"
            procedure = procedures[doc_code]
            assert procedure.text[start:end] == text, where
            assert 1 <= n_tokens <= cap, where
            assert len(digest) == 64, where
            assert clause_ids, where
            known = {clause.id for clause in procedure.clauses}
            assert set(clause_ids) <= known, where


@pytest.mark.integration
@pytest.mark.parametrize("name", ["clause-title_section", "clause-none"])
def test_built_clause_indexes_hold_one_chunk_per_clause_with_the_embedded_hash(
    name, built, conn, entry, procedures
):
    variant = next(v for v in VARIANTS if v.name == name)
    expected = chunk_corpus(
        list(procedures.values()), variant, WhitespaceCounter(), max_input_tokens=512
    )
    assert len(expected) == N_CLAUSES
    stored = stored_chunks(conn, built[name].index_id)
    assert len(stored) == N_CLAUSES
    passage_prefix = entry.passage_prefix
    for chunk, row in zip(expected, stored, strict=True):
        doc_code, chunk_no, clause_ids, start, end, _n, text, digest = row
        where = f"{name} {doc_code}/{chunk_no}"
        assert (doc_code, chunk_no) == (chunk.doc_code, chunk.chunk_no), where
        assert (start, end, text) == (chunk.char_start, chunk.char_end, chunk.text), where
        assert tuple(clause_ids) == chunk.clause_ids, where
        assert digest == embedded_text_sha256(passage_prefix, chunk.embed_text), where


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "size", "overlap"), [("fixed-64-16", 64, 16), ("fixed-128-32", 128, 32)]
)
def test_built_fixed_windows_cover_every_body_character_in_order(
    name, size, overlap, built, conn, procedures
):
    stored = stored_chunks(conn, built[name].index_id)
    by_doc: dict[str, list[tuple[int, int, int]]] = {}
    for doc_code, _no, _ids, start, end, n_tokens, _text, _digest in stored:
        by_doc.setdefault(doc_code, []).append((start, end, n_tokens))
    assert set(by_doc) == set(procedures)
    for code, windows in by_doc.items():
        procedure = procedures[code]
        assert windows[0][0] == procedure.body_start, code
        assert windows[-1][1] == procedure.body_end, code
        reach = windows[0][1]
        for (start, end, _n), (prev_start, prev_end, _p) in zip(windows[1:], windows, strict=False):
            assert (start > prev_start, end > prev_end) == (True, True), code
            assert start <= reach, f"{code}: a gap before {start}"
            reach = max(reach, end)
        # No stub: every window but possibly the last holds at least `size - overlap` tokens.
        for _start, _end, n_tokens in windows[:-1]:
            assert n_tokens >= size - overlap, code
        # The Qwen tokenizer's per-word counts are not exact: a window can exceed its size by a
        # few tokens, never by half.
        assert max(n for _s, _e, n in windows) <= size + size // 2, code


@pytest.mark.integration
def test_built_every_chunk_is_its_own_nearest_in_both_modes_and_the_modes_agree(
    built, store, conn, entry
):
    for name, row in built.items():
        keys = [(c[0], c[1]) for c in stored_chunks(conn, row.index_id)]
        for doc_code, chunk_no in keys[:: max(1, len(keys) // 12)]:
            vector_text = conn.execute(
                "select embedding::text from retrieval_vec_qwen3_06b"
                " where index_id = %s and doc_code = %s and chunk_no = %s",
                (row.index_id, doc_code, chunk_no),
            ).fetchone()[0]
            vector = [float(v) for v in vector_text.strip("[]").split(",")]
            exact = store.search(row, vector, compat_hash=row.spec.compat_hash, k=10, mode="exact")
            hnsw = store.search(row, vector, compat_hash=row.spec.compat_hash, k=10, mode="hnsw")
            where = f"{name} {doc_code}/{chunk_no}"
            assert (exact[0].doc_code, exact[0].chunk_no) == (doc_code, chunk_no), where
            assert math.isclose(exact[0].distance, 0.0, abs_tol=1e-6), where
            assert [(h.doc_code, h.chunk_no) for h in hnsw] == [
                (h.doc_code, h.chunk_no) for h in exact
            ], where


@pytest.mark.integration
def test_built_k_over_the_index_gives_its_own_chunks_only_in_both_modes(built, store, conn):
    """The four indexes share one vector table and one HNSW graph: a search filtered on one
    index must still return all of its chunks for a large k, and none of another's."""
    for name, row in built.items():
        keys = {(c[0], c[1]) for c in stored_chunks(conn, row.index_id)}
        vector_text = conn.execute(
            "select embedding::text from retrieval_vec_qwen3_06b where index_id = %s limit 1",
            (row.index_id,),
        ).fetchone()[0]
        vector = [float(v) for v in vector_text.strip("[]").split(",")]
        for mode in ("hnsw", "exact"):
            hits = store.search(row, vector, compat_hash=row.spec.compat_hash, k=100_000, mode=mode)
            assert {(h.doc_code, h.chunk_no) for h in hits} == keys, f"{name} {mode}"
            assert len(hits) == len(keys), f"{name} {mode}"
            distances = [h.distance for h in hits]
            assert distances == sorted(distances), f"{name} {mode}"


@pytest.mark.integration
def test_built_each_index_holds_the_eight_canary_vectors_of_its_texts(built, store, entry):
    canaries = load_canaries(CANARIES)
    for name, row in built.items():
        stored = {c.text_no: c for c in store.canaries(row.index_id)}
        assert sorted(stored) == list(range(8)), name
        for canary in canaries:
            prefix = row.spec.query_prefix if canary.kind == "query" else entry.passage_prefix
            assert stored[canary.number].text_sha256 == embedded_text_sha256(prefix, canary.text), (
                f"{name} canary {canary.number}"
            )
            norm = math.sqrt(sum(x * x for x in stored[canary.number].vector))
            assert math.isclose(norm, 1.0, abs_tol=1e-3), f"{name} canary {canary.number}"


@pytest.mark.integration
def test_built_no_canary_query_text_is_stored_in_any_retrieval_table(built, conn):
    """The step stores hashes and vectors of the canary queries, never their text."""
    canaries = [c for c in load_canaries(CANARIES) if c.kind == "query"]
    for table in ("retrieval_index", "retrieval_chunk", "retrieval_canary"):
        dump = conn.execute(sql.SQL("select t::text from {} t").format(sql.Identifier(table)))
        blob = "\n".join(row[0] for row in dump.fetchall())
        for canary in canaries:
            assert canary.text not in blob, f"{table}: canary {canary.number}"


# --- Ties at the edge of k (scratch schema) ----------------------------------------------------


@pytest.fixture
def live(settings):
    admin = connect_admin(SecretStr(admin_url()), settings)
    connection = connect(settings)
    schema = "it_ties_" + __import__("uuid").uuid4().hex[:8]
    admin.execute(sql.SQL("create schema {}").format(sql.Identifier(schema)))
    try:
        apply_migration(admin, schema)
        yield Live(connection, admin, schema)
    finally:
        admin.execute(sql.SQL("drop schema {} cascade").format(sql.Identifier(schema)))
        connection.close()
        admin.close()


def tied_chunk(no: int) -> Chunk:
    return Chunk(
        doc_code="ST-PR-01",
        chunk_no=no,
        char_start=0,
        char_end=4,
        text="abcd",
        embed_text="abcd",
        clause_ids=("ST-PR-01.1.1",),
        n_tokens=2,
    )


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["exact", "hnsw"])
def test_equal_distances_are_cut_at_k_by_document_and_chunk_number(live, entry, mode):
    """The search says ties go by document and chunk number so both paths agree. Chunks 0 to 5
    have the same vector and are inserted in reverse order; with k = 3 the answer must be
    chunks 0, 1, 2 whatever the scan order, since the engine's cut is otherwise arbitrary."""
    spec = IndexSpec(
        embedder_id=entry.id,
        compat_hash=compat_hash(entry),
        identity=dict(entry.identity()),
        query_prefix=entry.query_prefix,
        chunker="clause",
        chunker_params={"context": "none"},
        corpus_sha256="0" * 64,
        placement="cpu",
        engine={"build": "test"},
        dims=1024,
    )
    store = live.store
    row = store.create_index(spec)
    same = [1.0] + [0.0] * 1023
    other = [0.0, 1.0] + [0.0] * 1022
    chunks = [tied_chunk(no) for no in range(5, -1, -1)] + [tied_chunk(6)]
    vectors = [same] * 6 + [other]
    store.add_chunks(row.index_id, chunks, vectors, passage_prefix=entry.passage_prefix)
    store.add_canaries(row.index_id, [CanaryVector(0, "0" * 64, tuple(same))])
    row = store.mark_ready(row.index_id, built_ms=1)
    hits = store.search(row, same, compat_hash=row.spec.compat_hash, k=3, mode=mode)
    assert [h.chunk_no for h in hits] == [0, 1, 2]


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["exact", "hnsw"])
@pytest.mark.parametrize("k", [1, 4, 5])
def test_ties_across_documents_are_cut_by_document_code_then_chunk_number(live, entry, mode, k):
    """Eight chunks of three documents share one vector and go in shuffled; the first k in
    (document, chunk number) order are the answer, whichever document the cut falls in."""
    spec = IndexSpec(
        embedder_id=entry.id,
        compat_hash=compat_hash(entry),
        identity=dict(entry.identity()),
        query_prefix=entry.query_prefix,
        chunker="clause",
        chunker_params={"context": "none"},
        corpus_sha256="0" * 64,
        placement="cpu",
        engine={"build": "test"},
        dims=1024,
    )
    store = live.store
    row = store.create_index(spec)
    same = [1.0] + [0.0] * 1023
    other = [0.0, 1.0] + [0.0] * 1022
    keys = [("ST-PR-03", 2), ("ST-PR-01", 7), ("ST-PR-02", 0), ("ST-PR-01", 1), ("ST-PR-03", 0)]
    keys += [("ST-PR-02", 5), ("ST-PR-01", 0), ("ST-PR-03", 9)]
    chunks = [replace(tied_chunk(no), doc_code=doc) for doc, no in keys]
    chunks += [tied_chunk(50)]
    store.add_chunks(
        row.index_id, chunks, [same] * 8 + [other], passage_prefix=entry.passage_prefix
    )
    store.add_canaries(row.index_id, [CanaryVector(0, "0" * 64, tuple(same))])
    row = store.mark_ready(row.index_id, built_ms=1)
    hits = store.search(row, same, compat_hash=row.spec.compat_hash, k=k, mode=mode)
    assert [(h.doc_code, h.chunk_no) for h in hits] == sorted(keys)[:k]
    again = store.search(row, same, compat_hash=row.spec.compat_hash, k=k, mode=mode)
    assert [(h.doc_code, h.chunk_no) for h in again] == [(h.doc_code, h.chunk_no) for h in hits]
