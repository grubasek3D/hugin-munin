"""Package 1.9: BM25, RRF fusion and the hybrid part of the retrieval sheet.

- ``hugin.retrieval.lexical``: the tokenizer's Polish behaviour, stated as it is (inflection
  through a six-letter prefix, diacritics kept, digits whole), BM25 on three small documents
  scored by hand, ties, an empty query and a query with no hit;
- ``hugin.retrieval.fusion``: RRF by hand, ties (exact fractions: two sums equal as numbers
  that floats tell apart), a ranking that is empty, refusals;
- ``hugin.retrieval.hybrid``: dense, BM25 and RRF of one query by hand; the lexical index
  holds exactly what the dense index embedded (checked against the stored hashes);
- the store's ``read_chunks`` (one constant statement, the refusals of a search) and the
  provider's ``recorded_embedding`` (a recorded call read as the adapter reads an answer);
- the sheet with ``--hybrid`` and ``retrieval hybrid RUN_ID`` on the fake store: files, the
  printed section, the explorer still reads the run, no query text anywhere, and the replay
  from the call log gives the live numbers back with no model call, or refuses.
"""

import base64
import hashlib
import json
import math
import shutil
import struct
import uuid
from datetime import UTC, datetime
from fractions import Fraction

import pytest

from hugin.api.run import read_run as explorer_read_run
from hugin.calllog import Body, JsonlCallLog, OutcomeEntry, RequestEntry
from hugin.provider import EmbeddingError, EmbedResult, compat_hash
from hugin.provider.embeddings import recorded_embedding
from hugin.retrieval import commands as commands_module
from hugin.retrieval import hybrid_replay, load_procedures
from hugin.retrieval.fusion import RRF_K, FusionError, rrf
from hugin.retrieval.hybrid import (
    HybridError,
    LexicalIndex,
    hybrid_results,
    lexical_texts,
)
from hugin.retrieval.index import variant_of
from hugin.retrieval.lexical import Bm25Index, LexicalConfig, LexicalError, tokens
from hugin.retrieval.metrics import Span
from hugin.retrieval.queries import SheetQuery, key_queries
from hugin.retrieval.sheet import SheetIndex
from hugin.retrieval.store import (
    Hit,
    IndexMismatchError,
    IndexNotFoundError,
    IndexRow,
    IndexStateError,
    RetrievalStore,
    StoredChunk,
)
from tests.retrieval_fakes import FakeEmbedder, unit_vector
from tests.test_retrieval_index import fake_entry
from tests.test_retrieval_sheet import Sheet, all_queries, run_dir
from tests.test_retrieval_store import RecordingDb, make_spec

pytestmark = pytest.mark.unit

A0, A1, B0 = ("A", 0), ("A", 1), ("B", 0)
# The two variants built here: one per chunker.
TWO = ("--variant", "clause-title_section", "--variant", "fixed-64-16")


# --- Tokens: what the tokenizer does to Polish, stated -----------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Inflected forms sharing six letters match.
        ("Zakażenie, zakażenia i ZAKAŻENIEM.", ["zakaże", "zakaże", "i", "zakaże"]),
        ("saturacja saturacji", ["satura", "satura"]),
        # Short words keep their endings, so these forms do not match.
        ("ocena oceny", ["ocena", "oceny"]),
        # Stem alternation does not match either.
        ("ręka ręce", ["ręka", "ręce"]),
        # Unrelated words with a common six-letter prefix do match: the cost of the shortcut.
        ("informacja informatyk", ["inform", "inform"]),
        # Diacritics are kept: a word typed without them is another token.
        ("zakazenie", ["zakaze"]),
        # NFKC and case folding; digits and codes are kept whole; punctuation separates.
        (
            "SpO₂ 92%, RR 85/50, ST-PR-08.2.3, 38,5°C",
            ["spo2", "92", "rr", "85", "50", "st", "pr", "08", "2", "3", "38", "5", "c"],
        ),
        ("a_b", ["a", "b"]),
        ("", []),
        ("— … !!!", []),
    ],
)
def test_the_tokens_of_polish_text_are_as_stated(text, expected):
    assert tokens(text) == expected


def test_whole_words_without_a_prefix():
    assert tokens("Zakażenie zakażenia", prefix=None) == ["zakażenie", "zakażenia"]
    assert LexicalConfig(prefix=None).tokenizer == "nfkc-casefold-words-whole-v1"
    assert LexicalConfig().tokenizer == "nfkc-casefold-words-prefix6-v1"


@pytest.mark.parametrize(
    "changes", [{"prefix": 0}, {"k1": -0.1}, {"k1": math.inf}, {"b": 1.5}, {"b": -0.1}]
)
def test_a_bad_lexical_configuration_is_refused(changes):
    with pytest.raises(LexicalError):
        LexicalConfig(**changes)


# --- BM25 by hand ------------------------------------------------------------------------------

# N = 3 chunks, lengths 3, 2, 4: avgdl 3. df: kot 1, pies 2, ryba 2, żaba 1.
DOCS = [(A0, "kot pies kot"), (A1, "pies ryba"), (B0, "ryba ryba ryba żaba")]
IDF_RARE = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))  # ln(8/3): kot, żaba
IDF_HALF = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))  # ln(1.6): pies, ryba


def _term(idf, tf, dl, k1=1.2, b=0.75, avgdl=3.0):
    return idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))


def test_bm25_scores_three_chunks_as_computed_by_hand():
    index = Bm25Index(DOCS)
    assert (index.n, index.avgdl) == (3, 3.0)
    assert index.idf("kot") == pytest.approx(math.log(8 / 3))
    assert index.idf("pies") == pytest.approx(math.log(1.6))
    # "kot": only A0, tf 2 in a chunk of average length: ln(8/3) * 2 * 2.2 / (2 + 1.2).
    assert index.rank("kot") == [(A0, pytest.approx(IDF_RARE * 4.4 / 3.2))]
    # "pies": A1 (2 tokens) above A0 (3 tokens); tf 1 in each.
    (first, s1), (second, s2) = index.rank("pies")
    assert (first, second) == (A1, A0)
    assert s1 == pytest.approx(IDF_HALF * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 2 / 3)))
    assert s2 == pytest.approx(IDF_HALF)
    # "ryba żaba": B0 with ryba three times and the rare żaba, then A1; A0 holds neither.
    ranked = index.rank("Ryba, żaba!")
    assert [key for key, _ in ranked] == [B0, A1]
    assert ranked[0][1] == pytest.approx(_term(IDF_HALF, 3, 4) + _term(IDF_RARE, 1, 4))
    assert ranked[1][1] == pytest.approx(_term(IDF_HALF, 1, 2))


def test_a_query_word_given_twice_counts_twice():
    index = Bm25Index(DOCS)
    assert index.scores("kot kot")[A0] == pytest.approx(2 * index.scores("kot")[A0])


def test_the_inflected_query_finds_the_chunk_and_the_undiacritised_one_does_not():
    index = Bm25Index([(A0, "Podejrzenie zakażenia odcewnikowego"), (A1, "Ocena bólu")])
    assert [key for key, _ in index.rank("zakażeniem")] == [A0]
    assert index.rank("zakazeniem") == []
    assert index.rank("oceny") == []
    assert [key for key, _ in index.rank("ocena")] == [A1]


def test_equal_scores_go_by_document_and_chunk_number():
    same = "kontrola parametrów życiowych"
    index = Bm25Index([(("C", 2), same), (("B", 7), same), (("C", 0), same), (A0, "inne")])
    assert [key for key, _ in index.rank("parametry")] == [("B", 7), ("C", 0), ("C", 2)]


@pytest.mark.parametrize("query", ["", "   ", "?!", "słoń", "zaba"])
def test_an_empty_query_or_one_with_no_known_token_ranks_nothing(query):
    assert Bm25Index(DOCS).rank(query) == []


def test_a_chunk_with_no_token_counts_but_is_never_ranked():
    index = Bm25Index([*DOCS, (("C", 0), "— —")])
    assert (index.n, index.avgdl) == (4, 9 / 4)
    assert all(key != ("C", 0) for key, _ in index.rank("kot pies ryba żaba"))


def test_bm25_refuses_no_document_and_a_key_twice():
    with pytest.raises(LexicalError, match="no document"):
        Bm25Index([])
    with pytest.raises(LexicalError, match="twice"):
        Bm25Index([(A0, "a"), (A0, "b")])


# --- RRF by hand -------------------------------------------------------------------------------


def test_rrf_sums_one_over_k_plus_rank_as_computed_by_hand():
    a, b, c = ("A", 0), ("B", 0), ("C", 0)
    fused = rrf([[a, b, c], [c, a]])
    # a: 1/61 + 1/62; c: 1/63 + 1/61; b: 1/62 (in one ranking only).
    assert fused == [
        (a, Fraction(1, 61) + Fraction(1, 62)),
        (c, Fraction(1, 63) + Fraction(1, 61)),
        (b, Fraction(1, 62)),
    ]
    assert RRF_K == 60


def test_rrf_ties_go_by_key_whatever_the_input_order():
    first, second = ("B", 0), ("A", 5)
    fused = rrf([[first, second], [second, first]])
    assert fused[0][1] == fused[1][1]
    assert [key for key, _ in fused] == [second, first]


def test_rrf_scores_are_exact_where_floats_would_break_a_tie():
    # 1/66 + 1/99 == 1/72 + 1/88 as numbers; as floats they differ in the last bit.
    assert 1 / 66 + 1 / 99 != 1 / 72 + 1 / 88
    x, y = ("Z", 9), ("Y", 1)
    one = [(f"f{n}", 0) for n in range(40)]
    two = [(f"g{n}", 0) for n in range(40)]
    one[5], one[11] = x, y  # ranks 6 and 12
    two[38], two[27] = x, y  # ranks 39 and 28
    scores = dict(rrf([one, two]))
    assert scores[x] == scores[y] == Fraction(1, 66) + Fraction(1, 99)
    order = [key for key, _ in rrf([one, two]) if key in (x, y)]
    assert order == [y, x]


def test_rrf_with_an_empty_ranking_keeps_the_other_order():
    dense = [("B", 3), ("A", 9), ("C", 0), ("A", 1)]
    assert [key for key, _ in rrf([dense, []])] == dense


def test_rrf_refuses_a_chunk_twice_and_a_negative_k():
    with pytest.raises(FusionError):
        rrf([[A0, A0]])
    with pytest.raises(FusionError):
        rrf([[A0]], k=-1)
    assert rrf([[A0, A1]], k=0) == [(A0, Fraction(1)), (A1, Fraction(1, 2))]


# --- One query, three methods, by hand ---------------------------------------------------------

SPANS = {"A.1": Span("A", 0, 100), "A.2": Span("A", 100, 200), "B.1": Span("B", 0, 100)}
CHUNKS = {
    A0: StoredChunk("A", 0, ("A.1",), 0, 100, "kot pies kot", "-"),
    A1: StoredChunk("A", 1, ("A.2",), 100, 200, "pies ryba", "-"),
    B0: StoredChunk("B", 0, ("B.1",), 0, 100, "ryba ryba ryba żaba", "-"),
}
LEXICAL = LexicalIndex("v", "index-1", CHUNKS, Bm25Index(DOCS))


def _hit(key, distance):
    chunk = CHUNKS[key]
    return Hit(
        chunk.doc_code, chunk.chunk_no, chunk.clause_ids, chunk.char_start, chunk.char_end, distance
    )


DENSE = [_hit(A0, 0.1), _hit(A1, 0.2), _hit(B0, 0.3)]


def _query(text, gold=("B.1",), **more):
    return SheetQuery(
        id="q1", query_set="paraphrase", kind="paraphrase", gold=gold, text=text, **more
    )


def test_dense_bm25_and_rrf_rank_one_query_as_computed_by_hand():
    dense, bm25, fused = hybrid_results(LEXICAL, _query("ryba żaba"), DENSE, SPANS)
    assert [r.method for r in (dense, bm25, fused)] == ["dense", "bm25", "rrf"]
    # Dense has the gold B.1 third; BM25 ranks B0, A1 (A0 shares no token): gold first.
    assert dense.scores["strict"].chunk_rank == 3
    assert bm25.scores["strict"].chunk_rank == 1
    assert (dense.ranked, bm25.ranked, fused.ranked) == (3, 2, 3)
    # RRF: B0 1/63 + 1/61 = 124/3843, A1 2/62 = 1/31 (just under), A0 1/61.
    assert [(t.doc_code, t.chunk_no) for t in fused.top] == [B0, A1, A0]
    assert fused.top[0].value == pytest.approx(124 / 3843)
    assert fused.top[1].value == pytest.approx(1 / 31)
    assert fused.scores["strict"].chunk_rank == 1
    assert [t.value for t in dense.top] == [0.1, 0.2, 0.3]


def test_a_query_bm25_cannot_match_is_a_bm25_miss_and_keeps_the_dense_order_fused():
    dense, bm25, fused = hybrid_results(LEXICAL, _query("słoń"), DENSE, SPANS)
    assert (bm25.ranked, bm25.scores["strict"].chunk_rank, bm25.top) == (0, None, ())
    assert [(t.doc_code, t.chunk_no) for t in fused.top] == [A0, A1, B0]
    assert fused.scores["strict"].chunk_rank == dense.scores["strict"].chunk_rank == 3


def test_a_hard_negative_gets_its_confusable_rank_in_each_method():
    query = _query("kot", confusable_with="A.1")
    dense, bm25, fused = hybrid_results(LEXICAL, query, DENSE, SPANS)
    assert (dense.confusable_rank, bm25.confusable_rank, fused.confusable_rank) == (1, 1, 1)


def test_fusion_needs_the_whole_exact_ranking():
    with pytest.raises(HybridError, match="exact scan"):
        hybrid_results(LEXICAL, _query("ryba"), DENSE[:2], SPANS)
    moved = [*DENSE[:2], Hit("B", 0, ("B.1",), 5, 100, 0.3)]
    with pytest.raises(HybridError, match="another span"):
        hybrid_results(LEXICAL, _query("ryba"), moved, SPANS)


# --- The lexical index holds what the dense index embedded -------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Two variants (one clause, one fixed) built on the fake store; the sheet harness."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        sheet = Sheet(monkeypatch, tmp_path_factory.mktemp("lexical"))
        sheet.build("clause-title_section", "fixed-64-16")
        yield sheet


def _indexes(sheet):
    return [
        SheetIndex(variant_of(row.spec).name, row)
        for row in sheet.store.list_indexes(state="ready")
    ]


def test_each_chunk_is_indexed_under_the_text_its_vector_was_embedded_from(built):
    procedures = load_procedures(built.settings.procedures_dir)
    for index in _indexes(built):
        stored = built.store.read_chunks(index.row)
        texts = lexical_texts(index, stored, procedures)
        assert len(texts) == len(stored) == index.row.n_chunks
        for chunk in stored:
            embedded, _, _ = built.store.chunks[index.row.index_id][
                (chunk.doc_code, chunk.chunk_no)
            ]
            assert texts[(chunk.doc_code, chunk.chunk_no)] == embedded.embed_text
        if index.variant == "clause-title_section":
            # The title and the section heading are in the text, the clause number is not.
            first = stored[0]
            assert texts[(first.doc_code, first.chunk_no)] != first.text


def test_a_chunk_embedded_from_another_text_is_refused(built):
    procedures = load_procedures(built.settings.procedures_dir)
    for index in _indexes(built):
        stored = built.store.read_chunks(index.row)
        bad = [*stored[:-1], StoredChunk(**{**_fields(stored[-1]), "embed_sha256": "0" * 64})]
        with pytest.raises(HybridError, match="another text or span"):
            lexical_texts(index, bad, procedures)
        moved = [StoredChunk(**{**_fields(stored[0]), "char_end": stored[0].char_end + 1})]
        with pytest.raises(HybridError):
            lexical_texts(index, [*moved, *stored[1:]], procedures)
        with pytest.raises(HybridError, match="chunks read"):
            lexical_texts(index, stored[1:], procedures)


def _fields(chunk):
    return {
        name: getattr(chunk, name)
        for name in ("doc_code", "chunk_no", "clause_ids", "char_start", "char_end", "text")
    } | {"embed_sha256": chunk.embed_sha256}


# --- The store's read_chunks -------------------------------------------------------------------


class ChunkDb(RecordingDb):
    def __init__(self, state="ready", compat=None, missing=False):
        super().__init__()
        self.state, self.compat, self.missing = state, compat, missing

    def answer(self, text):
        if text.startswith("select compat_hash, state"):
            return [] if self.missing else [(self.compat or make_spec().compat_hash, self.state)]
        if text.startswith("select doc_code, chunk_no"):
            return [("ST-PR-01", 0, ["ST-PR-01.1.1"], 0, 10, "Tekst procedury.", "a" * 64)]
        return super().answer(text)


def _row():
    return IndexRow(uuid.uuid4(), make_spec(), "ready", 1, 1, datetime.now(UTC))


def test_read_chunks_is_one_constant_statement_after_the_state_check():
    db = ChunkDb()
    row = _row()
    (chunk,) = RetrievalStore(db).read_chunks(row)
    assert chunk == StoredChunk(
        "ST-PR-01", 0, ("ST-PR-01.1.1",), 0, 10, "Tekst procedury.", "a" * 64
    )
    assert "Tekst" not in repr(chunk)
    (check, _), (select, params) = db.statements
    assert check.startswith("select compat_hash, state")
    assert select == (
        "select doc_code, chunk_no, clause_ids, char_start, char_end, text, embed_sha256 from"
        ' "public"."retrieval_chunk" where index_id = %s order by doc_code, chunk_no'
    )
    assert params == (row.index_id,)


@pytest.mark.parametrize(
    ("db", "error"),
    [
        (ChunkDb(state="retired"), IndexStateError),
        (ChunkDb(compat="e" * 64), IndexMismatchError),
        (ChunkDb(missing=True), IndexNotFoundError),
    ],
)
def test_read_chunks_refuses_what_a_search_refuses(db, error):
    with pytest.raises(error):
        RetrievalStore(db).read_chunks(_row())
    assert len(db.statements) == 1


# --- A recorded embedding call read back -------------------------------------------------------

DIMS = 1024


def _f32(vector):
    return struct.unpack(f"<{len(vector)}f", struct.pack(f"<{len(vector)}f", *vector))


def _b64(vector):
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode()


def _bodies(inputs, vectors, *, indexes=None, model="embed-cpu"):
    request = json.dumps({"model": model, "input": inputs, "encoding_format": "base64"})
    data = [
        {"index": n, "embedding": _b64(v)}
        for n, v in zip(indexes or range(len(vectors)), vectors, strict=True)
    ]
    response = json.dumps({"data": data, "usage": {"prompt_tokens": 7}})
    return request.encode(), response.encode()


def test_a_recorded_call_reads_back_as_the_adapter_reads_an_answer():
    vectors = [_f32(unit_vector("a")), _f32(unit_vector("b"))]
    request, response = _bodies(["q: a", "q: b"], vectors, indexes=[1, 0])
    got = recorded_embedding(request, response, dimensions=DIMS, normalisation="l2")
    assert got.served_name == "embed-cpu"
    assert got.inputs == ("q: a", "q: b")
    # In input order: the answer listed index 1 first.
    assert got.vectors == (vectors[1], vectors[0])
    assert got.prompt_tokens == 7
    assert "q: a" not in repr(got)


@pytest.mark.parametrize(
    ("bodies", "kind"),
    [
        (_bodies(["a"], [_f32(unit_vector("a"))] * 2), "wrong_count"),
        (_bodies(["a"], [_f32(unit_vector("a", 8))]), "wrong_dimensions"),
        (_bodies(["a"], [[2.0] * DIMS]), "not_normalised"),
        ((b'{"model": "m", "input": []}', b'{"data": []}'), "bad_response"),
        ((b"not json", b"{}"), "bad_response"),
        (
            (b'{"model": "m", "input": ["a"]}', b'{"data": [{"index": 0, "embedding": "!"}]}'),
            "bad_response",
        ),
    ],
)
def test_a_recorded_call_is_refused_as_a_live_answer_would_be(bodies, kind):
    with pytest.raises(EmbeddingError) as caught:
        recorded_embedding(*bodies, dimensions=DIMS, normalisation="l2")
    assert caught.value.kind == kind


# --- The sheet with --hybrid and the replay, on the fake store ---------------------------------


class LoggingEmbedder(FakeEmbedder):
    """The fake embedder on the query placement, writing each call to the call log as the
    adapter does (request body, base64 float32 answer), so a run can be replayed from it."""

    def __init__(self, calllog, **kw):
        super().__init__(engine={"build": "b1-test", "served_name": "embed-cpu", "args": {}}, **kw)
        self._log = calllog

    async def embed(self, texts, kind):
        prefix = self.prefix(kind)
        vectors = [_f32(unit_vector(text, self.dimensions)) for text in texts]
        request, response = _bodies([prefix + text for text in texts], vectors)
        call_id, started = uuid.uuid4().hex, datetime.now(UTC)
        await self._log.append(
            RequestEntry(
                call_id=call_id,
                started_at=started,
                model_id=self.embedder_id,
                config_version=self.config_version,
                adapter="openai_compat_embeddings",
                endpoint="unix:/fake/router.sock",
                body=Body.of(request),
            )
        )
        await self._log.append(
            OutcomeEntry(
                call_id=call_id,
                started_at=started,
                status="ok",
                body=Body.of(response),
                latency_ms=2,
                prompt_tokens=7,
            )
        )
        self.calls.append((kind, tuple(texts)))
        return EmbedResult(
            vectors=tuple(vectors),
            kind=kind,
            prefix=prefix,
            embedder_id=self.embedder_id,
            compat_hash=self.compat_hash,
            config_version=self.config_version,
            placement=self.placement,
            latency_ms=2,
            prompt_tokens=7,
            call_ids=(call_id,),
        )


@pytest.fixture(scope="module")
def hybrid_runs(built):
    """A live sheet run with --hybrid (queries logged as the adapter logs them), then the
    replay of that run from the call log."""
    sheet = built
    entry = fake_entry()

    def open_logging(settings, *, placement, **_):
        if placement == settings.embed_query_placement:
            embedder = LoggingEmbedder(
                JsonlCallLog(settings.calllog_dir),
                compat_hash=compat_hash(entry),
                placement=placement,
            )
        else:
            embedder = FakeEmbedder(compat_hash=compat_hash(entry), placement=placement)
        sheet.embedders.append(embedder)
        return embedder

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(commands_module, "open_embedder", open_logging)
        live = sheet.run("retrieval-sheet", "case-01", "--allow-evict", "--hybrid", *TWO)
        assert live[0] == 0, live[2]
        run_id = run_dir(sheet, live[1]).name
        opened = len(sheet.embedders)
        replayed = sheet.run("retrieval", "hybrid", run_id)
        assert replayed[0] == 0, replayed[2]
        assert len(sheet.embedders) == opened, "the replay opened an embedder"
    return sheet, run_id, live, replayed


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_sheet_with_hybrid_writes_its_two_files_and_prints_the_section(hybrid_runs):
    sheet, run_id, (_, out, _), _ = hybrid_runs
    directory = sheet.runs / run_id
    names = sorted(path.name for path in directory.iterdir())
    assert names == sorted(
        ["results.jsonl", "summary.json", "manifest.json", "hybrid.jsonl", "hybrid-summary.json"]
    )
    for path in directory.iterdir():
        assert path.stat().st_mode & 0o777 == 0o600
    rows = _jsonl(directory / "hybrid.jsonl")
    # 81 queries, two indexes, three methods.
    assert len(rows) == 81 * 2 * 3
    assert {row["method"] for row in rows} == {"dense", "bm25", "rrf"}
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["lexical"]["fusion"] == {"method": "rrf", "k": 60}
    assert manifest["lexical"]["bm25"]["tokenizer"] == "nfkc-casefold-words-prefix6-v1"
    assert "## Dense, BM25 and RRF fusion side by side (exact scan)" in out
    assert "## Against dense-only (strict gold, chunk level; sign test on hit@3)" in out
    assert "RRF fusion changes R@5 from" in out
    assert out.rstrip().splitlines()[-1] == (
        f"files: {run_id}/ (results.jsonl, summary.json, manifest.json, hybrid.jsonl,"
        " hybrid-summary.json)"
    )


def test_the_dense_rows_of_the_hybrid_part_are_the_sheets_exact_rows(hybrid_runs):
    sheet, run_id, _, _ = hybrid_runs
    directory = sheet.runs / run_id
    exact = {
        (row["variant"], row["query_id"]): row["ranks"]
        for row in _jsonl(directory / "results.jsonl")
        if row["search"] == "exact"
    }
    dense = {
        (row["variant"], row["query_id"]): row["ranks"]
        for row in _jsonl(directory / "hybrid.jsonl")
        if row["method"] == "dense"
    }
    assert dense == exact


def test_the_summary_numbers_follow_from_the_rows(hybrid_runs):
    sheet, run_id, _, _ = hybrid_runs
    directory = sheet.runs / run_id
    summary = json.loads((directory / "hybrid-summary.json").read_text())
    rows = _jsonl(directory / "hybrid.jsonl")
    for entry in summary["metrics"]:
        if entry["gold"] != "strict" or entry["query_set"] != "paraphrase":
            continue
        ranks = [
            row["ranks"]["strict"]["chunk_rank"]
            for row in rows
            if (row["variant"], row["method"], row["query_set"])
            == (entry["variant"], entry["method"], "paraphrase")
        ]
        hits = sum(1 for rank in ranks if rank is not None and rank <= 5)
        assert entry["summary"]["recall"]["@5"] == {"hits": hits, "total": len(ranks)}
    against = summary["against_dense"]
    assert {(e["method"], e["query_set"]) for e in against} == {
        (m, s) for m in ("bm25", "rrf") for s in ("key", "fact", "deviation", "paraphrase")
    }
    for e in against:
        for cell in e["recall"].values():
            assert cell["delta"] == cell["method"] - cell["dense"]


def test_the_explorer_still_reads_a_run_made_with_hybrid(hybrid_runs):
    sheet, run_id, _, _ = hybrid_runs
    run = explorer_read_run(sheet.runs, run_id)
    assert run.run_id == run_id
    assert {search.search for search in run.manifest.searches} == {"exact", "hnsw"}


def test_no_query_text_reaches_the_hybrid_files_or_the_printed_sheet(hybrid_runs):
    sheet, _, (_, live_out, live_err), (_, replay_out, replay_err) = hybrid_runs
    # Texts long enough not to occur by chance in a file of ids and numbers.
    texts = [query.text for query in all_queries() if len(query.text) > 20]
    assert len(texts) > 70
    places = {
        str(path): path.read_text(encoding="utf-8")
        for directory in sheet.runs.iterdir()
        for path in directory.iterdir()
    }
    places |= {"live out": live_out, "live err": live_err, "out": replay_out, "err": replay_err}
    for name, content in places.items():
        leaked = [text for text in texts if text in content]
        assert not leaked, f"a query text in {name}"


def _replay_dir(sheet, out):
    return run_dir(sheet, out)


def test_the_replay_from_the_call_log_gives_the_live_hybrid_numbers_back(hybrid_runs):
    sheet, run_id, _, (_, out, _) = hybrid_runs
    replay = _replay_dir(sheet, out)
    assert sorted(path.name for path in replay.iterdir()) == [
        "hybrid-manifest.json",
        "hybrid-summary.json",
        "hybrid.jsonl",
    ]
    live = json.loads((sheet.runs / run_id / "hybrid-summary.json").read_text())
    again = json.loads((replay / "hybrid-summary.json").read_text())
    for part in ("metrics", "against_dense", "hard_negatives", "bm25_coverage", "lexical"):
        assert again[part] == live[part]

    def strip(rows):
        return [{k: v for k, v in row.items() if k != "run_id"} for row in rows]

    assert strip(_jsonl(replay / "hybrid.jsonl")) == strip(
        _jsonl(sheet.runs / run_id / "hybrid.jsonl")
    )
    record = json.loads((replay / "hybrid-manifest.json").read_text())
    assert record["replay_of"] == run_id
    assert record["command"] == "python -m hugin retrieval hybrid"
    assert record["query_vectors"]["calls"] == 81
    assert record["verified"]["exact_rows"] == 81 * 2
    assert record["verified"]["max_distance_difference"] == 0.0
    assert out.startswith(f"# Hybrid re-score of retrieval run {run_id}: case-01, run ")
    assert "No model call." in out
    assert f"{81 * 2} exact rows give the run's stored rows back" in out


def _copy_run(sheet, run_id, change_manifest=None, change_row=None):
    """A copy of the run under a new id, its manifest or one exact row changed."""
    new_id = f"{run_id[:-6]}{'f' * 6}" if not run_id.endswith("ffffff") else f"{run_id[:-6]}eeeeee"
    target = sheet.runs / new_id
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(mode=0o700)
    manifest = json.loads((sheet.runs / run_id / "manifest.json").read_text())
    manifest["run_id"] = new_id
    if change_manifest:
        change_manifest(manifest)
    (target / "manifest.json").write_text(json.dumps(manifest))
    rows = _jsonl(sheet.runs / run_id / "results.jsonl")
    changed = False
    for row in rows:
        row["run_id"] = new_id
        if change_row and not changed and row["search"] == "exact":
            change_row(row)
            changed = True
    (target / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return new_id


def test_the_replay_refuses_a_run_whose_stored_rows_it_cannot_give_back(hybrid_runs):
    sheet, run_id, _, _ = hybrid_runs

    def nudge(row):
        row["top"][0]["distance"] += 1e-3

    copy = _copy_run(sheet, run_id, change_row=nudge)
    code, out, err = sheet.run("retrieval", "hybrid", copy)
    assert code == 1
    assert "do not give the stored run back (1 problems)" in err
    assert "a top-five distance differs by 1.0e-03" in err
    assert out == ""


def test_the_replay_refuses_a_run_that_is_not_fresh(hybrid_runs):
    sheet, run_id, _, _ = hybrid_runs

    def other_corpus(manifest):
        manifest["corpus"]["sha256"] = "0" * 64

    code, _, err = sheet.run("retrieval", "hybrid", _copy_run(sheet, run_id, other_corpus))
    assert code == 1
    assert "is not fresh" in err
    assert "the procedures changed since the run" in err


def test_the_replay_refuses_calls_missing_from_the_call_log(hybrid_runs, tmp_path):
    sheet, run_id, _, _ = hybrid_runs
    settings = sheet.settings
    sheet.settings = settings.model_copy(update={"calllog_dir": tmp_path / "empty"})
    try:
        code, _, err = sheet.run("retrieval", "hybrid", run_id)
    finally:
        sheet.settings = settings
    assert code == 1
    assert "embedding calls of the run not in the call log" in err
    assert "(81 problems)" in err


def test_the_replay_refuses_a_query_whose_text_changed_since_the_run(hybrid_runs, monkeypatch):
    sheet, run_id, _, _ = hybrid_runs
    original = key_queries

    def edited(key):
        queries = original(key)
        first = queries[0]
        queries[0] = SheetQuery(
            id=first.id,
            query_set=first.query_set,
            kind=first.kind,
            gold=first.gold,
            text=first.text + " (zmienione)",
            lenient=first.lenient,
        )
        return queries

    monkeypatch.setattr(hybrid_replay, "key_queries", edited)
    code, _, err = sheet.run("retrieval", "hybrid", run_id)
    assert code == 1
    assert "the text embedded is not the query's text now" in err
    assert "zmienione" not in err


def test_the_replay_takes_a_run_id_of_the_sheets_form_only(hybrid_runs):
    sheet, _, _, _ = hybrid_runs
    with pytest.raises(SystemExit):
        sheet.run("retrieval", "hybrid", "../manifest")


def test_a_replay_record_names_its_hashes(hybrid_runs):
    sheet, run_id, _, (_, out, _) = hybrid_runs
    record = json.loads((_replay_dir(sheet, out) / "hybrid-manifest.json").read_text())
    manifest = json.loads((sheet.runs / run_id / "manifest.json").read_text())
    assert record["corpus"]["sha256"] == manifest["corpus"]["sha256"]
    assert record["case"]["key"]["sha256"] == manifest["case"]["key"]["sha256"]
    key_file = sheet.settings.cases_dir / "case-01" / "key" / "key.yaml"
    assert record["case"]["key"]["sha256"] == hashlib.sha256(key_file.read_bytes()).hexdigest()
    assert record["embedder"]["query_served_name"] == "embed-cpu"
    assert [i["variant"] for i in record["indexes"]] == ["clause-title_section", "fixed-64-16"]


def test_the_sheet_without_hybrid_writes_and_prints_what_it_did_before(built):
    code, out, err = built.run(
        "retrieval-sheet", "case-01", "--allow-evict", "--set", "paraphrase", *TWO
    )
    assert code == 0, err
    directory = run_dir(built, out)
    assert sorted(path.name for path in directory.iterdir()) == [
        "manifest.json",
        "results.jsonl",
        "summary.json",
    ]
    assert "lexical" not in json.loads((directory / "manifest.json").read_text())
    assert "BM25" not in out
    assert out.rstrip().splitlines()[-1] == (
        f"files: {directory.name}/ (results.jsonl, summary.json, manifest.json)"
    )
