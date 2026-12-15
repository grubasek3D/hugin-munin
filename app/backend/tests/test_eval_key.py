"""Retrieval step 7: the key reader (``hugin.eval.key``) and the sheet's query providers
(``hugin.retrieval.queries``).

The expected counts and gold are read from ``key/key.yaml`` here with plain ``yaml`` and
compared with what the reader gives, so the test does not trust the reader to describe the
key. This test reads ``key/``; V14 binds the loader, not the tests.
"""

import hashlib
import shutil

import pytest
import yaml

from hugin.case import loader
from hugin.core.config import REPO_ROOT
from hugin.eval import KeyCitation, KeyReadError, read_key
from hugin.eval import key as key_module
from hugin.retrieval import load_procedures
from hugin.retrieval.queries import (
    QueryError,
    SheetQuery,
    check_gold,
    gold_of,
    key_queries,
    paraphrase_queries,
    views_of,
)

pytestmark = pytest.mark.unit

CASES = REPO_ROOT / "testdata" / "cases"
PARAPHRASES = REPO_ROOT / "testdata" / "retrieval" / "paraphrases.yaml"
RAW = yaml.load(  # the C build of the safe loader
    (CASES / "case-01" / "key" / "key.yaml").read_bytes(), Loader=yaml.CSafeLoader
)
# A small key of the same shape, for the refusals: a few items with the fields the reader takes
# and one it does not (``event_ids``).
SMALL = {
    "case_id": "case-x1",
    "key_format": 2,
    "author": RAW["author"],
    "facts": [
        {k: f[k] for k in ("id", "kind", "statement_pl", "clause_refs", "event_ids")}
        for f in RAW["facts"][:6]
    ],
    "deviations": [
        {k: d[k] for k in ("id", "category", "statement_pl", "clause_id", "also_acceptable")}
        for d in RAW["deviations"][:2]
    ],
}


@pytest.fixture(scope="module")
def case_key():
    return read_key(CASES, "case-01")


@pytest.fixture(scope="module")
def clauses():
    return {
        clause.id: clause
        for procedure in load_procedures(REPO_ROOT / "testdata" / "procedures")
        for clause in procedure.clauses
    }


@pytest.fixture
def case_dir(tmp_path):
    """The small key under ``tmp_path/cases/case-x1``, to break."""
    target = tmp_path / "cases" / "case-x1" / "key"
    target.mkdir(parents=True)
    (target / "key.yaml").write_text(yaml.safe_dump(SMALL, allow_unicode=True), encoding="utf-8")
    return tmp_path / "cases"


def write_key(cases, data):
    (cases / "case-x1" / "key" / "key.yaml").write_text(
        yaml.safe_dump(data, allow_unicode=True), encoding="utf-8"
    )


# --- The key of case 1 -------------------------------------------------------------------------


def test_case_01_gives_the_40_facts_with_clause_refs_then_the_14_deviations(case_key):
    queries = key_queries(case_key)
    facts = [f for f in RAW["facts"] if f["clause_refs"]]
    assert len(facts) == 40
    assert len(RAW["deviations"]) == 14
    assert [q.id for q in queries] == [f["id"] for f in facts] + [
        d["id"] for d in RAW["deviations"]
    ]
    for query, fact in zip(queries, facts, strict=False):
        assert query.query_set == "fact"
        assert query.kind == fact["kind"]
        assert query.gold == query.lenient == tuple(fact["clause_refs"])
        assert query.text == fact["statement_pl"]
    for query, deviation in zip(queries[40:], RAW["deviations"], strict=True):
        assert query.query_set == "deviation"
        assert query.kind == deviation["category"]
        assert query.gold == (deviation["clause_id"],)
        assert query.lenient == (deviation["clause_id"], *deviation["also_acceptable"])
        assert query.text == deviation["statement_pl"]


def test_a_deviation_has_a_strict_and_a_lenient_gold(case_key):
    by_id = {q.id: q for q in key_queries(case_key)}
    first = by_id["dev.01"]
    assert gold_of(first, "strict") == ("ST-PR-01.4.1",)
    assert gold_of(first, "lenient") == ("ST-PR-01.4.1", "ST-PR-01.4.4")
    assert views_of("deviation") == ("strict", "lenient", "no_st_pr_09")
    assert views_of("fact") == views_of("paraphrase") == ("strict", "no_st_pr_09")


def test_the_key_records_its_hash_and_author_for_the_manifest(case_key):
    key = case_key
    raw = (CASES / "case-01" / "key" / "key.yaml").read_bytes()
    assert key.sha256 == hashlib.sha256(raw).hexdigest()
    assert key.key_format == 2
    assert key.author == RAW["author"]


def test_every_gold_clause_of_case_01_and_the_paraphrases_is_a_procedure_clause(clauses, case_key):
    queries = key_queries(case_key) + paraphrase_queries(PARAPHRASES)
    check_gold(queries, clauses)


def test_the_reader_does_not_go_through_the_case_loader(monkeypatch):
    def used(*_args, **_kwargs):
        pytest.fail("the loader was used")

    for name in ("load_case", "read_manifest", "_open_case_dir", "_read_fd", "_open_at"):
        monkeypatch.setattr(loader, name, used)
    assert len(read_key(CASES, "case-01").facts) == len(RAW["facts"])


def test_the_reader_is_not_part_of_the_case_package():
    # V14: the case loader's package never imports the key reader.
    for path in (REPO_ROOT / "app" / "backend" / "hugin" / "case").rglob("*.py"):
        assert "hugin.eval" not in path.read_text(encoding="utf-8"), path.name


# --- No statement shows ------------------------------------------------------------------------


def test_no_statement_shows_in_a_repr(case_key):
    key = case_key
    queries = key_queries(key) + paraphrase_queries(PARAPHRASES)
    shown = repr(key) + "".join(repr(q) for q in queries)
    for query in queries:
        assert query.text not in shown


def test_an_error_names_the_item_and_field_never_the_statement(case_dir):
    data = dict(SMALL)
    facts = [dict(f) for f in data["facts"]]
    statement = facts[3]["statement_pl"]
    facts[3]["clause_refs"] = [statement]  # a statement where a clause id belongs
    data["facts"] = facts
    write_key(case_dir, data)
    with pytest.raises(KeyReadError) as refused:
        read_key(case_dir, "case-x1")
    message = str(refused.value)
    assert f"facts.{facts[3]['id']}" in message
    assert statement not in message
    assert statement[:20] not in message


def test_a_fact_keeps_its_citations_by_source_and_offsets_only(case_key):
    """The value echo measure (``hugin.eval.echo``) needs where each fact stands, not what."""
    raw = {f["id"]: f.get("citations") or [] for f in RAW["facts"]}
    for fact in case_key.facts:
        expected = [(c["source_id"], c["char_start"], c["char_end"]) for c in raw[fact.id]]
        assert [(c.source_id, c.char_start, c.char_end) for c in fact.citations] == expected
    cited = {c.source_id for fact in case_key.facts for c in fact.citations}
    assert {"s05", "s06", "s07", "s15", "s17"} <= cited
    assert set(KeyCitation.model_fields) == {"source_id", "char_start", "char_end"}
    shown = repr(case_key)
    quotes = [c["quote"] for f in RAW["facts"] for c in f.get("citations") or []]
    assert not [quote for quote in quotes if len(quote) > 12 and quote in shown]


def test_a_citation_that_is_not_a_span_is_refused(case_dir):
    data = dict(SMALL)
    facts = [dict(f) for f in data["facts"]]
    quote = "tekst cytatu z dokumentu"
    facts[1]["citations"] = [{"source_id": "s05", "char_start": 9, "char_end": 9, "quote": quote}]
    data["facts"] = facts
    write_key(case_dir, data)
    with pytest.raises(KeyReadError, match=rf"facts\.{facts[1]['id']}\.citations") as refused:
        read_key(case_dir, "case-x1")
    assert quote not in str(refused.value)
    facts[1]["citations"] = [{"source_id": "../s05", "char_start": 1, "char_end": 9}]
    write_key(case_dir, data)
    with pytest.raises(KeyReadError, match="source_id"):
        read_key(case_dir, "case-x1")


# --- Refusals ----------------------------------------------------------------------------------


@pytest.mark.parametrize("case_id", ["../case-01", "case-01/key", "Case-01", "", "-x", "a" * 70])
def test_a_case_id_that_is_not_a_plain_name_is_refused(case_id):
    with pytest.raises(KeyReadError, match=r"plain|lower-case"):
        read_key(CASES, case_id)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"key_format": 1}, "key_format"),
        ({"case_id": "case-01"}, "its case_id is not case-x1"),
        ({"facts": None}, "facts"),
        ({"author": ""}, "author"),
    ],
)
def test_a_key_of_another_shape_is_refused(case_dir, change, message):
    write_key(case_dir, SMALL | change)
    with pytest.raises(KeyReadError, match=message):
        read_key(case_dir, "case-x1")


def test_a_repeated_id_or_a_malformed_clause_id_is_refused(case_dir):
    data = dict(SMALL)
    data["deviations"] = [*SMALL["deviations"], SMALL["deviations"][0]]
    write_key(case_dir, data)
    with pytest.raises(KeyReadError, match=r"ids repeat: dev\.01"):
        read_key(case_dir, "case-x1")
    data["deviations"] = [dict(SMALL["deviations"][0], clause_id="PR-01.4.1")]
    write_key(case_dir, data)
    with pytest.raises(KeyReadError, match=r"deviations\.dev\.01: .*clause id"):
        read_key(case_dir, "case-x1")


def test_a_linked_huge_or_broken_key_file_is_refused(case_dir, tmp_path, monkeypatch):
    path = case_dir / "case-x1" / "key" / "key.yaml"
    moved = tmp_path / "elsewhere.yaml"
    shutil.move(path, moved)
    path.symlink_to(moved)
    with pytest.raises(KeyReadError, match="symbolic link"):
        read_key(case_dir, "case-x1")
    path.unlink()
    path.write_bytes(b"facts: [\n")
    with pytest.raises(KeyReadError, match=r"not UTF-8 YAML \(.*Error\)"):
        read_key(case_dir, "case-x1")
    path.write_bytes(b"- a list\n")
    with pytest.raises(KeyReadError, match="not a mapping"):
        read_key(case_dir, "case-x1")
    monkeypatch.setattr(key_module, "MAX_KEY_BYTES", 100)
    path.write_bytes(b"#" * 101)
    with pytest.raises(KeyReadError, match="larger than 100 bytes"):
        read_key(case_dir, "case-x1")
    with pytest.raises(KeyReadError, match="No such file"):
        read_key(case_dir, "case-x2")


# --- The paraphrase set and the gold views -----------------------------------------------------


def test_the_paraphrase_set_has_22_paraphrases_and_5_hard_negatives():
    raw = yaml.safe_load(PARAPHRASES.read_text(encoding="utf-8"))["queries"]
    queries = paraphrase_queries(PARAPHRASES)
    assert [q.id for q in queries] == [item["id"] for item in raw]
    assert [q.kind for q in queries].count("paraphrase") == 22
    negatives = [q for q in queries if q.kind == "hard_negative"]
    assert len(negatives) == 5
    for query, item in zip(queries, raw, strict=True):
        assert query.query_set == "paraphrase"
        assert query.gold == query.lenient == tuple(item["gold"])
        assert query.confusable_with == item.get("confusable_with")
    assert all(q.confusable_with for q in negatives)


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ({"id": "p-90", "kind": "paraphrase", "text": "t", "gold": ["ST-PR-01.1.1"],
          "confusable_with": "ST-PR-01.1.2"}, "hard negatives only"),
        ({"id": "n-90", "kind": "hard_negative", "text": "t", "gold": ["ST-PR-01.1.1"]},
         "hard negatives only"),
        ({"id": "x-90", "kind": "paraphrase", "text": "t", "gold": ["ST-PR-01.1.1"]}, "id"),
        ({"id": "p-90", "kind": "paraphrase", "text": "t", "gold": []}, "gold"),
        ({"id": "p-90", "kind": "other", "text": "t", "gold": ["ST-PR-01.1.1"]}, "kind"),
    ],
)  # fmt: skip
def test_a_paraphrase_file_of_another_shape_is_refused(tmp_path, item, message):
    path = tmp_path / "paraphrases.yaml"
    path.write_text(yaml.safe_dump({"queries": [item]}), encoding="utf-8")
    with pytest.raises(QueryError, match=message):
        paraphrase_queries(path)


def test_without_st_pr_09_drops_the_four_facts_and_p_21_that_cite_it_alone(case_key):
    queries = key_queries(case_key) + paraphrase_queries(PARAPHRASES)
    dropped = [q.id for q in queries if not gold_of(q, "no_st_pr_09")]
    cite_it = [q.id for q in queries if any(c.startswith("ST-PR-09.") for c in q.gold)]
    assert len(dropped) == 5
    assert "p-21" in dropped
    assert dropped == cite_it  # on case 1 every query that cites ST-PR-09 cites it alone
    for query in queries:
        assert all(not c.startswith("ST-PR-09.") for c in gold_of(query, "no_st_pr_09"))


def test_a_gold_or_confusable_clause_outside_the_corpus_is_refused(clauses):
    def query(**changes):
        fields = {"id": "q-1", "query_set": "fact", "kind": "order", "gold": ("ST-PR-01.1.1",)}
        return SheetQuery(text="t", **(fields | changes))

    check_gold([query()], clauses)
    with pytest.raises(QueryError, match=r"q-1: clause ST-PR-01\.9\.9 is not in the procedures"):
        check_gold([query(gold=("ST-PR-01.9.9",))], clauses)
    with pytest.raises(QueryError, match=r"ST-PR-01\.9\.8"):
        check_gold([query(confusable_with="ST-PR-01.9.8")], clauses)
    with pytest.raises(QueryError, match="also gold"):
        check_gold([query(confusable_with="ST-PR-01.1.1")], clauses)
    with pytest.raises(QueryError, match="q-1 repeats"):
        check_gold([query(), query()], clauses)
    with pytest.raises(QueryError, match="no gold"):
        query(gold=())
