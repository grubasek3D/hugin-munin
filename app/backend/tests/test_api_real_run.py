"""The explorer's answers against the real retrieval sheet run of case 1, read independently.

``tests/api_runs.py`` builds a made-up run; here the stored run under ``var/retrieval/`` (the
sheet's own ``results.jsonl``, gitignored) is parsed with plain ``json`` and ``yaml`` and every
fact, variant, search and depth the API answers is compared with it. Offline: the store's list
of ready indexes is a fake taken from the manifest. Skipped where the run is absent (a fresh
clone).
"""

import json
from uuid import UUID

import pytest
import yaml
from fastapi.testclient import TestClient

from hugin.api.app import create_app
from hugin.api.data import load_explorer
from hugin.api.freshness import ReadyIndex
from hugin.case.loader import load_case
from hugin.core.config import REPO_ROOT, Settings
from tests.api_runs import explorer_run_id

REAL_RUN = explorer_run_id()
RUN_DIR = REPO_ROOT / "var" / "retrieval" / REAL_RUN
CASE_DIR = REPO_ROOT / "testdata" / "cases" / "case-01"
BASE = "http://127.0.0.1"

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(not RUN_DIR.is_dir(), reason="the real sheet run is not on this machine"),
]


@pytest.fixture(scope="module")
def manifest():
    return json.loads((RUN_DIR / "manifest.json").read_text())


@pytest.fixture(scope="module")
def rows():
    lines = (RUN_DIR / "results.jsonl").read_text().splitlines()
    parsed = [json.loads(line) for line in lines]
    return [row for row in parsed if row.get("query_set") == "fact"]


@pytest.fixture(scope="module")
def raw_key():
    return yaml.load((CASE_DIR / "key" / "key.yaml").read_bytes(), Loader=yaml.CSafeLoader)


@pytest.fixture(scope="module")
def client(manifest):
    ready = [
        ReadyIndex(
            UUID(index["index_id"]),
            manifest["embedder"]["compat_hash"],
            manifest["corpus"]["sha256"],
        )
        for index in manifest["indexes"]
    ]
    data = load_explorer(Settings(_env_file=None), REAL_RUN, lambda _id: ready)
    return TestClient(create_app(data), base_url=BASE)


def test_every_row_of_the_run_is_answered_with_its_stored_ranking(client, manifest, rows, raw_key):
    gold_of = {f["id"]: set(f.get("clause_refs", [])) for f in raw_key["facts"]}
    variant_of = {i["index_id"]: i["variant"] for i in manifest["indexes"]}
    checked = 0
    for row in rows:
        gold = gold_of[row["query_id"]]
        variant = variant_of[row["index_id"]]
        assert row["variant"] == variant
        top = row["top"]
        for k in (1, 3, len(top)):
            params = {"variant": variant, "search": row["search"], "k": k}
            if row["ef_search"] is not None:
                params["ef_search"] = row["ef_search"]
            response = client.get(
                f"/api/cases/case-01/facts/{row['query_id']}/clauses", params=params
            )
            assert response.status_code == 200, (row["query_id"], variant, params)
            body = response.json()
            assert body["run_id"] == REAL_RUN
            assert (body["variant"], body["search"], body["ef_search"]) == (
                variant,
                row["search"],
                row["ef_search"],
            )
            assert body["origin"] == "key"
            assert body["searched"] is True
            assert set(body["gold_clause_ids"]) == gold
            assert len(body["hits"]) == k
            for rank, (hit, stored) in enumerate(zip(body["hits"], top[:k], strict=True), 1):
                assert hit["rank"] == rank
                assert hit["chunk_no"] == stored["chunk_no"]
                assert hit["doc_code"] == stored["doc_code"]
                assert hit["distance"] == pytest.approx(stored["distance"])
                assert [c["clause_id"] for c in hit["clauses"]] == stored["clause_ids"]
                assert [c["gold"] for c in hit["clauses"]] == [
                    c in gold for c in stored["clause_ids"]
                ]
                assert hit["gold"] == bool(gold & set(stored["clause_ids"]))
            checked += 1
    assert checked == 3 * len(rows) > 1000


def test_a_gold_clause_outside_the_top_k_is_reported_missed_not_hidden(client, rows, raw_key):
    """No hit is marked gold when the stored top k holds none, and the answer then still
    carries the key's gold ids and the run's rank of it (or null beyond the search's depth), so
    a reader sees it was missed, not that it was never asked."""
    gold_of = {f["id"]: set(f.get("clause_refs", [])) for f in raw_key["facts"]}
    missed = 0
    for row in rows:
        stored = row["top"][:1]
        if gold_of[row["query_id"]] & {c for h in stored for c in h["clause_ids"]}:
            continue
        params = {"variant": row["variant"], "search": row["search"], "k": 1}
        if row["ef_search"] is not None:
            params["ef_search"] = row["ef_search"]
        body = client.get(
            f"/api/cases/case-01/facts/{row['query_id']}/clauses", params=params
        ).json()
        assert not any(hit["gold"] for hit in body["hits"])
        assert set(body["gold_clause_ids"]) == gold_of[row["query_id"]]
        assert body["gold_rank"] is not None
        strict = row["ranks"]["strict"]
        assert body["gold_rank"]["clause_rank"] == strict["clause_rank"]
        assert body["gold_rank"]["chunk_rank"] == strict["chunk_rank"]
        assert body["gold_rank"]["depth"] == row["depth"]
        missed += 1
    assert missed > 20


def test_the_clause_text_of_every_hit_is_in_its_procedure_file(client, rows):
    procedures = REPO_ROOT / "testdata" / "procedures"
    seen = set()
    for row in rows:
        if row["search"] != "exact" or row["variant"] != "clause-title_section":
            continue
        body = client.get(
            f"/api/cases/case-01/facts/{row['query_id']}/clauses", params={"k": 5}
        ).json()
        for hit in body["hits"]:
            for clause in hit["clauses"]:
                (path,) = procedures.glob(f"{clause['procedure_code']}-*.md")
                assert clause["text"].strip() in path.read_text(encoding="utf-8")
                seen.add(clause["clause_id"])
    assert len(seen) > 30


def test_every_citation_of_the_key_is_the_quote_at_its_span_in_every_source(client, raw_key):
    """All sources, the grid sources included: the fragment endpoint returns the quote at
    the key's span, marked, in code points of the rendered text."""
    case = load_case(CASE_DIR)
    kinds = {s.source_id: s.source_kind for s in case.sources}
    cited_kinds = set()
    for fact in raw_key["facts"]:
        for citation in fact.get("citations", []):
            sid, lo, hi = citation["source_id"], citation["char_start"], citation["char_end"]
            body = client.get(
                f"/api/cases/case-01/sources/{sid}/text",
                params={"start": lo, "end": hi, "context": 20},
            ).json()
            offset = body["highlight"]["char_start"] - body["fragment_start"]
            width = hi - lo
            assert body["text"][offset : offset + width] == citation["quote"], (fact["id"], sid)
            assert body["highlight"] == {"char_start": lo, "char_end": hi}
            cited_kinds.add(kinds[sid])
    assert len(cited_kinds) >= 2, cited_kinds
