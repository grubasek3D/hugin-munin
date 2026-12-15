"""Step EX-API: the case explorer's read-only API on case 1, offline (FastAPI's test client, a
stored run written by ``tests/api_runs.py``, no store, no model).

The expected values come from the key file read with plain ``yaml`` and from the case loader,
not from the API's own data, so a test does not trust the API to describe the case. This test
reads ``key/``; V14 binds the loader, not the tests.
"""

import builtins
import io
import os
import pathlib

import pytest
import yaml
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from hugin.api.app import CONTENT_SECURITY_POLICY, LOOPBACK_HOSTS, MAX_CONTEXT, create_app
from hugin.api.data import load_explorer
from hugin.api.models import FACTS_LABEL
from hugin.case.loader import load_case
from hugin.core.config import REPO_ROOT
from tests.api_runs import CASE_ID, RUN_ID, build_run, ready_of, settings, write_run

pytestmark = pytest.mark.unit

CASE_DIR = REPO_ROOT / "testdata" / "cases" / CASE_ID
RAW_KEY = yaml.load((CASE_DIR / "key" / "key.yaml").read_bytes(), Loader=yaml.CSafeLoader)
BASE = "http://127.0.0.1"
WRITE_METHODS = ("POST", "PUT", "PATCH", "DELETE")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    manifest, rows = build_run()
    write_run(runs, manifest, rows)
    return load_explorer(settings(runs), RUN_ID, lambda _id: ready_of(manifest))


@pytest.fixture(scope="module")
def client(data):
    return TestClient(create_app(data), base_url=BASE)


@pytest.fixture(scope="module")
def case():
    return load_case(CASE_DIR)


def content(case, source_id):
    return case.content_of(source_id)


# --- the case and its sources ------------------------------------------------------------


def test_health_names_the_case_and_the_run(client):
    assert client.get("/api/health").json() == {
        "status": "ok",
        "case_id": CASE_ID,
        "run_id": RUN_ID,
    }


def test_the_case_list_holds_the_case_of_the_run_with_its_origin(client, case):
    (summary,) = client.get("/api/cases").json()
    assert summary["case_id"] == CASE_ID
    assert summary["title"] == case.title
    assert summary["data_origin"] == "synthetic"
    assert "synthetic" in summary["data_origin_label"]
    assert summary["n_sources"] == len(case.sources) == 26
    assert summary["n_facts"] == len(RAW_KEY["facts"])
    assert summary["retrieval_run_id"] == RUN_ID


def test_the_case_lists_its_sources_with_ids_titles_and_doc_types(client, case):
    body = client.get(f"/api/cases/{CASE_ID}").json()
    assert [s["source_id"] for s in body["sources"]] == [s.source_id for s in case.sources]
    for got, source in zip(body["sources"], case.sources, strict=True):
        assert got["doc_type"] == source.doc_type
        assert got["title_as_written"] == source.title_as_written
        assert got["doc_type_label"] == source.doc_type_label
        assert got["n_chars"] == len(source.content)
    assert client.get(f"/api/cases/{CASE_ID}/sources").json() == body["sources"]


def test_one_source_by_id(client, case):
    body = client.get(f"/api/cases/{CASE_ID}/sources/s05").json()
    assert body["source_id"] == "s05"
    assert body["n_chars"] == len(content(case, "s05"))


def test_the_whole_source_text_is_the_rendered_text(client, case):
    body = client.get(f"/api/cases/{CASE_ID}/sources/s21/text").json()
    text = content(case, "s21")  # an .eml, decoded by render_source
    assert body["text"] == text
    assert (body["fragment_start"], body["fragment_end"], body["n_chars"]) == (
        0,
        len(text),
        len(text),
    )
    assert body["highlight"] is None


def test_a_fragment_around_a_span_marks_the_span_on_the_whole_text(client, case):
    text = content(case, "s01")
    body = client.get(
        f"/api/cases/{CASE_ID}/sources/s01/text", params={"start": 597, "end": 609, "context": 20}
    ).json()
    assert (body["fragment_start"], body["fragment_end"]) == (577, 629)
    assert body["text"] == text[577:629]
    assert body["highlight"] == {"char_start": 597, "char_end": 609}
    assert text[597:609] == "Wiek: 76 lat"


def test_a_fragment_is_clipped_at_both_ends_of_the_text(client, case):
    n = len(content(case, "s01"))
    first = client.get(f"/api/cases/{CASE_ID}/sources/s01/text", params={"start": 0, "end": 5})
    assert first.json()["fragment_start"] == 0
    last = client.get(f"/api/cases/{CASE_ID}/sources/s01/text", params={"start": n - 1, "end": n})
    assert last.json()["fragment_end"] == n


@pytest.mark.parametrize(
    "params",
    [
        {"start": 5},
        {"end": 5},
        {"start": 5, "end": 5},
        {"start": 9, "end": 5},
        {"start": 0, "end": 10_000_000},
        {"start": -1, "end": 5},
        {"start": 0, "end": 5, "context": MAX_CONTEXT + 1},
        {"start": "a", "end": 5},
    ],
)
def test_a_span_outside_the_text_or_half_given_is_refused(client, params):
    response = client.get(f"/api/cases/{CASE_ID}/sources/s01/text", params=params)
    assert response.status_code == 422


# --- the facts of the key --------------------------------------------------------------------


def test_the_facts_are_the_keys_and_say_so(client):
    body = client.get(f"/api/cases/{CASE_ID}/facts").json()
    assert body["origin"] == "key"
    assert body["facts_label"] == FACTS_LABEL == "facts from the key, not from the model"
    assert body["key_author"] == RAW_KEY["author"]
    assert [f["fact_id"] for f in body["facts"]] == [f["id"] for f in RAW_KEY["facts"]]
    for got, raw in zip(body["facts"], RAW_KEY["facts"], strict=True):
        assert got["kind"] == raw["kind"]
        assert got["statement_pl"] == raw["statement_pl"]
        assert got["clause_refs"] == raw.get("clause_refs", [])
        assert got["facts_label"] == FACTS_LABEL


def test_every_citation_quote_is_the_rendered_text_at_its_span_and_the_keys_quote(client, case):
    body = client.get(f"/api/cases/{CASE_ID}/facts").json()
    seen = 0
    for got, raw in zip(body["facts"], RAW_KEY["facts"], strict=True):
        expected = raw.get("citations", [])
        assert len(got["citations"]) == len(expected)
        for citation, cited in zip(got["citations"], expected, strict=True):
            span = (citation["char_start"], citation["char_end"])
            assert span == (cited["char_start"], cited["char_end"])
            assert citation["source_id"] == cited["source_id"]
            text = content(case, cited["source_id"])
            assert citation["quote"] == text[span[0] : span[1]] == cited["quote"]
            seen += 1
    assert seen > 100


def test_one_fact_by_id(client):
    body = client.get(f"/api/cases/{CASE_ID}/facts/f.009").json()
    assert body["fact_id"] == "f.009"
    assert body["origin"] == "key"
    assert body["clause_refs"] == ["ST-PR-06.3.1", "ST-PR-06.3.4"]


# --- the clauses of a fact from the stored run ----------------------------------------------


def test_the_top_clauses_of_a_fact_mark_the_keys_gold(client, data):
    body = client.get(f"/api/cases/{CASE_ID}/facts/f.009/clauses").json()
    assert body["run_id"] == RUN_ID
    assert (body["variant"], body["search"], body["ef_search"], body["k"]) == (
        "clause-title_section",
        "exact",
        None,
        5,
    )
    assert body["origin"] == "key"
    assert body["facts_label"] == FACTS_LABEL
    assert "not a live search" in body["retrieval_label"]
    assert body["searched"] is True
    assert body["gold_clause_ids"] == ["ST-PR-06.3.1", "ST-PR-06.3.4"]
    assert [hit["rank"] for hit in body["hits"]] == [1, 2, 3, 4, 5]
    assert [hit["gold"] for hit in body["hits"]] == [False, True, False, False, False]
    gold = body["hits"][1]["clauses"][0]
    assert gold["clause_id"] == "ST-PR-06.3.1"
    assert gold["gold"] is True
    assert gold["text"] == data.clauses["ST-PR-06.3.1"].text
    assert gold["text"].startswith("3.1. ")
    assert gold["procedure_code"] == "ST-PR-06"
    assert body["gold_rank"] == {"chunk_rank": 2, "clause_rank": 2, "depth": 125}


def test_the_clause_text_is_the_procedure_files_text(client):
    body = client.get(f"/api/cases/{CASE_ID}/facts/f.009/clauses").json()
    procedures = REPO_ROOT / "testdata" / "procedures"
    for hit in body["hits"]:
        for clause in hit["clauses"]:
            (procedure,) = procedures.glob(f"{clause['procedure_code']}-*.md")
            assert clause["text"] in procedure.read_text(encoding="utf-8")


def test_another_variant_and_search_and_a_smaller_k(client):
    body = client.get(
        f"/api/cases/{CASE_ID}/facts/f.009/clauses",
        params={"variant": "fixed-64-16", "search": "hnsw", "ef_search": 10, "k": 3},
    ).json()
    assert (body["variant"], body["search"], body["ef_search"]) == ("fixed-64-16", "hnsw", 10)
    assert len(body["hits"]) == 3
    assert all(len(hit["clauses"]) == 2 for hit in body["hits"])
    assert not any(hit["gold"] for hit in body["hits"])
    assert body["gold_rank"] == {"chunk_rank": None, "clause_rank": None, "depth": 10}


@pytest.mark.parametrize(
    "params",
    [
        {"variant": "clause-none"},
        {"variant": "../x"},
        {"search": "hnsw"},
        {"search": "hnsw", "ef_search": 40},
        {"search": "exact", "ef_search": 10},
        {"search": "fuzzy"},
        {"k": 0},
        {"k": 6},
    ],
)
def test_a_variant_or_search_the_run_does_not_hold_is_refused(client, params):
    response = client.get(f"/api/cases/{CASE_ID}/facts/f.009/clauses", params=params)
    assert response.status_code == 422


def test_a_fact_without_clauses_was_not_searched(client):
    fact = next(f["id"] for f in RAW_KEY["facts"] if not f.get("clause_refs"))
    body = client.get(f"/api/cases/{CASE_ID}/facts/{fact}/clauses").json()
    assert body["searched"] is False
    assert body["hits"] == []
    assert body["gold_rank"] is None


def test_the_run_names_its_options_and_its_agreement_record(client):
    body = client.get(f"/api/cases/{CASE_ID}/retrieval").json()
    assert body["run_id"] == RUN_ID
    assert body["variants"] == ["clause-title_section", "fixed-64-16"]
    assert body["searches"] == [
        {"search": "exact", "ef_search": None},
        {"search": "hnsw", "ef_search": 10},
    ]
    assert body["max_k"] == 5
    assert [entry["passed"] for entry in body["agreement"]] == [True, True]
    assert "not a live search" in body["retrieval_label"]


# --- ids from the request ----------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/api/cases/case-02",
        "/api/cases/case-02/facts",
        f"/api/cases/{CASE_ID}/sources/s99",
        f"/api/cases/{CASE_ID}/sources/s99/text",
        f"/api/cases/{CASE_ID}/facts/f.999",
        f"/api/cases/{CASE_ID}/facts/f.999/clauses",
        "/api/no-such-route",
    ],
)
def test_an_unknown_id_is_not_found(client, path):
    assert client.get(path).status_code == 404


@pytest.mark.parametrize(
    "path",
    [
        "/api/cases/Case-01",
        "/api/cases/case_01",
        "/api/cases/.case-01",
        f"/api/cases/{CASE_ID}/sources/s01.txt",
        f"/api/cases/{CASE_ID}/sources/..manifest",
        f"/api/cases/{CASE_ID}/sources/.s01",
        f"/api/cases/{CASE_ID}/sources/s01%00",
        f"/api/cases/{CASE_ID}/facts/f.1x",
        f"/api/cases/{CASE_ID}/facts/dev.001",
    ],
)
def test_an_id_that_is_not_a_plain_name_is_refused(client, path):
    assert client.get(path).status_code == 422


def test_a_fact_id_takes_any_number_of_ascii_digits_and_no_other_digit(client):
    """Review F7: the key takes ``f.`` and any number of digits; the route took six."""
    assert client.get(f"/api/cases/{CASE_ID}/facts/f.0000009").status_code == 404
    assert client.get(f"/api/cases/{CASE_ID}/facts/f.{'9' * 62}").status_code == 404
    arabic_indic_nine = chr(0x669)
    assert client.get(f"/api/cases/{CASE_ID}/facts/f.{arabic_indic_nine}").status_code == 422


@pytest.mark.parametrize(
    "path",
    [
        "/api/cases/../../key/key.yaml",
        f"/api/cases/{CASE_ID}/sources/..%2F..%2Fkey%2Fkey.yaml",
        f"/api/cases/{CASE_ID}/sources/%2e%2e/text",
        f"/api/cases/{CASE_ID}/sources/s01%2F..%2F..%2Fmanifest.yaml/text",
    ],
)
def test_a_path_in_an_id_reaches_nothing(client, path):
    assert client.get(path).status_code in (404, 422)


def test_no_request_opens_a_file(client, monkeypatch):
    """Every answer comes from what was loaded before the server listened: with every way to
    open a file broken, every route still answers."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("a request opened a file")

    for owner, name in [
        (builtins, "open"),
        (io, "open"),
        (os, "open"),
        (os, "listdir"),
        (os, "scandir"),
        (pathlib.Path, "open"),
        (pathlib.Path, "read_text"),
        (pathlib.Path, "read_bytes"),
    ]:
        monkeypatch.setattr(owner, name, refuse)
    paths = [
        "/api/health",
        "/api/cases",
        f"/api/cases/{CASE_ID}",
        f"/api/cases/{CASE_ID}/sources",
        f"/api/cases/{CASE_ID}/sources/s05",
        f"/api/cases/{CASE_ID}/sources/s05/text?start=10&end=20",
        f"/api/cases/{CASE_ID}/facts",
        f"/api/cases/{CASE_ID}/facts/f.009",
        f"/api/cases/{CASE_ID}/facts/f.009/clauses?k=2",
        f"/api/cases/{CASE_ID}/retrieval",
    ]
    for path in paths:
        assert client.get(path).status_code == 200, path


# --- read only ---------------------------------------------------------------------------


def _api_routes(routes):
    """Every APIRoute, also inside the routers FastAPI 0.141 includes lazily."""
    for route in routes:
        if isinstance(route, APIRoute):
            yield route
        inner = getattr(route, "original_router", None)  # fastapi.routing._IncludedRouter
        if inner is not None:
            yield from _api_routes(inner.routes)


def test_every_route_takes_get_only(data):
    app = create_app(data)
    routes = list(_api_routes(app.routes))
    assert len(routes) == 10
    for route in routes:
        assert route.methods == {"GET"}, route.path
    others = [r for r in app.routes if getattr(r, "methods", None) is not None]
    for route in others:
        assert route.methods <= {"GET", "HEAD"}, route.path
    operations = [m for item in app.openapi()["paths"].values() for m in item]
    assert operations == ["get"] * 10


@pytest.mark.parametrize("method", [*WRITE_METHODS, "OPTIONS"])
@pytest.mark.parametrize(
    "path",
    [
        "/api/health",
        "/api/cases",
        f"/api/cases/{CASE_ID}",
        f"/api/cases/{CASE_ID}/sources/s01/text",
        f"/api/cases/{CASE_ID}/facts",
        f"/api/cases/{CASE_ID}/facts/f.009/clauses",
        f"/api/cases/{CASE_ID}/retrieval",
    ],
)
def test_no_endpoint_accepts_a_write_method(client, method, path):
    assert client.request(method, path, json={"x": 1}).status_code == 405


def test_the_docs_page_is_off_and_the_schema_is_under_api(client):
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    schema = client.get("/api/openapi.json").json()
    methods = {m for item in schema["paths"].values() for m in item}
    assert methods == {"get"}


def test_api_answers_are_not_cached_and_not_sniffed(client):
    response = client.get("/api/health")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "server" not in response.headers


# --- hosts -------------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["127.0.0.1:54680", "localhost:54680", "127.0.0.1"])
def test_a_loopback_host_is_served(client, host):
    assert client.get("/api/health", headers={"host": host}).status_code == 200


@pytest.mark.parametrize(
    "host", ["rebound.example:54680", "192.0.2.10:54680", "0.0.0." + "0:54680", "devbox"]
)
def test_another_host_is_refused(client, host):
    """A page on another site cannot read the API through a name rebound to 127.0.0.1."""
    assert client.get("/api/health", headers={"host": host}).status_code == 400


def test_the_hosts_are_loopback_only():
    assert LOOPBACK_HOSTS == ("127.0.0.1", "localhost")


# --- the built frontend at / (same origin) ----------------------------------------------


@pytest.fixture
def with_frontend(data, tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>explorer</title>")
    (dist / "main.js").write_text("console.log(1)")
    outside = tmp_path / "outside.txt"
    outside.write_text("not served")
    (dist / "link.txt").symlink_to(outside)
    return TestClient(create_app(data, frontend_dir=dist), base_url=BASE)


def test_the_frontend_is_served_at_the_root_beside_the_api(with_frontend):
    assert "explorer" in with_frontend.get("/").text
    assert with_frontend.get("/main.js").status_code == 200
    assert with_frontend.get("/api/health").json()["run_id"] == RUN_ID


def test_the_frontend_takes_no_write_and_follows_no_link(with_frontend):
    assert with_frontend.post("/").status_code == 405
    assert with_frontend.put("/main.js").status_code == 405
    assert with_frontend.get("/link.txt").status_code == 404
    assert with_frontend.get("/../outside.txt").status_code == 404
    assert with_frontend.get("/%2e%2e/outside.txt").status_code == 404


def test_the_page_files_are_revalidated_and_the_api_is_not_stored(with_frontend):
    assert with_frontend.get("/").headers["cache-control"] == "no-cache"
    assert with_frontend.get("/main.js").headers["cache-control"] == "no-cache"
    assert with_frontend.get("/api/health").headers["cache-control"] == "no-store"


# --- the page's content security policy (EX-UI) ------------------------------------------


def _policy(header):
    directives = {}
    for part in header.split(";"):
        name, *sources = part.split()
        assert name not in directives, f"{name} given twice"
        directives[name] = sources
    return directives


@pytest.mark.parametrize(
    ("path", "status"),
    [("/", 200), ("/main.js", 200), ("/api/health", 200), ("/api/cases/nope", 404), ("/x", 404)],
)
def test_every_answer_carries_the_content_security_policy(with_frontend, path, status):
    response = with_frontend.get(path)
    assert response.status_code == status
    assert response.headers["content-security-policy"] == CONTENT_SECURITY_POLICY


def test_a_refused_host_gets_the_policy_too(with_frontend):
    response = with_frontend.get("/", headers={"host": "rebound.example"})
    assert response.status_code == 400
    assert response.headers["content-security-policy"] == CONTENT_SECURITY_POLICY


def test_the_policy_allows_this_origin_only_and_nothing_inline():
    policy = _policy(CONTENT_SECURITY_POLICY)
    assert policy["default-src"] == ["'none'"]
    for name in ("script-src", "style-src", "connect-src", "img-src", "font-src", "base-uri"):
        assert policy[name] == ["'self'"], name
    assert policy["frame-ancestors"] == ["'none'"]
    assert policy["form-action"] == ["'none'"]
    # Every directive but the Trusted Types one, whose 'script' names sinks, not sources.
    sources = {
        source
        for name, values in policy.items()
        if name != "require-trusted-types-for"
        for source in values
    }
    assert sources <= {"'self'", "'none'"}, "no other origin, scheme, wildcard or keyword"
    for loose in ("'unsafe-inline'", "'unsafe-eval'", "'unsafe-hashes'", "*", "data:", "http:"):
        assert loose not in CONTENT_SECURITY_POLICY


def test_the_policy_requires_trusted_types_for_scripts():
    """User decision D155 (P45): a plain string into a DOM script sink (innerHTML, a script's
    text, eval-like calls) is refused. No trusted-types directive: it would also have to name
    Angular's own policies, and 'allow-duplicates' or a wildcard would weaken it."""
    policy = _policy(CONTENT_SECURITY_POLICY)
    assert policy["require-trusted-types-for"] == ["'script'"]
    assert "trusted-types" not in policy
    assert set(policy) == {
        "default-src",
        "script-src",
        "style-src",
        "img-src",
        "font-src",
        "connect-src",
        "manifest-src",
        "base-uri",
        "form-action",
        "frame-ancestors",
        "require-trusted-types-for",
    }


def test_without_a_build_there_is_no_root(data, tmp_path):
    client = TestClient(create_app(data, frontend_dir=tmp_path / "missing"), base_url=BASE)
    assert client.get("/").status_code == 404
    assert client.get("/api/health").status_code == 200
