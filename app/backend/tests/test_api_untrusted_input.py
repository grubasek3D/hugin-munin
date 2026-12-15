"""The explorer API against hostile ids, spans and numbers in a request (offline).

A case id, source id, fact id, variant or span from the request is matched against what was
loaded or refused by pattern; it never reaches the file system or a query. An error says what
was wrong and never echoes what the request sent or case text.
"""

import pytest
from fastapi.testclient import TestClient

from hugin.api.app import MAX_CONTEXT, create_app
from hugin.api.data import load_explorer
from tests.api_live import raw_get, serving
from tests.api_runs import CASE_ID, RUN_ID, build_run, ready_of, settings, write_run

pytestmark = pytest.mark.unit

BASE = "http://127.0.0.1"
TEXT = f"/api/cases/{CASE_ID}/sources/s01/text"
CLAUSES = f"/api/cases/{CASE_ID}/facts/f.009/clauses"
ECHO_MARK = "Zq7canaryQ"

HOSTILE = [
    "..",
    "../..",
    "%2e%2e",
    "%2e%2e%2f%2e%2e%2fetc%2fpasswd",
    "..%5c..%5cwindows",
    "%252e%252e%252f",
    "s01%00",
    "s01%0a",
    "s01%20",
    "%20s01",
    "s01;x",
    "s01%3bx",
    "s01%23",
    "%EF%BC%8E%EF%BC%8E%EF%BC%8F",  # fullwidth ../
    "%E2%80%A5%E2%80%A5",  # two dot leader
    "%D1%951",  # a Cyrillic look-alike of s
    "s%CE%BF1",  # Greek omicron for o
    "%E2%80%AEs01",  # right-to-left override
    "S01%CC%81",  # combining mark
    "s0%EF%BC%91",  # fullwidth 1
    "%FF%FE",  # not UTF-8
    "a" * 5000,
    "%00",
    "~",
    "*",
    "%25",
    "{x}",
]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    manifest, rows = build_run()
    write_run(runs, manifest, rows)
    data = load_explorer(settings(runs), RUN_ID, lambda _id: ready_of(manifest))
    return TestClient(create_app(data), base_url=BASE)


@pytest.fixture(scope="module")
def live(client, tmp_path_factory):
    with serving(client.app, tmp_path_factory.mktemp("sock")) as path:
        yield path


TEMPLATES = [
    "/api/cases/{h}",
    "/api/cases/{h}/sources",
    "/api/cases/" + CASE_ID + "/sources/{h}",
    "/api/cases/" + CASE_ID + "/sources/{h}/text",
    "/api/cases/" + CASE_ID + "/facts/{h}",
    "/api/cases/" + CASE_ID + "/facts/{h}/clauses",
]


@pytest.mark.parametrize("hostile", HOSTILE)
@pytest.mark.parametrize("template", TEMPLATES)
def test_a_hostile_id_in_a_raw_request_reaches_nothing(live, template, hostile):
    """The request line is sent byte for byte to a real server (no client normalising
    ``..``): a refusal or a not-found, never a file's text or a traceback."""
    status, body = raw_get(live, template.format(h=hostile).encode())
    assert status in (404, 422, 400), (template, hostile, status)
    assert b"root:" not in body
    assert b"Traceback" not in body
    assert b"Zq7" not in body


@pytest.mark.parametrize(
    "target",
    [
        b"/api/cases/case-01/sources/../../../key/key.yaml",
        b"/api/cases/case-01/sources/../manifest.yaml",
        b"/api/cases/case-01/../../key/key.yaml",
        b"/api/../../../../etc/passwd",
        b"/../../../../etc/passwd",
        b"/%2e%2e/%2e%2e/etc/passwd",
        b"/..%2f..%2fetc/passwd",
        b"//etc/passwd",
        b"/etc/passwd",
        b"/index.html/../../../etc/passwd",
    ],
)
def test_a_dot_segment_target_serves_no_file_of_the_host(live, target):
    status, body = raw_get(live, target)
    assert b"root:" not in body
    assert b"statement_pl" not in body  # the key's text
    assert b"quote:" not in body
    assert status in (200, 400, 404, 405, 422)


@pytest.mark.parametrize("method", [b"POST", b"PUT", b"PATCH", b"DELETE", b"OPTIONS", b"TRACE"])
def test_a_real_server_refuses_every_write_method(live, method):
    status, _ = raw_get(live, b"/api/cases/case-01/facts", method=method)
    assert status in (400, 405, 501)


@pytest.mark.parametrize("host", [b"evil.example", b"127.0.0.1.evil.example", b"10.0.0.1"])
def test_a_real_server_refuses_a_foreign_host_header(live, host):
    status, _ = raw_get(live, b"/api/health", host=host)
    assert status == 400


@pytest.mark.parametrize("hostile", ["s01%0a", "s01%20", "s01%00", "%00"])
def test_a_control_character_is_never_an_id(client, hostile):
    assert client.get(f"/api/cases/{CASE_ID}/sources/{hostile}").status_code != 200


@pytest.mark.parametrize(
    "query",
    [
        "start=-1&end=5",
        "start=5&end=5",
        "start=9&end=5",
        "start=0&end=0",
        "start=a&end=5",
        "start=1.5&end=5",
        "start=1e3&end=5000",
        "start=%00&end=5",
        "start=0&end=99999999999999999999999999",
        "start=99999999999999999999999999&end=99999999999999999999999999",
        f"start=0&end=5&context={MAX_CONTEXT + 1}",
        "start=0&end=5&context=-1",
        "start=0&end=5&context=99999999999999999999",
        "start=0&end=5&context=x",
        "start=0&end=5&start=1&end=2&context=3&context=4",
        "start=%20&end=5",
        "end=5",
        "start=2",
        "start=%D9%A1&end=5",  # Arabic-indic digit
        "start=%EF%BC%91&end=5",  # fullwidth 1
    ],
)
def test_a_bad_span_is_refused_without_echo(client, query):
    response = client.get(f"{TEXT}?{query}")
    if response.status_code == 200:
        # Only a well-formed repeated parameter may pass; the span stays inside the text.
        body = response.json()
        assert 0 <= body["fragment_start"] <= body["fragment_end"] <= body["n_chars"]
        return
    assert response.status_code == 422, query
    assert "Traceback" not in response.text


def test_the_reversed_and_oversized_spans_name_the_range_not_the_text(client):
    n_chars = client.get(f"/api/cases/{CASE_ID}/sources/s01").json()["n_chars"]
    for query in (
        "start=10&end=5",
        f"start=0&end={n_chars + 1}",
        f"start={n_chars}&end={n_chars}",
    ):
        response = client.get(f"{TEXT}?{query}")
        assert response.status_code == 422
        detail = str(response.json()["detail"])
        assert str(n_chars) in detail or "start" in detail
    full = client.get(f"{TEXT}?start=0&end={n_chars}&context={MAX_CONTEXT}")
    assert full.status_code == 200
    assert full.json()["fragment_end"] == n_chars


def test_a_fragment_never_exceeds_the_span_and_its_context(client):
    body = client.get(f"{TEXT}?start=500&end=520&context={MAX_CONTEXT}").json()
    assert body["fragment_end"] - body["fragment_start"] <= 20 + 2 * MAX_CONTEXT
    assert len(body["text"]) == body["fragment_end"] - body["fragment_start"]


@pytest.mark.parametrize(
    "query",
    [
        "k=0",
        "k=-1",
        "k=101",
        "k=99999999999999999999999",
        "k=x",
        "k=",
        "variant=",
        "variant=%00",
        "variant=../../x",
        "variant=" + "a" * 3000,
        "variant=clause-title_section%00",
        "variant=CLAUSE",
        "search=",
        "search=exact%00",
        "search=hnsw&ef_search=0",
        "search=hnsw&ef_search=-5",
        "search=hnsw&ef_search=99999999999999999999",
        "search=hnsw&ef_search=abc",
        "ef_search=10",
        "search=exact&ef_search=",
    ],
)
def test_a_bad_clause_query_is_refused(client, query):
    response = client.get(f"{CLAUSES}?{query}")
    assert response.status_code == 422, (query, response.status_code)
    assert "Traceback" not in response.text


def test_an_unknown_variant_error_lists_the_runs_variants_only(client):
    response = client.get(f"{CLAUSES}?variant=clause-none")
    assert response.status_code == 422
    assert "clause-title_section" in response.text
    assert "fixed-64-16" in response.text


def test_no_error_body_holds_case_text(client):
    """A refusal names the pattern, the range or the options; none holds text of the case.
    (A 422 of FastAPI's validation repeats the request's own input; that is the caller's
    text, not the case's, and is not tested here.)"""
    shown = client.get(f"{TEXT}?start=100&end=400").json()["text"]
    probes = [
        f"{TEXT}?start=400&end=100",
        f"{TEXT}?start=0&end=99999999",
        f"{TEXT}?start=3",
        f"{CLAUSES}?variant=nope",
        f"{CLAUSES}?k=0",
        f"/api/cases/{CASE_ID}/sources/s99/text?start=100&end=400",
        f"/api/cases/{CASE_ID}/facts/f.999",
        "/api/cases/case-99",
    ]
    for probe in probes:
        response = client.get(probe)
        assert response.status_code >= 400, probe
        for piece in (shown[:40], shown[100:140], shown[200:240]):
            assert piece not in response.text, probe


def test_a_host_header_beyond_loopback_is_refused_before_any_route(client):
    for host in ("evil.example", "127.0.0.1.evil.example", "localhost.evil.example", "[::1]", ""):
        response = client.get("/api/health", headers={"host": host})
        assert response.status_code == 400, host
